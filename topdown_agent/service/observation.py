"""Tool-agnostic execution fingerprint, collected on every run.

The channel's differential acceptance (docs/design/tool-integration-channel.md)
compares runs against each other: a signed baseline, mutated inputs, repeats,
and history. All four need the same comparable object, and it must be produced
by the framework — a per-tool collector would make every tool's observations
incomparable, which defeats the purpose.

Three deliberate choices, each of which was got wrong first:

1. **`rows` is a STRUCTURAL count, not a domain count.** On the archived healthy
   TopPIC PrSM table, `hookkit.count_data_rows` reports 45 (it counts the
   parameter block as data), a tab-width heuristic reports 17 (it counts
   homologue continuation lines), and the file's own header says 14. Those are
   three different questions. This module answers only the structural one and
   says so via `rows_method`. The domain count stays where it already lives —
   the tool's own `validate_output` metadata.

2. **Elapsed is frozen before collection starts.** Hashing a multi-GB artifact
   takes real time, and `ToolResult.duration_seconds` feeds the reproduction
   differential check. Collecting inside the measured window would make the tool
   look slower the more outputs it wrote.

3. **Collection never fails a run.** Every field degrades to an explicit status
   string rather than raising — but it degrades *visibly*, because a silently
   empty observation would read as "nothing anomalous" to the very gates that
   exist to catch silent wrongness.
"""
from __future__ import annotations

from . import bounded_walk, toolsandbox_mounts

import hashlib
import os
import re
import socket
import stat
from pathlib import Path
from typing import Any

from ..path_bounds import is_link_or_junction

# Hashing is bounded: past this size we record the size and say we skipped.
# Chosen so the common top-down artifacts (msalign ~1MB, PrSM tables ~100KB)
# always hash, while MSFragger/TopPIC multi-GB outputs do not stall the runner.
MAX_HASH_BYTES = 256 * 1024 * 1024
_HASH_CHUNK = 1 << 20

# Log markers are pulled from the full log file, not ToolResult.log_tail:
# _tail_text keeps only the last 20 lines, and a tool's summary line
# ("Number of PrSMs: 1247") is usually written well before the end.
MAX_LOG_SCAN_BYTES = 4 * 1024 * 1024
_MARKER_RE = re.compile(
    r"^\s*(?:Number of [\w \-]+|Total [\w \-]+|[\w \-]*(?:identified|processed)[\w \-]*)\s*[:=]\s*\S.*$",
    re.IGNORECASE,
)
MAX_MARKERS = 40

_TABULAR_SUFFIXES = {".tsv", ".csv", ".txt"}


def _open_read_fh(
    path: Path, output_root: Path | None, policy: Any, *, text: bool = False, root_fd: int | None = None,
):
    if output_root is None:
        return path.open("r", errors="ignore", encoding="utf-8") if text else path.open("rb")
    kw = {"root_fd": root_fd} if root_fd is not None else {}
    fd = toolsandbox_mounts.open_host_output_read(path, output_root=output_root, policy=policy, **kw)
    return os.fdopen(fd, "r", errors="ignore", encoding="utf-8") if text else os.fdopen(fd, "rb")


def _sha256(
    path: Path, size: int, *, output_root: Path | None = None, policy: Any = None, root_fd: int | None = None,
) -> tuple[str | None, str]:
    """(digest, status). Bounded — see MAX_HASH_BYTES."""
    if size > MAX_HASH_BYTES:
        return None, f"skipped:too_large({size})"
    try:
        h = hashlib.sha256()
        with _open_read_fh(path, output_root, policy, root_fd=root_fd) as fh:
            while chunk := fh.read(_HASH_CHUNK):
                h.update(chunk)
        return h.hexdigest(), "ok"
    except (toolsandbox_mounts.ProgramLocationRefused, OSError) as exc:
        return None, f"error:{type(exc).__name__}"


def _tabular_shape(
    path: Path, *, output_root: Path | None = None, policy: Any = None, root_fd: int | None = None,
) -> dict[str, Any]:
    """Structural row/column count for a delimited text file.

    The header is taken to be the line with the most delimiters; rows are the
    following non-empty lines. This is a STRUCTURAL reading — see the module
    docstring on why it deliberately disagrees with a tool's self-reported
    identification count.
    """
    try:
        with _open_read_fh(path, output_root, policy, text=True, root_fd=root_fd) as fh:
            lines = fh.read().splitlines()
    except (toolsandbox_mounts.ProgramLocationRefused, OSError) as exc:
        return {"rows": None, "columns": None, "rows_method": f"error:{type(exc).__name__}"}
    if not lines:
        return {"rows": 0, "columns": 0, "rows_method": "empty_file"}
    counts = [ln.count("\t") for ln in lines]
    width = max(counts)
    if width < 1:
        # Not actually delimited — report line count and say we could not
        # identify a header rather than inventing a row count.
        return {"rows": None, "columns": None,
                "lines": len(lines), "rows_method": "no_delimiter"}
    hdr = counts.index(width)
    rows = sum(1 for ln in lines[hdr + 1:] if ln.strip())
    return {
        "rows": rows,
        "columns": [c.strip() for c in lines[hdr].split("\t")],
        "lines": len(lines),
        "rows_method": "widest_line_is_header",
    }


def _dir_entry_count(real: Path, output_root: Path, policy: Any, *, root_fd: int | None = None) -> int | None:
    from . import beneath_io
    try:
        if policy is None or policy.isolate_sessions:
            rel = beneath_io.rel_from_path(output_root, real, allow_root=True)
            return len(beneath_io.listdir(output_root if root_fd is None else root_fd, rel))
        return sum(1 for _ in real.iterdir())
    except (OSError, beneath_io.BeneathPathError):
        return None


def _describe_output(raw: str, output_root: Path, policy: Any = None, *, root_fd: int | None = None) -> dict[str, Any]:
    from . import beneath_io

    p = Path(raw)
    try:
        kw = {"root_fd": root_fd} if root_fd is not None else {}
        real = Path(toolsandbox_mounts.validate_host_output_read(p, output_root=output_root, policy=policy, **kw))
        if policy is None or policy.isolate_sessions:
            rel = beneath_io.rel_from_path(output_root, p, allow_root=True)
            st = beneath_io.stat_beneath(output_root if root_fd is None else root_fd, rel)
        else:
            st = real.lstat()
    except (toolsandbox_mounts.ProgramLocationRefused, beneath_io.BeneathPathError, OSError) as exc:
        return {"path": raw, "exists": False, "stat_status": f"error:{type(exc).__name__}"}
    if not stat.S_ISREG(st.st_mode):
        # Directory-valued outputs are real (topindex writes `<fasta>_idx/`).
        # Report the shape rather than pretending it is a file.
        n = _dir_entry_count(real, output_root, policy, root_fd=root_fd) if stat.S_ISDIR(st.st_mode) else 0
        return {"path": raw, "exists": True, "kind": "directory", "entries": n}
    digest, hstat = _sha256(p, st.st_size, output_root=output_root, policy=policy, root_fd=root_fd)
    out: dict[str, Any] = {
        "path": raw, "exists": True, "kind": "file",
        "bytes": st.st_size, "checksum": digest, "checksum_status": hstat,
    }
    if p.suffix.lower() in _TABULAR_SUFFIXES:
        out.update(_tabular_shape(p, output_root=output_root, policy=policy, root_fd=root_fd))
    return out


MAX_UNCLAIMED = 200


def _unclaimed_file_size(
    p: Path, output_root: Path, policy: Any, *, root_fd: int | None = None,
) -> tuple[bool, int | None]:
    from . import beneath_io

    try:
        kw = {"root_fd": root_fd} if root_fd is not None else {}
        real = Path(toolsandbox_mounts.validate_host_output_read(p, output_root=output_root, policy=policy, **kw))
    except (toolsandbox_mounts.ProgramLocationRefused, beneath_io.BeneathPathError):
        return False, None
    try:
        if policy is None or policy.isolate_sessions:
            rel = beneath_io.rel_from_path(output_root, p)
            st = beneath_io.stat_beneath(output_root if root_fd is None else root_fd, rel)
            return (True, st.st_size) if stat.S_ISREG(st.st_mode) else (False, None)
    except (beneath_io.BeneathPathError, OSError):
        return False, None
    if not real.is_file():
        return False, None
    try:
        size: int | None = os.lstat(real).st_size
    except OSError:
        size = None
    return True, size


def _unclaimed(
    output_root: Path, output_files: tuple[str, ...], log_file: Path | None,
    policy: Any = None, *, root_fd: int | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Files under the node directory that the tool's validator did not claim.

    Counted on every run, not only failed ones: a successful run that also left
    files nobody declared is exactly the case where a product exists with no
    producer on record. Recursive; a claimed directory claims everything under
    it (topindex writes `<fasta>_idx/`). Capped, and says so when capped. Only
    path and size — hashing strays would cost what hashing products costs.
    """
    claimed = {os.path.abspath(f) for f in output_files}
    claimed_dirs = [c for c in claimed if not is_link_or_junction(c) and os.path.isdir(c)]
    skip = os.path.abspath(log_file) if log_file is not None else ""
    found: list[dict[str, Any]] = []
    try:
        for p in bounded_walk.rglob(output_root):
            # Run records (.run/status.json is written while the tool runs;
            # see runtime/run_records.py) are bookkeeping, not products.
            if ".run" in p.relative_to(output_root).parts:
                continue
            ap = os.path.abspath(p)
            if ap in claimed or ap == skip or any(ap.startswith(d + os.sep) for d in claimed_dirs):
                continue
            ok, size = _unclaimed_file_size(p, output_root, policy, root_fd=root_fd)
            if not ok:
                continue
            if len(found) >= MAX_UNCLAIMED:
                return found, f"capped({MAX_UNCLAIMED})"
            found.append({"path": ap, "bytes": size})
    except bounded_walk.TraversalIncomplete as exc:
        return sorted(found, key=lambda item: item["path"]), f"partial:{exc}"
    except OSError as exc:
        return found, f"error:{type(exc).__name__}"
    found.sort(key=lambda item: item["path"])
    return found, "ok"


def _log_markers(
    log_file: Path | None, output_root: Path | None = None, policy: Any = None, *, root_fd: int | None = None,
) -> dict[str, Any]:
    """Summary-shaped lines from the FULL log, not the 20-line tail."""
    if log_file is None:
        return {"markers": [], "markers_status": "ok"}
    try:
        with _open_read_fh(log_file, output_root, policy, text=True, root_fd=root_fd) as fh:
            size = os.fstat(fh.fileno()).st_size
            if size > MAX_LOG_SCAN_BYTES:
                fh.seek(size - MAX_LOG_SCAN_BYTES)
                fh.readline()          # drop the partial line
                truncated = True
            else:
                truncated = False
            markers = [ln.strip() for ln in fh if _MARKER_RE.match(ln)]
    except (toolsandbox_mounts.ProgramLocationRefused, OSError) as exc:
        return {"markers": [], "markers_status": f"error:{type(exc).__name__}"}
    status = "ok" if not truncated else "tail_only"
    if len(markers) > MAX_MARKERS:
        markers, status = markers[-MAX_MARKERS:], status + ",capped"
    return {"markers": markers, "markers_status": status}


def _env(spec_name: str, binary: str | None, params: dict[str, Any],
         tool_version: str | None) -> dict[str, Any]:
    env: dict[str, Any] = {"tool": spec_name, "host": socket.gethostname(),
                           "tool_version": tool_version}
    if binary:
        env["binary"] = binary
        bp = Path(binary)
        if bp.is_file():
            try:
                digest, st = _sha256(bp, bp.stat().st_size)
                env["binary_sha256"], env["binary_sha256_status"] = digest, st
            except OSError as exc:
                env["binary_sha256_status"] = f"error:{type(exc).__name__}"
        else:
            # A bare name resolved through PATH ("java", "easypqp") is not a
            # path we can hash; say so instead of leaving the field absent.
            env["binary_sha256_status"] = "skipped:not_a_file"
    if "threads" in params:
        env["threads"] = params["threads"]
    return env


def _open_obs_root(output_root: Path, policy: Any, ws_anchor: str | Path | None) -> int | None:
    from contextlib import suppress

    from . import beneath_io

    if policy is not None and not policy.isolate_sessions:
        return None
    with suppress(FileNotFoundError, beneath_io.BeneathPathError, OSError), beneath_io.anchor_scope(ws_anchor):
        fd, owned = beneath_io._open_root_fd(output_root)
        return fd if owned else os.dup(fd)
    return None


def _collect_fs_obs(
    obs: dict[str, Any], output_files: tuple[str, ...], output_root: Path,
    log_file: Path, runtime_params: dict[str, Any],
) -> None:
    from . import beneath_io

    ws_anchor = runtime_params.get("_workspace_root")
    policy = toolsandbox_mounts.build_host_policy(ws_anchor, output_root=output_root)
    with beneath_io.anchor_scope(ws_anchor):
        rfd = _open_obs_root(output_root, policy, ws_anchor)
        try:
            obs["outputs"] = [_describe_output(f, output_root, policy=policy, root_fd=rfd) for f in output_files]
            obs["unregistered_outputs"], obs["unregistered_status"] = _unclaimed(
                output_root, output_files, log_file, policy=policy, root_fd=rfd)
            obs.update(_log_markers(log_file, output_root=output_root, policy=policy, root_fd=rfd))
        finally:
            if rfd is not None:
                os.close(rfd)


def collect(
    *,
    tool: str,
    status: str,
    exit_code: int | None,
    elapsed_seconds: float,
    output_files: tuple[str, ...],
    output_root: Path,
    log_file: Path,
    runtime_params: dict[str, Any],
    tool_version: str | None = None,
) -> dict[str, Any]:
    """Build the observation vector. Never raises — see module docstring."""
    obs: dict[str, Any] = {
        "schema": 1,
        "status": status,
        "exit_code": exit_code,
        "elapsed_seconds": elapsed_seconds,
    }
    try:
        _collect_fs_obs(obs, output_files, output_root, log_file, runtime_params)
        obs["env"] = _env(tool, runtime_params.get("binary_path"), runtime_params, tool_version)
        obs["collection_status"] = "ok"
    except Exception as exc:  # noqa: BLE001 — collection must not fail a run
        # Visible degradation: a silently empty observation would read as
        # "nothing anomalous" to the gates that exist to catch silent wrongness.
        obs["collection_status"] = f"error:{type(exc).__name__}: {exc}"
    return obs
