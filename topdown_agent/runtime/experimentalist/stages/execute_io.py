"""File and parameter helpers for the TopFD -> TopPIC execute stage."""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import re
import shutil
import stat
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePath
from typing import Any

from topdown_agent.analysis.proteoform import analyze_toppic_proteoforms
from topdown_agent.config import settings
from topdown_agent.runtime import run_io
from topdown_agent.runtime.experimentalist import evidence as E
from topdown_agent.runtime.experimentalist import knobs
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.service import beneath_io, sandbox, toolsandbox_host

logger = logging.getLogger(__name__)
_TOPFD_SUFFIXES = ("_ms2.feature", "_ms1.feature", "_ms2.msalign", "_ms1.msalign")


def _is_configured_path(root: os.PathLike[str] | str | None) -> bool:
    return root is not None and os.fspath(root).strip() not in ("", ".")


def _abs_ancestors_shallow_to_deep(target_dir: Path) -> list[Path]:
    abs_p = Path(os.path.abspath(os.fspath(target_dir)))
    return [anc for anc in reversed((abs_p, *abs_p.parents)) if anc.parent != anc]


def _find_realpath_anchor(ancs: list[Path], expected_real: str) -> Path | None:
    return next((anc for anc in ancs if os.path.realpath(os.fspath(anc)) == expected_real), None)


def _infer_workspace_anchors(ancs: list[Path]) -> list[Path]:
    if settings.has_thread_workspace_root() and (tr_path := sandbox.thread_workspace_root()) is not None:
        tr = os.path.abspath(os.fspath(tr_path))
        tr_real = os.path.realpath(tr)
        for anc in ancs:
            if os.path.abspath(os.fspath(anc.parent)) in (tr, tr_real):
                return [anc, Path(os.path.realpath(os.fspath(anc)))]
        return []
    sw_real = os.path.realpath(os.path.abspath(os.fspath(settings.studio_workspace())))
    if (anc := _find_realpath_anchor(ancs, sw_real)) is not None:
        return [anc, Path(sw_real)]
    return []


def resolve_run_anchors(db_ws: Path | None, target_dir: Path | None) -> tuple[Path, ...]:
    """Return literal and canonical workspace anchors matching *target_dir*."""
    ancs = _abs_ancestors_shallow_to_deep(target_dir) if _is_configured_path(target_dir) else []
    if _is_configured_path(db_ws):
        hit = _find_realpath_anchor(ancs, os.path.realpath(os.fspath(db_ws)))
        anchors = [hit, db_ws] if hit is not None else [db_ws]
    else:
        anchors = _infer_workspace_anchors(ancs)
    return tuple(dict.fromkeys(a for a in anchors if _is_configured_path(a)))


@contextmanager
def anchor_scopes(anchors: tuple[Path, ...] | list[Path] | Path | None) -> Iterator[None]:
    """Bind one or more workspace anchor paths into ``beneath_io`` without duplicates."""
    items = (anchors,) if isinstance(anchors, Path) else tuple(anchors or ())
    existing = beneath_io._ACTIVE_ANCHOR.get()
    with ExitStack() as stack:
        for anc in items:
            if _is_configured_path(anc) and anc not in existing:
                stack.enter_context(beneath_io.anchor_scope(anc))
        yield


@contextmanager
def open_confined_fd_path(
    root: Path, rel: str | os.PathLike[str], *, anchor: Path | None = None,
) -> Iterator[str]:
    """Open *rel* strictly beneath *root* and yield its ``/proc/self/fd/<fd>`` path."""
    need = anchor is not None or active_workspace_anchor(target=root) is None
    ancs = resolve_run_anchors(anchor, root) if need else ()
    with anchor_scopes(ancs):
        fd = beneath_io.open_read_beneath(root, rel)
    try:
        yield f"/proc/self/fd/{fd}"
    finally:
        os.close(fd)


def existing_file_beneath(
    path: Any, *, roots: tuple[Path, ...] = (), anchor: Path | None = None,
) -> str | None:
    """Return *path* as a string when it refers to a regular file inside run *roots*."""
    if not isinstance(path, str) or not path.strip():
        return None
    valid_roots = tuple(Path(r) for r in (roots or E.active_run_roots()) if _is_configured_path(r))
    if not valid_roots:
        logger.warning("Refusing unanchored result path check without run roots: %s", path)
        return None
    try:
        root, rel = run_io.beneath_loc(path, valid_roots)
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing out-of-run result path %s outside %s: %s", path, valid_roots, exc)
        return None
    need = anchor is not None or active_workspace_anchor(target=root) is None
    ancs = resolve_run_anchors(anchor, root) if need else ()
    try:
        with anchor_scopes(ancs):
            st = beneath_io.stat_beneath(root, rel)
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing confined stat failure for result path %s: %s", path, exc)
        return None
    except (FileNotFoundError, OSError):
        return None
    return str(Path(path)) if stat.S_ISREG(st.st_mode) else None


def collect_run_roots(output_dir: Path | None, stages: Any = ()) -> tuple[Path, ...]:
    """Return non-empty run confinement roots from *output_dir* and stage work roots."""
    cands = [output_dir, *(getattr(s, "work_root", None) for s in stages)]
    return tuple(dict.fromkeys(Path(c) for c in cands if _is_configured_path(c)))


def _anchor_match_score(anchor: Path, abs_parts: tuple[str, ...]) -> tuple[int, int] | None:
    abs_a = os.path.abspath(os.fspath(anchor))
    real_a = os.path.realpath(abs_a)
    for is_abs, base in ((1, abs_a), (0, real_a)):
        b_parts = PurePath(base).parts
        if len(b_parts) > 1 and len(abs_parts) >= len(b_parts) and abs_parts[:len(b_parts)] == b_parts:
            return (len(b_parts), is_abs)
    return None


def _match_anchor_for_target(target: Path, anchors: tuple[str | os.PathLike[str], ...]) -> Path | None:
    if not _is_configured_path(target):
        return None
    abs_parts = PurePath(os.path.abspath(os.fspath(target))).parts
    best: tuple[tuple[int, int], Path] | None = None
    for raw in anchors:
        if not _is_configured_path(raw):
            continue
        cand = Path(os.fspath(raw))
        if (score := _anchor_match_score(cand, abs_parts)) is not None and (best is None or score > best[0]):
            best = (score, cand)
    return best[1] if best is not None else None


def active_workspace_anchor(anchors: tuple[Path, ...] = (), target: Path | None = None) -> Path | None:
    """Return the bound anchor literally containing *target*, or None."""
    if target is None:
        return None
    cand = anchors or beneath_io._ACTIVE_ANCHOR.get()
    return _match_anchor_for_target(target, cand)


def anchors_for_dir(target_dir: Path) -> tuple[Path, ...]:
    """Return active anchors plus inferred workspace anchors when *target_dir* lacks one."""
    anchors = beneath_io._ACTIVE_ANCHOR.get()
    if active_workspace_anchor(target=target_dir) is not None:
        return anchors
    return (*anchors, *resolve_run_anchors(None, target_dir))


@contextmanager
def host_input_scope(workspace_root: Path | None) -> Iterator[None]:
    """Bind ``toolsandbox_host.host_read_scope`` with ``output_root=None`` for *workspace_root*."""
    if not _is_configured_path(workspace_root) or toolsandbox_host._FACT_READ_SCOPE.get() is not None:
        yield
        return
    with toolsandbox_host.host_read_scope(output_root=None, workspace_root=workspace_root):
        yield


def _customer_workspace_for(path: Path) -> Path | None:
    if (ws := active_workspace_anchor(target=path)) is not None:
        return ws
    if not settings.has_thread_workspace_root() and _is_configured_path(path.parent):
        return _match_anchor_for_target(path, (settings.studio_workspace(),))
    return None


@contextmanager
def run_controller_scope(db_ws: Path | None, output_dir: Path | None, stages: Any = ()) -> Iterator[None]:
    """Bind workspace anchors, host read scope, and run-confinement roots for a controller."""
    ws = db_ws if _is_configured_path(db_ws) else active_workspace_anchor(target=output_dir)
    ancs = resolve_run_anchors(db_ws, output_dir) if _is_configured_path(db_ws) or ws is None else ()
    if ws is None and output_dir is not None:
        ws = active_workspace_anchor(ancs, target=output_dir)
    with anchor_scopes(ancs), host_input_scope(ws), E.run_roots_scope(collect_run_roots(output_dir, stages)):
        yield


def write_sweep_outputs(
    output_dir: Path, results: dict[str, Any], candidates: Any, *, anchor: Path | None = None,
) -> None:
    """Persist controller results and candidate modifications beneath *output_dir*."""
    need = anchor is not None or active_workspace_anchor(target=output_dir) is None
    ancs = resolve_run_anchors(anchor, output_dir) if need else ()
    with anchor_scopes(ancs):
        beneath_io.ensure_root_dir(output_dir)
        beneath_io.write_text_atomic(output_dir, "results.json", json.dumps(results, indent=2, default=str), mode=0o644)
        beneath_io.write_text_atomic(
            output_dir, "candidate_modifications.json", json.dumps(candidates, indent=2, default=str), mode=0o644,
        )


def ensure_dir_beneath(root: Path, rel: str = ".") -> None:
    """Create *root* and optional *rel* subdirectory without following symlinks."""
    beneath_io.ensure_root_dir(root)
    if rel != ".":
        beneath_io.mkdir_p(root, rel, mode=0o755)


def read_diag_json_bytes(cwd: Path) -> bytes | None:
    """Read stage-diagnostics.json beneath *cwd*, returning None when absent."""
    try:
        return run_io.read_bytes_beneath(cwd, "stage-diagnostics.json")
    except FileNotFoundError:
        return None


def list_matching_paths(directory: Path, pattern: str) -> list[Path]:
    """List child paths in *directory* matching *pattern* via fd-based scandir."""
    return sorted(directory / e.name for e in beneath_io.listdir(directory, ".") if fnmatchcase(e.name, pattern))


def find_glob_beneath(directory: Path, pattern: str) -> list[Path]:
    """List non-symlink children of *directory* matching *pattern* beneath it."""
    entries = beneath_io.listdir(directory, ".")
    return sorted(directory / e.name for e in entries if fnmatchcase(e.name, pattern) and not e.is_symlink())


def _configured_sources(allowed_sources: tuple[Path | None, ...]) -> list[Path]:
    return [Path(p) for p in allowed_sources if _is_configured_path(p)]


def _match_allowed_raw(candidate: Path, sources: list[Path]) -> Path | None:
    abs_cand = os.path.abspath(os.fspath(candidate))
    return next((src for src in sources if os.path.abspath(os.fspath(src)) == abs_cand), None)


def _match_validated_source(link_target: str, sources: list[Path]) -> Path | None:
    norm_target = os.path.normpath(link_target)
    if (raw_hit := _match_allowed_raw(Path(norm_target), sources)) is not None:
        return raw_hit
    for src in sources:
        if os.path.lexists(src):
            stat_customer_input(src)
            if str(src.resolve()) == norm_target:
                return src
    return None


def is_internal_path(path: Path, *, out_root: Path | None = None, roots: tuple[Path, ...] = ()) -> bool:
    """Return True when *path* lies within active run/work confinement roots."""
    abs_p = Path(os.path.abspath(os.fspath(path)))
    for root in (*roots, *E.active_run_roots(), out_root):
        if not _is_configured_path(root):
            continue
        try:
            beneath_io.rel_from_path(root, abs_p, allow_root=True)
            return True
        except beneath_io.BeneathPathError:
            continue
    return False


def _internal_loc_and_anchors(
    path: Path, out_root: Path | None, src_roots: tuple[Path, ...],
) -> tuple[Path, str, tuple[Path, ...]]:
    eff = tuple(r for r in (*src_roots, *E.active_run_roots(), out_root) if _is_configured_path(r))
    root, rel = run_io.beneath_loc(path, eff)
    ancs = resolve_run_anchors(None, root) if active_workspace_anchor(target=root) is None else ()
    return root, rel, ancs


def _open_unanchored_dir_and_stat(path: Path) -> tuple[int, str, os.stat_result]:
    raw = os.fspath(path)
    if "\x00" in raw or "\\" in raw or not path.name or ".." in Path(raw).parts:
        logger.warning("Refusing invalid unanchored customer input path %s", path)
        raise toolsandbox_host.ProgramLocationRefused("path refused: invalid customer input path")
    abs_p = Path(os.path.abspath(raw))
    try:
        dfd = beneath_io.open_dir(abs_p.parent, ".", anchor=Path("/"))
    except beneath_io.BeneathPathError as exc:
        logger.warning("Refusing unanchored customer input with symlink ancestor %s: %s", path, exc)
        raise toolsandbox_host.ProgramLocationRefused("path refused: unanchored symlink in customer input") from exc
    try:
        st = os.stat(abs_p.name, dir_fd=dfd, follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            logger.warning("Refusing unanchored symlink customer input %s", path)
            raise toolsandbox_host.ProgramLocationRefused("path refused: unanchored symlink customer input")
    except BaseException:
        os.close(dfd)
        raise
    return dfd, abs_p.name, st


def _unanchored_customer_op(path: Path, *, open_stream: bool, binary: bool = False, errors: str = "replace") -> Any:
    dfd, leaf, st = _open_unanchored_dir_and_stat(path)
    fd = -1
    try:
        toolsandbox_host.validate_host_read_path(path, toolsandbox_host.build_host_policy(None))
        if not open_stream:
            return st
        fd = os.open(leaf, os.O_RDONLY | beneath_io._NOFOLLOW, dir_fd=dfd)
        mode = "rb" if binary else "r"
        stream = os.fdopen(fd, mode, encoding=None if binary else "utf-8", errors=None if binary else errors)
        fd = -1
        return stream
    except OSError as exc:
        if exc.errno in beneath_io._ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            logger.warning("Refusing unanchored symlink customer input %s: %s", path, exc)
            raise toolsandbox_host.ProgramLocationRefused("path refused: unanchored symlink customer input") from exc
        raise
    finally:
        if fd >= 0:
            os.close(fd)
        os.close(dfd)


def stat_customer_input(
    path: Path, *, out_root: Path | None = None, src_roots: tuple[Path, ...] = (),
) -> os.stat_result:
    """Stat *path* via ``beneath_io`` inside active run dirs or host input validation externally."""
    if is_internal_path(path, out_root=out_root, roots=src_roots):
        root, rel, ancs = _internal_loc_and_anchors(path, out_root, src_roots)
        with anchor_scopes(ancs):
            return beneath_io.stat_beneath(root, rel)
    if toolsandbox_host._FACT_READ_SCOPE.get() is not None:
        return toolsandbox_host.stat_host_fact_file(path, input_only=True)
    if (ws := _customer_workspace_for(path)) is not None:
        with toolsandbox_host.host_read_scope(output_root=None, workspace_root=ws):
            return toolsandbox_host.stat_host_fact_file(path, input_only=True)
    return _unanchored_customer_op(path, open_stream=False)


def open_customer_input_stream(
    path: Path, *, out_root: Path | None = None, src_roots: tuple[Path, ...] = (),
    binary: bool = False, errors: str = "replace",
):
    """Open *path* via ``run_io`` inside active run dirs or host input validation externally."""
    if is_internal_path(path, out_root=out_root, roots=src_roots):
        root, rel, ancs = _internal_loc_and_anchors(path, out_root, src_roots)
        with anchor_scopes(ancs):
            return run_io.open_read_stream(root, rel, binary=binary, errors=errors)
    mode = "rb" if binary else "r"
    enc, errs = (None, None) if binary else ("utf-8", errors)
    if toolsandbox_host._FACT_READ_SCOPE.get() is not None:
        return toolsandbox_host.open_host_fact_file(path, mode=mode, encoding=enc, errors=errs, input_only=True)
    if (ws := _customer_workspace_for(path)) is not None:
        with toolsandbox_host.host_read_scope(output_root=None, workspace_root=ws):
            return toolsandbox_host.open_host_fact_file(path, mode=mode, encoding=enc, errors=errs, input_only=True)
    return _unanchored_customer_op(path, open_stream=True, binary=binary, errors=errors)


def _resolve_internal_trusted_input(
    path: Path, work_root: Path, rel: str, allowed_sources: tuple[Path | None, ...],
) -> Path:
    st = beneath_io.stat_entry(work_root, rel, follow=False)
    if not stat.S_ISLNK(st.st_mode):
        return path
    try:
        beneath_io.stat_beneath(work_root, rel)
        return path
    except beneath_io.BeneathPathError:
        target = beneath_io.readlink_entry(work_root, rel)
        if not os.path.isabs(target):
            raise
        if (matched := _match_validated_source(target, _configured_sources(allowed_sources))) is None:
            raise
        stat_customer_input(matched)
        return matched


def resolve_trusted_input(path: Path, work_root: Path, allowed_sources: tuple[Path | None, ...]) -> Path:
    """Verify *path* is confined within *work_root* or matches a validated customer input."""
    if _is_configured_path(work_root):
        try:
            rel = beneath_io.rel_from_path(work_root, path)
        except beneath_io.BeneathPathError:
            rel = None
        if rel is not None:
            return _resolve_internal_trusted_input(path, work_root, rel, allowed_sources)
    sources = _configured_sources(allowed_sources)
    stat_customer_input(path)
    if _match_allowed_raw(path, sources) is not None:
        return path
    resolved_path = str(path.resolve())
    for src in (s for s in sources if os.path.lexists(s)):
        stat_customer_input(src)
        if str(src.resolve()) == resolved_path:
            return path
    raise beneath_io.BeneathPathError(f"path refused: {path} outside work root")


def stage_or_verify_link(
    dst: Path, expected_src: Path, work_root: Path, allowed_sources: tuple[Path | None, ...],
) -> None:
    """Stage *expected_src* at *dst*, or verify an existing entry stays confined."""
    if os.path.lexists(dst):
        resolve_trusted_input(dst, work_root, allowed_sources)
        return
    trusted_src = resolve_trusted_input(expected_src, work_root, allowed_sources)
    from topdown_agent.service import staging

    staging.pipeline_link_or_copy(trusted_src.resolve(), dst)


def stage_trial_inputs(
    work: Path, source: Path, work_root: Path, allowed_sources: tuple[Path | None, ...],
    *, feature_path: Path | None = None,
) -> bool:
    """Stage trial msalign and optional feature file under ``work/<msalign_stem>.feature``."""
    stage_or_verify_link(work / source.name, source, work_root, allowed_sources)
    feature_src = feature_path if feature_path is not None else source.with_suffix(".feature")
    if not os.path.lexists(feature_src):
        return False
    trusted_feat = resolve_trusted_input(feature_src, work_root, allowed_sources)
    stage_or_verify_link(work / source.with_suffix(".feature").name, trusted_feat, work_root, allowed_sources)
    return True


@dataclass(frozen=True, slots=True)
class _Done:
    msalign: Path
    diagnostics: dict[str, float]
    sha: str = ""


def _spectra_sha(msalign: Path, *, roots: tuple[Path, ...] = ()) -> str:
    """Hash of the spectra, not the file: TopFD's header carries a timestamp and
    the parameters, so two configurations that deconvolute identically still
    write different files."""
    with run_io.open_read_path(msalign, roots=roots, errors="replace") as fh:
        text = fh.read()
    first = text.find("BEGIN IONS")
    return hashlib.sha1(text[max(first, 0):].encode("utf-8")).hexdigest()[:16]


def _read_done(art: Path, identity: dict[str, Any] | None = None, verified: bool = False) -> _Done | None:
    """A published TopFD artifact, or None if there is none it can trust: the
    marker must name an existing msalign, carry the same input identity, and
    (unless this process already checked it) hash to the recorded spectra."""
    try:
        meta = json.loads(run_io.read_text_beneath(art, "DONE.json"))
        rel = beneath_io.rel_from_path(art, art / meta["msalign"])
        st = beneath_io.stat_beneath(art, rel)
    except (FileNotFoundError, OSError, ValueError, KeyError):
        return None
    if st.st_size == 0 or not stat.S_ISREG(st.st_mode):
        return None
    if identity is not None and meta.get("identity") != identity:
        return None
    msalign = art / rel
    sha = str(meta.get("msalign_sha") or "")
    if not verified and (not sha or _spectra_sha(msalign, roots=(art,)) != sha):
        logger.warning("topfd artifact %s does not match its marker; recomputing", art.name)
        return None
    return _Done(msalign=msalign, diagnostics=dict(meta.get("diagnostics") or {}), sha=sha)


_MSMS_SCANS_RE = re.compile(r"^#Number of MS/MS scans:\s*(\d+)", re.MULTILINE)


def _stat_optional_beneath(path: Path) -> bool:
    root, rel = run_io.beneath_loc(path)
    try:
        beneath_io.stat_beneath(root, rel)
    except FileNotFoundError:
        return False
    return True


def _topfd_output_problem(returncode: int, msalign: Path) -> str:
    """Why a TopFD run's output cannot be used ("" when it can)."""
    if returncode != 0:
        return f"topfd exited rc={returncode}"
    if not _stat_optional_beneath(msalign):
        return f"no {msalign.name} (an MS1-only or aborted run)"
    if not _stat_optional_beneath(msalign.with_suffix(".feature")):
        return f"no {msalign.with_suffix('.feature').name}"
    with run_io.open_read_path(msalign, errors="replace") as fh:
        text = fh.read()
    blocks = text.count("BEGIN IONS")
    if blocks == 0 or blocks != text.count("END IONS"):
        return f"{msalign.name} holds {blocks} spectrum blocks, some unterminated or none"
    # TopFD writes one block per MS/MS scan, but may drop a scan it cannot
    # process (PXD002768 F36: 394 blocks for 395 scans, in every TopFD run of it).
    # A small shortfall is that; a large one, or any excess, is a broken output.
    m = _MSMS_SCANS_RE.search(text[:5000])
    if m:
        scans = int(m.group(1))
        if blocks > scans or blocks < scans - max(2, scans // 100):
            return f"{msalign.name} holds {blocks} blocks but its header counts {scans} MS/MS scans"
    return ""


def file_identity(path: Path | None) -> str | None:
    """Content fingerprint of an input file: its size and a hash of its first and
    last 8 MB (a whole-file hash of a multi-GB mzML on the NAS costs minutes)."""
    if path is None:
        return None
    path = Path(path)
    try:
        with open_customer_input_stream(path, binary=True) as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(0)
            h = hashlib.sha1(str(size).encode())
            h.update(fh.read(8 << 20))
            if size > 16 << 20:
                fh.seek(-(8 << 20), os.SEEK_END)
                h.update(fh.read())
            else:
                h.update(fh.read())
    except OSError:
        return f"missing:{path}"
    return f"{size}:{h.hexdigest()[:16]}"


def tool_identity(runner: Any) -> str:
    """Which binary a runner executes (path, size and mtime), for cache keys and
    the resume check. Test runners without a binary identify by class name."""
    binary = getattr(runner, "_binary", None)
    if not binary:
        return type(runner).__name__
    found = shutil.which(binary) or binary
    try:
        st = Path(found).resolve().stat()
        return f"{Path(found).resolve()}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return str(binary)


def _collect_metric_values(res: Any, out: dict[str, float]) -> None:
    if res is not None and not res.error:
        for m in res.metrics:
            if isinstance(m.value, (int, float)) and not isinstance(m.value, bool):
                out[m.id] = float(m.value)


def _sibling_mzml_name(msalign_name: str) -> str:
    for suf in _TOPFD_SUFFIXES:
        if msalign_name.endswith(suf):
            return f"{msalign_name[: -len(suf)]}.mzML"
    return f"{Path(msalign_name).stem}.mzML"


def _topfd_instrument_profile(msalign: Path, mzml_path: Path | None, *, roots: tuple[Path, ...] = ()) -> str:
    from topdown_agent.analysis._profile import detect_instrument_class_from_mzml
    target = mzml_path if mzml_path is not None else msalign.with_name(_sibling_mzml_name(msalign.name))
    try:
        with open_customer_input_stream(target, src_roots=roots, binary=True) as fh:
            return detect_instrument_class_from_mzml(f"/proc/self/fd/{fh.fileno()}") or "unknown"
    except (FileNotFoundError, OSError):
        return "unknown"


def _analyze_topfd_feature_fd(
    msalign: Path, profile: str, out: dict[str, float], *, roots: tuple[Path, ...] = (),
) -> None:
    from topdown_agent.analysis.feature import analyze_topfd_feature_quality
    feat = msalign.with_suffix(".feature")
    try:
        with open_customer_input_stream(feat, src_roots=roots, binary=True) as fh:
            res = analyze_topfd_feature_quality(f"/proc/self/fd/{fh.fileno()}", profile_override=profile)
            _collect_metric_values(res, out)
    except FileNotFoundError:
        pass


def _topfd_diagnostics(
    msalign: Path, *, mzml_path: Path | None = None, roots: tuple[Path, ...] = ()
) -> dict[str, float]:
    """Numeric deconvolution metrics for the reasoning stages (steering, not targets)."""
    out: dict[str, float] = {}
    try:
        from topdown_agent.analysis.msalign import analyze_msalign_quality
        profile = _topfd_instrument_profile(msalign, mzml_path, roots=roots)
        with open_customer_input_stream(msalign, src_roots=roots, binary=True) as fh:
            ms_fd_path = f"/proc/self/fd/{fh.fileno()}"
            _collect_metric_values(analyze_msalign_quality(ms_fd_path, profile_override=profile), out)
            _analyze_topfd_feature_fd(msalign, profile, out, roots=roots)
            if (peaks := _median_peaks_fd(ms_fd_path)) is not None:
                out["median_peaks_per_spectrum"] = peaks
    except Exception:  # noqa: BLE001 — diagnostics are advisory
        logger.warning("topfd diagnostics failed for %s", msalign, exc_info=True)
    return out


def _median_peaks_fd(fd_path: str) -> float | None:
    counts: list[int] = []
    n = 0
    in_block = False
    with open(fd_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("BEGIN IONS"):
                in_block, n = True, 0
            elif line.startswith("END IONS"):
                in_block = False
                counts.append(n)
            elif in_block and line[:1].isdigit():
                n += 1
    if not counts:
        return None
    counts.sort()
    return float(counts[len(counts) // 2])


def _suspect_topfd_gain(ref: T.Trial, new: T.Trial) -> bool:
    """A TopFD change that raised the isotope-shift share by more than
    SUSPECT_ISOTOPE_RISE: its extra identifications may be precursors assigned
    one isotope off, which the target-decoy FDR does not see."""
    if T.normalize(ref.config).get("topfd") == T.normalize(new.config).get("topfd"):
        return False
    a = ref.diagnostics.get("isotope_error_fraction")
    b = new.diagnostics.get("isotope_error_fraction")
    return a is not None and b is not None and b - a > E.SUSPECT_ISOTOPE_RISE


def flat_params(config: T.Config) -> dict[str, Any]:
    """The legacy flat view of a configuration: TopPIC knobs by bare name, TopFD
    knobs as `topfd.<name>`. Kept for readers of `best_params`."""
    return {**dict(config.get("toppic") or {}), **{f"topfd.{k}": v for k, v in (config.get("topfd") or {}).items()}}


_flat = flat_params


def topfd_idempotency_key(dataset_id: str, topfd_params: dict[str, Any]) -> str:
    """Stable fingerprint of (dataset, normalized TopFD params) for deconv reuse."""
    norm = json.dumps({"d": dataset_id, "p": dict(sorted(topfd_params.items()))}, sort_keys=True, default=str)
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()[:16]


_MSALIGN_BLOCK_RE = re.compile(r"BEGIN IONS.*?END IONS\s*", re.DOTALL)


def _subsample_msalign(src: Path, dst: Path, fraction: float, seed: int, *, src_roots: tuple[Path, ...] = ()) -> None:
    """Write ``dst`` keeping about ``fraction`` of ``src``'s MS2 spectrum blocks.

    A block is kept when a seeded hash of its spectrum id falls below
    ``fraction``, so subsample ``seed`` holds the same spectra under every TopFD
    configuration (spectrum ids are scan-derived and do not change with the
    deconvolution). Header and block order are kept. FR-3 noise band only.
    """
    with open_customer_input_stream(src, src_roots=src_roots, errors="replace") as fh:
        text = fh.read()
    dst_root, dst_rel = run_io.beneath_loc(dst)
    first = text.find("BEGIN IONS")
    if first < 0:                       # no spectrum blocks -> copy verbatim
        beneath_io.write_text_atomic(dst_root, dst_rel, text, mode=0o644)
        return
    header, body = text[:first], text[first:]
    blocks = _MSALIGN_BLOCK_RE.findall(body)
    if not blocks:
        beneath_io.write_text_atomic(dst_root, dst_rel, text, mode=0o644)
        return

    def kept(i: int, block: str) -> bool:
        m = re.search(r"^(?:SPECTRUM_ID|ID)=(\S+)", block, re.MULTILINE)
        sid = m.group(1) if m else str(i)
        d = hashlib.blake2b(f"{seed}:{sid}".encode(), digest_size=4).digest()
        return int.from_bytes(d, "big") / 2**32 < fraction

    keep = [b for i, b in enumerate(blocks) if kept(i, b)] or blocks[:1]
    beneath_io.write_text_atomic(dst_root, dst_rel, header + "".join(keep), mode=0o644)


def _render_value(v: Any) -> str:
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)


def _build_topfd_args(topfd_params: dict[str, Any]) -> list[str]:
    """Map TopFD param names -> CLI flags via the knob registry (TopFD 1.8.1).

    Unknown names are dropped here, but nothing unknown should reach this point:
    plans are validated against the same registry before they are proposed.
    """
    args: list[str] = []
    for k, v in topfd_params.items():
        info = knobs.get("topfd", k)
        if info is None or info.flag is None or v is None:
            continue
        if info.type == "bool":
            if v:
                args.append(info.flag)
        else:
            args.extend([info.flag, _render_value(v)])
    return args


def _normalize_param_keys(params: dict[str, Any]) -> dict[str, Any]:
    """Strip a `toppic.`/`topfd.` namespace off plan parameter keys.

    The knob universe is presented to the reasoning stages as `toppic.num_shift`,
    and plans came back naming their params the same way. Nothing downstream
    recognised that form, so every parameter was dropped on the way to toppic and
    a run's candidates all returned the baseline count while its trace showed a
    varied search.
    """
    out: dict[str, Any] = {}
    for k, v in params.items():
        out.setdefault(k.split(".", 1)[1] if k.startswith(("toppic.", "topfd.")) else k, v)
    return out


def _bind_local_ptm(eff: dict[str, Any], args: list[str], work_dir: Path | None, n_shift: int, write: bool) -> None:
    has_miscore = eff.get("miscore_threshold") is not None
    if not ("--variable-ptm-file-name" in args or has_miscore or (n_shift >= 1 and work_dir is not None)):
        return
    if work_dir is None:
        raise ValueError("miscore_threshold requires work_dir to write the local PTM file")
    if write:
        from topdown_agent.runtime.experimentalist.ptm_evidence import local_ptm_mod_text
        beneath_io.write_text_atomic(work_dir, "local_ptm_mod.txt", local_ptm_mod_text(), mode=0o644)
    args.extend(["--local-ptm-file-name", "local_ptm_mod.txt"])
    if not has_miscore:
        eff["miscore_threshold"] = knobs.KNOB_BY_NAME["miscore_threshold"].default


def _apply_ptm_strategy(eff: dict[str, Any], args: list[str], work_dir: Path | None, write: bool = True) -> None:
    from topdown_agent.runtime.experimentalist.ptm_protocol import PTMLoaderError, suggest_protocol
    strategy = eff.pop("ptm_strategy", None)
    if composed := eff.pop("variable_ptms", None):
        strategy = composed if isinstance(composed, str) else "+".join(composed)
    raw_ns = eff.get("num_shift")
    num_shift = int((knobs.KNOB_BY_NAME["num_shift"].default or 1) if raw_ns is None else raw_ns)
    if strategy is not None:
        if work_dir is None:
            raise ValueError("ptm_strategy requires work_dir to write the mod file")
        try:
            protocol = suggest_protocol(strategy, num_shift=num_shift)
        except PTMLoaderError as e:
            logger.warning("ptm_strategy %r rejected: %s — falling back to unknown_only", strategy, e)
            protocol = suggest_protocol("unknown_only", num_shift=num_shift)
        eff["num_shift"] = num_shift = protocol.num_shift
        if protocol.mod_file_text:
            if write:
                beneath_io.write_text_atomic(work_dir, "ptm_mod.txt", protocol.mod_file_text, mode=0o644)
            args.extend(["--variable-ptm-file-name", "ptm_mod.txt"])
    _bind_local_ptm(eff, args, work_dir, num_shift, write)


def _build_args(op_args: dict[str, Any], work_dir: Path | None = None, *, write_files: bool = True) -> list[str]:
    """Map runner-side param names to toppic CLI flags; set write_files=False for flag-only probing."""
    args: list[str] = []
    # Derived from the knob registry rather than kept alongside it: a knob the
    # search space offers is runnable by construction.
    flag_map = {k.param: k.flag for k in knobs.KNOBS if k.flag and k.type != "bool"}
    bool_flags = {k.param: k.flag for k in knobs.KNOBS if k.flag and k.type == "bool"}
    effective = dict(op_args)
    _apply_ptm_strategy(effective, args, work_dir, write=write_files)
    for k, v in effective.items():
        if k in flag_map and v is not None:
            # None is how a plan says "leave this unset"; rendering it produced
            # `--fixed-mod None`, and toppic exited rc=1.
            args.extend([flag_map[k], _render_value(v)])
        elif k in bool_flags and v:
            args.append(bool_flags[k])
    return args


def _find_proteoform_tsv(work_dir: Path, msalign_stem: str) -> Path | None:
    try:
        cands = find_glob_beneath(work_dir, f"{msalign_stem}*_toppic_proteoform.tsv")
    except FileNotFoundError:
        return None
    return cands[0] if cands else None


def parse_all_metrics_path(fd_path: str) -> dict[str, float]:
    """Extract numeric proteoform metrics from an already-opened TSV or fd path."""
    result = analyze_toppic_proteoforms(fd_path)
    if result.error:
        return {}
    return {
        m.id: float(m.value) for m in result.metrics
        if isinstance(m.value, (int, float)) and not isinstance(m.value, bool)
    }


def _parse_all_metrics(work_dir: Path, msalign_stem: str) -> dict[str, float]:
    """Full numeric metric set from the proteoform analyzer (FR-11 diagnostics).

    These are steering signals for the reasoning stages — NOT optimization
    targets. Empty dict if no output / parse error.
    """
    pf_file = _find_proteoform_tsv(work_dir, msalign_stem)
    if pf_file is None:
        return {}
    with open_confined_fd_path(work_dir, pf_file.name) as fd_path:
        return parse_all_metrics_path(fd_path)
