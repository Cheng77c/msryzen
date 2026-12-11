"""The directories the product manages inside a workspace (L9 §2.1).

The one module that spells their names: every other module builds its paths from
these constants, so moving a directory is a change here and nowhere else. Each
value is relative to the workspace root.
"""
from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath
from typing import Literal

from topdown_agent.path_bounds import PathBoundsError, check_ident, is_within

#: The deployment workspace when STUDIO_WORKSPACE is unset; read through
#: ``config.settings.DEFAULT_WORKSPACE_ROOT``, the one default.
DEFAULT_WORKSPACE_ROOT = (
    str(Path(tempfile.gettempdir()) / "topdown_workspace") if os.name == "nt" else "/tmp/topdown_workspace"
)
#: Where the product keeps its own state inside a workspace (CLAUDE D14).
PRODUCT_DIR = ".msryzen"
STATE_DIR = f"{PRODUCT_DIR}/state"
MEMORY_DIR = f"{PRODUCT_DIR}/memory"
PRESETS_DIR = f"{PRODUCT_DIR}/presets"
ARTIFACTS_DIR = f"{PRODUCT_DIR}/artifacts"
#: Tool settings, MCP servers, user hooks and registered user packs.
REGISTRY_DIR = f"{PRODUCT_DIR}/state/registry"
THREADS_DIR = f"{STATE_DIR}/threads"
#: Oversized tool results inside each thread's state directory.
TOOL_RESULTS_SUBDIR = "tool-results"
WRITTEN_LOG_NAME = "written.jsonl"
READ_FINGERPRINTS_NAME = "read-fingerprints.json"
BASH_OUTPUT_SUBDIR = "bash-output"
SUBAGENTS_SUBDIR = "subagents"
SAMPLES_CACHE_SUBDIR = "samples/annotations"
#: Parent of per-session scratch directories mounted at /tmp inside sandboxes.
SCRATCH_DIR = f"{PRODUCT_DIR}/scratch"
#: Parent of the run directories ``<run_id>/`` inside the product directory (L9 §2.1).
PRODUCT_RUNS_DIR = f"{PRODUCT_DIR}/runs"
#: Tool-pack drafts, one folder per pack.
TOOLPACK_DRAFTS_DIR = f"{PRODUCT_DIR}/toolpacks"
#: Tool-integration scratch/trial/probe logs, one folder per tool.
INTEGRATIONS_DIR = f"{PRODUCT_DIR}/integrations"
#: Soft size limits for per-thread managed directories (L9 §7.1).
THREAD_STATE_SOFT_LIMIT_BYTES = 2 << 30
SCRATCH_SOFT_LIMIT_BYTES = 20 << 30


class Mount(Enum):
    """How a managed directory is mounted inside the shell/kernel sandbox."""

    RO = "ro"
    RW = "rw"
    TMP = "tmp"


@dataclass(frozen=True)
class ManagedDir:
    """One product-managed directory under PRODUCT_DIR (L9 §2.1)."""

    # file_tool_write joins ManagedDir when file tools migrate.
    rel: str
    bash: Mount
    per: Literal["workspace", "thread", "run", "artifact", "tool"]
    deleted_with_session: bool
    soft_limit_bytes: int | None = None


DIRS: tuple[ManagedDir, ...] = (
    ManagedDir("state/registry", Mount.RO, "workspace", False),
    ManagedDir("state/threads", Mount.RO, "thread", True, THREAD_STATE_SOFT_LIMIT_BYTES),
    ManagedDir("memory", Mount.RO, "workspace", False),
    ManagedDir("presets", Mount.RO, "workspace", False),
    ManagedDir("toolpacks", Mount.RW, "tool", False),
    ManagedDir("integrations", Mount.RW, "tool", False),
    ManagedDir("artifacts", Mount.RO, "artifact", True),
    ManagedDir("runs", Mount.RW, "run", True),
    ManagedDir("scratch", Mount.TMP, "thread", True, SCRATCH_SOFT_LIMIT_BYTES),
)


def soft_limit_bytes(rel: str) -> int | None:
    """Return the configured byte soft limit for managed directory *rel*, if any."""
    for entry in DIRS:
        if entry.rel == rel:
            return entry.soft_limit_bytes
    return None


def is_deleted_with_session(rel: str) -> bool:
    """Whether managed directory *rel* is deleted alongside its owning session."""
    return any(entry.rel == rel for entry in deleted_with_session_dirs())


def bash_deny_write() -> tuple[str, ...]:
    """Product directories mounted read-only inside shell sandboxes."""
    return tuple(f"{PRODUCT_DIR}/{entry.rel}" for entry in DIRS if entry.bash is Mount.RO)


def bash_rw_dirs() -> tuple[str, ...]:
    """Product directories rebound writable inside a read-only .msryzen root."""
    return tuple(f"{PRODUCT_DIR}/{entry.rel}" for entry in DIRS if entry.bash is Mount.RW)


def bash_tmp_dirs() -> tuple[str, ...]:
    """Product directories isolating per-session /tmp storage."""
    return tuple(f"{PRODUCT_DIR}/{entry.rel}" for entry in DIRS if entry.bash is Mount.TMP)


def deleted_with_session_dirs() -> tuple[ManagedDir, ...]:
    """Managed directories removed when their owning session is deleted."""
    return tuple(entry for entry in DIRS if entry.deleted_with_session)


def _ensure_component(cur: Path, ws_real: str) -> None:
    if os.path.islink(cur):
        raise ValueError(f"{cur} is a link; replace it with a folder")
    try:
        os.mkdir(cur)
    except FileExistsError:
        pass
    if os.path.islink(cur) or not os.path.isdir(cur):
        raise ValueError(f"{cur} is not a directory")
    if not is_within(ws_real, cur):
        raise ValueError(f"{cur} leaves the workspace")


def ensure_dir_nofollow(root: str | Path, target_dir: str | Path) -> None:
    """Create directories from *root* down to *target_dir* without following symlinks."""
    ws_real = os.path.realpath(root)
    target = Path(target_dir)
    rel = (Path(os.path.realpath(target.parent)) / target.name).relative_to(ws_real)
    cur = Path(ws_real)
    for part in rel.parts:
        cur = cur / part
        _ensure_component(cur, ws_real)


def _safe_layout_dir(path: str, ws_real: str) -> bool:
    if os.path.islink(path):
        raise ValueError(f"deny-write target is a symlink and cannot be enforced: {path}")
    if not os.path.exists(path):
        return False
    if not os.path.isdir(path) or not is_within(ws_real, path):
        raise ValueError(f"sandbox layout path leaves the workspace: {path}")
    return True


def sandbox_layout_mounts(
    workspace_roots: list[str], tmp_dir: str | None, norm_fn,
) -> tuple[list[str], list[str], list[tuple[str, str | None]]]:
    """Collect verified ro-root, rw-subdir, and scratch-tmpfs mount targets."""
    ro_prods: list[str] = []
    rw_subs: list[str] = []
    scratch_pairs: list[tuple[str, str | None]] = []
    tmp_norm = norm_fn(tmp_dir) if tmp_dir is not None else None
    for ws in workspace_roots:
        ws_n = norm_fn(ws)
        ws_real = os.path.realpath(ws_n)
        prod = os.path.join(ws_n, PRODUCT_DIR)
        if not _safe_layout_dir(prod, ws_real):
            continue
        ro_prods.append(prod)
        for rel in bash_rw_dirs():
            sub = os.path.join(ws_n, rel)
            if _safe_layout_dir(sub, ws_real):
                rw_subs.append(sub)
        scratch_parent = os.path.join(ws_n, SCRATCH_DIR)
        if _safe_layout_dir(scratch_parent, ws_real):
            session_tmp = (tmp_norm if tmp_norm is not None
                           and is_within(scratch_parent, tmp_norm) and tmp_norm != scratch_parent
                           else None)
            scratch_pairs.append((scratch_parent, session_tmp))
    return ro_prods, rw_subs, scratch_pairs


def ensure_layout(ws: str | Path) -> Path:
    """Create PRODUCT_DIR and its static subdirectories inside *ws* without following symlinks."""
    root = Path(ws)
    if not root.is_dir():
        raise NotADirectoryError(f"workspace is not a directory: {ws}")
    ws_real = os.path.realpath(root)
    for entry in DIRS:
        cur = root
        for part in (Path(PRODUCT_DIR) / entry.rel).parts:
            cur = cur / part
            _ensure_component(cur, ws_real)
    return root / PRODUCT_DIR


def thread_state_dir(ws: str | Path, thread_id: str) -> Path:
    """Return the workspace's state directory for a validated thread identifier."""
    return Path(ws) / THREADS_DIR / check_ident(thread_id, "thread id")


def bash_output_dir(ws: str | Path, thread_id: str) -> Path:
    """Return the per-thread directory holding spilled bash outputs."""
    return thread_state_dir(ws, thread_id) / BASH_OUTPUT_SUBDIR


def subagents_dir(ws: str | Path, thread_id: str) -> Path:
    """Return the per-thread directory holding sub-agent transcripts."""
    return thread_state_dir(ws, thread_id) / SUBAGENTS_SUBDIR


def samples_cache_dir(ws: str | Path, thread_id: str) -> Path:
    """Return the per-thread directory holding derived sample annotation caches."""
    return thread_state_dir(ws, thread_id) / SAMPLES_CACHE_SUBDIR


def scratch_dir(ws: str | Path, thread_id: str) -> Path:
    """Return the per-thread scratch directory bound to /tmp inside sandboxes."""
    return Path(ws) / SCRATCH_DIR / check_ident(thread_id, "thread id")


def run_dir(ws: str | Path, run_id: str) -> Path:
    """Return the per-run artifact directory (`.msryzen/runs/<run_id>`)."""
    return Path(ws) / PRODUCT_RUNS_DIR / check_ident(run_id, "run id")


def session_scratch_dir(ws: str | Path, thread_id: str | None) -> str | None:
    """Return the per-thread scratch directory string, or None when no session is set."""
    if not thread_id:
        return None
    return str(scratch_dir(ws, str(thread_id)))


def scratch_tmp_path(ws: str | Path, thread_id: str | None, log: str) -> Path | None:
    """Map an in-sandbox /tmp log path to the session's host scratch directory."""
    if not thread_id or not log.startswith("/tmp/"):
        return None
    try:
        return scratch_dir(ws, str(thread_id)) / log[len("/tmp/"):]
    except PathBoundsError:
        return None


def _is_thread_subdir_entry(rel_root: str, root: str | Path, path: str | Path, thread_id: str) -> bool:
    root_dir = Path(root)
    parts = PurePath(rel_root).parts
    if not root_dir.is_absolute() or root_dir.parts[-len(parts):] != parts:
        return False
    workspace = root_dir.parents[len(parts) - 1]
    try:
        expected = workspace / rel_root / check_ident(thread_id, "thread id")
        return Path(path) == expected and root_dir == root_dir.resolve()
    except (OSError, RuntimeError, PathBoundsError):
        return False


def _existing_thread_subdir(ws: str | Path, rel_root: str, thread_id: str) -> Path | None:
    try:
        path = Path(ws) / rel_root / check_ident(thread_id, "thread id")
    except PathBoundsError:
        return None
    return path if _is_thread_subdir_entry(rel_root, path.parent, path, thread_id) and os.path.lexists(path) else None


def is_thread_state_entry(root: str | Path, path: str | Path, thread_id: str) -> bool:
    """Check that a cleanup target names the thread itself under a real threads root."""
    return _is_thread_subdir_entry(THREADS_DIR, root, path, thread_id)


def existing_thread_state_dir(ws: str | Path, thread_id: str) -> Path | None:
    """Find the deletable thread entry without following a link at the leaf."""
    return _existing_thread_subdir(ws, THREADS_DIR, thread_id)


def is_scratch_entry(root: str | Path, path: str | Path, thread_id: str) -> bool:
    """Check that a cleanup target names the thread itself under a real scratch root."""
    return _is_thread_subdir_entry(SCRATCH_DIR, root, path, thread_id)


def scratch_deleted_with_session() -> bool:
    """Whether layout.DIRS marks scratch for deletion alongside its session."""
    return is_deleted_with_session("scratch")


def existing_scratch_dir(ws: str | Path, thread_id: str) -> Path | None:
    """Find the deletable thread scratch directory without following a link at the leaf."""
    if not scratch_deleted_with_session():
        return None
    return _existing_thread_subdir(ws, SCRATCH_DIR, thread_id)


def existing_thread_cleanup_dirs(
    ws: str | Path, thread_id: str, run_ids: Sequence[str] = (),
) -> list[tuple[str, Path]]:
    """Return existing ``(kind, path)`` per-thread layout directories slated for session deletion."""
    found: list[tuple[str, Path]] = []
    if is_deleted_with_session("state/threads") and (state := existing_thread_state_dir(ws, thread_id)) is not None:
        found.append(("thread_state", state))
    if (scratch := existing_scratch_dir(ws, thread_id)) is not None:
        found.append(("thread_scratch", scratch))
    for run in existing_product_run_dirs(ws, run_ids) if run_ids else ():
        found.append(("product_runs", run))
    return found


def _is_managed_child_entry(rel_root: str, ident_kind: str, root: str | Path, path: str | Path) -> bool:
    root_dir = Path(root)
    parts = PurePath(rel_root).parts
    if (
        not root_dir.is_absolute()
        or len(root_dir.parts) <= len(parts) + 1
        or root_dir.parts[-len(parts):] != parts
    ):
        return False
    try:
        expected = root_dir / check_ident(Path(path).name, ident_kind)
        return Path(path) == expected and root_dir == root_dir.resolve()
    except (OSError, RuntimeError, PathBoundsError):
        return False


def is_product_run_entry(root: str | Path, path: str | Path) -> bool:
    """Check that a cleanup target names a run directory under a real ``.msryzen/runs`` root."""
    return _is_managed_child_entry(PRODUCT_RUNS_DIR, "run id", root, path)


def is_artifact_snapshot_entry(root: str | Path, path: str | Path) -> bool:
    """Check that a cleanup target names a snapshot under a real ``.msryzen/artifacts`` root."""
    return _is_managed_child_entry(ARTIFACTS_DIR, "artifact id", root, path)


def is_product_run_for(path: str | Path, run_id: str) -> bool:
    """Return True when *path* is ``.msryzen/runs/<run_id>`` matching *run_id*."""
    target = Path(path)
    return target.name == run_id and is_product_run_entry(target.parent, target)


def product_run_under(path: str | Path) -> tuple[str, str] | None:
    """Return ``(runs_root, run_dir)`` when *path* lies under ``.../.msryzen/runs/<run_id>``."""
    if ".." in PurePath(str(path)).parts:
        return None
    parts = Path(os.path.abspath(path)).parts
    want = PurePath(PRODUCT_RUNS_DIR).parts
    for i in range(len(parts) - len(want) - 1, 0, -1):
        if parts[i:i + len(want)] == want:
            try:
                check_ident(parts[i + len(want)], "run id")
            except PathBoundsError:
                return None
            return str(Path(*parts[:i + len(want)])), str(Path(*parts[:i + len(want) + 1]))
    return None


def existing_product_run_dirs(ws: str | Path, run_ids: Sequence[str]) -> list[Path]:
    """Return existing ``.msryzen/runs/<run_id>`` directories for *run_ids*."""
    if not is_deleted_with_session("runs"):
        return []
    found: list[Path] = []
    for run_id in dict.fromkeys(run_ids):
        try:
            checked = check_ident(run_id, "run id")
        except PathBoundsError:
            continue
        cand = Path(ws) / PRODUCT_RUNS_DIR / checked
        if is_product_run_entry(cand.parent, cand) and os.path.lexists(cand):
            found.append(cand)
    return found


def has_dir(parts: Sequence[str], rel: str) -> bool:
    """Whether the path components *parts* pass through the managed directory *rel*.

    Matched by whole components, anywhere in the path, so a copy of the layout
    under any root counts and `.msryzen/state/registry-old` does not.
    """
    want = PurePath(rel).parts
    return any(tuple(parts[i:i + len(want)]) == want for i in range(len(parts) - len(want) + 1))
