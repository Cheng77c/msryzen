"""Pure path computation for completion-review snapshot storage.

Kept free of ``topdown_agent.agent`` imports so sandbox startup and secret-path
protection never cold-import the agent graph stack.
"""
from __future__ import annotations

import asyncio
import hashlib
import ntpath
import os
import posixpath
from pathlib import Path, PurePath, PureWindowsPath

from topdown_agent.config.settings import review_snapshots_enabled, studio_workspace
from topdown_agent.path_bounds import check_ident, str_within
from topdown_agent.runtime.state_db import studio_db_path

_INITIAL_CWD = os.getcwd()


def _on_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _lexical_path(raw: str | os.PathLike[str] | PurePath, *, allow_cwd: bool = True) -> PurePath:
    """Expand '~' and fold '.'/'..' lexically without calling os.getcwd() on an event loop."""
    if isinstance(raw, PureWindowsPath) and not isinstance(raw, Path):
        return PureWindowsPath(ntpath.normpath(str(raw)))
    text = os.fspath(raw) if isinstance(raw, os.PathLike) else str(raw)
    expanded = os.path.expanduser(text)
    path_mod = ntpath if os.name == "nt" else posixpath
    if not path_mod.isabs(expanded):
        base = os.getcwd() if allow_cwd else _INITIAL_CWD
        expanded = path_mod.join(base, expanded)
    normed = path_mod.normpath(expanded)
    if isinstance(raw, PurePath) and not isinstance(raw, Path):
        return type(raw)(normed)
    return Path(normed)


def _local_state_root(db: PurePath) -> Path:
    key = hashlib.sha256(str(db).encode("utf-8")).hexdigest()[:16]
    home = Path(os.path.normpath(str(Path.home())))
    return home / ".local" / "state" / "topdown" / f"review-ws-{key}"


def _db_and_workspace(
    db_path: PurePath | None = None,
    workspace: PurePath | None = None,
    *,
    _allow_cwd: bool | None = None,
) -> tuple[PurePath, PurePath]:
    allow_cwd = (not _on_running_loop()) if _allow_cwd is None else _allow_cwd
    db = _lexical_path(studio_db_path() if db_path is None else db_path, allow_cwd=allow_cwd)
    ws = _lexical_path(studio_workspace() if workspace is None else workspace, allow_cwd=allow_cwd)
    return db, ws


def _db_in_workspace(db: PurePath, ws: PurePath) -> bool:
    if isinstance(db, PureWindowsPath) != isinstance(ws, PureWindowsPath):
        return False
    return str_within(str(ws), str(db.parent), windows=isinstance(db, PureWindowsPath))


def path_for(
    thread_id: str,
    *,
    db_path: PurePath | None = None,
    workspace: PurePath | None = None,
    _allow_cwd: bool | None = None,
) -> PurePath:
    """Use the state DB's directory, except when it lies inside the configured workspace."""
    check_ident(thread_id, "thread id")
    db, ws = _db_and_workspace(db_path, workspace, _allow_cwd=_allow_cwd)
    if _db_in_workspace(db, ws):
        # Follows state_db's per-workspace local-state convention; the key
        # includes the DB path so independent installations do not share files.
        if not isinstance(db, Path):
            raise ValueError("a native path is required for a workspace-local state database")
        root: PurePath = _local_state_root(db)
    else:
        root = db.parent
    name = hashlib.sha256(thread_id.encode("utf-8")).hexdigest() + ".jsonl"
    return root / "completion_reviews" / name


def paths_for(thread_id: str, *, _allow_cwd: bool | None = None) -> list[Path]:
    """The configured location and the local-state fallback for this database."""
    primary = Path(path_for(thread_id) if _allow_cwd is None else path_for(thread_id, _allow_cwd=_allow_cwd))
    db, _ = _db_and_workspace(_allow_cwd=_allow_cwd)
    direct = Path(db.parent) / "completion_reviews" / primary.name
    fallback = _local_state_root(db) / "completion_reviews" / primary.name
    return list(dict.fromkeys((primary, direct, fallback)))


def storage_directories() -> list[Path]:
    """Return every directory that may hold completion-review snapshots for the active DB."""
    return list(dict.fromkeys(path.parent for path in paths_for("state-directory")))


def creatable_storage_directories(*, _allow_cwd: bool | None = None) -> list[Path]:
    """Non-workspace snapshot storage directories that must exist before sandbox startup."""
    if not review_snapshots_enabled():
        return []
    db, ws = _db_and_workspace(_allow_cwd=_allow_cwd)
    fallback = _local_state_root(db) / "completion_reviews"
    if _db_in_workspace(db, ws):
        return [fallback]
    direct = Path(db.parent) / "completion_reviews"
    return list(dict.fromkeys((direct, fallback)))
