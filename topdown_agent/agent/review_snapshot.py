"""Completion-review records written by earlier versions: read for diagnosis, removed with
the conversation. Nothing writes new ones."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import ntpath
import os
import posixpath
from pathlib import Path, PurePath, PureWindowsPath

from topdown_agent.config.settings import studio_workspace
from topdown_agent.path_bounds import check_ident, is_within
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime.state_db import studio_db_path

MAX_RECORDS = 50
_INITIAL_CWD = os.getcwd()


def enabled() -> bool:
    return os.environ.get("STUDIO_REVIEW_SNAPSHOTS", "1").strip().lower() not in {"0", "false", "off", "no"}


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
    ws = _lexical_path(studio_workspace()
                       if workspace is None else workspace, allow_cwd=allow_cwd)
    return db, ws


def path_for(thread_id: str, *, db_path: PurePath | None = None,
             workspace: PurePath | None = None, _allow_cwd: bool | None = None) -> PurePath:
    """Use the state DB's directory, except when it lies inside the configured workspace."""
    check_ident(thread_id, "thread id")
    db, ws = _db_and_workspace(db_path, workspace, _allow_cwd=_allow_cwd)
    if db.parent == ws or db.parent.is_relative_to(ws):
        # This follows state_db's per-workspace local-state convention. The key
        # includes the DB path so independent installations do not share files.
        if not isinstance(db, Path):
            raise ValueError("a native path is required for a workspace-local state database")
        root: PurePath = _local_state_root(db)
    else:
        root = db.parent
    name = hashlib.sha256(thread_id.encode("utf-8")).hexdigest() + ".jsonl"
    return root / "completion_reviews" / name


def _paths(thread_id: str, *, _allow_cwd: bool | None = None) -> list[Path]:
    """The configured location and the local-state fallback for this database."""
    primary = Path(path_for(thread_id) if _allow_cwd is None else path_for(thread_id, _allow_cwd=_allow_cwd))
    db, _ = _db_and_workspace(_allow_cwd=_allow_cwd)
    direct = Path(db.parent) / "completion_reviews" / primary.name
    fallback = _local_state_root(db) / "completion_reviews" / primary.name
    return list(dict.fromkeys((primary, direct, fallback)))


def storage_directories() -> list[Path]:
    return list(dict.fromkeys(path.parent for path in _paths("state-directory")))


def creatable_storage_directories(*, _allow_cwd: bool | None = None) -> list[Path]:
    """Non-workspace snapshot storage directories that must exist before sandbox startup."""
    if not enabled():
        return []
    db, ws = _db_and_workspace(_allow_cwd=_allow_cwd)
    fallback = _local_state_root(db) / "completion_reviews"
    if db.parent == ws or db.parent.is_relative_to(ws):
        return [fallback]
    direct = Path(db.parent) / "completion_reviews"
    return list(dict.fromkeys((direct, fallback)))


def _temporary_paths(path: Path) -> list[Path]:
    return list(path.parent.glob(f".{path.stem}.*.tmp")) if path.parent.exists() else []


@contextlib.contextmanager
def _locked_paths(paths: list[Path], selected: Path | None = None, workspace_root: str | None = None):
    lock_targets: set[Path] = set()
    if selected is not None:
        selected.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock_targets.add(selected.with_name(f"{selected.name}.lock"))
    for path in paths:
        lock = path.with_name(f"{path.name}.lock")
        if path.parent.exists() and (
            path.exists() or path.is_symlink() or _temporary_paths(path) or lock.exists()
        ):
            if workspace_root and is_within(workspace_root, lock) and not lock.exists():
                raise ValueError("cannot lock existing review snapshots inside the conversation workspace")
            lock_targets.add(lock)
    with contextlib.ExitStack() as stack:
        for lock in sorted(lock_targets, key=lambda p: os.path.normcase(str(_lexical_path(p)))):
            stack.enter_context(file_lock.exclusive(lock, timeout=10.0))
        yield


def _combined_lines(paths: list[Path]) -> list[bytes]:
    files = []
    for path in paths:
        if path.is_symlink():
            raise ValueError("review snapshot path is a link")
        try:
            lines = path.read_bytes().splitlines()
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            continue
        files.append((stamp, lines))
    if len(files) <= 1:
        return files[0][1] if files else []
    # A location change may leave two copies after an interrupted move.
    # Prefer the latest file's version of an attempt, then order by call time.
    unique = {}
    for _, lines in sorted(files, key=lambda item: item[0]):
        for line in lines:
            value = json.loads(line)
            ident = value.get("snapshot_id") or hashlib.sha256(line).hexdigest()
            unique[ident] = (str(value.get("time") or ""), line)
    return [line for _, line in sorted(unique.values(), key=lambda item: item[0])]


def read(thread_id: str, *, limit: int = MAX_RECORDS) -> list[dict]:
    if not 1 <= limit <= MAX_RECORDS:
        raise ValueError(f"limit must be between 1 and {MAX_RECORDS}")
    paths = _paths(thread_id, _allow_cwd=True)
    with _locked_paths(paths):
        lines = _combined_lines(paths)[-limit:]
    return [json.loads(line) for line in lines]


def delete(thread_id: str) -> None:
    paths = _paths(thread_id, _allow_cwd=True)
    with _locked_paths(paths):
        for path in paths:
            path.unlink(missing_ok=True)
            for stale in _temporary_paths(path):
                stale.unlink(missing_ok=True)


