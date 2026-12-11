"""Completion-review records written by earlier versions: read for diagnosis, removed with
the conversation. Nothing writes new ones."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

from topdown_agent.path_bounds import is_within
from topdown_agent.platform_layer import file_lock
from topdown_agent.workspace.review_snapshot_paths import _lexical_path, paths_for

MAX_RECORDS = 50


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
    paths = paths_for(thread_id, _allow_cwd=True)
    with _locked_paths(paths):
        lines = _combined_lines(paths)[-limit:]
    return [json.loads(line) for line in lines]


def delete(thread_id: str) -> None:
    paths = paths_for(thread_id, _allow_cwd=True)
    with _locked_paths(paths):
        for path in paths:
            path.unlink(missing_ok=True)
            for stale in _temporary_paths(path):
                stale.unlink(missing_ok=True)


