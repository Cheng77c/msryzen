"""One backend process per data directory (design §2, "SQLite 只由一个进程持有").

The state databases (jobs.db, checkpoints.db) live in one directory. Two backends
on that directory each open their own connections and each keep their own
in-memory view of runs and threads; SQLite locking keeps the files intact but
not the product consistent (desk-T6). So the backend takes an exclusive
cross-process lock on the directory for as long as it lives, and a second
backend is refused before it opens anything.

The lock is `platform_layer.file_lock` (flock / LockFileEx): it belongs to the
open handle, so a killed backend releases it with its handles and a restart
never finds a stale lock. The handle is opened non-inheritable (Python's
default), so tool processes the backend starts do not keep it alive.
"""
from __future__ import annotations

import atexit
import contextlib
import os
import threading
from pathlib import Path

from topdown_agent.platform_layer.file_lock import LockTimeout, exclusive

LOCK_NAME = "backend.lock"
#: Who holds the lock, for the refusal message only. Not the lock itself: on
#: Windows the locked byte of `backend.lock` cannot be written by anyone else.
OWNER_NAME = "backend.owner"


class DataDirBusy(RuntimeError):
    """Another process holds this data directory."""


_held: dict[str, contextlib.ExitStack] = {}
_guard = threading.Lock()


def _lock_key(data_dir: str | Path) -> str:
    resolved = os.path.realpath(data_dir)
    if resolved.startswith("\\\\?\\UNC\\"):
        resolved = "\\\\" + resolved[8:]
    elif resolved.startswith("\\\\?\\"):
        resolved = resolved[4:]
    return os.path.normcase(resolved)


def hold_data_dir(data_dir: str | Path, *, role: str = "backend") -> None:
    """Take the data directory's lock for the rest of this process's life.

    Idempotent within one process (the checkpointer and the graph build both
    call it). Raises `DataDirBusy` when another process holds it.
    """
    data_dir = Path(data_dir)
    key = _lock_key(data_dir)
    with _guard:
        if key in _held:
            return
        data_dir.mkdir(parents=True, exist_ok=True)
        stack = contextlib.ExitStack()
        try:
            stack.enter_context(exclusive(data_dir / LOCK_NAME, timeout=0))
        except LockTimeout:
            raise DataDirBusy(
                f"数据目录 {data_dir} 已被另一个进程占用（{_owner(data_dir)}）。"
                "同一个数据目录只能由一个后端进程打开；请先关闭那个进程再启动。"
            ) from None
        _held[key] = stack
        with contextlib.suppress(OSError):
            (data_dir / OWNER_NAME).write_text(f"{role} pid={os.getpid()}\n", encoding="utf-8")


@atexit.register
def _release_all() -> None:
    # Unlock while the interpreter is intact; left to garbage collection at
    # shutdown the lock's cleanup fails its late `import fcntl` noisily.
    with _guard:
        while _held:
            _held.popitem()[1].close()


def release_data_dir(data_dir: str | Path) -> None:
    """Release this process's lock on ``data_dir``, if held."""
    key = _lock_key(data_dir)
    with _guard:
        stack = _held.pop(key, None)
    if stack is not None:
        stack.close()


def holds_data_dir(data_dir: str | Path) -> bool:
    """Whether this process holds the data directory (i.e. is its backend)."""
    key = _lock_key(data_dir)
    with _guard:
        return key in _held


def _owner(data_dir: Path) -> str:
    try:
        return (data_dir / OWNER_NAME).read_text(encoding="utf-8").strip() or "未知进程"
    except OSError:
        return "未知进程"
