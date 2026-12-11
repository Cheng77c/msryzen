"""One cross-process exclusive lock for every read-modify-write file (design §8 ③).

Semantics, the same on both platforms:

* **Scope.** Exclusive between processes *and* between threads of one process,
  keyed by the lock file's path.
* **Released by the OS.** POSIX `flock` and Windows `LockFileEx` (what
  `msvcrt.locking` calls) both belong to the open handle, so a holder that is
  killed releases the lock when the kernel closes its handles. A lock *file*
  made with `O_EXCL` would not be released, which is why this is not one.
* **Timeout.** Waiting longer than `timeout` raises `LockTimeout`. It is not an
  `OSError` on purpose: callers that degrade on I/O trouble (`except OSError`)
  must not also swallow "someone else holds the lock", which is how a write
  used to be dropped without a word.

Windows locks the first byte of the lock file (locking past the end of an empty
file is allowed); POSIX locks the whole file. `msvcrt.locking` only exists on
Windows and `fcntl` only on POSIX, so each is imported where it is used.
"""
from __future__ import annotations

import contextlib
import errno
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import IO

from . import IS_WINDOWS

DEFAULT_TIMEOUT_S = 30.0
_POLL_S = 0.05


class LockTimeout(RuntimeError):
    """The lock was still held by someone else when the timeout ran out."""


_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _thread_locks_guard:
        return _thread_locks.setdefault(key, threading.Lock())


def _lock_fd_windows(fd: int, *, blocking: bool) -> bool:
    import msvcrt

    pos = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
        try:
            msvcrt.locking(fd, mode, 1)
        except OSError as exc:
            if not blocking and exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
        return True
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def _unlock_fd_windows(fd: int) -> None:
    import msvcrt

    pos = os.lseek(fd, 0, os.SEEK_CUR)
    try:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def lock_fd(fd: int, *, blocking: bool = True) -> bool:
    """Acquire an exclusive OS lock on an open descriptor."""
    if IS_WINDOWS:
        return _lock_fd_windows(fd, blocking=blocking)
    import fcntl

    mode = fcntl.LOCK_EX if blocking else (fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        fcntl.flock(fd, mode)
    except BlockingIOError:
        if not blocking:
            return False
        raise
    return True


def unlock_fd(fd: int) -> None:
    """Release an OS lock previously acquired on ``fd``."""
    if IS_WINDOWS:
        _unlock_fd_windows(fd)
        return
    import fcntl

    fcntl.flock(fd, fcntl.LOCK_UN)


def lock_handle(fh: IO[bytes], *, blocking: bool = True) -> bool:
    """Acquire an exclusive OS lock on a binary file handle."""
    return lock_fd(fh.fileno(), blocking=blocking)


def unlock_handle(fh: IO[bytes]) -> None:
    """Release an OS lock on a binary file handle."""
    unlock_fd(fh.fileno())


def _resolve_dir_path(path: Path) -> Path:
    if os.name == "nt":
        from topdown_agent.path_bounds import resolve_windows_path

        return resolve_windows_path(path)
    return Path(os.path.realpath(path))


def _windows_dir_lock_path(directory: str | Path, *, nofollow: bool) -> Path:
    from topdown_agent.path_bounds import is_link_or_junction

    raw_path = Path(os.path.abspath(os.fspath(directory)))
    if nofollow and is_link_or_junction(raw_path):
        raise OSError(errno.ELOOP, "directory is a symlink or junction", os.fspath(raw_path))
    if not raw_path.exists():
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), os.fspath(raw_path))
    if not raw_path.is_dir():
        raise NotADirectoryError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), os.fspath(raw_path))
    dir_path = raw_path if nofollow else _resolve_dir_path(raw_path)
    if dir_path.parent == dir_path or not dir_path.name:
        raise OSError(errno.EINVAL, "cannot lock filesystem root directory", os.fspath(dir_path))
    parent = _resolve_dir_path(dir_path.parent) if nofollow else dir_path.parent
    lock_path = parent / f".{dir_path.name}.lock"
    if is_link_or_junction(lock_path):
        raise OSError(errno.ELOOP, "lock file is a symlink or junction", os.fspath(lock_path))
    return lock_path


@contextlib.contextmanager
def locked_directory(directory: str | Path, *, nofollow: bool = False) -> Iterator[int | None]:
    """Hold an exclusive lock for ``directory``, yielding its POSIX fd or None on Windows."""
    if IS_WINDOWS:
        lock_path = _windows_dir_lock_path(directory, nofollow=nofollow)
        with exclusive(lock_path):
            yield None
        return
    flags = os.O_RDONLY | os.O_DIRECTORY | (os.O_NOFOLLOW if nofollow else 0)
    fd = os.open(directory, flags)
    try:
        lock_fd(fd, blocking=True)
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def exclusive(lock_path: str | Path, *, timeout: float | None = None) -> Iterator[None]:
    """Hold the lock on `lock_path` (created if missing) for the `with` body.

    `timeout` defaults to `DEFAULT_TIMEOUT_S`, read at call time.
    """
    lock_path = Path(lock_path)
    if timeout is None:
        timeout = DEFAULT_TIMEOUT_S
    deadline = time.monotonic() + timeout
    tlock = _thread_lock(lock_path)
    if not tlock.acquire(timeout=max(timeout, 0)):
        raise LockTimeout(f"{lock_path}: still locked by another thread after {timeout:g}s")
    try:
        with open(lock_path, "a+b") as fh:
            while not lock_handle(fh, blocking=False):
                if time.monotonic() >= deadline:
                    raise LockTimeout(
                        f"{lock_path}: still locked by another process after {timeout:g}s")
                time.sleep(_POLL_S)
            try:
                yield
            finally:
                unlock_handle(fh)
    finally:
        tlock.release()
