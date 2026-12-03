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
from pathlib import Path
from typing import IO, Iterator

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


def _try_lock(fh: IO[bytes]) -> bool:
    """One non-blocking attempt. False when another holder has it."""
    if IS_WINDOWS:
        import msvcrt
        fh.seek(0)
        try:
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EDEADLK):
                return False
            raise
        return True
    import fcntl
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(fh: IO[bytes]) -> None:
    if IS_WINDOWS:
        import msvcrt
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        return
    import fcntl
    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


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
            while not _try_lock(fh):
                if time.monotonic() >= deadline:
                    raise LockTimeout(
                        f"{lock_path}: still locked by another process after {timeout:g}s")
                time.sleep(_POLL_S)
            try:
                yield
            finally:
                _unlock(fh)
    finally:
        tlock.release()
