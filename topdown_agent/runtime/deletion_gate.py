"""Which conversations are being deleted (P0-11, DEC-016).

The durable record is the ``pending_deletions`` table; this is the in-process
copy every entry point can ask without awaiting: job submission, goal resume,
run_wake resume, AutoSearch start / resume. It is filled when a deletion starts
and, at start-up, from the table (before anything else resumes).
"""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_deleting: set[str] = set()
_deleted: set[str] = set()      # tombstones: kept for good
DIAGNOSTIC_LEASE_SECONDS = 120.0
_readers: dict[str, dict[object, float]] = {}


class DiagnosticExportActive(Exception):
    """Deletion is refused, rather than waiting on a slow download/disk."""

    def __init__(self):
        super().__init__('正在导出诊断包，请等待导出结束或取消后重试删除。')


def acquire_diagnostic_read(thread_id: str):
    """Atomically acquire a read lease against mark(); return an idempotent release."""
    with _lock:
        if thread_id in _deleting:
            raise SessionDeletingError(thread_id)
        if thread_id in _deleted:
            raise SessionDeletedError(thread_id)
        token = object()
        _readers.setdefault(thread_id, {})[token] = time.monotonic() + DIAGNOSTIC_LEASE_SECONDS
    released = False

    def release():
        nonlocal released
        with _lock:
            if released:
                return
            released = True
            readers = _readers.get(thread_id, {})
            readers.pop(token, None)
            if not readers:
                _readers.pop(thread_id, None)

    return release


class SessionDeletingError(Exception):
    """The conversation is being deleted; nothing new may start in it."""

    error_code = "THREAD_DELETING"

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"conversation {thread_id} is being deleted")
        self.thread_id = thread_id


class SessionDeletedError(SessionDeletingError):
    """The conversation was deleted (a tombstone is kept); nothing may be written to it."""

    error_code = "THREAD_DELETED"

    def __init__(self, thread_id: str) -> None:
        Exception.__init__(self, f"conversation {thread_id} was deleted")
        self.thread_id = thread_id


def mark(thread_id: str) -> None:
    with _lock:
        now = time.monotonic()
        readers = {token: expiry for token, expiry in _readers.get(thread_id, {}).items()
                   if expiry > now}
        if readers:
            _readers[thread_id] = readers
            raise DiagnosticExportActive()
        _readers.pop(thread_id, None)
        _deleting.add(thread_id)


def unmark(thread_id: str) -> None:
    with _lock:
        _deleting.discard(thread_id)


def is_deleting(thread_id: str | None) -> bool:
    if not thread_id:
        return False
    with _lock:
        return thread_id in _deleting


def snapshot() -> set[str]:
    with _lock:
        return set(_deleting)


def load(thread_ids) -> None:
    with _lock:
        _deleting.update(thread_ids)


def mark_deleted(thread_id: str) -> None:
    with _lock:
        _deleted.add(thread_id)


def is_deleted(thread_id: str | None) -> bool:
    if not thread_id:
        return False
    with _lock:
        return thread_id in _deleted


def snapshot_deleted() -> set[str]:
    with _lock:
        return set(_deleted)


def load_deleted(thread_ids) -> None:
    with _lock:
        _deleted.update(thread_ids)


def ensure_not_deleting(thread_id: str | None) -> None:
    """Raise for a conversation being deleted (``SessionDeletingError``) or deleted
    (``SessionDeletedError``): nothing may be written to either."""
    if is_deleting(thread_id):
        raise SessionDeletingError(str(thread_id))
    if is_deleted(thread_id):
        raise SessionDeletedError(str(thread_id))


def clear() -> None:
    """Test helper."""
    with _lock:
        _deleting.clear()
        _deleted.clear()
        _readers.clear()
