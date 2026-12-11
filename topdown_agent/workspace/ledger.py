"""The per-session write history and file-tool read fingerprints."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import os
import stat
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO

from topdown_agent.common.atomic import write_json_atomic
from topdown_agent.common.jsonio import StateFileCorrupt, dumps, read_json
from topdown_agent.common.timeutil import utcnow
from topdown_agent.path_bounds import PathBoundsError, str_within
from topdown_agent.platform_layer import fd as fd_helpers
from topdown_agent.platform_layer import file_lock
from topdown_agent.workspace import layout
from topdown_agent.workspace.paths import resolve_host

logger = logging.getLogger(__name__)
_LARGE_FILE_BYTES = 1024 * 1024


@dataclass(frozen=True)
class WrittenEntry:
    rel: str
    at: str
    by: str


@dataclass(frozen=True)
class Fingerprint:
    size: int
    mtime_ns: int
    sha256: str
    ino: int | None = None


_UNSTABLE_FINGERPRINT = Fingerprint(-1, -1, "", None)


class FileChangedSinceRead(OSError):
    """The current file differs from this session's recorded fingerprint."""


def _relative(root: Path, target: Path) -> str | None:
    if target != root and str_within(str(root), str(target)):
        return target.relative_to(root).as_posix()
    return None


def _load_entry(line: str) -> WrittenEntry:
    row = json.loads(line)
    if (not isinstance(row, dict) or row.keys() != {"rel", "at", "by"}
            or not all(isinstance(value, str) and value for value in row.values())):
        raise ValueError("Invalid write ledger entry")
    return WrittenEntry(**row)


def _regular_file(path: Path, flags: int) -> int:
    fd = fd_helpers.open_nofollow(
        path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0), 0o600,
    )
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("State file is not regular")
    except OSError:
        os.close(fd)
        raise
    return fd


def read_written(root: Path, thread_id: str) -> list[WrittenEntry]:
    """Read all write entries in order. An absent ledger starts empty; invalid data raises."""
    path = layout.thread_state_dir(root, thread_id) / layout.WRITTEN_LOG_NAME
    try:
        fd = _regular_file(path, os.O_RDONLY)
    except FileNotFoundError:
        return []
    with os.fdopen(fd, encoding="utf-8") as stream:
        return [_load_entry(line) for line in stream]


def record_write(root: Path, thread_id: str, target: Path, tool: str) -> None:
    """Append a completed workspace write. A failed append leaves future writes gated."""
    rel = _relative(root, target)
    if rel is None:
        return
    try:
        parent = layout.thread_state_dir(root, thread_id)
        parent.mkdir(parents=True, exist_ok=True)
        entry = WrittenEntry(rel, utcnow(), tool)
        data = (dumps(asdict(entry)) + "\n").encode("utf-8")
        fd = _regular_file(parent / layout.WRITTEN_LOG_NAME, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        with os.fdopen(fd, "ab", buffering=0) as out:
            if out.write(data) != len(data):
                raise OSError("Incomplete write ledger entry")
    except (OSError, ValueError):
        logger.warning("Could not record completed %s write to %s", tool, rel)


def customer_overwrite(root: Path, target: Path, thread_id: str | None) -> str | None:
    """Return the customer path requiring approval, or None for a new or recorded target."""
    real = resolve_host(target)
    rel = _relative(root, real)
    if rel is None or str_within(str(root / layout.PRODUCT_DIR), str(real)):
        return None
    try:
        # lstat treats a dangling symlink as an existing entry.
        target.lstat()
    except FileNotFoundError:
        return None
    except OSError:
        return rel
    if thread_id:
        try:
            if any(row.rel == rel for row in read_written(root, thread_id)):
                return None
        except (OSError, ValueError):
            logger.warning("Could not read the write ledger for %s", rel)
    return rel


def fingerprint(stream: BinaryIO, before: os.stat_result | None = None) -> Fingerprint:
    """Hash the open file and refuse to fingerprint an unstable observation."""
    before = before if before is not None else os.fstat(stream.fileno())
    stream.seek(0)
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
    after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns,
    ):
        raise FileChangedSinceRead
    return Fingerprint(before.st_size, before.st_mtime_ns, digest, before.st_ino)


def _read_fingerprints(path: Path) -> dict[str, dict[str, str | int | None]]:
    return read_json(path, missing_ok=True, expected_type=dict) or {}


def _load_or_reset_fingerprints(path: Path) -> dict[str, dict[str, str | int | None]]:
    try:
        return _read_fingerprints(path)
    except StateFileCorrupt:
        logger.warning("Read fingerprint store %s is corrupt; resetting to empty", path.name)
        return {}


@contextlib.contextmanager
def _locked_state_dir(parent: Path, *, create: bool = True) -> Iterator[Path]:
    if create:
        parent.mkdir(parents=True, exist_ok=True)
    with file_lock.locked_directory(parent, nofollow=True):
        yield parent / layout.READ_FINGERPRINTS_NAME


def _matches_stat(st: os.stat_result, saved: dict[str, str | int | None]) -> bool:
    if not isinstance(saved, dict):
        return False
    if (st.st_size, st.st_mtime_ns) != (saved.get("size"), saved.get("mtime_ns")):
        return False
    if saved.get("ino") is not None and st.st_ino != saved.get("ino"):
        return False
    digest = saved.get("sha256")
    return isinstance(digest, str) and bool(digest)


def _matches_saved(stream: BinaryIO, saved: dict[str, str | int | None]) -> bool:
    st = os.fstat(stream.fileno())
    if not _matches_stat(st, saved):
        return False
    if st.st_size >= _LARGE_FILE_BYTES and saved.get("ino") is not None:
        return True
    current = fingerprint(stream, st)
    return (current.size, current.mtime_ns, current.sha256) == (
        saved.get("size"), saved.get("mtime_ns"), saved.get("sha256"),
    )


def _clear_fingerprint(root: Path, thread_id: str, rel: str) -> None:
    parent = layout.thread_state_dir(root, thread_id)
    if not parent.is_dir() or not (parent / layout.READ_FINGERPRINTS_NAME).exists():
        return
    try:
        with _locked_state_dir(parent, create=False) as path:
            rows = _read_fingerprints(path)
            if rel in rows:
                del rows[rel]
                write_json_atomic(path, rows)
    except (OSError, StateFileCorrupt):
        logger.warning("Could not clear stale fingerprint for %s", rel)


def require_unchanged(root: Path, thread_id: str, target: Path) -> None:
    """Raise when a workspace file has changed since this session read or wrote it."""
    rel = _relative(root, target)
    if rel is None:
        return
    try:
        fd = _regular_file(target, os.O_RDONLY)
    except FileNotFoundError:
        _clear_fingerprint(root, thread_id, rel)
        return
    path = layout.thread_state_dir(root, thread_id) / layout.READ_FINGERPRINTS_NAME
    try:
        with os.fdopen(fd, "rb") as stream:
            saved = _read_fingerprints(path).get(rel)
            if saved is not None and not _matches_saved(stream, saved):
                raise FileChangedSinceRead
    except StateFileCorrupt as exc:
        raise FileChangedSinceRead from exc


def save_fingerprint(root: Path, thread_id: str, target: Path, current: Fingerprint) -> None:
    """Update a workspace fingerprint while serializing per-session read-modify-write."""
    rel = _relative(root, target)
    if rel is None:
        return
    with _locked_state_dir(layout.thread_state_dir(root, thread_id)) as path:
        rows = _load_or_reset_fingerprints(path)
        rows[rel] = asdict(current)
        write_json_atomic(path, rows)


def record_file_read(
    root: Path, thread_id: str, target: Path, stream: BinaryIO, before: os.stat_result,
) -> None:
    """Record a read fingerprint without failing the read on concurrent appends or store errors."""
    rel = _relative(root, target)
    if rel is None:
        return
    saved = _cached_large_entry(root, thread_id, rel, before)
    after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size, after.st_mtime_ns, after.st_ctime_ns,
    ):
        current = _UNSTABLE_FINGERPRINT
    elif saved is not None and _matches_stat(before, saved):
        return
    else:
        try:
            current = fingerprint(stream, before)
        except FileChangedSinceRead:
            current = _UNSTABLE_FINGERPRINT
    try:
        save_fingerprint(root, thread_id, target, current)
    except OSError as exc:
        if exc.errno != errno.EACCES and exc.errno != errno.EROFS:
            logger.warning("Could not save file fingerprint for %s", rel)
        else:
            logger.warning("State directory is not writable for %s", rel)


def _cached_large_entry(
    root: Path, thread_id: str, rel: str, before: os.stat_result,
) -> dict[str, str | int | None] | None:
    if before.st_size < _LARGE_FILE_BYTES:
        return None
    path = layout.thread_state_dir(root, thread_id) / layout.READ_FINGERPRINTS_NAME
    try:
        return _read_fingerprints(path).get(rel)
    except StateFileCorrupt:
        return None


def record_file_write(root: Path, thread_id: str, target: Path, tool: str) -> None:
    """Register a successful write and save the resulting file fingerprint."""
    record_write(root, thread_id, target, tool)
    if _relative(root, target) is None:
        return
    try:
        with os.fdopen(_regular_file(target, os.O_RDONLY), "rb") as stream:
            save_fingerprint(root, thread_id, target, fingerprint(stream))
    except (OSError, PathBoundsError, StateFileCorrupt):
        logger.warning("Could not refresh file fingerprint for %s", target.name)
