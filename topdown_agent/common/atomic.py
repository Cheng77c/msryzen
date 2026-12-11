"""Atomic file write helpers (unique temp file, flush, fsync, replace, dir fsync)."""
from __future__ import annotations

import contextlib
import os
import secrets
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

from topdown_agent import platform_layer
from topdown_agent.common.jsonio import dumps
from topdown_agent.platform_layer import fd as fd_helpers


class StateFileWriteError(OSError):
    """Raised when a state file cannot be serialized or durably written."""

    def __init__(self, path: str | Path, detail: str, *, errno: int | None = None) -> None:
        self.path = Path(path)
        super().__init__(f"atomic write failed for {self.path}: {detail}")
        self.errno = errno


def _sync_and_close(fd: int) -> None:
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_atomic(
    source: str | os.PathLike[str],
    path: str | os.PathLike[str],
    *,
    dst_dir_fd: int | None = None,
    sync_file: bool = True,
) -> None:
    """Publish a completed file by atomic replacement and sync the affected directories.

    With ``dst_dir_fd`` both basenames are relative to that open directory.
    Plain paths also support staging from a private directory on the same filesystem.
    Set ``sync_file=False`` for an already-synced file or to move a link as a directory entry.
    The caller owns the source until replacement. A directory sync error can occur after publication.
    """
    temporary, target = Path(source), Path(path)
    if dst_dir_fd is not None and not fd_helpers.use_dir_fd():
        parent_dir = fd_helpers.fd_real_path(dst_dir_fd)
        temporary = parent_dir / temporary.name
        target = parent_dir / target.name
        dst_dir_fd = None
    if sync_file:
        access = os.O_RDWR if (platform_layer.IS_WINDOWS or os.name == "nt") else os.O_RDONLY
        flags = access | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        fd = (fd_helpers.open_nofollow(temporary, flags) if dst_dir_fd is None
              else os.open(temporary.name, flags | getattr(os, "O_NOFOLLOW", 0), dir_fd=dst_dir_fd))
        _sync_and_close(fd)
    if dst_dir_fd is not None:
        os.replace(temporary.name, target.name, src_dir_fd=dst_dir_fd, dst_dir_fd=dst_dir_fd)
        os.fsync(dst_dir_fd)
        return
    os.replace(temporary, target)
    fd_helpers.sync_dir(target.parent)
    if temporary.parent != target.parent:
        fd_helpers.sync_dir(temporary.parent)


def _open_temporary(path: Path, mode: int, dst_dir_fd: int | None) -> tuple[int, str]:
    use_fd = dst_dir_fd if (dst_dir_fd is not None and fd_helpers.use_dir_fd()) else None
    parent = fd_helpers.fd_real_path(dst_dir_fd) if (dst_dir_fd is not None and use_fd is None) else path.parent
    if use_fd is None and mode == 0o600:
        return tempfile.mkstemp(dir=parent, prefix=f".{path.name}.", suffix=".tmp")
    name = f".atomic-{secrets.token_hex(8)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    if use_fd is not None:
        return os.open(name, flags, mode, dir_fd=use_fd), name
    temporary = str(parent / name)
    return os.open(temporary, flags, mode), temporary


@contextlib.contextmanager
def atomic_write(
    path: str | Path, *, mode: int = 0o600, dst_dir_fd: int | None = None,
) -> Iterator[BinaryIO]:
    """Yield a binary stream, then flush, sync, and replace the destination on success.

    ``mode`` is the creation mode before umask. By default, missing parents are
    created. With ``dst_dir_fd``, only the basename is used and the held parent
    is never opened by path. Failures propagate and the temporary entry is cleaned up.
    """
    target = Path(path)
    if dst_dir_fd is None:
        target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = _open_temporary(target, mode, dst_dir_fd)
    use_fd = dst_dir_fd if (dst_dir_fd is not None and fd_helpers.use_dir_fd()) else None
    try:
        try:
            stream = os.fdopen(fd, "wb")
        except BaseException:
            os.close(fd)
            raise
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                stream.close()
            raise
        stream.close()
        commit_atomic(temporary, target, dst_dir_fd=dst_dir_fd, sync_file=False)
    except BaseException:
        with contextlib.suppress(OSError):
            if use_fd is None:
                os.unlink(temporary)
            else:
                os.unlink(temporary, dir_fd=use_fd)
        raise


def write_bytes_atomic(path: str | Path, data: bytes, *, mode: int = 0o600) -> None:
    """Atomically write ``data`` to ``path`` via same-directory temp file and fsync.

    Args:
        path: Destination file path. Parent directories are created if absent.
        data: Raw bytes to persist.
        mode: Creation mode before umask.

    Raises:
        StateFileWriteError: On any I/O failure; temporary files are cleaned up.
    """
    try:
        with atomic_write(path, mode=mode) as stream:
            stream.write(data)
    except OSError as exc:
        raise StateFileWriteError(path, f"{type(exc).__name__}: {exc}", errno=exc.errno) from exc


def write_text_atomic(path: str | Path, text: str, *, encoding: str = "utf-8", mode: int = 0o600) -> None:
    """Atomically write UTF-8 (or specified encoding) text to ``path``.

    Args:
        path: Destination file path.
        text: Text content to encode and persist.
        encoding: Text encoding name, defaulting to ``"utf-8"``.
        mode: Creation mode before umask.

    Raises:
        StateFileWriteError: On encoding or I/O failure.
    """
    try:
        raw = text.encode(encoding)
    except (UnicodeEncodeError, LookupError) as exc:
        raise StateFileWriteError(path, f"{type(exc).__name__}: {exc}") from exc
    write_bytes_atomic(path, raw, mode=mode)


def write_json_atomic(
    path: str | Path,
    obj: Any,
    *,
    indent: int | None = 2,
    ensure_ascii: bool = False,
    default: Callable[[Any], Any] | None = None,
    sort_keys: bool = False,
) -> None:
    """Serialize ``obj`` as JSON and atomically write it to ``path``.

    Args:
        path: Destination file path.
        obj: JSON-serializable value.
        indent: Optional JSON indentation passed to ``common.jsonio.dumps``.
        ensure_ascii: Escape non-ASCII characters when ``True``.
        default: Fallback serializer for values that JSON cannot encode.
        sort_keys: Sort dictionary keys when ``True``.

    Raises:
        StateFileWriteError: If JSON serialization or the atomic write fails.
    """
    try:
        body = dumps(obj, indent=indent, ensure_ascii=ensure_ascii, default=default, sort_keys=sort_keys)
    except (TypeError, ValueError) as exc:
        raise StateFileWriteError(path, f"{type(exc).__name__}: {exc}") from exc
    write_text_atomic(path, body)
