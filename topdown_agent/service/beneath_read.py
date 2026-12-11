"""Hardened non-blocking, no-follow regular-file reader for pre-sandbox validation."""
from __future__ import annotations

import contextlib
import errno
import os
import stat
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, BinaryIO

from . import beneath_io

DEFAULT_HEAD_BYTES: int = 8192
MAX_HEAD_BYTES: int = 1 << 20
_O_NONBLOCK: int = getattr(os, "O_NONBLOCK", 0)
_O_BINARY: int = getattr(os, "O_BINARY", 0)
_ELOOP_ERRNOS = frozenset({errno.ELOOP, getattr(errno, "EMLINK", -1)})

UNSAFE_PATH_MSG = "path refused: symlink, '..' segment, or path outside workspace is not permitted"
NOT_REGULAR_MSG = "not a regular file; supply a regular file"
OPEN_ERROR_MSG = "file could not be opened safely"
READ_ERROR_MSG = "file could not be read safely"


class UnsafeInputReadError(beneath_io.BeneathPathError):
    """Refused pre-sandbox read of an unsafe path (symlink, '..', escape) or non-regular file."""

    def __init__(self, message: str, *, kind: str = "unsafe") -> None:
        super().__init__(message)
        self.kind = kind


def _resolve_unscoped_root_rel(path: Path) -> tuple[str | os.PathLike[str], str]:
    if path.is_absolute():
        fs_root = path.anchor or os.sep
        return fs_root, beneath_io.rel_from_path(fs_root, path)
    # Validate relative segments before anchoring to cwd so '..' and '.' fail closed.
    rel_parts = beneath_io.split_rel(path)
    abs_path = Path.cwd().joinpath(*rel_parts)
    fs_root = abs_path.anchor or os.sep
    return fs_root, beneath_io.rel_from_path(fs_root, abs_path)


def _policy_anchor_roots(
    ws: Path | None,
    policy: Any,
    allowed_roots: Iterable[str | os.PathLike[str]] | None,
) -> tuple[Path, ...]:
    from . import sandbox

    ep = policy.exec_policy
    raw_roots: list[Path] = [ws] if ws is not None else []
    if ep.own_ws_real:
        raw_roots.append(Path(ep.own_ws_real))
    raw_roots.extend(Path(r) for r in policy.registered_roots)
    raw_roots.extend(Path(r) for r in ep.extra_exec)
    if ep.ws_root:
        raw_roots.extend(Path(os.path.join(ep.ws_root, name)) for name in sandbox.THREAD_WORKSPACE_SHARED)
    if allowed_roots is not None:
        raw_roots.extend(Path(r) for r in allowed_roots)
    return tuple(dict.fromkeys(raw_roots))


def _classify_open_oserror(
    exc: OSError,
    root: str | os.PathLike[str],
    rel: str,
    anchor: str | os.PathLike[str] | None,
) -> tuple[None, str, str, int | None]:
    if exc.errno in _ELOOP_ERRNOS:
        return None, UNSAFE_PATH_MSG, "unsafe", exc.errno
    if exc.errno == errno.EISDIR:
        return None, NOT_REGULAR_MSG, "non_regular", exc.errno
    if exc.errno == errno.EACCES:
        # On Windows os.open raises EACCES on directories; probe non-following so directories fail closed.
        try:
            with beneath_io.anchor_scope(anchor):
                st = beneath_io.stat_entry(root, rel, follow=False)
        except beneath_io.BeneathPathError:
            return None, UNSAFE_PATH_MSG, "unsafe", exc.errno
        except OSError:
            return None, OPEN_ERROR_MSG, "io_error", exc.errno
        if stat.S_ISLNK(st.st_mode):
            return None, UNSAFE_PATH_MSG, "unsafe", exc.errno
        if not stat.S_ISREG(st.st_mode):
            return None, NOT_REGULAR_MSG, "non_regular", exc.errno
    return None, OPEN_ERROR_MSG, "io_error", exc.errno


def _open_beneath_roots(
    path: Path,
    roots: tuple[Path, ...],
    flags: int,
) -> tuple[int | None, str | None, str | None, int | None]:
    for root in roots:
        try:
            rel = beneath_io.rel_from_path(root, path, allow_root=False)
        except beneath_io.BeneathPathError:
            continue
        try:
            with beneath_io.anchor_scope(root):
                return beneath_io.open_file(root, rel, flags), None, None, None
        except beneath_io.BeneathPathError:
            return None, UNSAFE_PATH_MSG, "unsafe", None
        except OSError as exc:
            return _classify_open_oserror(exc, root, rel, root)
    return None, UNSAFE_PATH_MSG, "unsafe", None


def _open_with_policy(
    path: Path,
    ws: Path | None,
    allowed_roots: Iterable[str | os.PathLike[str]] | None,
    host_policy: Any | None,
    flags: int,
) -> tuple[int | None, str | None, str | None, int | None]:
    from . import toolsandbox_host

    raw = os.fspath(path)
    if "\x00" in raw or ".." in Path(raw).parts or not path.is_absolute():
        return None, UNSAFE_PATH_MSG, "unsafe", None
    policy = (
        host_policy
        if host_policy is not None
        else toolsandbox_host.build_host_policy(ws, registered_roots=allowed_roots)
    )
    try:
        toolsandbox_host.validate_host_read_path(path, policy, output_root=ws)
    except toolsandbox_host.ProgramLocationRefused:
        return None, UNSAFE_PATH_MSG, "unsafe", None
    return _open_beneath_roots(path, _policy_anchor_roots(ws, policy, allowed_roots), flags)


def _open_unscoped(path: Path, flags: int) -> tuple[int | None, str | None, str | None, int | None]:
    try:
        root, rel = _resolve_unscoped_root_rel(path)
    except beneath_io.BeneathPathError:
        return None, UNSAFE_PATH_MSG, "unsafe", None
    try:
        return beneath_io.open_file(root, rel, flags), None, None, None
    except beneath_io.BeneathPathError:
        return None, UNSAFE_PATH_MSG, "unsafe", None
    except OSError as exc:
        return _classify_open_oserror(exc, root, rel, None)


def open_regular_fd_ex(
    path: Path,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
    allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    host_policy: Any | None = None,
) -> tuple[int | None, str | None, str | None, int | None]:
    """Open *path* non-blocking, stepwise no-follow, under host read policy, requiring S_ISREG.

    Returns ``(fd, error_message, error_kind, error_errno)`` where ``error_kind`` is one of
    ``None``, ``"unsafe"``, ``"non_regular"``, or ``"io_error"``.
    """
    flags = os.O_RDONLY | _O_NONBLOCK | _O_BINARY
    ws = Path(workspace_root) if (workspace_root is not None and str(workspace_root).strip()) else None
    if ws is not None or allowed_roots is not None or host_policy is not None:
        fd, err, kind, eno = _open_with_policy(path, ws, allowed_roots, host_policy, flags)
    else:
        fd, err, kind, eno = _open_unscoped(path, flags)
    if fd is None:
        return None, err, kind, eno
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            return None, NOT_REGULAR_MSG, "non_regular", None
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.close(fd)
        return None, OPEN_ERROR_MSG, "io_error", exc.errno
    return fd, None, None, None


def open_regular_fd(
    path: Path,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
    allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    host_policy: Any | None = None,
) -> tuple[int | None, str | None]:
    """Open *path* as a verified regular file fd or return ``(None, actionable_message)``."""
    fd, err, _kind, _eno = open_regular_fd_ex(
        path, workspace_root=workspace_root, allowed_roots=allowed_roots, host_policy=host_policy,
    )
    return fd, err


@contextlib.contextmanager
def open_regular_stream(
    path: Path,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
    allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    host_policy: Any | None = None,
) -> Iterator[BinaryIO]:
    """Yield a binary stream for a verified regular file; fail closed on unsafe or non-regular paths."""
    fd, err, kind, eno = open_regular_fd_ex(
        path, workspace_root=workspace_root, allowed_roots=allowed_roots, host_policy=host_policy,
    )
    if kind in ("unsafe", "non_regular"):
        raise UnsafeInputReadError(err or UNSAFE_PATH_MSG, kind=kind)
    if fd is None:
        if eno == errno.ENOENT:
            raise FileNotFoundError(eno, os.strerror(eno), str(path))
        raise OSError(eno, err or OPEN_ERROR_MSG, str(path))
    with os.fdopen(fd, "rb") as fh:
        yield fh


def read_regular_head_bytes(
    path: Path,
    max_bytes: int = DEFAULT_HEAD_BYTES,
    *,
    workspace_root: str | os.PathLike[str] | None = None,
    allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    host_policy: Any | None = None,
    max_limit: int = MAX_HEAD_BYTES,
) -> tuple[bytes | None, str | None]:
    """Bounded, binary-safe, non-blocking no-follow head read of a regular file."""
    limit = min(max(int(max_bytes), 1), max_limit)
    fd, open_err = open_regular_fd(
        path, workspace_root=workspace_root, allowed_roots=allowed_roots, host_policy=host_policy,
    )
    if fd is None:
        return None, open_err
    try:
        chunks: list[bytes] = []
        remaining = limit
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), None
    except OSError:
        return None, READ_ERROR_MSG
    finally:
        os.close(fd)
