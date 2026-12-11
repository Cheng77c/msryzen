"""Windows / non-dir_fd implementation of beneath-root I/O confinement."""
from __future__ import annotations

import errno
import ntpath
import os
import stat
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.platform_layer import fd as _fd_helpers

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)
_ELOOP_ERRNOS = frozenset({errno.ELOOP, getattr(errno, "EMLINK", -1)})
_MAX_SYMLINK_HOPS = 40


def _beneath_err() -> type[Exception]:
    from . import beneath_io

    return beneath_io.BeneathPathError


def _strip_win_verbatim(raw: str) -> str:
    if raw.startswith("\\\\?\\UNC\\"):
        return "\\\\" + raw[8:]
    if raw.startswith("\\\\?\\"):
        return raw[4:]
    return raw


def dir_path_from_fd(dfd: int) -> Path:
    """Resolve the current real directory path for an open directory handle fd."""
    return _fd_helpers.fd_real_path(dfd)


def _check_single_name(name: str) -> str:
    has_drive = len(name) >= 2 and name[1] == ":" and name[0].isalpha()
    if not name or "\x00" in name or "/" in name or "\\" in name or name.rstrip(" .") in ("", ".", "..") or has_drive:
        raise _beneath_err()(f"path refused: unsafe segment {name!r}")
    return name


def _win_io_path(path: str | os.PathLike[str], *, windows: bool | None = None) -> str:
    raw = os.fspath(path)
    is_win = (os.name == "nt") if windows is None else windows
    if not is_win:
        return raw
    if raw.startswith(("\\\\?\\", "\\\\.\\")):
        return raw
    norm = ntpath.normpath(raw)
    if norm.startswith(("\\\\?\\", "\\\\.\\")):
        return norm
    if len(norm) < 240:
        return raw
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    if len(norm) >= 3 and norm[0].isascii() and norm[0].isalpha() and norm[1:3] == ":\\":
        return "\\\\?\\" + norm
    return raw


def _win_open_flags(flags: int) -> int:
    return (flags & ~(_NOFOLLOW | _O_DIRECTORY | _O_NONBLOCK)) | _O_BINARY


def open_anchor_fd(real_anchor: str, *, create: bool, mode: int) -> int:
    """Create anchor if requested and open a no-reparse Windows directory handle fd."""
    io_anchor = _win_io_path(real_anchor)
    if create and not os.path.lexists(io_anchor):
        os.makedirs(io_anchor, mode=mode, exist_ok=True)
    try:
        return _fd_helpers.open_dir_handle_windows(io_anchor)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise _beneath_err()("root refused: symlink or non-directory") from exc
        raise


def open_child_dir(parent_fd: int, name: str) -> int:
    """Open immediate child directory *name* under *parent_fd* without following links."""
    _check_single_name(name)
    try:
        return _fd_helpers.open_dir_handle_windows(_win_io_path(dir_path_from_fd(parent_fd) / name))
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise _beneath_err()("path refused: symlink or escape outside root") from exc
        raise


def _walk_parent_dir_fd(root_fd: int, parts: tuple[str, ...]) -> int:
    cur = os.dup(root_fd)
    try:
        for part in parts:
            _check_single_name(part)
            nxt = open_child_dir(cur, part)
            os.close(cur)
            cur = nxt
        return cur
    except BaseException:
        os.close(cur)
        raise


def open_stepwise(root_fd: int, parts: tuple[str, ...], flags: int, mode: int, *, is_dir: bool = False) -> int:
    """Traverse *parts* strictly beneath *root_fd* without following links or junctions."""
    beneath_err = _beneath_err()
    is_dir_req = bool(is_dir or (_O_DIRECTORY and (flags & _O_DIRECTORY)))
    if not parts:
        if is_dir_req:
            return os.dup(root_fd)
        raise beneath_err("path refused: cannot open directory root as file")
    if is_dir_req:
        return _walk_parent_dir_fd(root_fd, parts)
    root_dir = dir_path_from_fd(root_fd)
    pfd = _walk_parent_dir_fd(root_fd, parts[:-1])
    try:
        leaf = _check_single_name(parts[-1])
        target = dir_path_from_fd(pfd) / leaf
        io_target = _win_io_path(target)
        if path_bounds.is_link_or_junction(io_target) or not path_bounds.is_within_nofollow(root_dir, target):
            raise beneath_err("path refused: symlink or escape outside root")
        fd = os.open(io_target, _win_open_flags(flags), mode)
        try:
            if not path_bounds.contains_resolved(root_dir, _fd_helpers.fd_real_path(fd)):
                raise beneath_err("path refused: opened target escapes root")
        except BaseException:
            os.close(fd)
            raise
        return fd
    finally:
        os.close(pfd)


def _open_or_mkdir_child(cur: int, part: str, dir_mode: int) -> int:
    _check_single_name(part)
    try:
        return open_child_dir(cur, part)
    except FileNotFoundError:
        with suppress(FileExistsError):
            os.mkdir(_win_io_path(dir_path_from_fd(cur) / part), dir_mode)
        return open_child_dir(cur, part)


def ensure_dir_parts(root_fd: int, parts: tuple[str, ...], dir_mode: int = 0o755) -> int:
    """Ensure every directory segment in *parts* exists beneath *root_fd* without links."""
    cur = os.dup(root_fd)
    try:
        for part in parts:
            nxt = _open_or_mkdir_child(cur, part, dir_mode)
            os.close(cur)
            cur = nxt
        return cur
    except BaseException:
        os.close(cur)
        raise


def _push_link_target(stack: list[Path], queue: deque[str], cand: Path, root_real: Path) -> None:
    beneath_err = _beneath_err()
    try:
        raw_target = _strip_win_verbatim(os.readlink(_win_io_path(cand)))
    except OSError as exc:
        raise beneath_err("path refused: unreadable link target") from exc
    if "\x00" in raw_target:
        raise beneath_err("path refused: invalid symlink target")
    norm = raw_target.replace("\\", "/")
    tgt_path = Path(norm)
    if tgt_path.is_absolute() or norm.startswith("/"):
        if not path_bounds.str_within(str(root_real), str(tgt_path)):
            raise beneath_err("path refused: symlink escapes root")
        rel = os.path.relpath(tgt_path, root_real).replace("\\", "/")
        del stack[1:]
        segs: tuple[str, ...] = () if rel == "." else tuple(rel.split("/"))
    else:
        segs = tuple(s for s in norm.split("/") if s and s != ".")
        if any(len(s) >= 2 and s[1] == ":" and s[0].isalpha() for s in segs):
            raise beneath_err("path refused: drive-relative symlink target")
    queue.extendleft(reversed(segs))


def _advance_dir(cand: Path) -> Path:
    try:
        os.close(_fd_helpers.open_dir_handle_windows(_win_io_path(cand)))
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise _beneath_err()("path refused: symlink or non-directory component") from exc
        raise
    return cand


def beneath_op(root_fd: int, parts: tuple[str, ...], *, open_flags: int | None) -> Any:
    """Stat or open *parts* beneath *root_fd*, allowing links only while staying beneath *root_fd*."""
    beneath_err = _beneath_err()
    root_real = dir_path_from_fd(root_fd)
    if not parts:
        return os.stat(_win_io_path(root_real)) if open_flags is None else _raise_dir_open(beneath_err)
    stack, queue, hops = [root_real], deque(parts), 0
    while queue:
        part = queue.popleft()
        if part in ("", "."):
            continue
        if part == "..":
            if len(stack) <= 1:
                raise beneath_err("path refused: symlink escapes root")
            stack.pop()
            continue
        cand = stack[-1] / _check_single_name(part)
        if path_bounds.is_link_or_junction(_win_io_path(cand)):
            hops += 1
            if hops > _MAX_SYMLINK_HOPS:
                raise beneath_err("path refused: symlink loop")
            _push_link_target(stack, queue, cand, root_real)
            continue
        if not queue:
            return _beneath_leaf(root_real, cand, open_flags, beneath_err)
        stack.append(_advance_dir(cand))
    return os.stat(_win_io_path(stack[-1])) if open_flags is None else _raise_dir_open(beneath_err)


def _raise_dir_open(beneath_err: type[Exception]) -> Any:
    raise beneath_err("path refused: resolved path is a directory")


def _beneath_leaf(root_real: Path, cand: Path, open_flags: int | None, beneath_err: type[Exception]) -> Any:
    if not path_bounds.is_within_nofollow(root_real, cand):
        raise beneath_err("path refused: target outside root")
    io_cand = _win_io_path(cand)
    if open_flags is None:
        return os.stat(io_cand, follow_symlinks=False)
    fd = os.open(io_cand, _win_open_flags(open_flags), 0o600)
    try:
        if not path_bounds.contains_resolved(root_real, _fd_helpers.fd_real_path(fd)):
            raise beneath_err("path refused: opened target escapes root")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _assert_not_link_or_dir(target: str | Path, beneath_err: type[Exception]) -> None:
    io_target = _win_io_path(target)
    if path_bounds.is_link_or_junction(io_target):
        raise beneath_err("target refused: destination is a symlink")
    with suppress(FileNotFoundError):
        st = os.stat(io_target, follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            raise beneath_err("target refused: destination is a symlink")
        if stat.S_ISDIR(st.st_mode):
            raise beneath_err("target refused: destination is a directory")


def _replace_win_file(
    io_tmp: str,
    io_dst: str,
    replace_fn: Callable[[str | os.PathLike[str], str | os.PathLike[str]], None],
    beneath_err: type[Exception],
    *,
    windows: bool | None = None,
) -> None:
    """Replace *io_dst*, clearing a single-link read-only attribute on Windows PermissionError."""
    try:
        replace_fn(io_tmp, io_dst)
        return
    except PermissionError as exc:
        if not ((os.name == "nt") if windows is None else windows):
            raise
        _assert_not_link_or_dir(io_dst, beneath_err)
        try:
            st = os.stat(io_dst, follow_symlinks=False)
        except OSError:
            raise exc from None
        if not (stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and not (st.st_mode & stat.S_IWRITE)):
            raise
    # Only a single-link read-only regular file reaches here; restore mode if retry fails.
    os.chmod(io_dst, st.st_mode | stat.S_IWRITE)
    try:
        replace_fn(io_tmp, io_dst)
    except BaseException:
        with suppress(OSError):
            os.chmod(io_dst, st.st_mode)
        raise


def atomic_replace_child(
    parent_fd: int, leaf: str, mode: int, write_fn: Callable[[int], None],
    replace_fn: Callable[[str | os.PathLike[str], str | os.PathLike[str]], None], tmp_name: str,
) -> None:
    """Atomically write *leaf* under held *parent_fd* on non-dir_fd platforms."""
    beneath_err = _beneath_err()
    pdir = dir_path_from_fd(parent_fd)
    io_dst = _win_io_path(pdir / _check_single_name(leaf))
    io_tmp = _win_io_path(pdir / tmp_name)
    try:
        _assert_not_link_or_dir(io_dst, beneath_err)
        fd = os.open(io_tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY, mode)
        try:
            write_fn(fd)
        finally:
            os.close(fd)
        _assert_not_link_or_dir(io_dst, beneath_err)
        _replace_win_file(io_tmp, io_dst, replace_fn, beneath_err)
    except BaseException:
        with suppress(OSError):
            os.unlink(io_tmp)
        raise


def stat_entry(parent_fd: int, name: str | None, *, follow: bool = False) -> os.stat_result:
    """Stat *parent_fd* itself (when name is None) or direct child *name*."""
    pdir = dir_path_from_fd(parent_fd)
    return os.stat(_win_io_path(pdir if name is None else pdir / _check_single_name(name)), follow_symlinks=follow)


def readlink_entry(parent_fd: int, name: str) -> str:
    """Read symlink target of direct child *name* beneath *parent_fd*."""
    io_target = _win_io_path(dir_path_from_fd(parent_fd) / _check_single_name(name))
    if not path_bounds.is_link_or_junction(io_target):
        raise _beneath_err()("target refused: not a symlink")
    return _strip_win_verbatim(os.readlink(io_target))


def drop_child(parent_fd: int, name: str, *, repair_dir_perm: bool = False) -> None:
    """Unlink child file or symlink/junction *name* under held *parent_fd*."""
    io_target = _win_io_path(dir_path_from_fd(parent_fd) / _check_single_name(name))
    if path_bounds.is_link_or_junction(io_target):
        path_bounds._remove_link(io_target)
        return
    try:
        os.unlink(io_target)
    except PermissionError:
        if not repair_dir_perm or path_bounds.is_link_or_junction(io_target):
            raise
        with suppress(OSError):
            os.chmod(io_target, 0o600)
        os.unlink(io_target)


def mkdir_child(parent_fd: int, name: str, mode: int = 0o755) -> None:
    """Create direct subdirectory *name* under held *parent_fd*."""
    os.mkdir(_win_io_path(dir_path_from_fd(parent_fd) / _check_single_name(name)), mode)


def rmdir_child(parent_fd: int, name: str, *, repair_dir_perm: bool = False) -> None:
    """Remove empty direct subdirectory *name* under held *parent_fd*."""
    io_target = _win_io_path(dir_path_from_fd(parent_fd) / _check_single_name(name))
    try:
        os.rmdir(io_target)
    except PermissionError:
        if not repair_dir_perm or path_bounds.is_link_or_junction(io_target):
            raise
        with suppress(OSError):
            os.chmod(io_target, 0o700)
        os.rmdir(io_target)


def rename_child(src_parent_fd: int, src_name: str, dst_parent_fd: int, dst_name: str) -> None:
    """Rename direct child *src_name* under *src_parent_fd* to *dst_name* under *dst_parent_fd*."""
    src = _win_io_path(dir_path_from_fd(src_parent_fd) / _check_single_name(src_name))
    dst = _win_io_path(dir_path_from_fd(dst_parent_fd) / _check_single_name(dst_name))
    os.rename(src, dst)


def scandir_fd(dfd: int) -> Any:
    """Return ``os.scandir`` context manager for directory handle *dfd*."""
    return os.scandir(_win_io_path(dir_path_from_fd(dfd)))


def open_child_dir_for_walk(parent_fd: int, name: str, *, repair_dir_perms: bool = False) -> int:
    """Open child dir *name* for top-down traversal without following symlinks/junctions."""
    io_target = _win_io_path(dir_path_from_fd(parent_fd) / _check_single_name(name))
    try:
        return _fd_helpers.open_dir_handle_windows(io_target)
    except PermissionError:
        if not repair_dir_perms or path_bounds.is_link_or_junction(io_target):
            raise
        with suppress(OSError):
            os.chmod(io_target, 0o755)
        return _fd_helpers.open_dir_handle_windows(io_target)


def fstat_fd(fd: int) -> os.stat_result:
    """Stat open Windows file or directory handle *fd* using extended-length paths when needed."""
    return os.stat(_win_io_path(_fd_helpers.fd_real_path(fd)))


def is_link_entry(base_dir: Path, name: str) -> bool:
    """Return True if *base_dir / name* is a symlink or Windows junction (long-path safe)."""
    return path_bounds.is_link_or_junction(_win_io_path(base_dir / name))
