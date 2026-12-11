"""POSIX helper primitives extracted from beneath_io to stay within module limits."""
from __future__ import annotations

import ctypes
import errno
import os
import posixpath
import stat
from collections import deque
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_ELOOP_ERRNOS = frozenset({errno.ELOOP, getattr(errno, "EMLINK", -1)})
_MAX_SYMLINK_HOPS = 40
_RESOLVE_NO_SYMLINKS = 0x04
_RESOLVE_BENEATH = 0x08
_OPENAT2_RESOLVE = _RESOLVE_NO_SYMLINKS | _RESOLVE_BENEATH
_SYS_OPENAT2 = 437


class OpenHow(ctypes.Structure):
    """Linux ``struct open_how`` argument for ``openat2(2)``."""

    _fields_ = [("flags", ctypes.c_uint64), ("mode", ctypes.c_uint64), ("resolve", ctypes.c_uint64)]


def probe_openat2_blocked(syscall_fn: Any, dir_fd: int) -> bool:
    """Return True when seccomp/kernel blocks ``openat2`` on *dir_fd*."""
    how = OpenHow(os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, 0, _OPENAT2_RESOLVE)
    ctypes.set_errno(0)
    res = syscall_fn(_SYS_OPENAT2, dir_fd, b".", ctypes.byref(how), ctypes.sizeof(how))
    if res >= 0:
        os.close(int(res))
        return False
    return ctypes.get_errno() in (errno.ENOSYS, errno.EPERM, errno.EOPNOTSUPP)


@dataclass(frozen=True)
class BeneathDirEntry:
    """Metadata snapshot of a directory entry captured before closing its parent fd."""

    name: str
    path: str
    _lstat: os.stat_result

    def is_symlink(self) -> bool: return stat.S_ISLNK(self._lstat.st_mode)

    def is_dir(self, *, follow_symlinks: bool = False) -> bool:
        ok = stat.S_ISDIR(self._lstat.st_mode)
        return ok if not follow_symlinks else (not self.is_symlink() and ok)

    def is_file(self, *, follow_symlinks: bool = False) -> bool:
        ok = stat.S_ISREG(self._lstat.st_mode)
        return ok if not follow_symlinks else (not self.is_symlink() and ok)

    def stat(self, *, follow_symlinks: bool = False) -> os.stat_result:
        return os.stat(self.path, follow_symlinks=True) if follow_symlinks else self._lstat


def snapshot_entry(entry: os.DirEntry[str], base_dir: str | None) -> BeneathDirEntry | None:
    """Snapshot lstat metadata of *entry* before its directory handle closes."""
    try:
        st = entry.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    full = os.path.join(base_dir, entry.name) if base_dir is not None else entry.name
    return BeneathDirEntry(entry.name, full, st)


def collect_walk_children(
    dfd: int, rel: str, entries: list[os.DirEntry[str]], opts: tuple[frozenset[str], bool, Any, Any],
) -> list[tuple[int, str]]:
    """Collect readable immediate child directories for depth-first ``walk_fd``."""
    skip_names, repair_dir_perms, on_unreadable, open_child_fn = opts
    children: list[tuple[int, str]] = []
    for entry in reversed(entries):
        if entry.name in skip_names or not entry.is_dir(follow_symlinks=False):
            continue
        child_rel = entry.name if rel == "." else f"{rel}/{entry.name}"
        try:
            children.append((open_child_fn(dfd, entry.name, repair_dir_perms=repair_dir_perms), child_rel))
        except OSError as exc:
            if on_unreadable is not None:
                on_unreadable(child_rel, exc)
    return children


def has_symlink_component(root_fd: int, parts: tuple[str, ...]) -> bool:
    """Check stepwise on POSIX whether any component in *parts* beneath *root_fd* is a symlink."""
    cur = os.dup(root_fd)
    try:
        for idx, part in enumerate(parts):
            st = os.stat(part, dir_fd=cur, follow_symlinks=False)
            if stat.S_ISLNK(st.st_mode):
                return True
            if idx + 1 >= len(parts) or not stat.S_ISDIR(st.st_mode):
                return False
            nxt = os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur)
            os.close(cur)
            cur = nxt
    except OSError:
        return False
    finally:
        os.close(cur)
    return False


def map_open_error(err: int, root_fd: int, parts: tuple[str, ...], beneath_err: type[Exception]) -> Exception:
    """Translate symlink/escape errnos into *beneath_err*."""
    if err in _ELOOP_ERRNOS or err == errno.EXDEV:
        return beneath_err("path refused: symlink or escape outside root")
    if err == errno.ENOTDIR and has_symlink_component(root_fd, parts):
        return beneath_err("path refused: symlink component in directory")
    return OSError(err, os.strerror(err))


def resolve_beneath_symlink(
    stack: list[int], queue: deque[str], part: str, root_fd: int, root_real: str,
) -> None:
    """Resolve one POSIX symlink component in *queue*, rejecting root escapes."""
    from . import beneath_io

    target = os.readlink(part, dir_fd=stack[-1])
    if "\x00" in target or "\\" in target:
        raise beneath_io.BeneathPathError("path refused: invalid symlink target")
    if os.path.isabs(target):
        norm = posixpath.normpath(target)
        tail = beneath_io._tail_beneath_root(PurePath(root_real).parts, PurePath(norm).parts, allow_root=True)
        if tail is None:
            raise beneath_io.BeneathPathError("path refused: symlink escapes root")
        while stack:
            os.close(stack.pop())
        stack.append(os.dup(root_fd))
        segs: tuple[str, ...] = () if tail == "." else tuple(tail.split("/"))
    else:
        segs = tuple(s for s in target.split("/") if s and s != ".")
    queue.extendleft(reversed(segs))


def step_beneath_segment(
    stack: list[int], queue: deque[str], part: str, root_fd: int, root_real: str, hops: int,
) -> tuple[int, tuple[int, str] | None]:
    """Advance one POSIX segment inside ``_beneath_op`` following internal symlinks only."""
    from . import beneath_io

    if part in ("", "."):
        return hops, None
    if part == "..":
        if len(stack) <= 1:
            raise beneath_io.BeneathPathError("path refused: symlink escapes root")
        os.close(stack.pop())
        return hops, None
    st = os.stat(part, dir_fd=stack[-1], follow_symlinks=False)
    if stat.S_ISLNK(st.st_mode):
        if hops + 1 > _MAX_SYMLINK_HOPS:
            raise beneath_io.BeneathPathError("path refused: symlink loop")
        resolve_beneath_symlink(stack, queue, part, root_fd, root_real)
        return hops + 1, None
    if not queue:
        return hops, (stack[-1], part)
    stack.append(os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=stack[-1]))
    return hops, None
