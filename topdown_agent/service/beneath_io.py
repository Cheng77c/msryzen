"""Beneath-root file I/O primitives confined to a directory descriptor."""
from __future__ import annotations

import ctypes
import errno
import json
import logging
import os
import platform
import shutil
import stat
import sys
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from topdown_agent import path_bounds
from topdown_agent.platform_layer import fd as _fd_helpers

from . import _beneath_posix, _beneath_win
from ._beneath_posix import BeneathDirEntry as BeneathDirEntry

_OS_REPLACE = os.replace
_ACCEPT_BACKSLASH = os.name == "nt"

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_PATH = getattr(os, "O_PATH", 0o10000000) if sys.platform.startswith("linux") else 0
_ELOOP_ERRNOS = frozenset({errno.ELOOP, getattr(errno, "EMLINK", -1)})
_RESOLVE_NO_SYMLINKS = 0x04
_RESOLVE_BENEATH = 0x08
_OPENAT2_RESOLVE = _RESOLVE_NO_SYMLINKS | _RESOLVE_BENEATH
_SYS_OPENAT2 = 437
_OPENAT2_ARCHES = frozenset({"x86_64", "amd64", "aarch64", "arm64", "riscv64", "s390x", "ppc64le", "i386", "i686"})

_FORCE_FALLBACK = False
_OPENAT2_DISABLED = False
_OPENAT2_WARNED = False
_LIBC_SYSCALL: Any = None
_ORIG_PRODUCT_SECRETS: Any = None
_ACTIVE_ANCHOR: ContextVar[tuple[str | os.PathLike[str], ...]] = ContextVar("_ACTIVE_ANCHOR", default=())
logger = logging.getLogger(__name__)


class BeneathPathError(RuntimeError):
    """Refused path escape, symlink traversal, or unsafe target beneath root."""


def _get_openat2_syscall() -> Any:
    global _LIBC_SYSCALL, _OPENAT2_DISABLED, _OPENAT2_WARNED
    if _FORCE_FALLBACK or _OPENAT2_DISABLED or not sys.platform.startswith("linux"):
        return None
    if platform.machine().lower() not in _OPENAT2_ARCHES:
        _OPENAT2_DISABLED = True
        return None
    if _LIBC_SYSCALL is None:
        real_cdll = isinstance(ctypes.CDLL, type) and ctypes.CDLL.__module__ == "ctypes"
        try:
            fn = ctypes.CDLL(None, use_errno=True).syscall
            fn.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_long
            _LIBC_SYSCALL = fn
        except (AttributeError, OSError) as exc:
            _OPENAT2_DISABLED = _OPENAT2_DISABLED or real_cdll
            if not _OPENAT2_WARNED:
                _OPENAT2_WARNED = True
                logger.warning("beneath_io: openat2 unavailable (%s); falling back to stepwise open", exc)
            return None
    return _LIBC_SYSCALL


def _has_symlink_component(root_fd: int, parts: tuple[str, ...]) -> bool:
    return _beneath_posix.has_symlink_component(root_fd, parts)


def _map_open_error(err: int, root_fd: int, parts: tuple[str, ...]) -> Exception:
    return _beneath_posix.map_open_error(err, root_fd, parts, BeneathPathError)


def _openat2_fd(root_fd: int, parts: tuple[str, ...], flags: int, mode: int,
                *, resolve: int = _OPENAT2_RESOLVE, nofollow: bool = True) -> int | None:
    global _OPENAT2_DISABLED, _OPENAT2_WARNED
    syscall_fn = _get_openat2_syscall()
    if syscall_fn is None:
        return None
    rel_bytes = os.fsencode("/".join(parts) if parts else ".")
    effective_flags = flags | _NOFOLLOW if nofollow else flags
    how_mode = mode if (effective_flags & os.O_CREAT) else 0
    how = _beneath_posix.OpenHow(effective_flags, how_mode, resolve)
    while True:
        ctypes.set_errno(0)
        res = syscall_fn(_SYS_OPENAT2, root_fd, rel_bytes, ctypes.byref(how), ctypes.sizeof(how))
        if res >= 0:
            return int(res)
        err = ctypes.get_errno()
        if err == errno.EINTR:
            continue
        if err in (errno.ENOSYS, errno.EOPNOTSUPP) or (
            err == errno.EPERM and _beneath_posix.probe_openat2_blocked(syscall_fn, root_fd)
        ):
            _OPENAT2_DISABLED = True
            if not _OPENAT2_WARNED:
                _OPENAT2_WARNED = True
                logger.warning("beneath_io: openat2 unavailable (errno=%s); falling back to stepwise open", err)
            return None
        if resolve == _RESOLVE_BENEATH and err == errno.EXDEV:
            return None
        raise _map_open_error(err, root_fd, parts) from None


def _accept_backslash() -> bool:
    return bool(_ACCEPT_BACKSLASH or os.name == "nt")


def _has_drive_prefix(raw: str) -> bool:
    return len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha()


def split_rel(rel: str | os.PathLike[str], *, allow_root: bool = False) -> tuple[str, ...]:
    """Validate and split a relative subpath strictly beneath root."""
    raw = os.fspath(rel)
    if "\x00" in raw or (not _accept_backslash() and "\\" in raw) or not raw or raw.startswith("/"):
        raise BeneathPathError("path refused: empty, absolute, or invalid character")
    if _has_drive_prefix(raw):
        raise BeneathPathError("path refused: drive prefix not allowed")
    norm = raw.replace("\\", "/") if _accept_backslash() else raw
    trimmed = norm.rstrip("/") if len(norm) > 1 else norm
    if trimmed == ".":
        if allow_root:
            return ()
        raise BeneathPathError("path refused: '.' not allowed")
    segs = trimmed.split("/")
    if any(seg in ("", ".", "..") or _has_drive_prefix(seg) for seg in segs):
        raise BeneathPathError("path refused: unsafe segment")
    return tuple(segs)


def _tail_beneath_root(
    root_parts: tuple[str, ...], target_parts: tuple[str, ...], *,
    allow_root: bool, orig_parts: tuple[str, ...] | None = None,
) -> str | None:
    if len(target_parts) < len(root_parts) or target_parts[:len(root_parts)] != root_parts:
        return None
    if tail := (orig_parts or target_parts)[len(root_parts):]:
        return "/".join(split_rel("/".join(tail)))
    if allow_root:
        return "."
    raise BeneathPathError("path refused: target equals root")


def rel_from_path(root: str | os.PathLike[str], target: str | os.PathLike[str], *, allow_root: bool = False) -> str:
    """Compute relative path from *root* to *target* without resolving target symlinks."""
    raw_t = os.fspath(target)
    if "\x00" in raw_t or (not _accept_backslash() and "\\" in raw_t):
        raise BeneathPathError("path refused: invalid character")
    norm_t = raw_t.replace("\\", "/") if _accept_backslash() else raw_t
    if ".." in (segs := [s for s in norm_t.split("/") if s]) or "." in segs:
        raise BeneathPathError("path refused: dot segment in path")
    orig_parts = _split_pure_parts(raw_t)
    t_parts = _norm_parts(orig_parts)
    for candidate_root in (os.fspath(root), os.path.realpath(os.fspath(root))):
        matched = _tail_beneath_root(
            _norm_parts(_split_pure_parts(candidate_root)), t_parts, allow_root=allow_root, orig_parts=orig_parts,
        )
        if matched is not None:
            return matched
    real_root = _norm_cmp(_posix_realpath(root))
    stop = len(t_parts) + (1 if allow_root and not os.path.islink(raw_t) else 0)
    for idx in range(2, stop):
        if _norm_cmp(_posix_realpath(str(PurePath(*orig_parts[:idx])))) == real_root:
            return "." if idx == len(orig_parts) else "/".join(split_rel("/".join(orig_parts[idx:])))
    raise BeneathPathError("path refused: target outside root")
def _posix_realpath(path: str | os.PathLike[str]) -> str:
    return os.path.realpath(os.fspath(path), strict=False)
def _state_root_dir() -> Path:
    global _ORIG_PRODUCT_SECRETS
    from ..config import settings
    from . import sandbox

    _ORIG_PRODUCT_SECRETS = _ORIG_PRODUCT_SECRETS or sandbox.product_secret_paths
    if sandbox.product_secret_paths is _ORIG_PRODUCT_SECRETS:
        return settings.app_config_path().parent.parent
    return Path(sandbox.product_secret_paths()[0]).parent.parent


def _platform_anchors() -> tuple[Path, ...]:
    from ..config import settings
    from . import sandbox, tool_settings

    tr = sandbox.thread_workspace_root()
    tail = (Path(tr),) if tr else ()
    return (settings.studio_workspace(), tool_settings.user_packs_dir(), _state_root_dir(), *tail)


@contextmanager
def anchor_scope(anchor: str | os.PathLike[str] | None) -> Iterator[None]:
    """Bind an additional trusted workspace/platform anchor for nested ``beneath_io`` operations."""
    tok = _ACTIVE_ANCHOR.set((anchor, *_ACTIVE_ANCHOR.get())) if anchor is not None else None
    try:
        yield
    finally:
        if tok is not None:
            _ACTIVE_ANCHOR.reset(tok)


def call_with_anchor(anchor: str | os.PathLike[str] | None,
                     fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run *fn* inside :func:`anchor_scope` for executor and background thread handoffs."""
    with anchor_scope(anchor):
        return fn(*args, **kwargs)


def pick_anchor(primary: Any, fallback: Any = None) -> Any:
    """Prefer a symlinked workspace anchor over an alias-identical resolved path."""
    if primary and fallback and _posix_realpath(primary) == _posix_realpath(fallback):
        return fallback if os.path.abspath(os.fspath(fallback)) != _posix_realpath(fallback) else primary
    return primary or fallback


def _best_anchor_match(abs_target: str, cands: tuple[Path, ...]) -> tuple[str, tuple[str, ...]] | None:
    t_parts = PurePath(abs_target).parts
    best: tuple[int, str, tuple[str, ...]] | None = None
    for cand in cands:
        abs_a, real_a = os.path.abspath(os.fspath(cand)), _posix_realpath(cand)
        if (rel := _anchor_rel_parts(abs_a, real_a, abs_target)) is None:
            continue
        depth = len(t_parts) - len(rel)
        if best is None or depth > best[0]:
            best = (depth, real_a, rel)
    return (best[1], best[2]) if best is not None else None


def _best_host_anchor(abs_target: str, workspace_root: Any = None,
                      plat_cands: tuple[Any, ...] | None = None) -> tuple[str, tuple[str, ...]] | None:
    scoped = tuple(Path(str(c)) for c in (workspace_root, *_ACTIVE_ANCHOR.get()) if c and os.path.isabs(str(c)))
    if scoped and (match := _best_anchor_match(abs_target, scoped)) is not None:
        return match
    plat = _platform_anchors() if plat_cands is None else tuple(
        Path(str(c)) for c in plat_cands if c and os.path.isabs(str(c)))
    return _best_anchor_match(abs_target, plat) if plat else None


def _has_platform_anchor(path: str | os.PathLike[str]) -> bool:
    return _best_host_anchor(os.path.abspath(os.fspath(path))) is not None


def strip_link_ancestors(root: Path, is_link_fn: Callable[[str | os.PathLike[str]], bool]) -> Path:
    """Truncate *root* downward before its first symlink component past any trusted anchor."""
    if (match := _best_host_anchor(os.path.abspath(os.fspath(root)))) is not None:
        cur, parts = Path(match[0]), match[1]
    else:
        anc = root.anchor or "/"
        cur, parts = Path(anc), PurePath(root).parts[len(PurePath(anc).parts):]
    for part in parts:
        if is_link_fn(nxt := cur / part):
            return cur
        cur = nxt
    return cur


def _norm_cmp(val: str) -> str:
    return os.path.normcase(val) if _accept_backslash() else val


def _norm_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(p.lower() for p in parts) if _accept_backslash() else parts


def _split_pure_parts(raw: str) -> tuple[str, ...]:
    return PureWindowsPath(raw).parts if _accept_backslash() else PurePath(raw).parts


def _anchor_rel_parts(abs_anchor: str, real_anchor: str, abs_target: str) -> tuple[str, ...] | None:
    raw_parts = PurePath(abs_target).parts
    t_parts = _norm_parts(raw_parts)
    for base in (abs_anchor, real_anchor):
        b_parts = _norm_parts(PurePath(base).parts)
        if len(t_parts) >= len(b_parts) and t_parts[:len(b_parts)] == b_parts:
            return raw_parts[len(b_parts):]
    return None


def _open_anchor_fd(real_anchor: str, *, create: bool, mode: int) -> int:
    if not _fd_helpers.use_dir_fd():
        return _beneath_win.open_anchor_fd(real_anchor, create=create, mode=mode)
    if create and not os.path.lexists(real_anchor):
        os.makedirs(real_anchor, mode=mode, exist_ok=True)
    try:
        return os.open(real_anchor, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise BeneathPathError("root refused: symlink or non-directory") from exc
        raise


def _resolve_anchor(
    raw: str, anchor: str | os.PathLike[str] | int | None, *, create: bool = False, mode: int = 0o755,
) -> tuple[int, tuple[str, ...], bool]:
    if "\x00" in raw or ".." in PurePath(raw).parts:
        raise BeneathPathError("root refused: unsafe root path")
    if isinstance(anchor, int):
        return anchor, split_rel(raw, allow_root=True), False
    abs_target = os.path.abspath(raw)
    if anchor is not None:
        if (match := _best_anchor_match(abs_target, (Path(anchor),))) is None:
            raise BeneathPathError("root refused: outside trusted anchor")
        return _open_anchor_fd(match[0], create=create, mode=mode), match[1], True
    if (match := _best_host_anchor(abs_target)) is not None:
        return _open_anchor_fd(match[0], create=create, mode=mode), match[1], True
    fs_root = PurePath(abs_target).anchor or "/"
    tail = PurePath(abs_target).parts[len(PurePath(fs_root).parts):]
    return _open_anchor_fd(_posix_realpath(fs_root), create=False, mode=mode), tail, True


def _open_root_fd(root: str | os.PathLike[str] | int,
                  *, anchor: str | os.PathLike[str] | int | None = None) -> tuple[int, bool]:
    if isinstance(root, int):
        return root, False
    afd, parts, owned = _resolve_anchor(os.fspath(root), anchor)
    if not parts:
        return afd, owned
    try:
        fd = _openat2_fd(afd, parts, os.O_RDONLY | _O_DIRECTORY, 0)
        if fd is None:
            fd = _open_stepwise(afd, parts, os.O_RDONLY | _O_DIRECTORY, 0, is_dir=True)
    except OSError as exc:
        if exc.errno in _ELOOP_ERRNOS or exc.errno == errno.ENOTDIR:
            raise BeneathPathError("root refused: symlink or non-directory") from exc
        raise
    finally:
        if owned:
            os.close(afd)
    return fd, True


@contextmanager
def open_root(root: str | os.PathLike[str] | int,
              *, anchor: str | os.PathLike[str] | int | None = None) -> Iterator[int]:
    """Open or borrow a root directory descriptor strictly beneath a trusted anchor."""
    fd, owned = _open_root_fd(root, anchor=anchor)
    try:
        yield fd
    finally:
        if owned:
            os.close(fd)


def _open_stepwise(
    root_fd: int, parts: tuple[str, ...], flags: int, mode: int, *, dir_mode: int = 0o755, is_dir: bool = False,
) -> int:
    if not _fd_helpers.use_dir_fd():
        return _beneath_win.open_stepwise(root_fd, parts, flags, mode, is_dir=is_dir)
    if not parts:
        return os.open(".", flags | _NOFOLLOW, mode, dir_fd=root_fd)
    cur = os.dup(root_fd)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur)
            os.close(cur)
            cur = nxt
        return os.open(parts[-1], flags | _NOFOLLOW, mode, dir_fd=cur)
    except OSError as exc:
        raise _map_open_error(exc.errno or 0, root_fd, parts) from exc
    finally:
        os.close(cur)


def _open_or_mkdir_child(cur: int, part: str, root_fd: int, parts: tuple[str, ...], dir_mode: int) -> int:
    try:
        return os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur)
    except FileNotFoundError:
        try:
            with suppress(FileExistsError):
                os.mkdir(part, dir_mode, dir_fd=cur)
            return os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur)
        except OSError as exc:
            raise _map_open_error(exc.errno or 0, root_fd, parts) from exc
    except OSError as exc:
        raise _map_open_error(exc.errno or 0, root_fd, parts) from exc


def _ensure_dir_parts(root_fd: int, parts: tuple[str, ...], dir_mode: int = 0o755) -> int:
    if not _fd_helpers.use_dir_fd():
        return _beneath_win.ensure_dir_parts(root_fd, parts, dir_mode)
    cur = os.dup(root_fd)
    try:
        for part in parts:
            nxt = _open_or_mkdir_child(cur, part, root_fd, parts, dir_mode)
            os.close(cur)
            cur = nxt
        return cur
    except BaseException:
        os.close(cur)
        raise


def ensure_root_dir(path: str | os.PathLike[str], *, mode: int = 0o755,
                    anchor: str | os.PathLike[str] | int | None = None) -> Path:
    """Ensure *path* exists without following symlinks at any segment below the trusted anchor."""
    raw = os.fspath(path)
    afd, parts, owned = _resolve_anchor(raw, anchor, create=True, mode=mode)
    try:
        if parts:
            os.close(_ensure_dir_parts(afd, parts, dir_mode=mode))
        return Path(raw)
    finally:
        if owned:
            os.close(afd)


def open_file(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], flags: int,
              mode: int = 0o600, *, mkdir_parents: bool = False, dir_mode: int = 0o755) -> int:
    """Open file *rel* beneath *root* enforcing O_NOFOLLOW at every segment."""
    parts = split_rel(rel)
    with open_root(root) as rfd:
        if mkdir_parents and len(parts) > 1:
            os.close(_ensure_dir_parts(rfd, parts[:-1], dir_mode=dir_mode))
        fd = _openat2_fd(rfd, parts, flags, mode)
        return fd if fd is not None else _open_stepwise(rfd, parts, flags, mode, dir_mode=dir_mode)


def open_read(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> int:
    """Open *rel* read-only strictly beneath *root*."""
    return open_file(root, rel, os.O_RDONLY)


def _step_beneath_segment(stack: list[int], queue: deque[str], part: str, root_fd: int,
                        root_real: str, hops: int) -> tuple[int, tuple[int, str] | None]:
    return _beneath_posix.step_beneath_segment(stack, queue, part, root_fd, root_real, hops)


def _beneath_op(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *, open_flags: int | None) -> Any:
    parts = split_rel(rel, allow_root=open_flags is None)
    with open_root(root) as rfd:
        if not _fd_helpers.use_dir_fd():
            return _beneath_win.beneath_op(rfd, parts, open_flags=open_flags)
        if not parts:
            return os.fstat(rfd)
        at_flags = _O_PATH if open_flags is None else open_flags
        if (at_flags or open_flags is not None) and (
            fd := _openat2_fd(rfd, parts, at_flags, 0, resolve=_RESOLVE_BENEATH, nofollow=False)
        ) is not None:
            if open_flags is not None:
                return fd
            try:
                return os.fstat(fd)
            finally:
                os.close(fd)
        r_path = os.path.realpath(f"/proc/self/fd/{root}" if isinstance(root, int) else os.fspath(root))
        stack, queue, hops, leaf_pair = [os.dup(rfd)], deque(parts), 0, None
        try:
            while queue:
                hops, leaf_pair = _step_beneath_segment(stack, queue, queue.popleft(), rfd, r_path, hops)
            if leaf_pair is None:
                return os.fstat(stack[-1]) if open_flags is None else os.open(".", open_flags, dir_fd=stack[-1])
            dfd, leaf = leaf_pair
            return (os.stat(leaf, dir_fd=dfd, follow_symlinks=False)
                    if open_flags is None else os.open(leaf, open_flags | _NOFOLLOW, dir_fd=dfd))
        except OSError as exc:
            raise _map_open_error(exc.errno or 0, rfd, parts) from exc
        finally:
            while stack:
                os.close(stack.pop())


def open_read_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> int:
    """Open *rel* read-only beneath *root*, allowing resolved symlinks that stay within *root*."""
    return int(_beneath_op(root, rel, open_flags=os.O_RDONLY))


def stat_beneath(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> os.stat_result:
    """Stat *rel* beneath *root*, following symlinks only while they remain within *root*."""
    res = _beneath_op(root, rel, open_flags=None)
    assert isinstance(res, os.stat_result)
    return res


def open_write(
    root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *,
    mode: int = 0o600, mkdir_parents: bool = False, truncate: bool = True,
) -> int:
    """Open *rel* write-only beneath *root* refusing any symlink in path or leaf."""
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if truncate else 0)
    return open_file(root, rel, flags, mode, mkdir_parents=mkdir_parents)


def open_dir(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str] = ".", *, mkdir_parents: bool = False,
             mode: int = 0o755, anchor: str | os.PathLike[str] | int | None = None) -> int:
    """Open subdirectory *rel* beneath *root* with O_DIRECTORY | O_NOFOLLOW."""
    parts = split_rel(rel, allow_root=True)
    with open_root(root, anchor=anchor) as rfd:
        if mkdir_parents and parts:
            return _ensure_dir_parts(rfd, parts, dir_mode=mode)
        fd = _openat2_fd(rfd, parts, os.O_RDONLY | _O_DIRECTORY, 0)
        return fd if fd is not None else _open_stepwise(rfd, parts, os.O_RDONLY | _O_DIRECTORY, 0, is_dir=True)


def mkdir_p(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *, mode: int = 0o755,
            anchor: str | os.PathLike[str] | int | None = None) -> None:
    """Create directory *rel* beneath *root* without following symlinks at any level."""
    if parts := split_rel(rel, allow_root=True):
        with open_root(root, anchor=anchor) as rfd:
            os.close(_ensure_dir_parts(rfd, parts, dir_mode=mode))


def read_bytes(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> bytes:
    """Read entire file *rel* beneath *root*."""
    with os.fdopen(open_read(root, rel), "rb") as fh:
        return fh.read()


def read_text(
    root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *, encoding: str = "utf-8", errors: str = "strict",
) -> str:
    """Read text file *rel* beneath *root*."""
    return read_bytes(root, rel).decode(encoding, errors=errors)


def _assert_not_symlink_leaf(parent_fd: int, leaf: str) -> None:
    with suppress(FileNotFoundError):
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
        if stat.S_ISLNK(st.st_mode):
            raise BeneathPathError("target refused: destination is a symlink")
        if stat.S_ISDIR(st.st_mode):
            raise BeneathPathError("target refused: destination is a directory")


def _atomic_replace_child(
    root: str | os.PathLike[str] | int, rel: str | os.PathLike[str],
    mode: int, mkdir_parents: bool, write_fn: Callable[[int], None],
) -> None:
    parts = split_rel(rel)
    parent_fd = open_dir(root, "/".join(parts[:-1]) if len(parts) > 1 else ".", mkdir_parents=mkdir_parents)
    leaf = parts[-1]
    tmp_name = f".{leaf}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        if not _fd_helpers.use_dir_fd():
            _beneath_win.atomic_replace_child(parent_fd, leaf, mode, write_fn, _OS_REPLACE, tmp_name)
            return
        _assert_not_symlink_leaf(parent_fd, leaf)
        fd = os.open(tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, mode, dir_fd=parent_fd)
        try:
            write_fn(fd)
        finally:
            os.close(fd)
        _assert_not_symlink_leaf(parent_fd, leaf)
        _OS_REPLACE(tmp_name, leaf, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
    except BaseException:
        with suppress(OSError):
            if _fd_helpers.use_dir_fd():
                os.unlink(tmp_name, dir_fd=parent_fd)
        raise
    finally:
        os.close(parent_fd)


def write_bytes_atomic(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], data: bytes, *,
                       mode: int = 0o600, mkdir_parents: bool = True, sync: bool = False) -> None:
    """Atomically write *data* to *rel* beneath *root*, refusing symlink targets."""
    def _write(fd: int) -> None:
        view, written = memoryview(data), 0
        while written < len(view):
            written += os.write(fd, view[written:])
        if sync:
            os.fsync(fd)

    _atomic_replace_child(root, rel, mode, mkdir_parents, _write)


def write_text_atomic(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], text: str, *,
                      mode: int = 0o600, mkdir_parents: bool = True, sync: bool = False) -> None:
    """Atomically write UTF-8 *text* to *rel* beneath *root*."""
    write_bytes_atomic(root, rel, text.encode("utf-8"), mode=mode, mkdir_parents=mkdir_parents, sync=sync)


def write_json_atomic(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], payload: Any, *,
                      indent: int = 2, mode: int = 0o600, mkdir_parents: bool = True) -> None:
    """Atomically write JSON *payload* to *rel* beneath *root*."""
    write_text_atomic(root, rel, json.dumps(payload, indent=indent, ensure_ascii=True, default=str) + "\n",
                      mode=mode, mkdir_parents=mkdir_parents, sync=True)


def write_final_records(output_dir: str | os.PathLike[str], execution: dict[str, Any] | None,
                        status_doc: dict[str, Any]) -> None:
    """Write ``.run/execution.json``, optional ``facts.json``, and ``status.json`` beneath *output_dir*."""
    with suppress(FileNotFoundError), open_root(output_dir) as root_fd:
        if execution is not None:
            write_json_atomic(root_fd, ".run/execution.json", execution, mode=0o600, mkdir_parents=True)
            if execution.get("facts"):
                write_json_atomic(root_fd, ".run/facts.json", execution["facts"], mode=0o600, mkdir_parents=True)
        write_json_atomic(root_fd, ".run/status.json", {**status_doc, "updated_at": datetime.now(UTC).isoformat()},
                          mode=0o600, mkdir_parents=True)


def copy_into_beneath(src: str | os.PathLike[str], root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *,
                      follow_src: bool = True, mode: int | None = 0o644, preserve_stat: bool = False) -> None:
    """Copy file *src* into *rel* beneath *root* without following symlinks in *root*."""
    if not follow_src and not _fd_helpers.use_dir_fd() and path_bounds.is_link_or_junction(src):
        raise BeneathPathError("source refused: symlink")
    try:
        src_fd = os.open(os.fspath(src), os.O_RDONLY | getattr(os, "O_BINARY", 0) | (0 if follow_src else _NOFOLLOW))
    except OSError as exc:
        if not follow_src and exc.errno in _ELOOP_ERRNOS:
            raise BeneathPathError("source refused: symlink") from exc
        raise
    try:
        src_st = os.fstat(src_fd)
        if not stat.S_ISREG(src_st.st_mode):
            raise BeneathPathError("source refused: not a regular file")
        eff_mode = (stat.S_IMODE(src_st.st_mode) | stat.S_IWUSR) if mode is None else mode

        def _copy(dst_fd: int) -> None:
            with os.fdopen(src_fd, "rb", closefd=False) as fin, os.fdopen(dst_fd, "wb", closefd=False) as fout:
                shutil.copyfileobj(fin, fout, 1024 * 1024)
            if preserve_stat and os.utime in os.supports_fd:
                os.utime(dst_fd, ns=(src_st.st_atime_ns, src_st.st_mtime_ns))

        _atomic_replace_child(root, rel, eff_mode, True, _copy)
    finally:
        os.close(src_fd)


def _snapshot_entry(entry: os.DirEntry[str], base_dir: str | None) -> BeneathDirEntry | None:
    return _beneath_posix.snapshot_entry(entry, base_dir)


def scandir_fd(dfd: int) -> Any:
    """Return an ``os.scandir`` context manager over directory handle *dfd*."""
    return os.scandir(dfd) if _fd_helpers.use_dir_fd() else _beneath_win.scandir_fd(dfd)


def fstat_fd(fd: int) -> os.stat_result:
    """Stat open file/directory handle *fd* cleanly across platforms."""
    return os.fstat(fd) if _fd_helpers.use_dir_fd() else _beneath_win.fstat_fd(fd)


def mkdir_child(parent_fd: int, name: str, mode: int = 0o755) -> None:
    """Create direct subdirectory *name* under held *parent_fd*."""
    if _fd_helpers.use_dir_fd():
        os.mkdir(name, mode, dir_fd=parent_fd)
    else:
        _beneath_win.mkdir_child(parent_fd, name, mode)


def rmdir_child(parent_fd: int, name: str, *, repair_dir_perm: bool = False) -> None:
    """Remove empty subdirectory *name* under held *parent_fd*."""
    if not _fd_helpers.use_dir_fd():
        _beneath_win.rmdir_child(parent_fd, name, repair_dir_perm=repair_dir_perm)
        return
    try:
        os.rmdir(name, dir_fd=parent_fd)
    except PermissionError:
        if not repair_dir_perm:
            raise
        os.fchmod(parent_fd, stat.S_IMODE(os.fstat(parent_fd).st_mode) | stat.S_IWUSR | stat.S_IXUSR)
        os.rmdir(name, dir_fd=parent_fd)


def rename_child(src_parent_fd: int, src_name: str, dst_parent_fd: int, dst_name: str) -> None:
    """Rename direct child *src_name* under *src_parent_fd* to *dst_name* under *dst_parent_fd*."""
    if _fd_helpers.use_dir_fd():
        os.rename(src_name, dst_name, src_dir_fd=src_parent_fd, dst_dir_fd=dst_parent_fd)
    else:
        _beneath_win.rename_child(src_parent_fd, src_name, dst_parent_fd, dst_name)


def listdir(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str] = ".") -> list[BeneathDirEntry]:
    """Return directory entry snapshots for *rel* beneath *root* via fd-based scandir."""
    base_dir: str | None = None
    if not isinstance(root, int):
        parts = split_rel(rel, allow_root=True)
        base_dir = os.fspath(root) if not parts else os.path.join(os.fspath(root), *parts)
    fd = open_dir(root, rel)
    try:
        with scandir_fd(fd) as it:
            return [s for entry in it if (s := _snapshot_entry(entry, base_dir)) is not None]
    finally:
        os.close(fd)


def stat_entry(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *,
               follow: bool = False) -> os.stat_result:
    """Stat *rel* beneath *root* using an open parent directory descriptor."""
    parts = split_rel(rel, allow_root=True)
    owned = not (isinstance(root, int) and len(parts) <= 1)
    pfd = open_dir(root, "/".join(parts[:-1]) if len(parts) > 1 else ".") if owned else int(root)
    try:
        if not _fd_helpers.use_dir_fd():
            return _beneath_win.stat_entry(pfd, parts[-1] if parts else None, follow=follow)
        return os.fstat(pfd) if not parts else os.stat(parts[-1], dir_fd=pfd, follow_symlinks=follow)
    finally:
        if owned:
            os.close(pfd)


def readlink_entry(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str]) -> str:
    """Read symlink target of *rel* beneath *root* without following symlinks."""
    parts = split_rel(rel)
    pfd = open_dir(root, "/".join(parts[:-1]) if len(parts) > 1 else ".")
    try:
        if not _fd_helpers.use_dir_fd():
            return _beneath_win.readlink_entry(pfd, parts[-1])
        if not stat.S_ISLNK(os.stat(parts[-1], dir_fd=pfd, follow_symlinks=False).st_mode):
            raise BeneathPathError("target refused: not a symlink")
        return os.readlink(parts[-1], dir_fd=pfd)
    finally:
        os.close(pfd)


def drop_entry(root: str | os.PathLike[str] | int, rel: str | os.PathLike[str], *,
               repair_dir_perm: bool = False) -> None:
    """Unlink file or symlink *rel* beneath *root* using parent dir_fd."""
    parts = split_rel(rel)
    pfd = open_dir(root, "/".join(parts[:-1]) if len(parts) > 1 else ".")
    try:
        drop_child(pfd, parts[-1], repair_dir_perm=repair_dir_perm)
    finally:
        os.close(pfd)


def drop_child(parent_fd: int, name: str, *, repair_dir_perm: bool = False) -> None:
    """Unlink child *name* directly under open *parent_fd*."""
    if not _fd_helpers.use_dir_fd():
        _beneath_win.drop_child(parent_fd, name, repair_dir_perm=repair_dir_perm)
        return
    try:
        os.unlink(name, dir_fd=parent_fd)
    except PermissionError:
        if not repair_dir_perm:
            raise
        st = os.fstat(parent_fd)
        getattr(os, "fchmod", lambda *_a: None)(parent_fd, stat.S_IMODE(st.st_mode) | stat.S_IWUSR | stat.S_IXUSR)
        os.unlink(name, dir_fd=parent_fd)


def _repair_dir_fd(parent_fd: int, name: str) -> bool:
    try:
        st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if not _O_PATH or stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            return False
        pfd = os.open(name, _O_PATH | _O_DIRECTORY | _NOFOLLOW, dir_fd=parent_fd)
    except OSError:
        return False
    try:
        os.chmod(f"/proc/self/fd/{pfd}", stat.S_IMODE(os.fstat(pfd).st_mode) | stat.S_IRUSR | stat.S_IXUSR)
        return True
    except OSError:
        return False
    finally:
        os.close(pfd)


def _open_child_dir_for_walk(parent_fd: int, name: str, *, repair_dir_perms: bool) -> int:
    if not _fd_helpers.use_dir_fd():
        return _beneath_win.open_child_dir_for_walk(parent_fd, name, repair_dir_perms=repair_dir_perms)
    try:
        fd = os.open(name, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=parent_fd)
    except PermissionError:
        if not repair_dir_perms or not _repair_dir_fd(parent_fd, name):
            raise
        return os.open(name, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=parent_fd)
    if repair_dir_perms:
        need = stat.S_IRUSR | stat.S_IXUSR
        if (mode := stat.S_IMODE(os.fstat(fd).st_mode)) & need != need:
            with suppress(OSError, AttributeError):
                os.fchmod(fd, mode | need)
    return fd


def _read_scandir_entries(dfd: int) -> list[os.DirEntry[str]]:
    with scandir_fd(dfd) as it:
        return list(it)


def has_link_entry(dfd: int, base_dir: Path) -> bool:
    """Return True if any direct entry in *dfd* is a symlink or Windows junction."""
    return any(_beneath_win.is_link_entry(base_dir, e.name) for e in _read_scandir_entries(dfd))


def walk_fd(
    root: str | os.PathLike[str] | int, *, skip_names: frozenset[str] = frozenset(),
    repair_dir_perms: bool = False, on_unreadable: Callable[[str, OSError], None] | None = None,
) -> Iterator[tuple[int, str, list[os.DirEntry[str]]]]:
    """Top-down fd-based walk beneath *root* without following symlinks."""
    with open_root(root) as rfd:
        stack: list[tuple[int, str]] = [(os.dup(rfd), ".")]
        while stack:
            dfd, rel = stack.pop()
            try:
                entries = _read_scandir_entries(dfd)
                yield dfd, rel, entries
                opts = (skip_names, repair_dir_perms, on_unreadable, _open_child_dir_for_walk)
                stack.extend(_beneath_posix.collect_walk_children(dfd, rel, entries, opts))
            finally:
                os.close(dfd)
