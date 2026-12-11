"""Linux filesystem helpers for linking inputs, temporary directories, clones, and exclusive renames."""
from __future__ import annotations

import ctypes
import errno
import ntpath
import os
import shutil
import stat
import sys
import tempfile
from functools import lru_cache
from typing import Any


def _link_or_copy_windows(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> str:
    full = os.path.join(os.path.dirname(os.path.abspath(dst)), os.fspath(src))
    is_dir = os.path.isdir(full)
    try:
        os.symlink(src, dst, target_is_directory=is_dir)
        return "symlink"
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
    if os.path.lexists(dst):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(dst))
    if is_dir:
        shutil.copytree(full, dst)
        return "copy"
    try:
        os.link(full, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(full, dst)
        return "copy"


def link_or_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> str:
    """Create a symbolic link at ``dst`` pointing to ``src`` and return ``"symlink"``.

    A relative ``src`` resolves relative to ``dst``'s directory; ``dst`` must not exist.
    On Windows without developer-mode symlink privilege (1314), falls back to hardlink/copy.
    """
    if sys.platform == "win32" or os.name == "nt":
        return _link_or_copy_windows(src, dst)
    os.symlink(src, dst)
    return "symlink"


def mkdtemp(prefix: str = "tmp", dir: str | os.PathLike[str] | None = None) -> str:
    """Create a private temporary directory with mode ``0o700``."""
    return tempfile.mkdtemp(prefix=prefix, dir=dir)


_FICLONE = 0x40049409                 # linux/fs.h: _IOW(0x94, 9, int)


def clone_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> bool:
    """Make ``dst`` a copy-on-write clone of ``src`` via FICLONE; False when unsupported.

    Every failure (another volume, no support, a directory) returns False and leaves
    no ``dst`` behind; the caller then copies the bytes. ``dst`` must not exist. File
    attributes remain the caller's to copy (shutil.copystat).
    """
    created = []
    try:
        done = _clone_linux(src, dst, created)
    except Exception:                                  # noqa: BLE001 - "cannot clone" is any failure
        done = False
    if not done and created:
        try:
            os.unlink(dst)
        except FileNotFoundError:
            pass
    return done


def clone_fd(src_fd: int, dst_fd: int) -> bool:
    """Make ``dst_fd`` a copy-on-write clone of ``src_fd`` via FICLONE; False when unsupported."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import fcntl

        fcntl.ioctl(dst_fd, _FICLONE, src_fd)
        return True
    except Exception:  # noqa: BLE001 - "cannot clone" is any failure; caller copies bytes
        return False


def _clone_linux(src, dst, created=None) -> bool:
    import fcntl
    with open(src, "rb") as fi, open(dst, "xb") as fo:
        if created is not None:
            created.append(True)
        fcntl.ioctl(fo.fileno(), _FICLONE, fi.fileno())
    return True


class RenameNotSupported(OSError):
    """Safe exclusive rename is unavailable; no fallback name was created."""

    def __init__(self, src, dst, code, reason):
        super().__init__(code,
                         f"exclusive rename refused: {reason}; "
                         f"当前文件系统不支持安全改名，请手动移走：{os.fspath(src)}；"
                         f"预期目标：{os.fspath(dst)}",
                         os.fspath(src))


def _inside(root, path) -> bool:
    from topdown_agent.path_bounds import is_within
    return is_within(root, os.path.dirname(os.path.abspath(path)))


def _rename_noreplace_windows(
    src: str | os.PathLike[str], dst: str | os.PathLike[str], *, src_dir_fd=None, dst_dir_fd=None,
) -> None:
    from ctypes import wintypes

    if src_dir_fd is not None or dst_dir_fd is not None:
        raise RenameNotSupported(src, dst, errno.ENOSYS, "dir_fd rename is unavailable on Windows")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    move_file_w = kernel.MoveFileW
    move_file_w.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    move_file_w.restype = wintypes.BOOL
    if not move_file_w(os.fspath(src), os.fspath(dst)):
        err = ctypes.get_last_error()
        if err in (183, 80):
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(dst))
        if err == 2:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), os.fspath(src))
        raise ctypes.WinError(err)


def rename_noreplace(src, dst, *, managed_root=None, src_dir_fd=None, dst_dir_fd=None) -> None:
    """Move a directory entry without replacing an existing destination.

    Uses ``renameat2(RENAME_NOREPLACE)``; an unsupported kernel/filesystem
    falls back to link + unlink for files and refuses directories.
    Refusal includes the source for manual recovery; callers propagate it as
    OSError and retain the original item. Optional directory descriptors keep
    file publication on already opened parents when those parents have been
    renamed.

    With ``managed_root`` (the product's own output directory) and a ``dst``
    inside it, a directory on a filesystem without RENAME_NOREPLACE is renamed
    after an lstat shows ``dst`` absent; one node never runs concurrently, so
    that window is accepted. Anywhere else the refusal stands.
    """
    if sys.platform == "win32" or os.name == "nt":
        _rename_noreplace_windows(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RenameNotSupported(src, dst, errno.ENOSYS, "renameat2 is unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(src_dir_fd if src_dir_fd is not None else -100, os.fsencode(src),
              dst_dir_fd if dst_dir_fd is not None else -100, os.fsencode(dst), 1) != 0:
        code = ctypes.get_errno()
        if code not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise OSError(code, os.strerror(code), os.fspath(dst))
    else:
        return

    mode = os.stat(src, dir_fd=src_dir_fd, follow_symlinks=False).st_mode
    if stat.S_ISLNK(mode):
        # Hard links to symlinks lose their content on some NAS (EIO on readlink): recreate it.
        os.symlink(os.readlink(src, dir_fd=src_dir_fd), dst, dir_fd=dst_dir_fd)
        os.unlink(src, dir_fd=src_dir_fd)
        return
    if not stat.S_ISDIR(mode):
        try:
            os.link(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=False)
        except FileExistsError:
            raise
        except OSError as exc:
            raise RenameNotSupported(src, dst, exc.errno,
                                     "hard links unavailable; "
                                     "requires hard links or RENAME_NOREPLACE") from exc
        os.unlink(src, dir_fd=src_dir_fd)
        return

    if managed_root is not None and src_dir_fd is None and dst_dir_fd is None and _inside(managed_root, dst):
        try:
            os.lstat(dst)
        except FileNotFoundError:
            os.rename(src, dst)
            return
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), os.fspath(dst))
    raise RenameNotSupported(src, dst, code,
                             "directories require atomic RENAME_NOREPLACE")


_WIN_EPOCH_100NS = 116_444_736_000_000_000
_FILE_BASIC_INFO_CLASS = 0
_FILE_READ_ATTRIBUTES = 0x80
_FILE_SHARE_ALL = 0x7
_OPEN_EXISTING = 3
_BACKUP_AND_REPARSE = 0x02200000
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


class _FileBasicInfo(ctypes.Structure):
    _fields_ = [
        ("CreationTime", ctypes.c_int64),
        ("LastAccessTime", ctypes.c_int64),
        ("LastWriteTime", ctypes.c_int64),
        ("ChangeTime", ctypes.c_int64),
        ("FileAttributes", ctypes.c_uint32),
    ]


def win_extended_path(raw: str) -> str:
    if len(raw) < 248 or raw.startswith(("\\\\?\\", "\\\\.\\")):
        return raw
    norm = ntpath.normpath(raw)
    if norm.startswith("\\\\"):
        return "\\\\?\\UNC\\" + norm[2:]
    if len(norm) >= 3 and norm[1] == ":" and norm[2] == "\\":
        return "\\\\?\\" + norm
    return raw


@lru_cache(maxsize=1)
def _win_kernel32() -> Any:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.GetFileInformationByHandleEx.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32,
    ]
    k32.GetFileInformationByHandleEx.restype = ctypes.c_int
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int
    return k32


def _win_change_time_ns(path: str | os.PathLike[str], *, kernel: Any = None) -> int | None:
    k32 = _win_kernel32() if kernel is None else kernel
    raw = win_extended_path(os.fspath(path))
    handle = k32.CreateFileW(
        raw, _FILE_READ_ATTRIBUTES, _FILE_SHARE_ALL, None, _OPEN_EXISTING, _BACKUP_AND_REPARSE, None,
    )
    if handle is None or handle == _INVALID_HANDLE_VALUE:
        return None
    info = _FileBasicInfo()
    try:
        ok = k32.GetFileInformationByHandleEx(
            handle, _FILE_BASIC_INFO_CLASS, ctypes.byref(info), ctypes.sizeof(info),
        )
    finally:
        k32.CloseHandle(handle)
    if not ok or info.ChangeTime <= 0:
        return None
    return (int(info.ChangeTime) - _WIN_EPOCH_100NS) * 100


def lstat_change_time_ns(path: str | os.PathLike[str], st: os.stat_result) -> int:
    """Return inode/metadata change timestamp in nanoseconds without following leaf links."""
    if sys.platform != "win32" and os.name != "nt":
        return st.st_ctime_ns
    changed = _win_change_time_ns(path)
    return st.st_ctime_ns if changed is None else changed
