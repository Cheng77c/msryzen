"""Platform-specific file descriptor, PTY, and Windows handle helpers."""
from __future__ import annotations

import errno
import os
import stat
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, BinaryIO

from topdown_agent import platform_layer


def dup_fd_above(fd: int, min_fd: int, *, cloexec: bool = False) -> int:
    """Duplicate ``fd`` to the lowest available descriptor >= ``min_fd``."""
    import fcntl

    cmd = fcntl.F_DUPFD_CLOEXEC if cloexec else fcntl.F_DUPFD
    return fcntl.fcntl(fd, cmd, min_fd)


def set_pty_winsize(fd: int, rows: int, cols: int) -> None:
    """Set terminal window dimensions on a POSIX PTY slave descriptor."""
    import fcntl
    import termios

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))


def _fd_real_path_windows(fd: int) -> Path:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetFinalPathNameByHandleW.argtypes = [
        wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
    ]
    k32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
    buf = ctypes.create_unicode_buffer(32768)
    n = k32.GetFinalPathNameByHandleW(msvcrt.get_osfhandle(fd), buf, len(buf), 0)
    if n == 0 or n >= len(buf):
        raise ctypes.WinError(ctypes.get_last_error())
    text = buf.value
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return Path(text)


def fd_real_path(fd: int) -> Path:
    """Return the kernel-resolved real path of an open file descriptor."""
    if sys.platform.startswith("linux"):
        text = os.readlink(f"/proc/self/fd/{fd}")
        if text.endswith(" (deleted)"):
            raise OSError(errno.ENOENT, "file was deleted while opening")
        return Path(text)
    if sys.platform == "darwin":  # pragma: no cover - macOS only
        import fcntl

        raw = fcntl.fcntl(fd, 50, b"\0" * 1024)  # F_GETPATH
        return Path(raw.split(b"\0", 1)[0].decode())
    if os.name == "nt":  # pragma: no cover - Windows only
        return _fd_real_path_windows(fd)
    raise OSError(errno.ENOSYS, "no way to get the path of an open handle here")


def _open_shared_read_windows(path: str | os.PathLike[str]) -> int:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    create.restype = ctypes.c_void_p
    close = kernel.CloseHandle
    close.argtypes = [ctypes.c_void_p]
    close.restype = wintypes.BOOL
    # GENERIC_READ; SHARE_READ | SHARE_WRITE | SHARE_DELETE; OPEN_EXISTING.
    handle = create(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | getattr(os, "O_BINARY", 0x8000))
    except BaseException:
        close(handle)
        raise


def open_shared_read(
    path: str | os.PathLike[str], *, windows: bool | None = None, buffering: int = -1,
) -> BinaryIO:
    """Open ``path`` for reading; POSIX uses O_NOFOLLOW, Windows uses shared read/delete CreateFileW."""
    is_win = (os.name == "nt") if windows is None else windows
    if is_win:  # pragma: no cover - Windows only
        fd = _open_shared_read_windows(path)
    else:
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        fd = os.open(path, flags)
    try:
        return os.fdopen(fd, "rb", buffering=buffering)
    except BaseException:
        os.close(fd)
        raise


def windows_mark_delete(handle: int) -> None:
    """Mark an open Windows file handle for deletion on close."""
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    dispose = kernel.SetFileInformationByHandle
    dispose.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    dispose.restype = wintypes.BOOL
    delete = ctypes.c_ubyte(1)
    if not dispose(handle, 4, ctypes.byref(delete), ctypes.sizeof(delete)):
        raise ctypes.WinError(ctypes.get_last_error())


def windows_open_temp(path: Path) -> BinaryIO:
    """Open a uniquely named Windows temporary file with delete sharing and access."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    handle = create(str(path), 0x40000000 | 0x00010000, 0x7, None, 1, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY)
    except BaseException:
        try:
            windows_mark_delete(handle)
        finally:
            kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    try:
        return os.fdopen(fd, "wb")
    except BaseException:
        try:
            windows_mark_delete(msvcrt.get_osfhandle(fd))
        finally:
            os.close(fd)
        raise


def windows_discard_temp(target: BinaryIO) -> None:
    """Delete an opened Windows temporary object even if its parent was moved."""
    import msvcrt

    windows_mark_delete(msvcrt.get_osfhandle(target.fileno()))


def open_nofollow(path: str | os.PathLike[str], flags: int, mode: int = 0o666) -> int:
    """Open ``path`` without following a final symlink or Windows junction."""
    if hasattr(os, "O_NOFOLLOW"):
        return os.open(path, flags | os.O_NOFOLLOW, mode)
    from topdown_agent.path_bounds import is_link_or_junction

    if is_link_or_junction(path):
        raise OSError(errno.ELOOP, "Refusing to follow symlink", os.fspath(path))
    return os.open(path, flags, mode)


def sync_dir(path: str | os.PathLike[str]) -> None:
    """Fsync directory ``path`` on POSIX; no-op on Windows where dir fds are unsupported."""
    if platform_layer.IS_WINDOWS or os.name == "nt" or not hasattr(os, "O_DIRECTORY"):
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _probe_posix_dir_fd() -> bool:
    return os.name != "nt" and os.open in os.supports_dir_fd


_POSIX_DIR_FD = _probe_posix_dir_fd()


def _use_dir_fd() -> bool:
    return not platform_layer.IS_WINDOWS and os.name != "nt" and _POSIX_DIR_FD


def use_dir_fd() -> bool:
    """Return True when directory-descriptor ``dir_fd`` operations are natively supported."""
    return _use_dir_fd()


def _validate_win_dir_handle(k32: Any, handle: Any, raw: str, ctypes_mod: Any, wintypes_mod: Any) -> None:
    class _FileInfo(ctypes_mod.Structure):
        _fields_ = [
            ("dwFileAttributes", wintypes_mod.DWORD), ("ftCreationTime", wintypes_mod.FILETIME),
            ("ftLastAccessTime", wintypes_mod.FILETIME), ("ftLastWriteTime", wintypes_mod.FILETIME),
            ("dwVolumeSerialNumber", wintypes_mod.DWORD), ("nFileSizeHigh", wintypes_mod.DWORD),
            ("nFileSizeLow", wintypes_mod.DWORD), ("nNumberOfLinks", wintypes_mod.DWORD),
            ("nFileIndexHigh", wintypes_mod.DWORD), ("nFileIndexLow", wintypes_mod.DWORD),
        ]

    k32.GetFileInformationByHandle.argtypes = [wintypes_mod.HANDLE, ctypes_mod.POINTER(_FileInfo)]
    k32.GetFileInformationByHandle.restype = wintypes_mod.BOOL
    info = _FileInfo()
    if not k32.GetFileInformationByHandle(handle, ctypes_mod.byref(info)):
        err = ctypes_mod.get_last_error()
        k32.CloseHandle(handle)
        raise ctypes_mod.WinError(err)
    attrs = int(info.dwFileAttributes)
    if attrs & 0x400:
        k32.CloseHandle(handle)
        raise OSError(errno.ELOOP, "Refusing symlink or junction directory", raw)
    if not (attrs & 0x10):
        k32.CloseHandle(handle)
        raise OSError(errno.ENOTDIR, "Not a directory", raw)


def open_dir_handle_windows(path: str | os.PathLike[str]) -> int:
    """Open a Windows directory handle without following symlinks or junctions."""
    raw = os.fspath(path)
    if os.name != "nt" and "msvcrt" not in sys.modules:
        return os.open(raw, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    import ctypes
    import msvcrt
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
        wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    # FILE_READ_ATTRIBUTES (0x80), SHARE_ALL (0x7), OPEN_EXISTING (3), BACKUP_SEMANTICS | OPEN_REPARSE_POINT.
    handle = k32.CreateFileW(raw, 0x80, 0x7, None, 3, 0x02200000, None)
    if handle is None or handle == ctypes.c_void_p(-1).value:
        err = ctypes.get_last_error()
        if err in (2, 3):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)
        if err == 5:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), raw)
        raise ctypes.WinError(err)
    _validate_win_dir_handle(k32, handle, raw, ctypes, wintypes)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY)
    except BaseException:
        k32.CloseHandle(handle)
        raise


def safe_fchmod(fd: int, mode: int) -> None:
    """Apply ``os.fchmod`` when supported by the host OS."""
    if hasattr(os, "fchmod"):
        os.fchmod(fd, mode)


def _walk_nofollow_path(root: str | os.PathLike[str], parts: Sequence[str]) -> Path:
    from topdown_agent.path_bounds import is_link_or_junction, is_within

    real_root = Path(os.path.realpath(root))
    cur = real_root
    if is_link_or_junction(cur):
        raise OSError(errno.ELOOP, "Refusing symlink root", str(cur))
    for part in parts:
        cur = cur / part
        if is_link_or_junction(cur):
            raise OSError(errno.ELOOP, "Refusing symlink component", str(cur))
    if not is_within(real_root, cur):
        raise OSError(errno.EXDEV, "Path escapes root", str(cur))
    return cur


def _open_beneath_dir_fd(root: str | os.PathLike[str], dir_parts: Sequence[str]) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
    dfd = os.open(os.path.realpath(root), flags)
    try:
        for part in dir_parts:
            dfd, prev = os.open(part, flags, dir_fd=dfd), dfd
            os.close(prev)
        return dfd
    except BaseException:
        os.close(dfd)
        raise


def read_beneath_bytes(root: str | os.PathLike[str], parts: Sequence[str], *, max_bytes: int) -> bytes:
    """Read up to ``max_bytes`` from a regular file at ``parts`` under ``root`` without following symlinks."""
    if _use_dir_fd():
        dfd = _open_beneath_dir_fd(root, parts[:-1])
        try:
            fd = os.open(parts[-1], os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dfd)
        finally:
            os.close(dfd)
    else:
        target = _walk_nofollow_path(root, parts)
        fd = open_nofollow(target, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    with os.fdopen(fd, "rb") as fh:
        return fh.read(max_bytes) if stat.S_ISREG(os.fstat(fh.fileno()).st_mode) else b""


def _write_beneath_run_file_posix(
    root: str | os.PathLike[str], rel_parts: Sequence[str], data: bytes | dict[str, Any],
) -> None:
    from topdown_agent.common.atomic import atomic_write
    from topdown_agent.common.jsonio import dumps

    dfd = _open_beneath_dir_fd(root, rel_parts)
    try:
        if isinstance(data, dict):
            with atomic_write("result.json", mode=0o600, dst_dir_fd=dfd) as fh:
                fh.write(dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
            return
        append_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_APPEND
            | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
        )
        with os.fdopen(os.open("output.log", append_flags, 0o600, dir_fd=dfd), "ab") as fh:
            fh.write(data)
    finally:
        os.close(dfd)


def write_beneath_run_file(
    root: str | os.PathLike[str], rel_parts: Sequence[str], data: bytes | dict[str, Any],
) -> None:
    """Write ``result.json`` or append ``output.log`` safely beneath ``root``."""
    from topdown_agent.common.atomic import atomic_write
    from topdown_agent.common.jsonio import dumps

    if _use_dir_fd():
        _write_beneath_run_file_posix(root, rel_parts, data)
        return
    run_dir = _walk_nofollow_path(root, rel_parts)
    if isinstance(data, dict):
        with atomic_write(run_dir / "result.json", mode=0o600) as fh:
            fh.write(dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
        return
    fd = open_nofollow(
        run_dir / "output.log",
        os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0),
        0o600,
    )
    with os.fdopen(fd, "ab") as fh:
        fh.write(data)
