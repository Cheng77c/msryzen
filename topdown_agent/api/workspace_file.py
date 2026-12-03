"""Bounded text previews of files under a thread's registered roots."""
from __future__ import annotations

import asyncio
import errno
import ntpath
import os
import stat
import sys
from collections.abc import Collection
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from topdown_agent.api.deps import get_thread_store
from topdown_agent.path_bounds import (
    PathBoundsError,
    check_ident,
    check_path_text,
    contains_resolved,
    is_device_name,
    path_key,
    str_within,
)
from topdown_agent.workspace import WorkspaceError, WorkspaceNotSelectedError, WorkspacePathNotFoundError
from topdown_agent.workspace.paths import PathContext, PathResolutionError, classify_registered_read, path_context

router = APIRouter()

_MAX_PREVIEW_LINES = 500
_MAX_PREVIEW_BYTES = 256 * 1024  # 256 KB cap
_BINARY_SNIFF_BYTES = 8 * 1024


class _Refused(Exception):
    """A read that must not proceed: ``(status, message)``."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status, self.message = status, message


def _handle_path(fd: int) -> Path:
    """The real path of what the open handle ``fd`` is, from the kernel — not from any name.

    Linux ``/proc/self/fd/N``; macOS ``F_GETPATH``; Windows ``GetFinalPathNameByHandleW``
    (Windows and macOS are only exercised on those systems). Raises OSError when it cannot
    be had; the caller then refuses the read.
    """
    if sys.platform.startswith("linux"):
        text = os.readlink(f"/proc/self/fd/{fd}")
        if text.endswith(" (deleted)"):
            raise OSError(errno.ENOENT, "file was deleted while opening")
        return Path(text)
    if sys.platform == "darwin":                               # pragma: no cover - macOS only
        import fcntl
        raw = fcntl.fcntl(fd, 50, b"\0" * 1024)               # F_GETPATH
        return Path(raw.split(b"\0", 1)[0].decode())
    if os.name == "nt":                                        # pragma: no cover - Windows only
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFinalPathNameByHandleW.argtypes = [wintypes.HANDLE, wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD]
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
    raise OSError(errno.ENOSYS, "no way to get the path of an open handle here")


def _preview_identity(path: Path) -> Path:
    """A normal Windows disk name, not an authorization grant. Never resolve a handle name."""
    if os.name != "nt":
        return path
    text = str(path)
    if text[:8].upper() == "\\\\?\\UNC\\":
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
        if not (len(text) >= 3 and text[0].isascii() and text[0].isalpha() and text[1:3] == ":\\"):
            raise ValueError("not a Windows disk path")
    if text.startswith("\\\\.\\"):
        raise ValueError("device paths cannot be previewed")
    result = Path(text)
    if result.anchor and not result.is_absolute():
        raise ValueError("partially qualified paths cannot be previewed")
    if any(is_device_name(part.split(":", 1)[0].rstrip(" .")) for part in result.parts):
        raise ValueError("device names cannot be previewed")
    return result


def _preview_io_path(path: Path) -> Path:
    """Native IO spelling of a disk path; callers still authorize its resolved identity."""
    path = _preview_identity(path)
    if os.name != "nt":
        return path
    text = str(path)
    drive, tail = ntpath.splitdrive(text)
    if len(drive) == 2 and drive[0].isascii() and drive[0].isalpha() and drive[1] == ":" and tail.startswith("\\"):
        return Path("\\\\?\\" + text)
    if drive.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + text[2:])
    return path  # relative/drive-relative text is never promoted to a device namespace


def _preview_path(path: str | Path) -> Path:
    """Resolve links/junctions with native long-path IO; keep the normal display identity."""
    candidate = Path(path).expanduser()
    if os.name == "nt":
        candidate = _preview_io_path(candidate.absolute())
    return _preview_identity(candidate.resolve())


def _authorized(real: Path, root: str | None, dirs) -> bool:
    """``real`` is in the workspace ``root`` or under one of the data directories ``dirs``."""
    if os.name == "nt":
        try:
            real = _preview_identity(real)
            if root is not None:
                base = _preview_path(root)
                if (not str(real).startswith("\\\\") or str(base).startswith("\\\\")):
                    if str_within(path_key(base), path_key(real), windows=True):
                        return True
            return any(str_within(path_key(d), path_key(real), windows=True) for d in dirs)
        except (OSError, RuntimeError, ValueError):
            return False
    if root is not None:
        if contains_resolved(root, real):
            return True
    return any(str_within(str(d), str(real)) for d in dirs)


def _open_authorized(path: str, root: str | None, dirs):
    """Open ``path`` and authorize the file that was ACTUALLY opened.

    The name is resolved first only to pick what to open and to refuse the obvious case
    early. The decision that counts is made on the open handle: its real path (after any
    link swapped in since) must be in the workspace or under a data directory of the thread.
    The last component is opened without following a link where the platform can. A handle
    whose path cannot be read is refused. Returns ``(real path, binary file object, fstat)``.
    """
    try:
        target = _preview_path(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _Refused(400, f"path is not usable: {getattr(exc, 'strerror', None) or type(exc).__name__}") from exc
    checked_dirs = frozenset(dirs)
    if root is not None:
        try:
            checked_dirs |= {_preview_path(root)}
        except (OSError, RuntimeError, ValueError):
            pass  # a bad root still grants nothing; a data directory can still cover the file
    if not _authorized(target, root, dirs):
        raise _Refused(403, "path is outside this thread's workspace")
    return _open_checked(target, checked_dirs)


def _open_preview_fd(target: Path) -> int:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        return os.open(_preview_io_path(target), flags)
    except FileNotFoundError as exc:
        raise _Refused(404, "file does not exist on disk") from exc
    except OSError as exc:
        if os.name == "nt" and exc.errno == errno.EACCES:
            # Win32's CRT cannot open a directory as a file descriptor.
            try:
                directory = stat.S_ISDIR(os.stat(_preview_io_path(target)).st_mode)
            except OSError:
                directory = False
            if directory:
                raise _Refused(404, "path is not a regular file") from exc
        if exc.errno == errno.ELOOP:
            raise _Refused(409, "file changed after the access check") from exc
        if exc.errno in (errno.ENAMETOOLONG, errno.EINVAL):
            raise _Refused(400, f"path is not usable: {exc.strerror or type(exc).__name__}") from exc
        if exc.errno in (errno.EISDIR, errno.ENOTDIR):
            raise _Refused(404, "path is not a regular file") from exc
        raise _Refused(500, exc.strerror or type(exc).__name__) from exc


def _open_checked(target: Path, roots: Collection[Path]):
    fd = _open_preview_fd(target)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise _Refused(404, "path is not a regular file")
        try:
            real = _preview_identity(_handle_path(fd))
        except (OSError, ValueError) as exc:
            raise _Refused(403, "cannot verify which file was opened") from exc
        if not _authorized(real, None, roots):
            raise _Refused(409, "file changed after the access check")
    except BaseException:
        os.close(fd)
        raise
    return real, os.fdopen(fd, "rb"), info


def _authorize_and_read(path: Path, lines: int, roots: Collection[Path]) -> tuple[Path | None, dict]:
    """One worker-thread step (blockbuster): authorize the opened file, then read it."""
    try:
        real, fh, info = _open_checked(path, roots)
    except _Refused as exc:
        return None, {"status": exc.status, "error": exc.message}
    try:
        with fh:
            data = fh.read(_MAX_PREVIEW_BYTES)
    except OSError as exc:
        return real, {"status": 500, "error": exc.strerror or type(exc).__name__}
    # 二进制判定：前 8KB 里有 NUL 就不给预览。
    if b"\x00" in data[:_BINARY_SNIFF_BYTES]:
        return real, {"status": 415, "error": "binary file — no preview available"}

    text = data.decode("utf-8", errors="replace")
    head = text.splitlines()[:lines]
    truncated = len(data) < info.st_size or len(text.splitlines()) > lines
    return real, {
        "status": 200,
        "bytes": info.st_size,
        "truncated": truncated,
        "text": "\n".join(head),
    }


async def _preview_target(path: str, thread_id: str) -> tuple[Path, PathContext]:
    store = get_thread_store()
    await store.initialize()
    ctx = await path_context(thread_id, store.database)
    try:
        raw = await asyncio.to_thread(lambda: str(_preview_identity(Path(path).expanduser())))
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathResolutionError("INVALID_ARGUMENT", "path is not usable") from exc
    return await classify_registered_read(raw, ctx), ctx


@router.get("/workspace-file")
async def workspace_file(
    thread_id: str, path: str, lines: int = 100,
) -> JSONResponse:
    """返回 ``path`` 的前 ``lines`` 行文本。

    200 ``{ok, path, bytes, truncated, text}``
    400 ``lines`` 越界，``thread_id`` 为空或不是合规标识符，``path`` 含空字节或超长
    403 the path is neither under the thread's workspace root nor under one of its data
        directories, or the real path of the opened handle cannot be read
    404 不存在 / 不是普通文件
    409 授权之后文件或其祖先被换了（按实际打开的那个文件重新授权未通过）
    415 二进制
    """
    if lines < 1 or lines > _MAX_PREVIEW_LINES:
        return JSONResponse(
            {"ok": False, "error": f"lines must be in [1, {_MAX_PREVIEW_LINES}]"},
            status_code=400,
        )

    if not thread_id.strip():
        return JSONResponse(
            {"ok": False, "error": "thread_id is required"},
            status_code=400,
        )
    try:
        check_ident(thread_id, "thread_id")
        check_path_text(path, "path")      # NUL / over-long would crash resolve() below
    except PathBoundsError as exc:
        return JSONResponse({"ok": False, "code": "BAD_IDENTIFIER", "error": str(exc)}, status_code=400)

    try:
        target, ctx = await _preview_target(path, thread_id)
    except WorkspaceNotSelectedError:
        return JSONResponse({"ok": False, "code": "WORKSPACE_NOT_SELECTED",
                             "error": "this conversation has no workspace"}, status_code=403)
    except WorkspacePathNotFoundError:
        return JSONResponse({"ok": False, "error": "file does not exist on disk"}, status_code=404)
    except PathResolutionError as exc:
        return JSONResponse({"ok": False, "code": "BAD_IDENTIFIER", "error": str(exc)}, status_code=400)
    except WorkspaceError:
        return JSONResponse({"ok": False, "error": "path is outside this thread's workspace"}, status_code=403)

    real, result = await asyncio.to_thread(_authorize_and_read, target, lines, ctx.roots.values())
    if result["status"] != 200:
        body = {"ok": False, "error": result["error"]}
        if result["status"] == 400:
            body["code"] = "BAD_IDENTIFIER"
        return JSONResponse(body, status_code=result["status"])
    return JSONResponse({
        "ok": True,
        "path": str(real),
        "bytes": result["bytes"],
        "truncated": result["truncated"],
        "text": result["text"],
    })
