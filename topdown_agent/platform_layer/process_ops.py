"""Cross-platform process-group, PTY, resource-limit, and liveness primitives."""
from __future__ import annotations

import asyncio
import os
import signal
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from . import IS_WINDOWS
from . import fd as fd_helpers

_ERROR_ACCESS_DENIED = 5
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_KERNEL32_CACHE: tuple[Any, Any] | None = None


def supports_pty() -> bool:
    """Return True when POSIX pseudo-terminals are supported on this platform."""
    return not IS_WINDOWS


def supports_rlimits() -> bool:
    """Return True when POSIX ``resource.setrlimit`` quotas are supported."""
    return not IS_WINDOWS


def new_session_kwargs() -> dict[str, Any]:
    """Return subprocess kwargs to isolate a child into its own session when supported."""
    return {} if IS_WINDOWS else {"start_new_session": True}


def subprocess_spawn_kwargs(preexec: Any) -> dict[str, Any]:
    """Return POSIX session/preexec kwargs omitted cleanly on Windows."""
    if IS_WINDOWS:
        return {}
    return {**new_session_kwargs(), "preexec_fn": preexec}


def rlimit_exit_reason(code: int) -> str | None:
    """Map POSIX RLIMIT signals (-SIGXCPU/-SIGXFSZ) to limit strings safely across OSes."""
    sig_cpu = getattr(signal, "SIGXCPU", None)
    if sig_cpu is not None and code == -sig_cpu:
        return "limit:CPU"
    sig_fsize = getattr(signal, "SIGXFSZ", None)
    if sig_fsize is not None and code == -sig_fsize:
        return "limit:FSIZE"
    return None


def kill_process_tree_windows(pid: int, *, force: bool = False, wait_timeout: float = 0.0) -> None:
    """Terminate or kill a Windows process and its descendants bottom-up."""
    if pid <= 0:
        return
    import psutil

    with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
        root = psutil.Process(pid)
        targets = [*reversed(root.children(recursive=True)), root]
        for target in targets:
            with suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                target.kill() if force else target.terminate()
        if wait_timeout > 0:
            psutil.wait_procs(targets, timeout=wait_timeout)


def kill_child_sync(process: Any, *, wait_timeout: float = 3.0) -> None:
    """Kill a subprocess and, on Windows, its descendant tree (e.g. venv launcher children)."""
    if IS_WINDOWS and process.pid:
        kill_process_tree_windows(process.pid, force=True, wait_timeout=wait_timeout)
    with suppress(ProcessLookupError, OSError):
        process.kill()


async def kill_child_async(proc: Any, *, wait_timeout: float = 3.0) -> None:
    """Async counterpart of :func:`kill_child_sync` without blocking the event loop."""
    try:
        if IS_WINDOWS and proc.pid:
            await asyncio.to_thread(kill_process_tree_windows, proc.pid, force=True, wait_timeout=wait_timeout)
    finally:
        with suppress(ProcessLookupError, OSError):
            proc.kill()


def open_pty(
    *, rows: int | None = None, cols: int | None = None, raw_output: bool = False,
) -> tuple[int, int]:
    """Open a POSIX PTY pair, optionally configuring raw output and window size."""
    if not supports_pty():
        raise NotImplementedError("POSIX PTY is unavailable on Windows")
    import pty
    import termios

    master_fd, slave_fd = pty.openpty()
    try:
        if raw_output:
            with suppress(Exception):
                attrs = termios.tcgetattr(slave_fd)
                attrs[1] &= ~termios.OPOST
                attrs[3] &= ~(termios.ECHO | termios.ECHONL)
                termios.tcsetattr(slave_fd, termios.TCSANOW, attrs)
        if rows is not None and cols is not None:
            fd_helpers.set_pty_winsize(slave_fd, rows, cols)
    except BaseException:
        with suppress(OSError):
            os.close(master_fd)
        with suppress(OSError):
            os.close(slave_fd)
        raise
    return master_fd, slave_fd


def build_rlimit_applier(
    *,
    core: int,
    cpu_seconds: int | None = None,
    cpu_hard_grace: int = 0,
    fsize_bytes: int | None = None,
    nproc: int | None = None,
) -> Callable[[], None]:
    """Build a child pre-exec callable applying POSIX ``resource.setrlimit`` bounds."""
    if not supports_rlimits():
        raise NotImplementedError("POSIX setrlimit is unavailable on Windows")
    import resource

    def _apply() -> None:
        resource.setrlimit(resource.RLIMIT_CORE, (core, core))
        if cpu_seconds is not None:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + cpu_hard_grace))
        if fsize_bytes is not None:
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize_bytes, fsize_bytes))
        if nproc is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))

    return _apply


def _is_protected_pgid(pgid: int) -> bool:
    if pgid <= 1:
        return True
    protected = {os.getpgrp()}
    with suppress(OSError):
        protected.add(os.getsid(0))
    return pgid in protected


def process_group_id(pid: int) -> int | None:
    """Return the POSIX process-group ID for ``pid``, or None if unavailable."""
    if IS_WINDOWS or pid <= 0:
        return None
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def kill_process_group(pid: int, *, leader_only: bool = False) -> bool:
    """Send SIGKILL to ``pid``'s process group on POSIX; return False on Windows or error."""
    if IS_WINDOWS or pid <= 0:
        return False
    try:
        pgid = os.getpgid(pid)
        if _is_protected_pgid(pgid) or (leader_only and pgid != pid):
            return False
        os.killpg(pgid, signal.SIGKILL)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def terminate_process_group(pgid: int) -> bool:
    """Send SIGTERM to ``pgid`` on POSIX; return False on Windows or missing/denied process."""
    if IS_WINDOWS or _is_protected_pgid(pgid):
        return False
    try:
        os.killpg(pgid, signal.SIGTERM)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


def _windows_kernel32() -> Any:
    import ctypes
    from ctypes import wintypes

    global _KERNEL32_CACHE
    windll = ctypes.WinDLL
    if _KERNEL32_CACHE is not None and _KERNEL32_CACHE[0] is windll:
        return _KERNEL32_CACHE[1]
    kernel = windll("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    _KERNEL32_CACHE = (windll, kernel)
    return kernel


def _pid_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    if pid <= 0:
        return False
    kernel = _windows_kernel32()
    handle = kernel.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == _STILL_ACTIVE
    finally:
        kernel.CloseHandle(handle)


def pid_alive(pid: int) -> bool:
    """Return True if process ``pid`` is currently alive without reaping it."""
    if IS_WINDOWS:
        return _pid_alive_windows(pid)
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
