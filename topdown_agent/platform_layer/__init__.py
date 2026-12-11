"""What differs between the platforms the backend runs on (design §8, boundary ③).

Stage 1 of native Windows made the backend import and serve without opening
any way to run a program: every execution entry asked `execution_refusal()`
first and, on Windows, answered with `STAGE2_REFUSAL` instead of trying. Stage 2
replaces each refusal with the Job-object launcher (`platform_layer.proc`), one
entry at a time; the entries that still ask are the ones not moved yet.
"""
from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

IS_WINDOWS = sys.platform == "win32"
_LAUNCHER_PYTHON_ENV = "TOPDOWN_WINLAUNCH_PYTHON"
_VCRT_DIR_NAME = "vcrt"
_VCRT_MARKER = "vcruntime140.dll"
_LOG = logging.getLogger(__name__)

#: The one sentence every refused execution entry returns on Windows.
STAGE2_REFUSAL = "Windows 桌面版尚未开放此能力（阶段 2）"


def execution_refusal(capability: str) -> str | None:
    """None where `capability` may run; the refusal text where it may not.

    `capability` names the entry (``runner``, ``bash``, ``python_kernel``,
    ``hook``, ``mcp``) so a log line or a test can tell them apart; the text a
    user sees is the same for all of them.
    """
    if IS_WINDOWS:
        return f"{STAGE2_REFUSAL}：{capability}"
    return None


def foreign_absolute(path: str) -> bool:
    """A POSIX absolute path on a platform where it is not absolute.

    On Windows `/opt/tool/bin` is "the root of the current drive", which is
    never what a manifest written for Linux meant. Such a path names a program
    this platform does not have: the tool is unavailable here, not malformed.
    """
    return IS_WINDOWS and path.startswith("/") and not Path(path).is_absolute()


def windows_required_env() -> dict[str, str]:
    """What a child built from a clean environment needs to start on Windows.

    Without SYSTEMROOT a child cannot even initialise Winsock (desk-T8: every
    `langgraph dev` started from a hand-built env died with WinError 10106).
    Without PYTHONUTF8 a Python child reads files in the ANSI code page: on a
    Chinese Windows langgraph-api then fails to read its own openapi.json
    (`'gbk' codec can't decode byte 0x94`, measured by desk-N1).
    Empty on POSIX, so `{**windows_required_env(), ...}` is a no-op there.
    """
    if not IS_WINDOWS:
        return {}
    return {"SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "PYTHONUTF8": "1"}


def _norm_win_dir(path: str) -> str:
    return path.strip().rstrip("\\/").lower()


def _has_vcrt_dll(dir_path: str) -> bool:
    return bool(dir_path) and (Path(dir_path) / _VCRT_MARKER).is_file()


def _runtime_python_dirs(env: Mapping[str, str] | None, base_prefix: str | None) -> tuple[str, ...]:
    launcher = next(
        (v.strip() for k, v in (env or {}).items() if k.upper() == _LAUNCHER_PYTHON_ENV and v.strip()),
        "",
    )
    raw = [os.path.dirname(launcher)] if launcher else []
    raw.append(sys.base_prefix if base_prefix is None else base_prefix)
    out: list[str] = []
    seen: set[str] = set()
    for cand in raw:
        key = _norm_win_dir(cand)
        if key and key not in seen:
            seen.add(key)
            out.append(cand)
    return tuple(out)


def _vcrt_sibling(py_dir: str) -> str:
    clean = py_dir.rstrip("\\/")
    parent = os.path.dirname(clean)
    return os.path.join(parent, _VCRT_DIR_NAME) if parent and parent != clean else ""


def windows_runtime_dll_dirs(
    env: Mapping[str, str] | None = None,
    *,
    is_windows: bool | None = None,
    base_prefix: str | None = None,
) -> tuple[str, ...]:
    """Return bundled Windows VC++ runtime directories: dedicated ``<rt>\\vcrt`` first, else ``<rt>\\python``."""
    if not (IS_WINDOWS if is_windows is None else is_windows):
        return ()
    py_dirs = _runtime_python_dirs(env, base_prefix)
    vcrt_dirs = tuple(dict.fromkeys(v for d in py_dirs if _has_vcrt_dll(v := _vcrt_sibling(d))))
    if vcrt_dirs:
        return vcrt_dirs
    fallbacks: list[str] = []
    for py_dir in py_dirs:
        if _has_vcrt_dll(py_dir):
            _LOG.warning(
                "Bundled Windows VC++ runtime dir %s missing; falling back to %s",
                _vcrt_sibling(py_dir) or _VCRT_DIR_NAME,
                py_dir,
            )
            fallbacks.append(py_dir)
    return tuple(fallbacks)


def _insert_runtime_dirs(parts: list[str], added: list[str], py_keys: set[str]) -> list[str]:
    added_keys = {_norm_win_dir(d) for d in added}
    shadowed = py_keys - added_keys
    if shadowed:
        for idx, entry in enumerate(parts):
            if _norm_win_dir(entry) in shadowed:
                return [*parts[:idx], *added, *parts[idx:]]
    return [*parts, *added]


def with_windows_runtime_path(
    env: Mapping[str, str],
    *,
    is_windows: bool | None = None,
    base_prefix: str | None = None,
    pathsep: str | None = None,
) -> dict[str, str]:
    """Ensure bundled Windows VC++ runtime DLL directories are on ``PATH`` for tool child processes."""
    out = dict(env)
    if not (IS_WINDOWS if is_windows is None else is_windows):
        return out
    dirs = windows_runtime_dll_dirs(out, is_windows=True, base_prefix=base_prefix)
    if not dirs:
        return out
    sep = ";" if pathsep is None else pathsep
    path_key = next((k for k in out if k.upper() == "PATH"), "PATH")
    parts = [p for p in out.get(path_key, "").split(sep) if p]
    seen = {_norm_win_dir(p) for p in parts}
    added = [d for d in dirs if _norm_win_dir(d) not in seen]
    if added:
        py_keys = {_norm_win_dir(d) for d in _runtime_python_dirs(out, base_prefix)}
        out[path_key] = sep.join(_insert_runtime_dirs(parts, added, py_keys))
    return out


def _load_windows_token_api() -> tuple[Any, Any, Callable[[], int]]:
    """Load kernel32/advapi32 with explicit 64-bit Win32 ctypes signatures."""
    import ctypes

    handle_t = ctypes.c_void_p
    dword_t = ctypes.c_uint32
    bool_t = ctypes.c_int

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = handle_t
    kernel32.CloseHandle.argtypes = [handle_t]
    kernel32.CloseHandle.restype = bool_t

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.OpenProcessToken.argtypes = [handle_t, dword_t, ctypes.POINTER(handle_t)]
    advapi32.OpenProcessToken.restype = bool_t
    advapi32.GetTokenInformation.argtypes = [
        handle_t, dword_t, ctypes.c_void_p, dword_t, ctypes.POINTER(dword_t),
    ]
    advapi32.GetTokenInformation.restype = bool_t
    return kernel32, advapi32, ctypes.get_last_error


def _probe_windows_token_elevation(*, win_api: tuple[Any, Any, Callable[[], int]] | None = None) -> bool:
    """Query Win32 TokenElevation; fail closed (return True) on any API or ctypes error."""
    import ctypes

    token_query = 0x0008
    token_elevation_class = 20
    try:
        kernel32, advapi32, get_last_error = _load_windows_token_api() if win_api is None else win_api
        h_token = ctypes.c_void_p()
        if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), token_query, ctypes.byref(h_token)):
            _LOG.warning(
                "OpenProcessToken failed (WinError %s); treating Windows process as elevated (fail-closed)",
                get_last_error(),
            )
            return True
    except (OSError, ctypes.ArgumentError, AttributeError, ValueError, TypeError) as exc:
        _LOG.warning("Windows token elevation probe failed (%s); treating process as elevated (fail-closed)", exc)
        return True

    try:
        elevated = ctypes.c_uint32(0)
        ret_len = ctypes.c_uint32(0)
        expected_size = ctypes.sizeof(elevated)
        ok = advapi32.GetTokenInformation(
            h_token, token_elevation_class, ctypes.byref(elevated), expected_size, ctypes.byref(ret_len),
        )
        if not ok:
            _LOG.warning(
                "GetTokenInformation(TokenElevation) failed (WinError %s); treating process as elevated (fail-closed)",
                get_last_error(),
            )
            return True
        if ret_len.value != expected_size:
            _LOG.warning(
                "GetTokenInformation(TokenElevation) returned unexpected size %s (expected %s); fail-closed",
                ret_len.value,
                expected_size,
            )
            return True
        return bool(elevated.value)
    except (OSError, ctypes.ArgumentError, AttributeError, ValueError, TypeError) as exc:
        _LOG.warning("GetTokenInformation(TokenElevation) raised (%s); treating process as elevated (fail-closed)", exc)
        return True
    finally:
        try:
            kernel32.CloseHandle(h_token)
        except (OSError, ctypes.ArgumentError, AttributeError, ValueError, TypeError):
            pass


def is_elevated_windows_process(
    *,
    is_windows: bool | None = None,
    probe: Callable[[], bool] | None = None,
) -> bool:
    """Return True when the current Windows process is elevated or cannot be confirmed non-elevated (fail-closed)."""
    if not (IS_WINDOWS if is_windows is None else is_windows):
        return False
    try:
        return bool((_probe_windows_token_elevation if probe is None else probe)())
    except Exception as exc:  # noqa: BLE001 - isolation point: fail-closed when elevation probe fails unexpectedly
        _LOG.warning(
            "Windows elevation probe raised unexpectedly (%s); treating process as elevated (fail-closed)", exc
        )
        return True


def default_scan_roots(
    home: Path | None = None,
    *,
    is_windows: bool | None = None,
) -> tuple[Path, ...]:
    """Return OS-appropriate default tool discovery roots (no POSIX roots on Windows)."""
    user_home = Path.home() if home is None else home
    if IS_WINDOWS if is_windows is None else is_windows:
        return (
            user_home / "tools",
            user_home / "Downloads",
        )
    return (
        Path("/opt"),
        Path("/usr/local"),
        user_home / "tools",
        user_home / "opt",
        user_home / "Downloads",
        user_home / ".local" / "share",
    )


def __getattr__(name: str):
    """``terminate_residual`` and ``is_alive`` (``platform_layer.residual``), imported on first use."""
    if name in ("terminate_residual", "is_alive"):
        from . import residual
        return getattr(residual, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
