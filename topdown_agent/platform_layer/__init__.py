"""What differs between the platforms the backend runs on (design §8, boundary ③).

Stage 1 of native Windows (docs/design/desktop-native-windows.md §9) made the
backend import and serve without opening any way to run a program: every
execution entry asked `execution_refusal()` first and, on Windows, answered
with `STAGE2_REFUSAL` instead of trying. Stage 2 replaces each refusal with
the Job-object launcher (`platform_layer.proc`), one entry at a time; the
entries that still ask are the ones not moved yet.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

IS_WINDOWS = sys.platform == "win32"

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

    On Windows `/opt/sage/sage` is "the root of the current drive", which is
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


def __getattr__(name: str):
    """``terminate_residual`` and ``is_alive`` (``platform_layer.residual``), imported on first use."""
    if name in ("terminate_residual", "is_alive"):
        from . import residual
        return getattr(residual, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
