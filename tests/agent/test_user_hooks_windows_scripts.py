"""Tests for Windows script-path pinning in user_hooks._referenced_scripts."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.agent.hooks import user_hooks


def test_referenced_scripts_windows_extracts_drive_quoted_and_unc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows mode keeps backslashes, unquotes tokens, and filters relative/POSIX paths."""
    existing = {
        r"C:\hooks\gate.ps1": r"C:\hooks\gate.ps1",
        r"C:\Program Files\My Hook\check.cmd": r"C:\Program Files\My Hook\check.cmd",
        r"\\server\share\hooks\audit.bat": r"\\server\share\hooks\audit.bat",
        r"D:\tools\verify.py": r"D:\tools\verify.py",
    }

    monkeypatch.setattr(user_hooks.Path, "is_file", lambda self: str(self).replace("/", "\\") in existing)
    monkeypatch.setattr(user_hooks.os.path, "realpath", lambda p: existing.get(str(p).replace("/", "\\"), str(p)))

    cmd = (
        r'/bin/sh C:\hooks\gate.ps1 '
        r'"C:\Program Files\My Hook\check.cmd" '
        r"'\\server\share\hooks\audit.bat' "
        r"D:/tools/verify.py "
        r"C:rel\ignored.ps1 /etc/ignored"
    )
    pinned = user_hooks._referenced_scripts(cmd, windows=True)
    assert pinned == tuple(sorted(existing.values()))


def test_referenced_scripts_windows_real_tmp_file_changes_digest(tmp_path: Path) -> None:
    """Real backslash commands produce pinned scripts whose edit makes trust stale."""
    script = tmp_path / "gate.cmd"
    script.write_text("@echo off\nexit /b 0\n", encoding="utf-8")
    pinned = user_hooks._referenced_scripts(f"cmd /c {script}", windows=(os.name == "nt"))
    assert pinned == (os.path.realpath(script),)
    entry = user_hooks.HookEntry(
        hook_id="h1", event="PreToolUse", matcher="", command=f"cmd /c {script}",
        timeout_s=30, scripts=pinned,
    )
    before = user_hooks.digest_of(entry)
    script.write_text("@echo off\nexit /b 2\n", encoding="utf-8")
    assert user_hooks.digest_of(entry) != before


def test_referenced_scripts_posix_keeps_posix_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POSIX mode preserves forward-slash pinning and unquoting behavior."""
    if os.name == "nt":
        posix_script = "/opt/with space/gate.sh"
        monkeypatch.setattr(
            user_hooks.Path, "is_file",
            lambda self: str(self).replace("\\", "/") == posix_script,
        )
        monkeypatch.setattr(user_hooks.os.path, "realpath", lambda p: str(p).replace("\\", "/"))
        pinned = user_hooks._referenced_scripts(f'sh "{posix_script}" relative/skip.sh', windows=False)
        assert pinned == (posix_script,)
        return
    spaced = tmp_path / "with space" / "gate.sh"
    spaced.parent.mkdir()
    spaced.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    pinned = user_hooks._referenced_scripts(f'sh "{spaced}" relative/skip.sh', windows=False)
    assert pinned == (os.path.realpath(spaced),)
