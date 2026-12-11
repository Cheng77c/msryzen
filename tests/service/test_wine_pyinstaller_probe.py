"""Regression tests for Wine PyInstaller bootloader failures in startup_probe."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from topdown_agent.service import toolsandbox, user_packs


def _make_script(path: Path, body: str) -> Path:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    "stderr_line",
    [
        "[PYI-1240:ERROR] Could not create temporary directory!",
        "Could not create temporary directory!",
        "[PYI-1240:ERROR] Failed to extract pyimod01_archive: decompression resulted in return code -1!",
        "[PYI-1240:ERROR] Failed to load dynlib/dll 'C:\\\\users\\\\Public\\\\Temp\\\\_MEI123\\\\python311.dll'.",
        "Error loading Python lib: Failed to load Python DLL",
        "wine: could not open working directory L\"unix\\\\tmp\\\\ro\", starting in the Windows directory.",
    ],
)
def test_wine_startup_probe_rejects_pyinstaller_and_wine_bootloader_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stderr_line: str,
) -> None:
    exe = tmp_path / "bundled_tool.exe"
    exe.write_bytes(b"MZ")
    fake_runner = _make_script(
        tmp_path / "fake_wine_fail.sh",
        f"printf '%s\\n' {stderr_line!r} >&2\nexit 255",
    )
    spec = SimpleNamespace(
        name="pyi-wine-tool",
        default_binary=str(exe),
        launcher="wine",
        runtime="wine",
    )

    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(toolsandbox, "display_launcher", lambda: "/usr/bin/Xvfb", raising=False)
    monkeypatch.setattr(toolsandbox, "build_argv", lambda command, **kwargs: [str(fake_runner)])

    report = user_packs.startup_probe(spec, str(tmp_path), lambda _s: (str(exe), "wine"))

    assert report["ran"] is True
    assert report["ok"] is False, report
    assert report["exit_code"] == 255


def test_wine_startup_probe_still_allows_nonzero_flag_rejection_when_program_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    exe = tmp_path / "cli_tool.exe"
    exe.write_bytes(b"MZ")
    fake_runner = _make_script(
        tmp_path / "fake_wine_ok.sh",
        "printf 'Unknown argument: --version\\nUsage: cli_tool.exe -i in.mzML\\n' >&2\nexit 2",
    )
    spec = SimpleNamespace(
        name="cli-wine-tool",
        default_binary=str(exe),
        launcher="wine",
        runtime="wine",
    )

    monkeypatch.setattr(toolsandbox, "available", lambda: True)
    monkeypatch.setattr(toolsandbox, "bwrap_functional", lambda: (True, "bwrap"))
    monkeypatch.setattr(toolsandbox, "display_launcher", lambda: "/usr/bin/Xvfb", raising=False)
    monkeypatch.setattr(toolsandbox, "build_argv", lambda command, **kwargs: [str(fake_runner)])

    report = user_packs.startup_probe(spec, str(tmp_path), lambda _s: (str(exe), "wine"))

    assert report["ran"] is True
    assert report["ok"] is None and report["version_unknown"] is True, report
    assert report["exit_code"] == 2
