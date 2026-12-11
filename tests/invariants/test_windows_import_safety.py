"""Invariant tests verifying clean Windows imports across topdown_agent."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BANNED_OS_MODULES = ("fcntl", "msvcrt", "pty", "termios", "resource", "winreg", "pwd", "grp")

_SWEEP_SCRIPT = """
import importlib, json, pkgutil, sys

banned = tuple(sys.argv[1:])
if sys.platform != "win32":
    import psutil  # third-party Linux backend loads resource on import
    _ = psutil
    for mod in banned:
        sys.modules[mod] = None

import topdown_agent

ok = 0
failures = []
for info in pkgutil.walk_packages(topdown_agent.__path__, prefix="topdown_agent."):
    if ".skills." in info.name and ".scripts." in info.name:
        continue
    try:
        importlib.import_module(info.name)
        ok += 1
    except Exception as exc:
        failures.append([info.name, type(exc).__name__, str(exc)])
print(json.dumps({"ok": ok, "failures": failures}))
"""


def test_all_topdown_agent_modules_import_without_os_only_stdlib() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _SWEEP_SCRIPT, *BANNED_OS_MODULES],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data["failures"] == []
    assert data["ok"] >= 400


def test_red_guard_catches_top_level_os_only_import(tmp_path: Path) -> None:
    bad_mod = tmp_path / "bad_os_mod.py"
    bad_mod.write_text("import fcntl\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    script = (
        "import importlib, sys; "
        f"sys.modules.update({{m: None for m in {BANNED_OS_MODULES!r}}}); "
        "importlib.import_module('bad_os_mod')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode != 0
    assert "ModuleNotFoundError" in proc.stderr


def test_zero_os_module_tid251_outside_platform_layer() -> None:
    if importlib.util.find_spec("ruff") is None and shutil.which("ruff") is None:
        pytest.skip("ruff not installed in this environment")
    cmd = (
        [sys.executable, "-m", "ruff"]
        if importlib.util.find_spec("ruff") is not None
        else ["ruff"]
    )
    proc = subprocess.run(
        [*cmd, "check", "--no-cache", "--select", "TID251", "--output-format", "json", "topdown_agent", "scripts"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    items = json.loads(proc.stdout or "[]")
    os_hits = [
        f"{item.get('filename')}:{item.get('location', {}).get('row')} {item.get('message')}"
        for item in items
        if any(mod in item.get("message", "") for mod in BANNED_OS_MODULES)
    ]
    assert os_hits == []
