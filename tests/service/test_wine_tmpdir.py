"""Wine 9.0 crashes at startup whenever TMPDIR is set (D154): a wine tool
must start without it, whatever the backend's own environment holds."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from topdown_agent.service.execution import launch
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="wine is a POSIX launcher")


def test_only_a_wine_program_loses_tmpdir() -> None:
    env = {"TMPDIR": "/tmp/x", "PATH": "/usr/bin"}
    assert "TMPDIR" not in launch._env_for_program(["wine", "msconvert.exe"], env)
    assert "TMPDIR" not in launch._env_for_program(["/usr/bin/wine64", "a.exe"], env)
    assert launch._env_for_program(["python3", "-c", "1"], env) == env
    assert env["TMPDIR"] == "/tmp/x"          # the caller's copy is untouched


def _fake_wine_spec() -> ToolSpec:
    return ToolSpec(
        name="fakewine", default_binary="wine", version="0",
        supported_input_extensions=(), param_defs={},
        expected_output_patterns=("seen.txt",),
        build_command=lambda params, inputs, out: ["wine", "tool.exe"],
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda inputs, params: None},
        outputs=(OutputDecl("seen.txt", "text"),),
    )


@pytest.mark.asyncio
async def test_the_runner_starts_a_wine_tool_without_tmpdir(tmp_path: Path, monkeypatch) -> None:
    bindir = tmp_path / "bin"; bindir.mkdir()
    fake = bindir / "wine"
    fake.write_text("#!/bin/sh\nprintf '%s' \"${TMPDIR-unset}\" > seen.txt\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    out = tmp_path / "out"; out.mkdir()
    config = ToolServiceConfig(env={"PATH": f"{bindir}:{os.environ.get('PATH', '/usr/bin:/bin')}"})
    result = await run_tool_process(_fake_wine_spec(), (), out, {"binary_path": "wine"}, config)
    assert result.status == "completed", result.error_message
    assert (out / "seen.txt").read_text() == "unset"


@pytest.mark.skipif(shutil.which("wine") is None, reason="no wine")
def test_this_machines_wine_runs_with_the_env_the_runner_gives_it(tmp_path: Path) -> None:
    env = {**os.environ, "TMPDIR": str(tmp_path)}
    fixed = subprocess.run(["wine", "cmd", "/c", "ver"], env=launch._env_for_program(["wine"], env),
                           capture_output=True, timeout=120)
    assert fixed.returncode == 0, fixed.stderr[-500:]
