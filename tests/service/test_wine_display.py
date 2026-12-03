from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(0o755)


def _write_xvfb(path: Path) -> None:
    _write_executable(path, "#!/usr/bin/python3\n"
                      "import os, signal, sys\n"
                      "open('wrapped.txt', 'w').write(' '.join(sys.argv[1:]))\n"
                      "os.kill(os.getppid(), signal.SIGUSR1)\n"
                      "signal.pause()\n")


def _spec() -> ToolSpec:
    return ToolSpec(
        name="displaytest", default_binary="wine", version="0",
        supported_input_extensions=(), param_defs={},
        expected_output_patterns=("seen.txt",),
        build_command=lambda params, inputs, out: ["wine", "tool.exe"],
        hooks={"parse_progress": lambda *args: None, "validate_inputs": lambda inputs, params: None},
        outputs=(OutputDecl("seen.txt", "text"),),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("display,config_display,available", [
    (None, None, True), (":42", None, True), (None, None, False),
    (":host", "", True), (None, ":configured", True),
])
async def test_runner_uses_the_actual_display_environment(
    tmp_path: Path, monkeypatch, display: str | None, config_display: str | None, available: bool,
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "wine", "#!/bin/sh\nprintf '%s' \"${DISPLAY-unset}\" > seen.txt\n")
    _write_xvfb(bin_dir / "Xvfb")
    if display is None:
        monkeypatch.delenv("DISPLAY", raising=False)
    else:
        monkeypatch.setenv("DISPLAY", display)
    original_which = shutil.which
    if not available:
        monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kw:
                            None if cmd == "Xvfb" else original_which(cmd, *args, **kw))
    output = tmp_path / "output"
    output.mkdir()
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin"}
    if config_display is not None:
        env["DISPLAY"] = config_display
    effective_display = config_display if config_display is not None else display
    config = ToolServiceConfig(env=env)
    result = await run_tool_process(_spec(), (), output, {"binary_path": "wine"}, config)
    assert result.status == "completed", result.error_message
    record = result.metadata["execution"]
    if not effective_display and available:
        seen_display = (output / "seen.txt").read_text()
        assert seen_display.startswith(":") and seen_display[1:].isdecimal()
        assert (output / "wrapped.txt").read_text() == f"{seen_display} -nolisten tcp"
        assert Path(record["argv"][0]).name == "bash"
        assert str(bin_dir / "Xvfb") in record["argv"]
    else:
        assert not (output / "wrapped.txt").exists()
        assert (output / "seen.txt").read_text() == (effective_display or "unset")
        assert record["argv"][0] == "wine"
    warning = "无显示环境，图形界面工具可能失败"
    assert (warning in result.warnings) == (not effective_display and not available)


@pytest.mark.asyncio
async def test_a_failed_run_also_reports_a_missing_display(tmp_path: Path, monkeypatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "wine", "#!/bin/sh\nexit 9\n")
    monkeypatch.delenv("DISPLAY", raising=False)
    original_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda cmd, *args, **kw:
                        None if cmd == "Xvfb" else original_which(cmd, *args, **kw))
    out = tmp_path / "output"
    out.mkdir()
    config = ToolServiceConfig(env={"PATH": f"{bin_dir}:/usr/bin:/bin"})
    result = await run_tool_process(_spec(), (), out,
                                    {"binary_path": "wine", "run_id": "missing-display"}, config)
    assert result.status == "failed"
    receipt = json.loads((out / ".run" / "result-missing-display.json").read_text())
    assert "无显示环境，图形界面工具可能失败" in receipt["result"]["warnings"]
    assert "无显示环境，图形界面工具可能失败" in result.warnings


@pytest.mark.asyncio
async def test_host_display_launcher_with_a_restricted_tool_path(tmp_path: Path, monkeypatch) -> None:
    host_bin = tmp_path / "host-bin"
    tool_bin = tmp_path / "tool-bin"
    host_bin.mkdir()
    tool_bin.mkdir()
    (tool_bin / "prlimit").symlink_to("/usr/bin/prlimit")
    _write_xvfb(host_bin / "Xvfb")
    _write_executable(tool_bin / "wine", "#!/bin/sh\nprintf '%s' \"$DISPLAY\" > seen.txt\n"
                      "printf '%s' \"$PATH\" > seen-path.txt\n")
    monkeypatch.setenv("PATH", f"{host_bin}:/usr/bin:/bin")
    monkeypatch.delenv("DISPLAY", raising=False)
    out = tmp_path / "output"
    out.mkdir()
    config = ToolServiceConfig(env={"PATH": str(tool_bin)})
    result = await run_tool_process(_spec(), (), out, {"binary_path": "wine"}, config)
    assert result.status == "completed", result.error_message
    seen_display = (out / "seen.txt").read_text()
    assert seen_display.startswith(":") and seen_display[1:].isdecimal()
    assert (out / "wrapped.txt").read_text() == f"{seen_display} -nolisten tcp"
    assert (out / "seen-path.txt").read_text() == str(tool_bin)


@pytest.mark.parametrize("indirect", [False, True])
def test_wine_startup_probe_reports_a_missing_display(tmp_path: Path, monkeypatch, indirect: bool) -> None:
    from topdown_agent.service import user_packs

    exe = tmp_path / "tool.exe"
    exe.write_bytes(b"MZ")
    binary = "/usr/bin/python3" if indirect else str(exe)
    launcher = None if indirect else "wine"
    spec = SimpleNamespace(name="display-probe", default_binary=binary,
                           launcher=launcher, runtime="wine" if indirect else "")
    called = {}

    def build(command, **kwargs):
        called.update(kwargs)
        return ["/bin/true"]

    monkeypatch.setattr(toolsandbox, "display_launcher", lambda: None, raising=False)
    monkeypatch.setattr(toolsandbox, "build_argv", build)
    report = user_packs.startup_probe(spec, str(tmp_path), lambda spec: (binary, launcher))
    assert called["wine"] is True
    assert report["ok"] is True
    assert "无显示环境，图形界面工具可能失败" in report.get("warnings", [])


def test_sandbox_wraps_declared_wine_inside_the_private_tmp(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("DISPLAY", ":42")  # the sandbox deliberately does not forward it
    if not shutil.which("Xvfb") or not toolsandbox.available():
        pytest.skip("needs Xvfb and bubblewrap")
    out = tmp_path / "out"
    out.mkdir()
    argv = toolsandbox.build_argv(["/usr/bin/python3", "/pack/run.py"],
                                  output_root=out, binary="/usr/bin/python3", wine=True)
    assert ["--tmpfs", "/tmp"] == argv[argv.index("--tmpfs"):argv.index("--tmpfs") + 2]
    command = argv[argv.index("--") + 1:]
    assert Path(command[0]).name == "bash"
    assert shutil.which("Xvfb") in command
    assert command[-2:] == ["/usr/bin/python3", "/pack/run.py"]
    assert "--unshare-net" in argv


def test_sandbox_display_and_denied_marker_are_isolated(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WINEPREFIX", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    if not all(shutil.which(p) for p in ("bwrap", "Xvfb")):
        pytest.skip("needs bubblewrap and Xvfb")
    denied = tmp_path / "outside" / "marker.txt"
    denied.parent.mkdir()
    denied.write_text("private-marker")
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(denied.parent)]))
    out = tmp_path / "out"
    out.mkdir()
    code = (
        "import json,os,socket,sys; "
        "d=os.environ.get('DISPLAY','').lstrip(':').split('.')[0]; "
        "s=socket.socket(socket.AF_UNIX); s.close(); "
        "print(json.dumps({'display':bool(d), 'socket':os.path.exists('/tmp/.X11-unix/X'+d), "
        "'lock':os.path.exists('/tmp/.X'+d+'-lock'), 'denied':os.path.exists(sys.argv[1])}))"
    )
    argv = toolsandbox.build_argv(["/usr/bin/python3", "-c", code, str(denied)],
                                  output_root=out, binary="/usr/bin/python3", wine=True)
    result = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    facts = json.loads(result.stdout.strip().splitlines()[-1])
    assert facts == {"display": True, "socket": True, "lock": True, "denied": False}


@pytest.mark.asyncio
async def test_p3_wine_runtime_and_display_preserved(tmp_path: Path, monkeypatch) -> None:
    """L2b P3: wine runtime detection, Xvfb display wrap, and TMPDIR stripping remain intact."""
    from topdown_agent.service.specs import TOOL_SPECS

    for name in ("msconvert", "pbfgen", "promex", "mspathfindert"):
        assert toolsandbox.wine_runtime(TOOL_SPECS[name]), name

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(
        bin_dir / "wine",
        "#!/bin/sh\nprintf '%s\\n%s' \"${DISPLAY-unset}\" \"${TMPDIR-unset}\" > seen.txt\n",
    )
    _write_xvfb(bin_dir / "Xvfb")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("TMPDIR", "/tmp/should-be-stripped")
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")

    out = tmp_path / "output"
    out.mkdir()
    config = ToolServiceConfig(env={"PATH": f"{bin_dir}:/usr/bin:/bin"})
    result = await run_tool_process(_spec(), (), out, {"binary_path": "wine"}, config)
    assert result.status == "completed", result.error_message
    exec_meta = result.metadata["execution"]
    assert exec_meta["display_environment"] == "Xvfb"
    assert (out / "wrapped.txt").exists()
    seen_display, seen_tmpdir = (out / "seen.txt").read_text().splitlines()
    assert seen_display.startswith(":") and seen_display[1:].isdecimal()
    assert seen_tmpdir == "unset"
