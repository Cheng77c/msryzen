from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import sys
from pathlib import Path

import psutil
import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Linux Wine/Xvfb display lifecycle test")

from topdown_agent.service import toolsandbox
from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import OutputDecl, ToolSpec


def _program(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


def _setup(tmp_path: Path, monkeypatch, command: str, *, accept_nonzero: bool = False):
    binary = tmp_path / "bin"
    binary.mkdir()
    output = tmp_path / "output"
    output.mkdir()
    marker = output / "display-pid"
    lock = output / "display-lock"
    display = binary / "Xvfb"
    _program(display, f"""#!/usr/bin/python3
import os, signal, sys, time
def stop(signum, frame):
    os.unlink({str(lock)!r})
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
open({str(lock)!r}, 'w').write('locked')
open({str(marker)!r}, 'w').write(str(os.getpid()))
if '-displayfd' in sys.argv:
    os.write(int(sys.argv[sys.argv.index('-displayfd') + 1]), b'77\\n')
else:
    os.kill(os.getppid(), signal.SIGUSR1)
while True:
    time.sleep(1)
""")
    _program(binary / "wine", "#!/bin/sh\n" + command)
    monkeypatch.delenv("DISPLAY", raising=False)
    config = ToolServiceConfig(
        env={"PATH": f"{binary}:/usr/bin:/bin"}, heartbeat_interval=0.1,
        kill_grace_seconds=0.5,
    )
    spec = ToolSpec(
        name="displaylifecycle", default_binary="wine", version="0",
        supported_input_extensions=(), param_defs={},
        expected_output_patterns=("result.txt",),
        build_command=lambda params, inputs, out: ["wine", "tool.exe"],
        outputs=(OutputDecl("result.txt", "text"),),
        accept_nonzero_exit_if_output_valid=accept_nonzero,
    )
    return spec, config, output, display, marker


def _alive(pid: int, executable: Path) -> bool:
    try:
        process = psutil.Process(pid)
        command = process.cmdline()
        return (process.status() != psutil.STATUS_ZOMBIE and bool(command)
                and (str(executable) in command or Path(command[0]).name == executable.name))
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return False


async def _remove_own_display(pid: int, executable: Path) -> None:
    if _alive(pid, executable):
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not _alive(pid, executable):
                return
            await asyncio.sleep(0.02)
        if _alive(pid, executable):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sig",
    [s for s in (getattr(signal, "SIGKILL", None), signal.SIGTERM, signal.SIGABRT) if s is not None],
)
@pytest.mark.parametrize("accept_nonzero", [False, True])
async def test_signal_status_is_preserved_with_display(tmp_path: Path, monkeypatch, sig, accept_nonzero):
    spec, config, output, display, marker = _setup(
        tmp_path, monkeypatch, f"printf 'product' > result.txt\nkill -{int(sig)} $$\n",
        accept_nonzero=accept_nonzero,
    )
    result = await run_tool_process(spec, (), output, {"binary_path": "wine"}, config)
    assert marker.exists(), "display process did not start"
    pid = int(marker.read_text())
    try:
        assert result.exit_code == -int(sig), (result.status, result.exit_code, result.error_message)
        assert result.status == "failed"
        assert not _alive(pid, display)
    finally:
        await _remove_own_display(pid, display)


@pytest.mark.asyncio
async def test_plain_exit_137_with_product_is_not_a_signal(tmp_path: Path, monkeypatch):
    spec, config, output, display, marker = _setup(
        tmp_path, monkeypatch, "printf 'product' > result.txt\nexit 137\n", accept_nonzero=True,
    )
    result = await run_tool_process(spec, (), output, {"binary_path": "wine"}, config)
    assert marker.exists(), "display process did not start"
    pid = int(marker.read_text())
    try:
        assert result.exit_code == 137
        assert result.status == "completed", result.error_message
        assert not _alive(pid, display)
    finally:
        await _remove_own_display(pid, display)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "exit_value",
    [*(() if (_k := getattr(signal, "SIGKILL", None)) is None else (-int(_k),)), -signal.SIGTERM, -signal.SIGABRT, 137],
)
@pytest.mark.parametrize("accept_nonzero", [False, True])
async def test_sandboxed_display_preserves_exit_status(tmp_path: Path, monkeypatch, exit_value, accept_nonzero):
    if not shutil.which("Xvfb") or not toolsandbox.available():
        pytest.skip("needs Xvfb and bubblewrap")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WINEPREFIX", raising=False)
    output = tmp_path / "output"
    output.mkdir()
    tool = output / "wine"
    finish = f"kill -{int(-exit_value)} $$" if exit_value < 0 else f"exit {exit_value}"
    _program(tool, "#!/bin/sh\nprintf '%s' \"$DISPLAY\" > display.txt\n"
              f"printf product > result.txt\n{finish}\n")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(output)]))
    spec = ToolSpec(
        name="sandboxdisplay", default_binary=str(tool), version="0", origin="user", runtime="wine",
        supported_input_extensions=(), param_defs={}, expected_output_patterns=("result.txt",),
        build_command=lambda params, inputs, out: [str(tool)],
        outputs=(OutputDecl("result.txt", "text"),),
        accept_nonzero_exit_if_output_valid=accept_nonzero,
    )
    result = await run_tool_process(spec, (), output, {"binary_path": str(tool)}, ToolServiceConfig())
    assert (output / "display.txt").read_text().startswith(":")
    assert result.exit_code == int(exit_value)
    assert result.status == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", ["normal", "cancel", "timeout"])
@pytest.mark.parametrize("supervised", [True, False])
async def test_display_process_ends_with_the_tool(tmp_path: Path, monkeypatch, finish, supervised):
    if not supervised:
        from topdown_agent.platform_layer import proc
        monkeypatch.setattr(proc, "_supervised_platform", lambda: False)
    spec, config, output, display, marker = _setup(
        tmp_path, monkeypatch,
        "printf 'ready' > ready\nwhile [ ! -f finish ]; do sleep 0.05; done\n"
        "printf 'product' > result.txt\n",
    )
    if finish == "timeout":
        from dataclasses import replace
        config = replace(config, limits_default={"wall_seconds": 3})
    cancelled = asyncio.Event()
    task = asyncio.create_task(run_tool_process(
        spec, (), output, {"binary_path": "wine"}, config, cancel_requested=cancelled,
    ))
    pid = None
    try:
        for _ in range(200):
            if marker.exists() and (output / "ready").exists():
                pid = int(marker.read_text())
                break
            assert not task.done(), (await task).error_message
            await asyncio.sleep(0.02)
        assert pid is not None, "display and tool did not start"
        assert _alive(pid, display)
        if finish == "normal":
            (output / "finish").touch()
        elif finish == "cancel":
            cancelled.set()
        result = await asyncio.wait_for(task, 15)
        assert result.status == {"normal": "completed", "cancel": "cancelled", "timeout": "failed"}[finish]
        assert not _alive(pid, display), f"display process {pid} is still running"
        assert not (output / "display-lock").exists()
    finally:
        if not task.done():
            task.cancel()
            await task
        if pid is not None:
            await _remove_own_display(pid, display)


@pytest.mark.asyncio
async def test_private_sandbox_ends_the_display_process(tmp_path: Path, monkeypatch):
    xvfb = shutil.which("Xvfb")
    if not xvfb or not toolsandbox.available():
        pytest.skip("needs Xvfb and bubblewrap")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WINEPREFIX", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    output = tmp_path / "output"
    output.mkdir()
    tool = output / "wine"
    _program(tool, "#!/bin/sh\nprintf 'ready' > ready\n"
              "while [ ! -f finish ]; do sleep 0.05; done\n")
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(output)]))
    argv = toolsandbox.build_argv([str(tool)], output_root=output, binary=str(tool), wine=True)
    process = await asyncio.create_subprocess_exec(*argv, cwd=output, stdout=asyncio.subprocess.PIPE,
                                                   stderr=asyncio.subprocess.STDOUT)
    display_pid = None
    try:
        for _ in range(250):
            if process.returncode is not None:
                break
            try:
                children = psutil.Process(process.pid).children(recursive=True)
                displays = [child for child in children if _alive(child.pid, Path(xvfb))]
            except psutil.NoSuchProcess:
                displays = []
            if displays and (output / "ready").exists():
                display_pid = displays[0].pid
                break
            await asyncio.sleep(0.02)
        assert display_pid is not None, "sandbox display did not start"
        (output / "finish").touch()
        stdout, _ = await asyncio.wait_for(process.communicate(), 15)
        assert process.returncode == 0, stdout.decode(errors="replace")
        assert not _alive(display_pid, Path(xvfb)), f"display process {display_pid} is still running"
    finally:
        if process.returncode is None:
            try:
                command = psutil.Process(process.pid).cmdline()
            except psutil.NoSuchProcess:
                command = []
            if "bwrap" in " ".join(command) and str(output) in command:
                process.terminate()
                await asyncio.wait_for(process.wait(), 10)
        if display_pid is not None:
            await _remove_own_display(display_pid, Path(xvfb))
