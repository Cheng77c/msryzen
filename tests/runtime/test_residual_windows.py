"""Windows process identity and fail-closed residual cleanup tests."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

from topdown_agent.platform_layer import proc, residual


def test_windows_residual_guards_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    assert residual.terminate_residual(None)["skipped"][0]["reason"] == "no_identity"
    assert residual.is_alive(None) is False
    assert residual.is_alive({"platform": "windows", "tool_pid": True, "tool_ctime": 1.0}) is False
    assert residual.is_alive({"platform": "windows", "tool_pid": 100, "tool_ctime": "bad"}) is False
    assert residual.is_alive({"platform": "windows", "tool_pid": 100, "tool_ctime": float("nan")}) is False

    missing = residual.terminate_residual({"platform": "windows", "tool_pid": 999999})
    assert missing["skipped"][0]["reason"] == "missing_identity"

    sys_pid = residual.terminate_residual({"platform": "windows", "tool_pid": 4, "tool_ctime": 1.0})
    assert sys_pid["skipped"][0]["reason"] == "guard:pid_le_4"

    self_pid = residual.terminate_residual({"platform": "windows", "tool_pid": os.getpid(), "tool_ctime": 1.0})
    assert self_pid["skipped"][0]["reason"] == "guard:self"

    parent_pid = os.getppid()
    if parent_pid > 4:
        par = residual.terminate_residual({"platform": "windows", "tool_pid": parent_pid, "tool_ctime": 1.0})
        assert par["skipped"][0]["reason"] == "guard:ancestor"

    called: list[int] = []
    monkeypatch.setattr(
        "topdown_agent.platform_layer.process_ops.kill_process_tree_windows",
        lambda pid, **_kw: called.append(pid),
    )
    mismatch = residual.terminate_residual({"platform": "windows", "tool_pid": 50000, "tool_ctime": 1.0})
    assert mismatch["skipped"][0]["reason"] == "gone_or_reused"
    assert called == []


@pytest.mark.skipif(sys.platform != "win32", reason="real winlaunch Job object needs Windows")
@pytest.mark.asyncio
async def test_windows_spawn_identity_tracks_tool_until_stop(tmp_path: Path) -> None:
    handle = await proc.spawn(
        proc.Kind.TASK,
        [sys.executable, "-c", "import time; time.sleep(30)"],
        env=dict(os.environ),
        cwd=tmp_path,
    )
    try:
        assert handle.identity is not None
        assert handle.identity["platform"] == "windows"
        assert handle.identity["tool_pid"] == handle.pid
        assert isinstance(handle.identity["tool_ctime"], float)
        assert residual.is_alive(handle.identity) is True
    finally:
        await handle.stop()
    assert residual.is_alive(handle.identity) is False


def test_windows_terminate_residual_ends_matching_child_and_reports() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        ident = {
            "platform": "windows",
            "tool_pid": child.pid,
            "tool_ctime": psutil.Process(child.pid).create_time(),
        }
        assert residual.is_alive(ident) is True
        res = residual.terminate_residual(ident)
        assert res["terminated"] == [{"what": "tool", "pid": child.pid}]
        deadline = time.monotonic() + 5.0
        while child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child.poll() is not None
        assert residual.is_alive(ident) is False
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
