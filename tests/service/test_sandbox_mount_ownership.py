"""Sandbox mount points must not outlive their run or replace user files."""

import asyncio
import os
import shutil
import threading

import pytest

from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.agent.tools import bash_ops
from topdown_agent.service import sandbox


pytestmark = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")

_DENIED = (".git", ".claude", ".vscode", ".idea", ".mcp.json")
_PROBE = """python3 - <<'PY'
import os
for path in ('.mcp.json', '.vscode', '.idea', '.msryzen/state/registry', '.msryzen/memory',
             '.msryzen/state/threads', '.msryzen/artifacts',
             '.git/config', '.git/hooks', '.claude/commands', '.claude/agents'):
    try:
        with open(path, 'w') as f:
            f.write('x')
    except OSError:
        pass
    else:
        print('WRITTEN:', path)
with open('ordinary.txt', 'w') as f:
    f.write('ok')
print('DONE')
PY"""


async def test_denied_names_leave_no_stubs_and_preserve_preexisting_empty_names(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    result = await run_sandboxed(_PROBE, workspace=str(empty), timeout_s=30)
    assert "DONE" in result and "WRITTEN:" not in result, result
    assert [p.name for p in empty.iterdir() if p.name != ".msryzen"] == ["ordinary.txt"]
    assert all(not (empty / name).exists() for name in _DENIED)

    existing = tmp_path / "existing"
    existing.mkdir()
    for name in (".git", ".claude", ".msryzen/scratch/t1"):
        (existing / name).mkdir(parents=True, exist_ok=True)
    for name in (".mcp.json", ".idea", ".vscode"):
        path = existing / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        path.chmod(0o444)
    before = {p.name: (p.stat().st_dev, p.stat().st_ino) for p in existing.iterdir()}
    result = await run_sandboxed(_PROBE, workspace=str(existing), timeout_s=30, thread_id="t1")
    assert "DONE" in result and "WRITTEN:" not in result, result
    assert {p.name: (p.stat().st_dev, p.stat().st_ino)
            for p in existing.iterdir() if p.name != "ordinary.txt"} == before
    assert list((existing / ".msryzen/scratch/t1").iterdir()) == []


async def test_concurrent_runs_keep_new_git_directory_readonly(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    first = asyncio.create_task(run_sandboxed("sleep 2", workspace=str(ws), timeout_s=30))
    try:
        for _ in range(100):
            if (ws / ".git").is_dir():
                break
            await asyncio.sleep(0.02)
        result = await run_sandboxed(
            "echo changed > .git/other && echo WRITTEN || echo BLOCKED",
            workspace=str(ws), timeout_s=30,
        )
        assert "BLOCKED" in result and "WRITTEN" not in result, result
    finally:
        await first
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []


def test_cleanup_does_not_remove_a_replacement_empty_file(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    path = ws / ".mcp.json"
    points = sandbox.lease_mount_points(allow_write=[str(ws)], deny_write=[".mcp.json"])
    if not path.exists():
        path.touch()  # bwrap's placeholder in the old implementation
    replacement = tmp_path / "replacement"
    replacement.touch()
    os.replace(replacement, path)
    sandbox.release_mount_points(points)
    assert path.exists()


async def test_failed_sandbox_plan_does_not_leave_a_created_tmp_dir(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()

    def fail_plan(**_kwargs):
        raise sandbox.SandboxConfigError("planning unavailable")

    monkeypatch.setattr(bash_ops, "build_bwrap_argv", fail_plan)
    result = await run_sandboxed("echo should-not-run", workspace=str(ws), timeout_s=30, thread_id="t1")
    assert "planning unavailable" in result, result
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    assert not (ws / ".msryzen/scratch/t1").exists()


async def test_missing_workspace_is_not_created_by_mount_planning(tmp_path):
    ws = tmp_path / "missing"
    result = await run_sandboxed("echo should-not-run", workspace=str(ws), timeout_s=30)
    assert "allow_write path does not exist" in result, result
    assert not ws.exists()


async def test_symlinked_sandbox_tmp_is_not_used_for_mount_points(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    (ws / ".msryzen/scratch").mkdir(parents=True)
    (ws / ".msryzen/scratch/t1").symlink_to(other, target_is_directory=True)
    result = await run_sandboxed("echo changed > /tmp/output", workspace=str(ws), timeout_s=30, thread_id="t1")
    assert "sandbox temp directory is a symlink" in result, result
    assert list(other.iterdir()) == []


async def test_cancelling_after_planning_releases_owned_mount_points(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    entered, resume = threading.Event(), threading.Event()
    original = bash_ops.lease_tmp_mount_points

    def delayed(*args, **kwargs):
        original(*args, **kwargs)
        entered.set()
        if not resume.wait(10):
            raise TimeoutError("planning probe timed out")

    monkeypatch.setattr(bash_ops, "lease_tmp_mount_points", delayed)
    task = asyncio.create_task(run_sandboxed("true", workspace=str(ws), timeout_s=30, thread_id="t1"))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    assert not (ws / ".msryzen/scratch/t1").exists()


async def test_cancelling_before_spawn_closes_status_pipe_and_mount_points(tmp_path, monkeypatch):
    ws = tmp_path / "workspace"
    ws.mkdir()
    entered, resume = threading.Event(), threading.Event()
    recorded = []
    original_pipe = bash_ops._status_pipe

    def pipe():
        ends = original_pipe()
        recorded.extend(ends)
        return ends

    def delayed_limit():
        entered.set()
        if not resume.wait(10):
            raise TimeoutError("launch probe timed out")
        return False

    monkeypatch.setattr(bash_ops, "_status_pipe", pipe)
    monkeypatch.setattr(bash_ops, "prlimit_available", delayed_limit)
    task = asyncio.create_task(run_sandboxed("true", workspace=str(ws), timeout_s=30, thread_id="t1"))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        task.cancel()
    finally:
        resume.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [p.name for p in ws.iterdir() if p.name != ".msryzen"] == []
    assert not (ws / ".msryzen/scratch/t1").exists()
    assert len(recorded) == 2
    for fd in recorded:
        with pytest.raises(OSError):
            os.fstat(fd)
