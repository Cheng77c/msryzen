"""P0-3b scenarios with a real backend process that is SIGKILLed under a running
real tool (B1, B2), and a real tool whose watcher dies (B4).

``tests/runtime/_real_backend.py`` is the backend: the production chain
JobManager -> RunHandle -> run_tool_process -> proc. The "restart" is a new
JobManager on the same database."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from tests.runtime._real_backend import RealService, real_input
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore

HERE = Path(__file__).parent
REPO = HERE.parents[1]


def _start_backend(db: Path, tmp: Path, out: Path, mode: str) -> tuple[subprocess.Popen, str]:
    """Start the stand-in backend on the state directory holding ``db``; this process must
    not have opened it (the backend takes the state directory's one-holder lock)."""
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop("STUDIO_STATE_DIR", None)
    state = db.parents[1]
    p = subprocess.Popen([sys.executable, str(HERE / "_real_backend.py"), str(state), str(tmp), str(out), mode],
                         stdout=subprocess.PIPE, text=True, env=env, start_new_session=True)
    node_id = p.stdout.readline().strip()  # type: ignore[union-attr]
    assert node_id, "the stand-in backend did not submit"
    return p, node_id


async def _wait_for(pred, what: str, timeout: float = 30.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _pid(path: Path) -> int | None:
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


def _assert_ours(pid: int, started: float) -> None:
    """CONSTRAINTS §5: a signal goes only to a process this test started. The pid
    is above 1, in neither our process group nor our session, was created after the
    test began (creation time checked, so a reused pid does not pass) and is the
    sleeping tool of ``_real_backend``."""
    assert pid > 1 and pid != os.getpid()
    assert os.getpgid(pid) != os.getpgrp() and os.getsid(pid) != os.getsid(0)
    p = psutil.Process(pid)
    assert p.create_time() >= started, "created before this test: not ours"
    assert "time.sleep(300)" in " ".join(p.cmdline()), p.cmdline()


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


@pytest_asyncio.fixture
async def restarted(tmp_path: Path):
    """The 'next backend': a fresh JobStore + JobManager on the same database."""
    db = state_db_file(tmp_path)
    opened: list[JobStore] = []
    leftovers: list[Path] = []
    started = time.time() - 1

    async def open_() -> tuple[JobManager, JobStore]:
        s = await make_job_store(tmp_path)
        opened.append(s)
        return JobManager(RealService("outputs_then_sleep"), tmp_path, s, LineageStore()), s

    yield db, open_, leftovers
    for s in opened:
        await s.close()
    for pidfile in leftovers:        # a tool the supervisor should have taken down; belt and braces
        pid = _pid(pidfile)
        if pid and not _gone(pid):
            _assert_ours(pid, started)
            os.kill(pid, signal.SIGKILL)


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt", range(10))
async def test_b1_real_backend_killed_after_outputs_before_the_record(
    tmp_path: Path, restarted, attempt: int,
) -> None:
    """B1: outputs written, the run not finished, the backend dies: LOST, every time."""
    db, open_, leftovers = restarted
    out = tmp_path / "node"
    backend, node_id = _start_backend(db, tmp_path, out, "outputs_then_sleep")
    leftovers.append(out / "step1.pid")
    try:
        await _wait_for(lambda: (out / "s1.out").exists() and _pid(out / "step1.pid"), "outputs and the running tool")
        os.kill(backend.pid, signal.SIGKILL)
        backend.wait()
        await _wait_for(lambda: _gone(_pid(out / "step1.pid")), "the supervisor to end the tool with its backend")
        assert not list((out / ".run").glob("result-*.json"))                   # no record was written
        manager, store = await open_()
        await manager.recover_jobs()
        n = await store.get_node(node_id)
        assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST"), (n.status, n.error_code)
        assert n.output_dir == str(out)
    finally:
        if backend.poll() is None:
            backend.kill()
            backend.wait()


@pytest.mark.asyncio
async def test_b2_real_backend_killed_between_step_one_and_step_two(tmp_path: Path, restarted) -> None:
    """B2: step 1 done and its file written, step 2 just started, the backend dies: LOST."""
    db, open_, leftovers = restarted
    out = tmp_path / "node"
    backend, node_id = _start_backend(db, tmp_path, out, "two_steps")
    leftovers.append(out / "step2.pid")
    try:
        await _wait_for(lambda: (out / "s1.out").exists() and _pid(out / "step2.pid"), "step 2 running")
        os.kill(backend.pid, signal.SIGKILL)
        backend.wait()
        await _wait_for(lambda: _gone(_pid(out / "step2.pid")), "the supervisor to end the tool with its backend")
        assert not list((out / ".run").glob("result-*.json"))
        manager, store = await open_()
        await manager.recover_jobs()
        n = await store.get_node(node_id)
        assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
    finally:
        if backend.poll() is None:
            backend.kill()
            backend.wait()


@pytest.mark.asyncio
async def test_b4_real_tool_with_a_dead_watcher_is_ended_and_lost(tmp_path: Path, restarted, monkeypatch) -> None:
    """B4: the watcher of a running real tool dies, the tool lives. The monitor ends
    the tool (identity checked) and calls the node LOST — it used to call it COMPLETED
    when the outputs were there."""
    db, open_, leftovers = restarted
    t0 = time.time() - 1
    out = tmp_path / "node"
    leftovers.append(out / "step1.pid")
    store = await make_job_store(tmp_path)
    await seed_thread(store, "t-b4", tmp_path)
    manager = JobManager(RealService("outputs_then_sleep"), tmp_path, store, LineageStore())
    try:
        ref = await manager.submit_step(
            tool="toppic", input_specs=[real_input(tmp_path / "in")],
            output_dir=str(out), params={}, thread_id="t-b4")
        await _wait_for(lambda: (out / "s1.out").exists() and _pid(out / "step1.pid"), "outputs and the running tool")
        row = None
        for _ in range(100):                                  # the identity is recorded asynchronously
            row = await store.get_active_run(ref.node_id)
            if row and row["identity"]:
                break
            await asyncio.sleep(0.05)
        # DEC-029: the identity is the one the process layer reported for the tool
        # this test started; check it before anything can act on it.
        ident = row["identity"]
        assert ident["supervisor_pid"] > 1 and ident["tool_pid"] > 1 and ident["tool_pgid"] > 1
        assert ident["tool_pgid"] != os.getpgrp() and ident["tool_sid"] != os.getsid(0)
        assert ident["tool_pid"] == _pid(out / "step1.pid")
        _assert_ours(ident["tool_pid"], t0)
        # The watcher dies; the tool lives. (Cancelling the real watcher would
        # cancel the run it awaits, and the runner would stop the tool itself.)
        async def _done() -> None:
            return
        dead = asyncio.ensure_future(_done())
        await asyncio.sleep(0)
        manager._watchers[ref.node_id] = dead
        # no live handle either, so the identity path (not the cancel path) is the one tested
        manager._active_handles.pop(ref.node_id, None)
        report = await manager.reconcile_orphans()
        n = await store.get_node(ref.node_id)
        assert ref.node_id in getattr(report, "lost", [])
        assert n is not None and (n.status, n.error_code) == ("FAILED", "LOST")
        tool_pid = _pid(out / "step1.pid")
        assert tool_pid is not None
        await _wait_for(lambda: _gone(tool_pid), "the tool to be ended")
        assert "已按身份核对后终止" in (n.error_message or "")
        assert await store.get_active_run(ref.node_id) is None
    finally:
        await store.close()
