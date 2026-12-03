"""S4 with real child processes (P0-3 wiring): deleting a conversation that has a
tool really running. Signals go only to processes this test started (CONSTRAINTS §5):
every pid is asserted to be ours before it is signalled."""
from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import pytest_asyncio

from tests.runtime._real_backend import RealService, real_input
from tests.runtime._session_seed import seed_session, write
from tests.runtime.test_session_delete import FakeSweepManager, rows_of, services, A
from topdown_agent.runtime import deletion_gate, session_delete as sdel
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.workspace import layout
from tests.helpers.state import state_db_file, make_job_store, make_thread_store, state_env

HERE = Path(__file__).parent
REPO = HERE.parents[1]


def _pid(path: Path):
    try:
        return int(path.read_text())
    except (OSError, ValueError):
        return None


async def _wait_for(pred, what, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def _assert_ours(pid: int, started: float) -> None:
    assert pid > 1 and pid != os.getpid()
    p = psutil.Process(pid)
    assert p.create_time() >= started, "created before this test: not ours"
    assert "time.sleep(300)" in " ".join(p.cmdline()), p.cmdline()
    # a tool the supervisor started: its own session, not ours (a signal can never reach us through it)
    assert os.getsid(pid) != os.getsid(0)
    assert os.getpgid(pid) != os.getpgrp()


@pytest_asyncio.fixture
async def world(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    deletion_gate.clear()
    db = state_db_file(tmp_path)
    store = await make_job_store(tmp_path)
    t = await make_thread_store(tmp_path)
    await t.close()
    raw = write(tmp_path / "raw" / "s.raw")
    info = seed_session(db, A, tmp_path / "files", uploads=tmp_path / "uploads", raw=raw, tag="a")
    started = time.time() - 1
    leftovers: list[Path] = []
    yield SimpleNamespace(tmp=tmp_path, db=db, store=store, info=info, started=started, leftovers=leftovers)
    for pidfile in leftovers:            # belt and braces: only ever our own test's tool
        pid = _pid(pidfile)
        if pid and not _gone(pid):
            _assert_ours(pid, started)
            os.kill(pid, signal.SIGKILL)
    await store.close()
    deletion_gate.clear()


async def test_s4_real_tool_running_in_this_backend_is_cancelled_then_the_conversation_is_deleted(world):
    out = world.info["proj"] / layout.PRODUCT_RUNS_DIR / "live"
    out.mkdir(parents=True)
    jm = JobManager(RealService("outputs_then_sleep"), world.tmp, world.store, LineageStore())
    ref = await jm.submit_step(tool="toppic", thread_id=A, output_dir=str(out), params={},
                               input_specs=[real_input(world.tmp / "in")])
    world.leftovers.append(out / "step1.pid")
    await _wait_for(lambda: _pid(out / "step1.pid"), "the real tool")
    pid = _pid(out / "step1.pid")
    _assert_ours(pid, world.started)
    assert not _gone(pid)
    seen = []
    real_close = jm.stop_node_for_deletion

    async def spy(node_id):
        seen.append(rows_of(world.db, A).get("nodes"))
        return await real_close(node_id)
    jm.stop_node_for_deletion = spy                       # type: ignore[method-assign]

    try:
        res = await sdel.delete(services(world.store, get_job_manager=lambda: jm, stop_timeout=20, inline_wait=120), A)
    except sdel.DeletionRefused as exc:
        raise AssertionError(f"refused: {exc.details}")

    assert res.status == "deleted"
    assert _gone(pid), "the tool process must be gone when the deletion finishes"
    assert rows_of(world.db, A) == {}
    assert not out.exists()
    async with world.store.read() as db:
        async with db.execute("SELECT COUNT(*) FROM active_runs") as cur:
            assert (await cur.fetchone())[0] == 0
    assert all(n and n >= 6 for n in seen)               # any close-out ran while the rows were still there


def _create_state_in_a_child(state: Path) -> None:
    """Create the state database from another process: the process that opens a state
    directory holds its one-backend lock until it exits, and the stand-in backend below
    must be the one holding it while it runs."""
    code = ("import asyncio, sys\n"
            "from topdown_agent.db.bootstrap import open_state\n"
            "async def main():\n"
            "    db = await open_state(sys.argv[1])\n"
            "    await db.close()\n"
            "asyncio.run(main())\n")
    subprocess.run([sys.executable, "-c", code, str(state)], check=True, timeout=60,
                   env={**os.environ, "PYTHONPATH": str(REPO)})


async def test_s4_real_tool_orphaned_by_a_killed_backend_is_closed_out_then_deleted(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    deletion_gate.clear()
    db = state_db_file(tmp_path)
    _create_state_in_a_child(db.parents[1])
    info = seed_session(db, A, tmp_path / "files", uploads=tmp_path / "uploads",
                        raw=write(tmp_path / "raw" / "s.raw"), tag="a")
    started = time.time() - 1
    out = info["proj"] / layout.PRODUCT_RUNS_DIR / "orphan"
    out.mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop("STUDIO_STATE_DIR", None)
    backend = subprocess.Popen([sys.executable, str(HERE / "_real_backend.py"), str(db.parents[1]), str(tmp_path),
                                str(out), "outputs_then_sleep", A],
                               stdout=subprocess.PIPE, text=True, env=env, start_new_session=True)
    node_id = backend.stdout.readline().strip()
    assert node_id
    pid = None
    try:
        await _wait_for(lambda: _pid(out / "step1.pid"), "the real tool")
        pid = _pid(out / "step1.pid")
        _assert_ours(pid, started)
        assert backend.poll() is None and backend.pid > 1 and backend.pid != os.getpid()
        os.kill(backend.pid, signal.SIGKILL)               # our own child, just started
        backend.wait()
        await _wait_for(lambda: _gone(pid), "the supervisor to end the tool")
        store = await make_job_store(tmp_path)              # the next backend: this process
        try:
            node = await store.get_node(node_id)
            assert node.status in ("RUNNING", "PENDING")    # nobody has closed it out: a stale row
            jm = JobManager(RealService("outputs_then_sleep"), tmp_path, store, LineageStore())
            res = await sdel.delete(services(store, get_job_manager=lambda: jm, stop_timeout=20, inline_wait=120), A)
            assert res.status == "deleted"
            assert rows_of(db, A) == {}
        finally:
            await store.close()
    finally:
        if backend.poll() is None:
            backend.kill()
            backend.wait()
        if pid and not _gone(pid):                          # belt and braces: only our own test's tool
            _assert_ours(pid, started)
            os.kill(pid, signal.SIGKILL)
        deletion_gate.clear()


async def test_s5_a_surviving_registration_row_means_process_not_confirmed_gone_and_refuses(world):
    """P0-3b keeps a node's active_runs row when it could not confirm the process gone;
    that row alone refuses the deletion, even for a node that is already terminal."""
    from tests.runtime._session_seed import counts, ins, snapshot_tree
    import sqlite3
    c = sqlite3.connect(world.db)
    ins(c, "active_runs", node_id=world.info["node_ids"][0], run_id="r-x")
    c.commit(); c.close()
    before = (counts(world.db), snapshot_tree(world.tmp / "files"))
    with pytest.raises(sdel.DeletionRefused) as exc:
        await sdel.delete(services(world.store, stop_timeout=0.3), A)
    assert exc.value.code == "RUN_NOT_STOPPABLE" and "not confirmed gone" in exc.value.details[0]["message"]
    assert (counts(world.db), snapshot_tree(world.tmp / "files")) == before
    assert not deletion_gate.is_deleting(A)


def test_assert_ours_really_refuses_a_process_that_is_not_a_test_tool():
    """Rule 17 for the guard itself: this very process, and pid 1, must not pass."""
    with pytest.raises(AssertionError):
        _assert_ours(os.getpid(), time.time() - 10)
    with pytest.raises(AssertionError):
        _assert_ours(1, time.time() - 10)
