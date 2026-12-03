"""Tests for lazy reaping of dead/stale RUNNING sweeps in SweepManager."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

SWEEP_THREAD = "t-sweep"


def _old_iso(seconds_ago: float) -> str:
    t = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@pytest.fixture
async def setup(tmp_path: Path, monkeypatch):
    # This process opened the state, so it holds the state directory: it is the backend.
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    sm = SweepManager(store=store, db_path=db, outputs_root=outputs)
    yield sm, store, outputs, db
    await js.close()


async def test_dead_pidfile_reaped(setup):
    sm, store, outputs, _ = setup
    await store.insert_run("r1", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    run_dir = outputs / "r1"
    run_dir.mkdir()
    # PID that almost certainly does not exist -> /proc read fails -> dead
    (run_dir / "runner.pid").write_text("2147480000")
    s = await sm.get_status("r1")
    assert s["state"] == "INTERRUPTED"
    assert s["interrupt_reason"] == "dead_process"


async def test_stale_heartbeat_reaped(setup):
    sm, store, outputs, db = setup
    await store.insert_run("r2", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    # no pidfile (absent) but heartbeat is old -> stale
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE sweep_runs SET heartbeat_at = ? WHERE run_id = 'r2'",
        (_old_iso(120),),
    )
    conn.commit()
    conn.close()
    s = await sm.get_status("r2")
    assert s["state"] == "INTERRUPTED"
    assert s["interrupt_reason"] == "stale_heartbeat"


async def test_fresh_heartbeat_not_reaped(setup):
    sm, store, outputs, db = setup
    await store.insert_run("r3", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE sweep_runs SET heartbeat_at = ? WHERE run_id = 'r3'",
        (_old_iso(5),),
    )
    conn.commit()
    conn.close()
    s = await sm.get_status("r3")
    assert s["state"] == "RUNNING"


async def test_no_pidfile_no_heartbeat_left_running(setup):
    # mirrors the pre-existing test_status_for_existing_run path
    sm, store, *_ = setup
    await store.insert_run("r4", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    s = await sm.get_status("r4")
    assert s["state"] == "RUNNING"


async def test_list_runs_reaps(setup):
    sm, store, outputs, _ = setup
    await store.insert_run("r5", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    run_dir = outputs / "r5"
    run_dir.mkdir()
    (run_dir / "runner.pid").write_text("2147480000")
    runs = await sm.list_runs()
    assert runs[0]["state"] == "INTERRUPTED"


async def test_alive_pid_stale_heartbeat_not_reaped(setup, monkeypatch):
    # A live runner with a temporarily stale heartbeat must NOT be reaped.
    sm, store, outputs, db = setup
    await store.insert_run("ralive", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    conn = sqlite3.connect(str(db))
    conn.execute(
        "UPDATE sweep_runs SET heartbeat_at = ? WHERE run_id = 'ralive'",
        (_old_iso(120),),
    )
    conn.commit()
    conn.close()
    monkeypatch.setattr(
        "topdown_agent.runtime.experimentalist.agent_bridge._runner_pid_state",
        lambda _outputs_dir: "alive",
    )
    s = await sm.get_status("ralive")
    assert s["state"] == "RUNNING"


async def test_resume_allows_interrupted(setup, monkeypatch):
    sm, store, outputs, _ = setup
    await store.insert_run("r6", "{}", state="INTERRUPTED", thread_id=SWEEP_THREAD)
    run_dir = outputs / "r6"
    run_dir.mkdir()
    (run_dir / "config.yaml").write_text("run_id: r6\n")
    # stub the actual respawn so the test stays in-process
    async def _respawn(**_):
        await store.mark_started("r6")  # the simulated runner immediately obtains a slot
        return 12345

    monkeypatch.setattr(
        "topdown_agent.runtime.experimentalist.agent_bridge._respawn_runner", _respawn,
    )
    res = await sm.resume("r6")
    assert res.run_id == "r6"
    assert (await store.get_run("r6"))["state"] == "RUNNING"
