"""GET /thread-activity: the per-thread aggregation behind the sidebar's activity badges."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from topdown_agent.api.thread_activity import _iso, build_activity
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.models import NodeFact

T0 = "2026-10-02T01:00:00.000000Z"
T1 = "2026-10-02T02:00:00.000000Z"
T2 = "2026-10-02T03:00:00.000000Z"


def test_idle_thread_without_since_reports_its_last_end() -> None:
    out = build_activity({"a": {"status": "idle", "updated_at": "2026-10-02T01:00:00+00:00"}}, {}, {}, None)
    assert out == {"a": {"done_at": T0}}


def test_busy_thread_updated_at_is_not_an_end() -> None:
    out = build_activity({"a": {"status": "busy", "updated_at": T1}}, {}, {}, T2)
    assert out == {"a": {"status": "busy"}}


def test_delta_drops_idle_threads_with_nothing_new() -> None:
    threads = {"old": {"status": "idle", "updated_at": T0}, "new": {"status": "idle", "updated_at": T2}}
    assert set(build_activity(threads, {}, {}, T1)) == {"new"}


def test_waiting_and_background_work_always_reported() -> None:
    threads = {
        "ask": {"status": "interrupted", "updated_at": T0},
        "jobs": {"status": "idle", "updated_at": T0},
        "sweep": {"status": "idle", "updated_at": T0},
        "err": {"status": "error", "updated_at": T0},
    }
    out = build_activity(
        threads,
        {"jobs": {"running": 2, "finished_at": None, "last_status": None}},
        {"sweep": {"running": 1, "finished_at": None, "last_state": None}},
        T2,
    )
    assert out["ask"]["status"] == "interrupted"
    assert out["jobs"]["jobs"] == 2
    assert out["sweep"]["autosearch"] == 1
    # An old error is not news; it was reported when it happened.
    assert "err" not in out


def test_latest_end_across_sources_and_last_states() -> None:
    out = build_activity(
        {"a": {"status": "idle", "updated_at": T0}},
        {"a": {"running": 0, "finished_at": "2026-10-02 02:00:00", "last_status": "FAILED"}},
        {"a": {"running": 0, "finished_at": T2, "last_state": "COMPLETED"}},
        None,
    )
    assert out["a"] == {"done_at": T2, "jobs_last": "FAILED", "autosearch_last": "COMPLETED"}


def test_threads_unknown_to_langgraph_are_left_out() -> None:
    out = build_activity({}, {"gone": {"running": 1}}, {"gone": {"running": 1}}, None)
    assert out == {}


def test_iso_normalises_spellings() -> None:
    assert _iso("2026-10-02T01:00:00Z") == T0
    assert _iso("2026-10-02 09:00:00+08:00") == T0
    assert _iso("garbage") is None


@pytest.mark.asyncio
async def test_job_store_groups_tool_runs_by_thread(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    await seed_thread(store, "t1")
    await store.ensure_lineage_root("r1", "/d/a.raw", thread_id="t1")
    for nid, status in (("n1", "RUNNING"), ("n2", "COMPLETED"), ("n3", "FAILED")):
        await store.insert_node(NodeFact(
            node_id=nid, root_id="r1", parent_node_id=None, job_group_id=None,
            tool="topfd", params={}, status=status, inputs=[],
        ))
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET finished_at = ? WHERE node_id = 'n2'", (T1,))
        await db.execute("UPDATE nodes SET finished_at = ? WHERE node_id = 'n3'", (T2,))
    act = await store.thread_job_activity()
    assert act == {"t1": {"running": 1, "finished_at": T2, "last_status": "FAILED"}}
    await store.close()


@pytest.mark.asyncio
async def test_sweep_manager_reports_running_and_latest_end(tmp_path: Path) -> None:
    db = state_db_file(tmp_path)
    js = await make_job_store(tmp_path)
    store = ExperimentalistStore(js)
    (tmp_path / "out").mkdir()
    sm = SweepManager(store=store, db_path=db, outputs_root=tmp_path / "out")
    await seed_thread(js, "t1")
    await store.insert_run("live", json.dumps({}), state="RUNNING", thread_id="t1")
    await store.insert_run("done", json.dumps({}), state="RUNNING", thread_id="t1")
    await store.update_run_state("done", "COMPLETED", finished_at=True, expected_state="RUNNING")
    act = await sm.thread_activity()
    assert set(act) == {"t1"}
    assert act["t1"]["running"] == 1
    assert act["t1"]["last_state"] == "COMPLETED"
    assert act["t1"]["finished_at"]
    await js.close()


def test_interrupted_without_interrupts_is_not_awaiting_approval() -> None:
    # A SIGKILLed run leaves status "interrupted" with no pending interrupt: nothing to approve.
    threads = {
        "ghost": {"status": "interrupted", "interrupts": {}, "updated_at": T2},
        "ask": {"status": "interrupted", "interrupts": {"t1": [{"value": "x"}]}, "updated_at": T0},
    }
    out = build_activity(threads, {}, {}, T1)
    assert "status" not in out["ghost"]
    assert out["ask"]["status"] == "interrupted"


def test_compact_entry_adds_non_ended_state_and_wake_pending() -> None:
    threads = {
        "run": {"status": "idle", "updated_at": T0},
        "appr": {"status": "idle", "updated_at": T0},
        "bg": {"status": "idle", "updated_at": T0},
        "done_wake": {"status": "idle", "updated_at": T0},
        "done_quiet": {"status": "idle", "updated_at": T0},
    }
    request_states = {
        "run": "working",
        "appr": "waiting_approval",
        "bg": "waiting_background",
        "done_wake": "done",
        "done_quiet": "stopped",
    }
    out = build_activity(
        threads,
        {},
        {},
        T2,
        request_states=request_states,
        wake_pending_threads={"done_wake", "unknown"},
    )
    assert out == {
        "run": {"done_at": T0, "state": "running"},
        "appr": {"done_at": T0, "state": "waiting_approval"},
        "bg": {"done_at": T0, "state": "waiting_background"},
        "done_wake": {"done_at": T0, "wake_pending": True},
    }


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ([{"status": "pending"}], "pending"),
        ([{"status": "pending"}, {"status": "success"}], "pending"),
        ([{"status": "pending"}, {"status": "running"}], "running"),
        ([{"status": "running"}], "running"),
        ([{"status": "success"}], None),
    ],
)
def test_focus_run_status_distinguishes_pending_from_running(runs, expected) -> None:
    from topdown_agent.api.thread_activity import _focus_run_status

    assert _focus_run_status(runs) == expected


def test_thread_activity_focus_reports_pending_run_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from tests.helpers.state import state_env
    from topdown_agent.api import thread_activity
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)

    async def _fake_threads(_request, _graph_id):
        return {"t-pend": {"status": "busy", "updated_at": T0}}

    async def _fake_runs(_request, tid):
        return [{"status": "pending"}, {"status": "success"}] if tid == "t-pend" else []

    class _NoSweeps:
        async def thread_activity(self):
            return {}

    async def _fake_sweeps():
        return _NoSweeps()

    monkeypatch.setattr(thread_activity, "_langgraph_threads", _fake_threads)
    monkeypatch.setattr(thread_activity, "_langgraph_thread_runs", _fake_runs)
    monkeypatch.setattr(thread_activity, "get_sweep_manager", _fake_sweeps)

    app = FastAPI()
    app.include_router(thread_activity.router)
    try:
        with TestClient(app) as client:
            resp = client.get("/thread-activity", params={"thread_id": "t-pend"})
            assert resp.status_code == 200
            assert resp.json()["focus"]["run_status"] == "pending"
    finally:
        asyncio.run(state_db.aclose_stores())

