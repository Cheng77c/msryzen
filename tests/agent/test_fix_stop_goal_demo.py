"""Red->Green tests for Item 3: goal mode, startup/delete-undo recovery, and demo scheduler respect stop."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_controller, request_state, thread_stop, wake_delivery
from topdown_agent.api.app import app
from topdown_agent.api.demo_presets import DemoScheduler
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import deletion_gate, session_delete, state_db

TID = "11111111-1111-1111-1111-111111111111"
TID_B = "22222222-2222-2222-2222-222222222222"



class _NotFound(Exception):
    response = SimpleNamespace(status_code=404)


class _GoalFakeClient:
    def __init__(self, on_turn: Callable[[dict], dict] | None = None) -> None:
        self.on_turn = on_turn or (lambda _msg: {})
        self.metadata: dict = {}
        self.messages: list[dict] = []
        self.runs: list[dict] = []
        client = self

        class _Runs:
            async def list(self, thread_id: str, limit: int = 10, offset: int = 0) -> list[dict]:
                return list(reversed(client.runs))[offset:offset + limit]

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict:
                msg = kw["input"]["messages"][0]
                client.messages.append({"type": "human", "id": msg["id"], "content": msg["content"]})
                outcome = client.on_turn(msg) or {}
                n = len(client.runs) + 1
                if outcome.get("acted"):
                    client.messages.append({"type": "ai", "id": f"ai{n}",
                                            "tool_calls": [{"name": "bash", "id": f"c{n}"}]})
                else:
                    client.messages.append({"type": "ai", "id": f"ai{n}", "content": "ok"})
                if outcome.get("close"):
                    await asyncio.to_thread(goal_mode.set_status, TID, outcome["close"], "done")
                run = {
                    "run_id": f"r{n}",
                    "status": outcome.get("status", "success"),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "kwargs": {"input": kw["input"]},
                }
                client.runs.append(run)
                return {"run_id": run["run_id"]}

            async def join(self, thread_id: str, run_id: str) -> dict:
                return {}

            async def get(self, thread_id: str, run_id: str) -> dict:
                for run in client.runs:
                    if run["run_id"] == run_id:
                        return run
                raise _NotFound("404")

        class _Threads:
            async def get(self, thread_id: str) -> dict:
                return {"metadata": client.metadata}

            async def get_state(self, thread_id: str) -> dict:
                return {"values": {"messages": client.messages}, "tasks": []}

        self.runs_api, self.threads = _Runs(), _Threads()


class _SDK:
    def __init__(self, fake: _GoalFakeClient) -> None:
        self.runs = fake.runs_api
        self.threads = fake.threads


@pytest_asyncio.fixture(autouse=True)
async def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    deletion_gate.clear()
    yield tmp_path
    await goal_mode.shutdown()
    await _close_stores()
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    deletion_gate.clear()


async def _start_request(thread_id):
    database = await thread_stop._request_database(thread_id)
    async with database.write() as tx:
        await agent_requests.insert(tx, {
            "thread_id": thread_id, "request_id": f"req-{thread_id}", "state": "working",
            "opened_by": "user", "user_message_id": thread_id,
        })


def test_user_stop_and_cancel_pause_active_goal_and_resume_endpoint_rearms(_isolated: Path) -> None:
    asyncio.run(_start_request(TID))
    asyncio.run(_start_request(TID_B))
    with TestClient(app) as client:
        r_create = client.put(f"/threads/{TID}/goal", json={"objective": "Analyze samples"})
        assert r_create.status_code == 201
        assert r_create.json()["goal"]["status"] == "active"

        r_stop = client.post(f"/threads/{TID}/stop", json={"run_id": "run-1"})
        assert r_stop.status_code == 200
        assert asyncio.run(thread_stop.is_stopped(TID))
        assert (goal_mode.load(TID) or {}).get("status") == "paused"

        r_create_b = client.put(f"/threads/{TID_B}/goal", json={"objective": "Check QC"})
        assert r_create_b.status_code == 201
        r_cancel = client.post(f"/threads/{TID_B}/runs/run-2/cancel")
        assert r_cancel.status_code != 409
        assert asyncio.run(thread_stop.is_stopped(TID_B))
        assert (goal_mode.load(TID_B) or {}).get("status") == "paused"

        r_resume = client.patch(f"/threads/{TID}/goal", json={"status": "active"})
        assert r_resume.status_code == 200
        assert r_resume.json()["goal"]["status"] == "active"
        assert asyncio.run(thread_stop.is_stopped(TID))

        async def _can_rearm() -> tuple[bool, bool]:
            db = state_db.get_job_store().database
            async with db.read() as conn:
                req = await agent_requests.latest(conn, TID)
                pend = await wake_outbox.has_undelivered(conn, TID)
            assert req is not None
            snap = request_state.RequestSnapshot(state=request_state.RequestState(req["state"]))
            ok = request_state._can_open(
                snap,
                request_state.OpenSegment(
                    "seg-check", request_state.SegmentKind.GOAL_CONTINUE, req["updated_at"], goal_active=True,
                ),
            )
            return ok, pend

        can_open, has_outbox = asyncio.run(_can_rearm())
        assert can_open and has_outbox


def test_creating_a_goal_on_a_stopped_conversation_can_execute(_isolated: Path) -> None:
    from typing import TypedDict
    from uuid import uuid4

    from langgraph.graph import START, StateGraph

    from topdown_agent.agent import request_scope
    from topdown_agent.obs.segment_row import SegmentOutcome

    opened: list[str] = []

    class _Input(TypedDict):
        messages: list

    async def step(_state, config):
        opened.append(request_scope.segments.current(config).request_id)
        request_scope.segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    builder = StateGraph(_Input)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    graph = request_scope.compile_agent_graph(builder)

    async def run_goal_turn() -> None:
        class _Client:
            runs = threads = None

            async def get(self, _tid, run_id=None):
                return {"status": "success"} if run_id else {}

            async def list(self, _tid, **_kw):
                return []

            async def get_state(self, _tid):
                return {"values": {}}

            async def create(self, thread_id, _assistant, *, input, config, **_kw):
                rid = uuid4()
                cfg = dict(config or {})
                await graph.ainvoke(input, {**cfg, "run_id": rid,
                                            "configurable": {**cfg.get("configurable", {}), "thread_id": thread_id}})
                await asyncio.to_thread(goal_mode.set_status, thread_id, "complete", "done")
                return {"run_id": str(rid)}

        c = _Client()
        c.runs = c.threads = c
        db = state_db.get_job_store().database
        await ensure_open(db)
        await wake_delivery.deliver_pending(db, client=c, get_store=state_db.get_job_store, thread_id=TID)

    asyncio.run(_start_request(TID))
    with TestClient(app) as client:
        assert client.post(f"/threads/{TID}/stop", json={"run_id": "run-1"}).status_code == 200
        assert asyncio.run(thread_stop.is_stopped(TID))
        r_create = client.put(f"/threads/{TID}/goal", json={"objective": "Analyze samples"})
        assert r_create.status_code == 201
        assert r_create.json()["goal"]["status"] == "active"

    asyncio.run(run_goal_turn())
    assert len(opened) == 1
    assert opened[0] == f"req-{TID}"
    assert not asyncio.run(thread_stop.is_stopped(TID))

    async def read_reqs():
        async with state_db.get_job_store().database.read() as conn:
            req = await agent_requests.get(conn, f"req-{TID}")
            return req

    resumed_req = asyncio.run(read_reqs())
    assert (resumed_req["opened_by"], resumed_req["state"]) == ("user", "done")
    assert resumed_req["stopped_at"] is None


@pytest.mark.asyncio
async def test_stopped_active_goal_does_not_step_or_resume_or_undo_arm(_isolated: Path, persist_request_stop) -> None:
    await asyncio.to_thread(goal_mode.create, TID, "Analyze samples")
    await persist_request_stop(TID)
    await asyncio.to_thread(goal_mode.pause_on_stop, TID)
    fake = _GoalFakeClient()
    sdk = _SDK(fake)
    db = state_db.get_job_store().database

    assert await goal_mode.resume(sdk) == 0
    assert fake.runs == []

    await wake_delivery.deliver_pending(db, client=sdk, get_store=state_db.get_job_store, thread_id=TID)
    assert fake.runs == []

    sv = session_delete.Services(state_db.get_job_store(), client=sdk)
    await session_delete._abort(sv, TID)
    await wake_delivery.deliver_pending(db, client=sdk, get_store=state_db.get_job_store, thread_id=TID)
    assert fake.runs == []


@pytest.mark.asyncio
async def test_stopped_wrapup_goal_does_not_deliver_wrapup_after_stop_or_restart(
    _isolated: Path, persist_request_stop, monkeypatch: pytest.MonkeyPatch,
) -> None:
    created = await asyncio.to_thread(goal_mode.create, TID, "Finish report", origin="u-stop-wrap")
    await asyncio.to_thread(
        goal_mode.update,
        TID,
        lambda g: g.update({
            "status": "budget_paused",
            "limit": "tokens",
            "reason": "budget used up",
        }),
    )
    db = state_db.get_job_store().database
    async with db.write() as tx:
        await goal_controller.enqueue_goal_event_tx(tx, TID, created["goal_id"], "goal_closing", seq=1)
    monkeypatch.setattr(thread_stop, "session_exists", lambda _t: asyncio.sleep(0, result=True))
    await persist_request_stop(TID)
    await thread_stop.stop_by_user(TID)
    fake = _GoalFakeClient()
    sdk = _SDK(fake)

    assert await goal_mode.resume(sdk) == 0
    assert fake.runs == []

    await wake_delivery.deliver_pending(db, client=sdk, get_store=state_db.get_job_store, thread_id=TID)
    assert fake.runs == []
    async with db.read() as conn:
        assert await wake_outbox.has_undelivered(conn, TID) is False


@pytest.mark.asyncio
async def test_demo_scheduler_monitor_keeps_slot_of_stopped_thread_until_background_work_and_wake_are_done(
    _isolated: Path, monkeypatch: pytest.MonkeyPatch, persist_request_stop,
) -> None:
    tmp_path = _isolated
    store = state_db.get_thread_store()
    await store.initialize()
    await store.set_workspace(TID, str(tmp_path / "demo-ws"))
    await store.mark_demo(TID, str(tmp_path / "demo-ws"))

    job_store = state_db.get_job_store()
    await job_store.initialize()
    monkeypatch.setattr(
        job_store,
        "list_thread_unfinished_nodes",
        lambda _tid: asyncio.sleep(0, result=[SimpleNamespace(node_id="unfinished-1")]),
    )

    import sqlite3

    with sqlite3.connect(job_store._db_path) as conn:
        conn.execute(
            "INSERT INTO wake_outbox (notice_id, thread_id, event, facts_json, created_at) "
            "VALUES ('demo-job-1', ?, 'final', ?, '2026-11-21T00:00:00Z')",
            (TID, json.dumps({"job_id": "demo-job-1", "report": "held report"})),
        )
        conn.commit()

    class _DemoRuns:
        async def list(self, thread_id: str, limit: int = 20) -> list[dict]:
            return [{"run_id": "r1", "status": "interrupted"}]

    demo_client = SimpleNamespace(runs=_DemoRuns())
    scheduler = DemoScheduler()

    # A user stop ends only the turn: the unfinished job's completion notice will still wake
    # the agent, so a stopped demo thread keeps its slot exactly like a non-stopped one.
    await persist_request_stop(TID)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(scheduler.monitor(TID, demo_client), timeout=0.15)


@pytest.mark.asyncio
async def test_not_stopped_goal_mode_equivalence(_isolated: Path) -> None:
    from topdown_agent.repos import agent_segments

    turn = 0

    def on_turn(_msg: dict) -> dict:
        nonlocal turn
        turn += 1
        return {"acted": True} if turn == 1 else {"close": "complete"}

    await asyncio.to_thread(goal_mode.create, TID, "Complete analysis")
    fake = _GoalFakeClient(on_turn=on_turn)
    sdk = _SDK(fake)
    db = state_db.get_job_store().database
    await wake_delivery.deliver_pending(db, client=sdk, get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 1
    seg_row = {
        "run_id": fake.runs[0]["run_id"],
        "request_id": "req-eq-1",
        "thread_id": TID,
        "segment_kind": "goal_continue",
        "segment_mode": "continue",
        "started_at": "2026-11-24T00:00:00Z",
        "ended_at": "2026-11-24T00:00:01Z",
        "duration_ms": 50,
        "exit": "reply_done",
        "exit_code": None,
        "waiting_run_ids_json": "[]",
        "tool_calls": 1,
        "app_version": "0.1.0",
    }
    async with db.write() as tx:
        await tx.execute(
            "INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, '2026-11-24T00:00:00Z')", (TID,),
        )
        await agent_requests.insert(
            tx, {"request_id": "req-eq-1", "thread_id": TID, "state": "working", "opened_by": "goal"},
        )
        await agent_segments.insert(tx, seg_row)
        await goal_controller.apply_segment_end(tx, seg_row, None)
    await wake_delivery.deliver_pending(db, client=sdk, get_store=state_db.get_job_store, thread_id=TID)
    assert len(fake.runs) == 2
    assert (goal_mode.load(TID) or {}).get("status") == "complete"
