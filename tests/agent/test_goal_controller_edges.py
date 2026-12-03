"""Edge-case wiring tests for D-542 goal controller rework (ra2-1, ra2-2, ra2-3)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, StateGraph

from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import (
    goal_controller,
    reason_steps,
    request_scope,
    thread_stop,
    wake,
    wake_delivery,
)
from topdown_agent.agent.request_state import ExitCode, SegmentExit
from topdown_agent.agent.state import AgentState
from topdown_agent.api import deps
from topdown_agent.api.goal import router as goal_router
from topdown_agent.obs.usage import Usage
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import deletion_gate, state_db

TID = "11111111-1111-1111-1111-111111111111"


def _fake_delivery_client():
    created_runs: list[dict] = []

    class _FakeRuns:
        async def list(self, thread_id: str, limit: int = 20):
            return []

        async def create(
            self, thread_id: str, assistant_id: str, *, input: dict, config: dict, multitask_strategy: str,
        ):
            created_runs.append({"thread_id": thread_id, "input": input, "config": config})
            return {"run_id": f"lg-{len(created_runs)}"}

    class _FakeThreads:
        async def get(self, thread_id: str):
            return {"thread_id": thread_id, "metadata": {"ui_lang": "en"}}

        async def get_state(self, thread_id: str):
            return {"values": {"messages": []}}

        async def update_state(self, thread_id: str, values: dict):
            pass

    return SimpleNamespace(runs=_FakeRuns(), threads=_FakeThreads()), created_runs


async def _invoke_sys_node(db, run_id: str, req_id: str, fn) -> None:
    b = StateGraph(AgentState)
    b.add_node("work", fn)
    b.add_edge(START, "work")
    compiled = request_scope.compile_agent_graph(b, database=db)
    await compiled.ainvoke(
        {"messages": [HumanMessage(
            id=f"{wake.NOTICE_ID_PREFIX}{run_id}", content="Go",
            additional_kwargs={"system_event": {
                "v": 1, "kind": "goal_continue", "mode": "continue", "request_id": req_id,
            }},
        )]},
        {"configurable": {"thread_id": TID}, "run_id": run_id},
    )


@pytest.mark.asyncio
async def test_ra2_1_put_goal_bg_drops_continue_keeps_closing_and_blocks_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-1: active non-enqueue exit drops goal_continue (keeps closing); delivery skips wait/claim."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        g = await asyncio.to_thread(goal_mode.create, TID, "Wait bg cleanly")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="gc-keep-close", thread_id=TID, request_id=None, event="goal_closing",
            )

        async def _submit_bg(_state, config):
            seg = request_scope.segments.current(config)
            async with store.database.write() as tx:
                await tx.execute(
                    "INSERT INTO runs (run_id, kind, panel, job_group_id, thread_id, request_id, state, "
                    "notify, submitted_at) VALUES ('bg-1', 'workflow', 'bottom-up', 'grp-bg1', ?, ?, 'RUNNING', "
                    "1, '2027-01-01T00:00:00Z')",
                    (TID, seg.request_id),
                )
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.WAITING_BACKGROUND, waiting_run_ids=("bg-1",))
            return {"messages": [AIMessage(content="submitted job")]}

        b = StateGraph(AgentState)
        b.add_node("work", _submit_bg)
        b.add_edge(START, "work")
        await request_scope.compile_agent_graph(b, database=store.database).ainvoke(
            {"messages": [HumanMessage(id="u-bg-first", content="Start bg")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-u-bg-1"},
        )
        async with store.database.write() as tx:
            rows = await wake_outbox.pending(tx, thread_id=TID)
            pending_events = [r["event"] for r in rows]
            await wake_outbox.mark_delivered(tx, "gc-keep-close", "history")
            await wake_outbox.enqueue(
                tx, notice_id="gc-stale-bg", thread_id=TID, request_id=None, event="goal_continue",
            )
        assert pending_events == ["goal_closing"]

        fake_client, created_runs = _fake_delivery_client()
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert created_runs == []

        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-claim-done", "thread_id": TID, "opened_by": "goal", "state": "done",
            })
            await tx.execute("UPDATE runs SET state = 'COMPLETED' WHERE run_id = 'bg-1'")
            gr = await goals_repo.get(tx, g["goal_id"])
            assert gr is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "cl-wait", "goal_id": g["goal_id"], "segment_run_id": "run-u-bg-1",
                "ledger_version": 0, "evidence_json": "{}", "signatures_json": "{}",
            }, expect_rev=int(gr["rev"]))
            await wake_outbox.enqueue(
                tx, notice_id="gc-stale-claim", thread_id=TID, request_id=None, event="goal_continue",
            )
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert created_runs == []
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_ra2_1_superseded_goal_continue_falls_back_without_crashing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-1: GOAL_CONTINUE targeting a superseded request falls back instead of crashing."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Continue after supersede", origin="u-sup")
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-sup-old", "thread_id": TID, "opened_by": "goal", "state": "superseded",
            })
            await agent_requests.insert(tx, {
                "request_id": "req-u-newer", "thread_id": TID, "opened_by": "user",
                "user_message_id": "u-newer", "state": "done",
            })

        async def _cont(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.input_tokens = 90
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="continued ok")]}

        await _invoke_sys_node(store.database, "run-gc-sup", "req-sup-old", _cont)
        assert goal_mode.load(TID)["turns"] == 1
        async with store.database.read() as conn:
            latest = await agent_requests.latest(conn, TID)
            assert (await agent_requests.get(conn, "req-u-newer"))["state"] == "superseded"
        assert latest is not None and latest["state"] == "done" and latest["opened_by"] == "goal"
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_ra2_2_mid_segment_stop_books_tokens_and_enqueues_no_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-2: mid-segment stop clearing current_run_id still accounts tokens without queueing."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Mid-segment stop accounting", origin="u-stop-init")
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-stop-seg", "thread_id": TID, "opened_by": "goal", "state": "done",
            })
        monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))

        async def _stop_mid_turn(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.add_model_response(
                "m", "m", "p", Usage(input_tokens=400, output_tokens=100, cache_read_tokens=50),
            )
            await thread_stop.stop_by_user(TID)
            return reason_steps.halt_for_user_stop(config)

        await _invoke_sys_node(store.database, "run-mid-stop", "req-stop-seg", _stop_mid_turn)
        after = goal_mode.load(TID)
        assert after is not None and after["status"] == "paused" and after["cause"] == "stop"
        assert after["turns"] == 1 and after["tokens"] == 450 and after["tokens_total_incl_cache"] == 500
        assert after["tokens_while_paused"] == 0
        async with store.database.read() as conn:
            seg_row = await agent_segments.get_by_run_id(conn, "run-mid-stop")
            assert seg_row is not None and seg_row["exit"] == "stopped"
            assert await wake_outbox.has_undelivered(conn, TID) is False
        assert goal_controller.account(after, dict(seg_row)) == after
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_ra2_3_goal_end_records_stopped_goal_end_on_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-3: POST /goal/end makes halt_for_user_stop write STOPPED/GOAL_END on the segment."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    deps.clear_sweep_manager()
    deletion_gate.clear()
    app = FastAPI()
    app.include_router(goal_router)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "End in flight", origin="u-ge")

        async def _work_end(_state, config):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test",
            ) as client:
                resp = await client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": False})
                assert resp.status_code == 200
            return reason_steps.halt_for_user_stop(config)

        b = StateGraph(AgentState)
        b.add_node("work", _work_end)
        b.add_node("finalize", lambda _s: {})
        b.add_edge(START, "work")
        await request_scope.compile_agent_graph(b, database=store.database).ainvoke(
            {"messages": [HumanMessage(id="u-ge", content="Run")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-ge-halt"},
        )
        async with store.database.read() as conn:
            row = await agent_segments.get_by_run_id(conn, "run-ge-halt")
            req = await agent_requests.get(conn, "req-u-ge")
        assert row is not None and row["exit"] == SegmentExit.STOPPED
        assert row["exit_code"] == ExitCode.GOAL_END
        assert req is not None and req["last_exit_code"] == ExitCode.GOAL_END
    finally:
        deps.clear_sweep_manager()
        deletion_gate.clear()
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_ra2_3_goal_end_abort_and_subsequent_user_stop_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-3: abort via RunStoppedByUser records GOAL_END; later user stop records USER_STOP."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))
    deps.clear_sweep_manager()
    deletion_gate.clear()
    app = FastAPI()
    app.include_router(goal_router)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Abort on goal/end", origin="u-ge2")

        async def _abort_work(_state):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test",
            ) as client:
                with thread_stop.run_scope(TID):
                    task = asyncio.create_task(client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": False}))
                    try:
                        await thread_stop.await_abortable(TID, asyncio.sleep(5))
                    finally:
                        resp = await task
                        assert resp.status_code == 200
            return {"messages": [AIMessage(content="unreachable")]}

        b = StateGraph(AgentState)
        b.add_node("work", _abort_work)
        b.add_edge(START, "work")
        g = request_scope.compile_agent_graph(b, database=store.database)
        with pytest.raises(thread_stop.RunStoppedByUser):
            await g.ainvoke(
                {"messages": [HumanMessage(id="u-ge2", content="Go")]},
                {"configurable": {"thread_id": TID}, "run_id": "run-ge-abort"},
            )

        async def _user_stop_work(_state, config):
            await thread_stop.stop_by_user(TID)
            return reason_steps.halt_for_user_stop(config)

        b2 = StateGraph(AgentState)
        b2.add_node("work", _user_stop_work)
        b2.add_node("finalize", lambda _s: {})
        b2.add_edge(START, "work")
        await request_scope.compile_agent_graph(b2, database=store.database).ainvoke(
            {"messages": [HumanMessage(id="u-stop2", content="Again")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-user-stop2"},
        )
        async with store.database.read() as conn:
            r_abort = await agent_segments.get_by_run_id(conn, "run-ge-abort")
            r_user = await agent_segments.get_by_run_id(conn, "run-user-stop2")
        assert r_abort is not None and (r_abort["exit"], r_abort["exit_code"]) == ("stopped", ExitCode.GOAL_END)
        assert r_user is not None and (r_user["exit"], r_user["exit_code"]) == ("stopped", ExitCode.USER_STOP)
    finally:
        deps.clear_sweep_manager()
        deletion_gate.clear()
        await store.close()
        await state_db.aclose_stores()
