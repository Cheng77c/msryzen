"""Request transitions, startup reconciliation, and stopped goal resumption."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt

from tests.helpers.state import state_env
from topdown_agent.agent import (
    goal,
    goal_controller,
    goal_store,
    request_scope,
    request_state,
    run_wake,
    thread_stop,
    wake_delivery,
)
from topdown_agent.agent.finalize import make_finalize_node
from topdown_agent.agent.state import AgentState
from topdown_agent.api.app import app
from topdown_agent.api.thread_gate import ThreadWriteGate
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.obs.segment_row import SegmentOutcome
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import state_db

THREAD = "11111111-1111-1111-1111-111111111111"
REQUEST = "req-user-message"
BEFORE = "2026-11-20T10:00:00.000000Z"
AFTER = "2026-11-20T10:01:00.000000Z"


@pytest.fixture
async def database(tmp_path, monkeypatch):
    await state_db.aclose_stores()
    state_env(monkeypatch, tmp_path)
    database = state_db.get_job_store().database
    await ensure_open(database)
    yield database
    await goal.shutdown()
    await state_db.aclose_stores()


async def _seed(tx, state, *, thread_id=THREAD, request_id=REQUEST, **fields):
    return await agent_requests.insert(tx, {
        "thread_id": thread_id, "request_id": request_id, "opened_by": "user",
        "user_message_id": request_id.removeprefix("req-"), "state": state,
        "stopped_at": BEFORE if state == "stopped" else None, **fields,
    })


def _event(event, detail):
    if event == "new":
        kind = "goal_continue" if detail in {"goal", "goal_inactive"} else detail
        opened_by = "goal" if kind == "goal_continue" else detail
        return request_state.OpenRequest(
            request_state.OpenSegment("run", request_state.SegmentKind(kind), AFTER, goal_active=detail == "goal"),
            THREAD, opened_by, "user-message" if detail == "user" else None,
        )
    if event in {"wake", "goal_continue", "goal_closing", "approval_resume", "other"}:
        extra = {"goal_closing": True} if detail == "closing" else {}
        return request_state.OpenSegment(
            "run", request_state.SegmentKind(event), AFTER,
            goal_active=detail not in {"inactive", "closing"}, **extra,
        )
    if event == "end":
        outcome = SegmentOutcome(detail, "USER_STOP" if detail == "stopped" else None)
        return request_state.SegmentEnded(outcome, AFTER)
    return {
        "supersede": request_state.Supersede,
        "stop": request_state.UserStop,
        "reconcile": request_state.ReconcileLost,
    }[event](AFTER)


@pytest.mark.parametrize(("state", "event", "detail", "expected"), [
    (None, "new", "user", "working"),
    (None, "new", "goal", "working"),
    (None, "new", "goal_inactive", None),
    (None, "new", "wake", "working"),
    ("waiting_background", "supersede", None, "superseded"),
    ("waiting_background", "wake", None, "working"),
    ("done", "wake", None, "working"),
    ("stopped", "wake", None, "working"),
    ("waiting_user", "wake", None, "working"),
    ("error", "wake", None, "working"),
    ("waiting_approval", "approval_resume", None, "working"),
    ("stopped", "approval_resume", None, None),
    ("waiting_approval", "wake", None, None),
    ("waiting_approval", "other", None, None),
    ("done", "goal_continue", None, "working"),
    ("waiting_background", "goal_continue", None, "working"),
    ("error", "goal_closing", None, None),
    ("error", "goal_closing", "closing", "working"),
    ("waiting_user", "goal_closing", "closing", "working"),
    ("done", "goal_closing", None, None),
    ("done", "goal_closing", "closing", "working"),
    ("done", "goal_continue", "inactive", None),
    ("stopped", "goal_continue", "resumed", "working"),
    ("stopped", "goal_continue", "inactive", None),
    ("stopped", "goal_closing", "resumed", None),
    ("stopped", "goal_closing", "closing", None),
    ("working", "end", "reply_done", "done"),
    ("working", "end", "waiting_background", "waiting_background"),
    ("working", "end", "waiting_approval", "waiting_approval"),
    ("working", "end", "waiting_user", "waiting_user"),
    ("working", "end", "limit", "waiting_user"),
    ("working", "end", "error", "error"),
    ("working", "stop", None, "stopped"),
    ("stopped", "end", "stopped", "stopped"),
    ("stopped", "end", "reply_done", "stopped"),
    ("waiting_background", "stop", None, "stopped"),
    ("waiting_approval", "stop", None, "stopped"),
    ("waiting_user", "stop", None, "stopped"),
    ("working", "reconcile", None, "error"),
])
async def test_request_transition_table(database, state, event, detail, expected):
    async with database.write() as tx:
        original = await _seed(tx, state) if state is not None else None
        revision = original["rev"] if original is not None else None
        if expected is None:
            with pytest.raises(request_state.IllegalRequestTransition):
                await agent_requests.transition(tx, REQUEST, _event(event, detail), expect_rev=revision)
            current = await agent_requests.get(tx, REQUEST)
            assert (None if current is None else dict(current)) == (None if original is None else dict(original))
            return
        row = await agent_requests.transition(tx, REQUEST, _event(event, detail), expect_rev=revision)
    assert row["state"] == expected
    assert row["stopped_at"] == (AFTER if event == "stop" else BEFORE if expected == "stopped" else None)
    if expected == "working":
        assert row["current_run_id"] == "run"
    if event == "end" and state == "stopped":
        assert dict(row) == dict(original)


async def test_concurrent_transition_rev_conflict(database):
    async with database.write() as tx:
        row = await _seed(tx, "waiting_background")

    async def write(event):
        async with database.write() as tx:
            return await agent_requests.transition(tx, REQUEST, event, expect_rev=row["rev"])

    results = await asyncio.gather(
        write(_event("wake", None)), write(_event("supersede", None)), return_exceptions=True,
    )
    assert sum(isinstance(result, agent_requests.StaleRequestRevisionError) for result in results) == 1
    winner, = [result for result in results if not isinstance(result, BaseException)]
    async with database.read() as conn:
        actual = await agent_requests.get(conn, REQUEST)
    assert dict(actual) == dict(winner)
    assert actual["rev"] == row["rev"] + 1


async def test_startup_reconcile_marks_segment_lost(database):
    async with database.write() as tx:
        orphan = await _seed(tx, "working", current_run_id="lost", current_segment_kind="user",
                             current_segment_started_at=BEFORE)
        live = await _seed(tx, "working", thread_id="live", request_id="req-live")
        waiting = await _seed(tx, "waiting_approval", thread_id="approval", request_id="req-approval")
        assert await agent_requests.reconcile_on_startup(tx, {"live"}) == 1
        assert await agent_requests.reconcile_on_startup(tx, {"live"}) == 0
    async with database.read() as conn:
        recovered = await agent_requests.get(conn, REQUEST)
        assert dict(await agent_requests.get(conn, "req-live")) == dict(live)
        assert dict(await agent_requests.get(conn, "req-approval")) == dict(waiting)
    assert recovered["state"] == "error"
    assert recovered["last_exit"] == "error"
    assert recovered["last_exit_code"] == "SEGMENT_LOST"
    assert recovered["current_run_id"] is None
    assert recovered["rev"] == orphan["rev"] + 1


def _graph(database, node, *, checkpointer=None):
    from typing import TypedDict

    class Input(TypedDict):
        messages: list

    builder = StateGraph(Input)
    builder.add_node("step", node)
    builder.add_edge(START, "step")
    return request_scope.compile_agent_graph(builder, checkpointer=checkpointer, database=database)


async def test_waiting_approval_resumes_after_startup_reconcile(database):
    from langgraph.checkpoint.memory import MemorySaver

    async def approve(_state, config):
        seg = request_scope.segments.current(config)
        seg.exit_hint = SegmentOutcome("waiting_approval")
        assert interrupt({"approval": "required"}) is True
        seg.outcome = SegmentOutcome("reply_done")
        return {}

    graph = _graph(database, approve, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": THREAD}}
    await graph.ainvoke({"messages": [{"type": "human", "id": "user-message", "content": "Run"}]}, cfg)
    async with database.write() as tx:
        assert await agent_requests.reconcile_on_startup(tx, set()) == 0
    await graph.ainvoke(Command(resume=True), cfg)
    async with database.read() as conn:
        rows = await agent_segments.for_request(conn, REQUEST)
    assert [(row["segment_kind"], row["exit"]) for row in rows] == [
        ("user", "waiting_approval"), ("approval_resume", "reply_done"),
    ]


class _GoalClient:
    def __init__(self, database):
        self.runs = self.threads = self
        self.opened = []
        self.graph = _graph(database, self._observe_open)
        self.database = database

    async def _observe_open(self, _state, config):
        async with self.database.read() as conn:
            self.opened.append(await agent_requests.get(conn, REQUEST))
        request_scope.segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    async def get(self, _thread_id, run_id=None):
        return {"status": "success"} if run_id else {}

    async def list(self, _thread_id, **_kwargs):
        return []

    async def get_state(self, _thread_id):
        return {"values": {}}

    async def create(self, thread_id, _assistant, *, input, config, **_kwargs):
        run_id = uuid4()
        cfg = dict(config or {})
        await self.graph.ainvoke(input, {**cfg, "run_id": run_id,
                                        "configurable": {**cfg.get("configurable", {}), "thread_id": thread_id}})
        await asyncio.to_thread(goal.set_status, thread_id, "complete")
        return {"run_id": str(run_id)}


async def _run_controller(database, _monkeypatch=None):
    client = _GoalClient(database)
    store_stub = SimpleNamespace(database=database)
    await wake_delivery.deliver_pending(
        database, client=client, get_store=lambda: store_stub, thread_id=THREAD,
    )
    return client.opened


async def _patch_active():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.patch(f"/threads/{THREAD}/goal", json={"status": "active"})


async def test_stop_before_goal_pause_does_not_open_segment(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
    async with database.write() as tx:
        stopped = await _seed(tx, "stopped")
    await asyncio.to_thread(goal.pause_on_stop, THREAD)
    assert await _run_controller(database, monkeypatch) == []
    async with database.read() as conn:
        assert dict(await agent_requests.get(conn, REQUEST)) == dict(stopped)


async def test_goal_resume_opens_segment_and_clears_stopped_at(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
    await asyncio.to_thread(goal.pause_on_stop, THREAD)
    async with database.write() as tx:
        await _seed(tx, "stopped")
    result = await _patch_active()
    assert result.status_code == 200
    assert result.json()["goal"]["status"] == "active"
    opened, = await _run_controller(database, monkeypatch)
    assert (opened["state"], opened["current_segment_kind"], opened["stopped_at"]) == (
        "working", "goal_continue", None,
    )
    async with database.read() as conn:
        assert [row["segment_kind"] for row in await agent_segments.for_request(conn, REQUEST)] == ["goal_continue"]


async def test_goal_paused_by_stop_does_not_open_segment(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
    await asyncio.to_thread(goal.pause_on_stop, THREAD)
    async with database.write() as tx:
        stopped = await _seed(tx, "stopped")
    assert await _run_controller(database, monkeypatch) == []
    async with database.read() as conn:
        assert dict(await agent_requests.get(conn, REQUEST)) == dict(stopped)


@pytest.fixture
async def approval_checkpoint(database, monkeypatch):
    async with database.write() as tx:
        await _seed(tx, "waiting_approval")
    monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))
    state = {"values": {"request_id": REQUEST}, "tasks": [{"interrupts": [{"value": {"approval_id": "a"}}]}]}
    client = SimpleNamespace(
        threads=SimpleNamespace(get_state=AsyncMock(return_value=state), get=AsyncMock(return_value={})),
        runs=SimpleNamespace(list=AsyncMock(return_value=[])),
    )
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    return client


@pytest.fixture
async def post_user_message(database):
    async def reply(_state, config):
        request_scope.segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    graph = _graph(database, reply)
    server = FastAPI()

    @server.post("/threads/{thread_id}/runs")
    async def start(thread_id: str, body: dict):
        await graph.ainvoke(body["input"], {"configurable": {"thread_id": thread_id}})
        return {"accepted": True}

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=ThreadWriteGate(server)),
                                 base_url="http://test") as client:
        async def post():
            return await client.post(f"/threads/{THREAD}/runs", json={
                "input": {"messages": [{"type": "human", "id": "next", "content": "Next question"}]},
            })

        yield post


async def test_user_message_opens_request_after_stopping_an_approval(database, approval_checkpoint, post_user_message):
    assert await thread_stop.stop_by_user(THREAD) == 0
    response = await post_user_message()
    assert response.status_code == 200
    async with database.read() as conn:
        assert (await agent_requests.get(conn, REQUEST))["state"] == "superseded"
        segment, = await agent_segments.for_request(conn, "req-next")
    assert segment["segment_kind"] == "user"


async def test_job_wake_is_free_after_stopping_an_approval(approval_checkpoint):
    assert await thread_stop.stop_by_user(THREAD) == 0
    assert await run_wake._check(approval_checkpoint, THREAD, "notice-id") == "free"


async def test_user_message_gets_409_while_its_thread_waits_for_approval(approval_checkpoint, post_user_message):
    response = await post_user_message()
    assert response.status_code == 409
    assert response.json()["code"] == "APPROVAL_PENDING"


async def _insert_job(tx, run_id, state, *, thread_id=THREAD, request_id=None):
    await tx.execute(
        "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, panel, state, submitted_at) "
        "VALUES (?, 'workflow', ?, ?, ?, 'bottom-up', ?, ?)",
        (run_id, thread_id, request_id, f"group-{run_id}", state, BEFORE),
    )


def _finalizing_graph(database, prepare, *, checkpointer=None, sweeps_reply=""):
    adapter = SimpleNamespace(
        get_workspace_for_thread=AsyncMock(return_value=None),
        build_active_sweeps_block=AsyncMock(return_value=sweeps_reply),
    )
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", lambda _: {})
    builder.add_node("finalize", make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "finalize")
    builder.add_edge("compact", "finalize")
    return request_scope.compile_agent_graph(builder, checkpointer=checkpointer, database=database)


@pytest.mark.parametrize(("job_state", "exit_name", "waiting_ids"), [
    ("RUNNING", "waiting_background", '["current"]'),
    ("NEEDS_DECISION", "reply_done", "[]"),
])
async def test_finalize_waits_only_for_jobs_in_flight_for_its_request(database, job_state, exit_name, waiting_ids):
    async def prepare(_state, config):
        current = request_scope.segments.current(config)
        async with database.write() as tx:
            await _seed(tx, "superseded", request_id="req-other")
            await _insert_job(tx, "other", "QUEUED", request_id="req-other")
            await _insert_job(tx, "current", job_state, request_id=current.request_id)
        return {"messages": [AIMessage(content="I have the result.")]}

    graph = _finalizing_graph(database, prepare)
    await graph.ainvoke({"messages": [HumanMessage(id="user-message", content="Run")]},
                        {"configurable": {"thread_id": THREAD}})
    async with database.read() as conn:
        row, = await agent_segments.for_request(conn, REQUEST)
    assert (row["exit"], row["waiting_run_ids_json"]) == (exit_name, waiting_ids)


@pytest.mark.parametrize("at_limit", [True, False])
async def test_gate_applies_the_thread_quota_to_active_runs(database, tmp_path, at_limit):
    from tests.agent.test_permission_gating import _build_graph, _tool_call_response
    from topdown_agent.agent.permissions import MAX_ACTIVE_JOBS

    async with database.write() as tx:
        for index in range(MAX_ACTIVE_JOBS - 2):
            await _insert_job(tx, f"busy-{index}", "RUNNING")
        await _insert_job(tx, "unrelated", "RUNNING", thread_id="another-thread")
        await _insert_job(tx, "needs-user", "NEEDS_DECISION")
        await _insert_job(tx, "last", "QUEUED" if at_limit else "COMPLETED")
    graph = _build_graph(tmp_path, _tool_call_response("run_workflow", {"action": "start"}))
    cfg = {"configurable": {"thread_id": THREAD}}
    await graph.ainvoke(
        {"messages": [HumanMessage(content="Run the workflow")], "approval_mode": "interactive"}, cfg,
    )
    snapshot = await graph.aget_state(cfg)
    assert (snapshot.values["pending_approval"]["category"] == "quota:active_jobs") is at_limit


@pytest.mark.parametrize(("last_exit", "last_exit_code", "goal_active", "expected"), [
    ("limit", "GOAL_TURN_CALLS", True, "working"),
    ("limit", "TURN_ROUND_LIMIT", True, "working"),
    ("limit", "STEP_BUDGET", True, "working"),
    ("limit", "RECURSION_LIMIT", True, "working"),
    ("limit", "GOAL_REPEAT", True, "working"),
    ("limit", "GOAL_TOKENS", True, "working"),
    ("waiting_user", "ESCALATED", True, "working"),
    ("waiting_user", "ESCALATED", False, None),
    ("reply_done", None, True, "working"),
    ("reply_done", None, False, None),
])
async def test_goal_continue_from_waiting_user_when_goal_active(
    database, last_exit, last_exit_code, goal_active, expected,
):
    detail = None if goal_active else "inactive"
    async with database.write() as tx:
        original = await _seed(tx, "waiting_user", last_exit=last_exit, last_exit_code=last_exit_code)
        if expected is None:
            with pytest.raises(request_state.IllegalRequestTransition):
                await agent_requests.transition(
                    tx, REQUEST, _event("goal_continue", detail), expect_rev=original["rev"],
                )
            assert dict(await agent_requests.get(tx, REQUEST)) == dict(original)
            return
        row = await agent_requests.transition(tx, REQUEST, _event("goal_continue", detail), expect_rev=original["rev"])
    assert row["state"] == expected


@pytest.mark.parametrize(("limit_code", "opens"), [
    ("GOAL_TURN_CALLS", True),
    ("TURN_ROUND_LIMIT", True),
    ("STEP_BUDGET", True),
    ("GOAL_TOKENS", False),
])
async def test_goal_continues_after_limit_when_goal_is_active(database, monkeypatch, limit_code, opens):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")

    async def hit_limit(_state, config):
        request_scope.segments.current(config).outcome = SegmentOutcome("limit", limit_code)
        return {}

    graph = _graph(database, hit_limit)
    await graph.ainvoke({"messages": [{"type": "human", "id": "user-message", "content": "Run"}]},
                        {"configurable": {"thread_id": THREAD}})
    if opens:
        opened, = await _run_controller(database, monkeypatch)
        assert (opened["state"], opened["current_segment_kind"]) == ("working", "goal_continue")
        return
    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke({"messages": [{"type": "human", "id": f"{goal.NOTICE_ID_PREFIX}1", "content": "Go"}]},
                            {"configurable": {"thread_id": THREAD}})


async def test_goal_closing_opens_from_waiting_user_when_budget_paused_has_wrapup(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples", max_tokens=100, origin="u-close")
    await asyncio.to_thread(
        goal.update, THREAD,
        lambda g: g.update({
            "status": "budget_paused",
            "limit": "tokens",
            "tokens": 100,
        }),
    )
    async with database.write() as tx:
        await _seed(tx, "waiting_user", last_exit="limit", last_exit_code="GOAL_TOKENS")

    async def finish_closing(_state, config):
        request_scope.segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    graph = _graph(database, finish_closing)
    await graph.ainvoke(
        {
            "messages": [{
                "type": "human",
                "id": f"{goal.NOTICE_ID_PREFIX}close",
                "content": "Closing",
                "additional_kwargs": {"system_event": {"v": 1, "kind": "goal_closing", "mode": "report"}},
            }],
        },
        {"configurable": {"thread_id": THREAD}},
    )
    async with database.read() as conn:
        req = await agent_requests.get(conn, REQUEST)
    assert req is not None and req["state"] == "done" and req["current_segment_kind"] is None


async def test_goal_closing_rejected_for_active_goal_without_wrapup(database):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
    async with database.write() as tx:
        await _seed(tx, "done")

    async def step(_state, config):
        raise AssertionError(f"closing node must not execute for {config}")

    graph = _graph(database, step)
    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke(
            {
                "messages": [{
                    "type": "human",
                    "id": f"{goal.NOTICE_ID_PREFIX}late-close",
                    "content": "Closing",
                    "additional_kwargs": {"system_event": {"v": 1, "kind": "goal_closing", "mode": "report"}},
                }],
            },
            {"configurable": {"thread_id": THREAD}},
        )

    # New request without prior row also rejects GOAL_CLOSING when goal_closing is False.
    with pytest.raises(request_state.IllegalRequestTransition):
        request_state.transition(
            None,
            request_state.OpenRequest(
                request_state.OpenSegment(
                    "run-fresh", request_state.SegmentKind.GOAL_CLOSING, AFTER,
                    goal_active=True, goal_closing=False,
                ),
                THREAD,
                "goal",
            ),
        )


async def test_regenerate_from_checkpoint_opens_new_user_request_across_states(database):
    from langgraph.checkpoint.memory import MemorySaver

    first_run = True
    approve_once = True

    async def step(state, config):
        nonlocal first_run, approve_once
        seg = request_scope.segments.current(config)
        if state.get("messages") and state["messages"][0].content == "Approve" and approve_once:
            approve_once = False
            seg.exit_hint = SegmentOutcome("waiting_approval")
            interrupt({"approval": "required"})
        if first_run:
            first_run = False
            seg.exit_hint = SegmentOutcome("stopped", "USER_STOP")
            return {"messages": [AIMessage(content="Stopped partial reply.")]}
        seg.outcome = SegmentOutcome("reply_done")
        return {"messages": [AIMessage(content="Regenerated reply.")]}

    graph = _finalizing_graph(database, step, checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": THREAD}}
    await graph.ainvoke({"messages": [HumanMessage(id="user-message", content="Run")]}, cfg)
    parent = [s.config async for s in graph.aget_state_history(cfg) if s.next == ("prepare",)][-1]
    assert "checkpoint_id" in parent["configurable"]
    assert await thread_stop.is_stopped(THREAD)

    # Control: without checkpoint_id, stopped conversation still rejects empty replay.
    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke(None, cfg)

    # First regenerate from stopped state opens new user request and updates checkpoint request_id.
    await graph.ainvoke(None, parent)
    assert not await thread_stop.is_stopped(THREAD)
    first_regen = (await graph.aget_state(cfg)).values["request_id"]
    assert first_regen != REQUEST
    async with database.read() as conn:
        assert (await agent_requests.get(conn, REQUEST))["state"] == "superseded"
        req1 = await agent_requests.get(conn, first_regen)
        segs1 = await agent_segments.for_request(conn, first_regen)
    assert (req1["opened_by"], req1["state"]) == ("user", "done")
    assert [s["segment_kind"] for s in segs1] == ["user"]

    # Second regenerate from the same parent checkpoint opens another distinct request.
    await graph.ainvoke(None, parent)
    second_regen = (await graph.aget_state(cfg)).values["request_id"]
    assert second_regen not in {REQUEST, first_regen}
    async with database.read() as conn:
        assert (await agent_requests.get(conn, first_regen))["state"] == "superseded"
        assert (await agent_requests.get(conn, second_regen))["state"] == "done"

    # Regenerate from waiting_approval also supersedes cleanly.
    cfg_app = {"configurable": {"thread_id": f"{THREAD}-app"}}
    await graph.ainvoke({"messages": [HumanMessage(id="app-msg", content="Approve")]}, cfg_app)
    app_parent = [s.config async for s in graph.aget_state_history(cfg_app) if s.next == ("prepare",)][-1]
    async with database.read() as conn:
        assert (await agent_requests.get(conn, "req-app-msg"))["state"] == "waiting_approval"
    await graph.ainvoke(None, app_parent)
    async with database.read() as conn:
        assert (await agent_requests.get(conn, "req-app-msg"))["state"] == "superseded"


async def test_extend_goal_continues_after_stop(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples", max_tokens=100)
    await asyncio.to_thread(
        goal.update, THREAD,
        lambda g: g.update({"status": "budget_paused", "limit": "tokens", "tokens": 100}),
    )
    async with database.write() as tx:
        await _seed(tx, "stopped", stopped_at=BEFORE)
    resumed = await asyncio.to_thread(goal_store.extend_goal, THREAD, {"tokens": 400})
    assert resumed is not None and resumed["status"] == "active"
    opened, = await _run_controller(database, monkeypatch)
    assert (opened["state"], opened["current_segment_kind"], opened["stopped_at"]) == (
        "working", "goal_continue", None,
    )


@pytest.mark.parametrize(("kind", "expected_exit", "expected_ids"), [
    ("autosearch", "waiting_background", '["bg-run"]'),
    ("conversion", "waiting_background", '["bg-run"]'),
    (None, "reply_done", "[]"),
])
async def test_finalize_waits_only_for_runs_rows_not_legacy_fallbacks(
    database, monkeypatch, kind, expected_exit, expected_ids,
):
    from topdown_agent.runtime import run_table

    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: True)

    async def _prepare(_state, config):
        if kind is not None:
            current = request_scope.segments.current(config)
            async with database.write() as tx:
                await run_table.insert_run(
                    tx, run_id="bg-run", kind=kind, thread_id=THREAD,
                    request_id=current.request_id, state="RUNNING",
                )
        return {"messages": [AIMessage(content="I checked the folder. I'll now run TopPIC on it.")]}

    graph = _finalizing_graph(database, _prepare, sweeps_reply="Active AutoSearch sweep")
    result = await graph.ainvoke(
        {"messages": [HumanMessage(id="user-message", content="Run")]},
        {"configurable": {"thread_id": THREAD, "ui_lang": "en"}},
    )
    async with database.read() as conn:
        row, = await agent_segments.for_request(conn, REQUEST)
    assert (row["exit"], row["waiting_run_ids_json"]) == (expected_exit, expected_ids)
    last = str(result["messages"][-1].content)
    if kind is None:
        assert "[Automatic check" in last
    else:
        assert last == "I checked the folder. I'll now run TopPIC on it."


@pytest.mark.parametrize("goal_status", [None, "paused", "complete"])
async def test_inactive_goal_notice_does_not_open_segment(database, goal_status):
    if goal_status is not None:
        await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
        if goal_status != goal.ACTIVE:
            await asyncio.to_thread(goal.set_status, THREAD, goal_status, "test")
    async with database.write() as tx:
        await _seed(tx, "done")
    graph = _graph(database, lambda _s: {})
    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke(
            {"messages": [{"type": "human", "id": f"{goal.NOTICE_ID_PREFIX}1", "content": "Continue"}]},
            {"configurable": {"thread_id": THREAD}},
        )


async def test_goal_step_aborts_before_create_if_paused_during_verification(database, monkeypatch, tmp_path):
    from topdown_agent.agent import goal_store, goal_verify
    from topdown_agent.repos import goals as goals_repo

    created = await asyncio.to_thread(goal.create, THREAD, "Analyze the samples", origin="u-verify")
    async with database.write() as tx:
        await goals_repo.insert_claim(tx, {
            "claim_id": "c1", "goal_id": created["goal_id"], "segment_run_id": "seg-1",
            "ledger_version": 0, "evidence_json": "[]", "signatures_json": "{}", "note": "done",
        }, expect_rev=int(created["rev"]))
    async with database.write() as tx:
        await _seed(tx, "done")

    async def pause_during_verify(*_args, **_kwargs):
        await asyncio.to_thread(goal.pause_on_stop, THREAD)
        return goal_verify.ClaimVerifyResult(
            claim_id="c1", claim_state="passed", proposed_label="complete",
            needs_user=False, requirements=(), failures=(),
        )

    goal_controller.set_adapter_provider(None)
    monkeypatch.setattr(goal_verify, "verify_claim", pause_during_verify)
    monkeypatch.setattr(goal_store, "_database", lambda: database)
    await goal_verify.verify_and_apply_pending_claim(database, goal_id=created["goal_id"], workspace=tmp_path)
    assert await _run_controller(database, monkeypatch) == []
    assert goal.load(THREAD)["status"] == "paused"
    async with database.read() as conn:
        assert (await agent_requests.get(conn, REQUEST))["state"] == "done"
        assert await agent_segments.for_request(conn, REQUEST) == []


async def test_stop_by_user_still_aborts_calls_on_db_error(database, monkeypatch):
    await asyncio.to_thread(goal.create, THREAD, "Analyze the samples")
    monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))
    monkeypatch.setattr(thread_stop, "_request_database", AsyncMock(side_effect=RuntimeError("db down")))
    with thread_stop.run_scope(THREAD):
        ev = thread_stop._current_event.get()
        assert ev is not None and not ev.is_set()
        signalled = await thread_stop.stop_by_user(THREAD)
        assert signalled == 1
        assert ev.is_set()
    # Single-tx stop leaves persisted goal untouched when DB fails, unlike partial writes.
    assert (goal.load(THREAD) or {}).get("status") == "active"


async def test_has_waiting_approval_warns_and_returns_false_on_missing_or_error_request(database, caplog):
    import logging

    caplog.set_level(logging.WARNING, logger="topdown_agent.agent.run_wake")
    no_req_state = {"values": {}, "interrupts": [{"value": {"approval_id": "a"}}]}
    assert await run_wake.has_waiting_approval(THREAD, no_req_state) is False
    missing_state = {"values": {"request_id": "req-missing"}, "interrupts": [{"value": {"approval_id": "a"}}]}
    assert await run_wake.has_waiting_approval(THREAD, missing_state) is False
    async with database.write() as tx:
        await _seed(tx, "error")
    err_state = {"values": {"request_id": REQUEST}, "tasks": [{"interrupts": [{"value": {"approval_id": "a"}}]}]}
    assert await run_wake.has_waiting_approval(THREAD, err_state) is False
    warnings = [r for r in caplog.records if r.name == "topdown_agent.agent.run_wake" and r.levelno == logging.WARNING]
    assert len(warnings) >= 3


async def test_has_pending_approval_fails_open_when_db_read_errors(monkeypatch):
    from topdown_agent.api import thread_gate

    client = SimpleNamespace(
        threads=SimpleNamespace(get_state=AsyncMock(return_value={
            "values": {"request_id": REQUEST}, "interrupts": [{"value": {"approval_id": "a"}}],
        }))
    )
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    monkeypatch.setattr(run_wake, "has_waiting_approval", AsyncMock(side_effect=RuntimeError("sqlite locked")))
    assert await thread_gate.has_pending_approval(THREAD) is False


async def test_startup_reconcile_writes_segment_row_when_run_killed_before_finalize(database, monkeypatch):
    from scripts.e2e.agent_driver import invariants
    from topdown_agent.api.app import _reconcile_requests

    class _SimulatedKill(RuntimeError):
        pass

    killed_run, wake_run = str(uuid4()), str(uuid4())
    finalize_ran = False
    scope = request_scope.RequestScope("LangGraph", database=database)
    monkeypatch.setattr(scope, "_close", AsyncMock())

    async def before_finalize(_state):
        async with database.read() as conn:
            req = await agent_requests.get(conn, REQUEST)
            segs = await agent_segments.for_request(conn, REQUEST)
        assert (req["state"], req["current_run_id"], segs) == ("working", killed_run, [])
        raise _SimulatedKill("killed before finalize")

    async def after_kill(_state):
        nonlocal finalize_ran
        finalize_ran = True
        return {}

    builder = StateGraph(AgentState)
    builder.add_node("work", before_finalize)
    builder.add_node("finalize", after_kill)
    builder.add_edge(START, "work")
    builder.add_edge("work", "finalize")
    killed_graph = builder.compile().with_config(callbacks=[scope])

    with pytest.raises(_SimulatedKill):
        await killed_graph.ainvoke(
            {"messages": [HumanMessage(id="user-message", content="Run")]},
            {"configurable": {"thread_id": THREAD}, "run_id": killed_run},
        )
    if (active_seg := request_scope.segments.for_thread(THREAD)) is not None:
        request_scope.segments.remove(active_seg)
    assert not finalize_ran

    await _reconcile_requests(SimpleNamespace(runs=SimpleNamespace(list=AsyncMock(return_value=[]))))
    async with database.read() as conn:
        reconciled = await agent_requests.get(conn, REQUEST)
        reconciled_rows = [dict(r) for r in await agent_segments.for_request(conn, REQUEST)]
    assert (reconciled["state"], reconciled["last_exit_code"]) == ("error", "SEGMENT_LOST")
    assert len(reconciled_rows) == 1
    assert (reconciled_rows[0]["run_id"], reconciled_rows[0]["exit"], reconciled_rows[0]["exit_code"]) == (
        killed_run, "error", "SEGMENT_LOST",
    )

    async def complete_wake(_state, config):
        request_scope.segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    await _graph(database, complete_wake).ainvoke(
        {"messages": [HumanMessage(
            id=run_wake.notice_id("job-1"), content="Wake",
            additional_kwargs={"system_event": {
                "v": 1, "kind": "run_wake", "request_id": REQUEST, "mode": "continue",
                "job_id": "job-1", "job_kind": "workflow", "event": "final",
                "status": "COMPLETED", "name": "job", "count": 1, "is_last": True,
            }},
        )]},
        {"configurable": {"thread_id": THREAD}, "run_id": wake_run},
    )
    async with database.read() as conn:
        recovered = await agent_requests.get(conn, REQUEST)
        rows = [dict(r) for r in await agent_segments.for_request(conn, REQUEST)]
    assert recovered["state"] == "done"
    assert len(rows) == 2
    assert (rows[0]["segment_kind"], rows[0]["llm_calls"], rows[0]["tool_calls"], rows[0]["seq"], rows[1]["seq"]) == (
        "user", 0, 0, 1, 2,
    )
    assert invariants.segments_match_runs(rows, [killed_run, wake_run])
    assert invariants.segment_rows_complete(rows)


async def test_finalize_exits_waiting_user_escalated_and_skips_stop_hook_and_unkept_promise(database, monkeypatch):
    from topdown_agent.agent import continuation, hooks

    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(side_effect=AssertionError("stop hook must be skipped")))
    monkeypatch.setattr(
        continuation,
        "reply_check",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("unkept_promise must be skipped")),
    )

    async def prepare(_state, config):
        current = request_scope.segments.current(config)
        return {
            "messages": [AIMessage(content="I will keep trying.")],
            "request_id": current.request_id,
            "tool_failures": {
                "request_id": current.request_id,
                "streaks": {},
                "escalated": {"tool": "w_fail", "error_code": "RUNTIME_ERROR", "at": AFTER},
            },
        }

    graph = _finalizing_graph(database, prepare)
    await graph.ainvoke(
        {"messages": [HumanMessage(id="user-message", content="Run")]},
        {"configurable": {"thread_id": THREAD}},
    )
    async with database.read() as conn:
        req = await agent_requests.get(conn, REQUEST)
        row, = await agent_segments.for_request(conn, REQUEST)
    assert (req["state"], req["last_exit_code"]) == ("waiting_user", "ESCALATED")
    assert (row["exit"], row["exit_code"]) == ("waiting_user", "ESCALATED")


async def test_goal_end_exit_code_and_waiting_user_reopen_with_active_goal(database):
    """D-522: ExitCode.GOAL_END closes STOPPED and WAITING_USER reopens GOAL_CONTINUE only when goal_active."""
    assert getattr(request_state.ExitCode, "GOAL_END", None) == "GOAL_END"
    ended = request_state.transition(
        request_state.RequestSnapshot(state=request_state.RequestState.WORKING),
        request_state.SegmentEnded(
            SegmentOutcome(request_state.SegmentExit.STOPPED, request_state.ExitCode.GOAL_END), AFTER,
        ),
    )
    assert ended["state"] == request_state.RequestState.STOPPED
    assert ended["last_exit_code"] == "GOAL_END"

    escalated = request_state.RequestSnapshot(
        state=request_state.RequestState.WAITING_USER,
        last_exit=request_state.SegmentExit.WAITING_USER,
        last_exit_code=request_state.ExitCode.ESCALATED,
    )
    opened = request_state.transition(
        escalated,
        request_state.OpenSegment("run-resume", request_state.SegmentKind.GOAL_CONTINUE, AFTER, goal_active=True),
    )
    assert opened["state"] == request_state.RequestState.WORKING
    assert opened["current_run_id"] == "run-resume"

    with pytest.raises(request_state.IllegalRequestTransition):
        request_state.transition(
            escalated,
            request_state.OpenSegment(
                "run-blocked", request_state.SegmentKind.GOAL_CONTINUE, AFTER, goal_active=False,
            ),
        )
