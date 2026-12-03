"""Root graph runs and their durable request and segment records."""
from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path
from typing import Any, TypedDict
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph
from langgraph.types import interrupt

from tests.agent.test_chat_no_review import ScriptedModel
from tests.helpers.state import make_job_store, state_db_file, state_env
from topdown_agent.agent import continuation, goal, hooks, request_scope, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import thread_events

_THREAD = "request-scope"
_REQUEST = "req-user-message"


class _Input(TypedDict):
    messages: list[Any]


@pytest.fixture
async def store(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: store, raising=False)
    yield store
    await store.close()


def _config(**kwargs) -> RunnableConfig:
    return {"configurable": {"thread_id": _THREAD, "ui_lang": "en"}, "run_id": uuid4(), **kwargs}


def _input(message=None) -> _Input:
    return {"messages": [message if message is not None else HumanMessage(content="Hello", id="user-message")]}


def _compile(step, *, loop=False):
    builder = StateGraph(_Input)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    if loop:
        builder.add_edge("step", "step")
    else:
        builder.add_node("next", lambda state: {})
        builder.add_edge("step", "next")
    return request_scope.compile_agent_graph(builder, checkpointer=MemorySaver())


def _agent(tmp_path, monkeypatch, replies):
    monkeypatch.setattr(run_wake, "pending_for", lambda thread_id: False)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kw: None)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in ("build_tree_context_cached", "build_recent_user_ops_block",
                 "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    model = ScriptedModel(replies)
    builder = build_agent_graph(model, [], adapter)
    return request_scope.compile_agent_graph(builder, checkpointer=MemorySaver()), model


async def _records(store, request_id=_REQUEST):
    async with store.database.read() as conn:
        return await agent_requests.get(conn, request_id), await agent_segments.for_request(conn, request_id)


async def test_exception_still_writes_segment(store):
    async def broken(state):
        raise ValueError("synthetic node failure")

    cfg = _config()
    with pytest.raises(ValueError, match="synthetic node failure"):
        await _compile(broken).ainvoke(_input(), cfg)

    request, rows = await _records(store)
    assert [(row["run_id"], row["exit"], row["exit_code"]) for row in rows] == [
        (str(cfg["run_id"]), "error", "EXCEPTION:ValueError")
    ]
    assert request["state"] == "error"
    assert request["current_run_id"] is None


async def test_double_callback_inserts_once_and_warns(store, caplog):
    async def reply(state, config: RunnableConfig):
        from topdown_agent.agent.request_scope import segments
        from topdown_agent.obs.segment_row import SegmentOutcome

        segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    graph = _compile(reply)
    cfg = _config()
    outputs = await graph.ainvoke(_input(), cfg)
    with caplog.at_level(logging.WARNING):
        await graph.config["callbacks"][0].on_chain_end(outputs, run_id=cfg["run_id"])

    _, rows = await _records(store)
    assert len(rows) == 1
    assert str(cfg["run_id"]) in caplog.text


async def test_update_state_root_does_not_open_a_segment(store, tmp_path, monkeypatch):
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Hello.")])
    cfg = _config()
    await graph.ainvoke(_input(), cfg)
    _, before = await _records(store)
    # With no checkpoint, LangGraph uses START and creates a root update run.
    history_config = _config(configurable={"thread_id": "request-scope-history", "ui_lang": "en"})
    await graph.aupdate_state(history_config, _input(HumanMessage(content="History entry", id="history")))
    request, after = await _records(store)
    assert len(before) == len(after) == 1
    assert request["state"] == "done"
    assert (await _records(store, "req-history")) == (None, [])


async def test_check_fires_at_most_once_per_request(store, tmp_path, monkeypatch):
    promise = "Next, I will run the comparison."
    graph, model = _agent(tmp_path, monkeypatch, [AIMessage(content=promise) for _ in range(5)])
    first = await graph.ainvoke(_input(), _config())
    assert len(model.calls) == 2
    assert sum(continuation.is_notice(message) for message in first["messages"]) == 1
    replay, replay_model = _agent(tmp_path, monkeypatch, [AIMessage(content=promise) for _ in range(3)])
    await replay.ainvoke(_input(), _config())

    request, rows = await _records(store)
    assert len(replay_model.calls) == 1
    assert json.loads(request["checks_fired_json"]) == ["unkept_promise"]
    assert [json.loads(row["checks_fired_json"]) for row in rows] == [["unkept_promise"], []]


async def test_check_error_fails_open_and_logs(store, tmp_path, monkeypatch, caplog):
    def broken(*args):
        raise RuntimeError("synthetic check failure")

    monkeypatch.setattr(continuation, "reply_check", broken)
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    result = await graph.ainvoke(_input(), _config())

    _, rows = await _records(store)
    assert result["messages"][-1].content == "Answer."
    assert "unkept_promise" in caplog.text
    assert [row["exit"] for row in rows] == ["reply_done"]
    assert json.loads(rows[0]["checks_fired_json"]) == ["unkept_promise:error"]


@pytest.mark.parametrize(
    "exit_name,code,request_state",
    [
        ("reply_done", None, "done"),
        ("waiting_background", None, "waiting_background"),
        ("waiting_approval", None, "waiting_approval"),
        ("limit", "RECURSION_LIMIT", "waiting_user"),
        ("stopped", "USER_STOP", "stopped"),
        ("error", "EXCEPTION:ValueError", "error"),
    ],
)
async def test_each_run_exit_writes_one_row(
    store, tmp_path, monkeypatch, exit_name, code, request_state, persist_request_stop,
):
    from topdown_agent.agent.request_scope import segments
    from topdown_agent.obs.segment_row import SegmentOutcome

    entered = asyncio.Event()

    async def step(state, config: RunnableConfig):
        seg = segments.current(config)
        if exit_name == "waiting_approval":
            seg.exit_hint = SegmentOutcome("waiting_approval")
            interrupt({"approval": "required"})
        if exit_name == "stopped":
            entered.set()
            await asyncio.Future()
        if exit_name == "error":
            raise ValueError("synthetic failure")
        if exit_name != "limit":
            seg.outcome = SegmentOutcome(exit_name, code)
        return {}

    cfg = _config(recursion_limit=3)
    run = _compile(step, loop=exit_name == "limit").ainvoke(_input(), cfg)
    exceptions = {"error": ValueError, "limit": GraphRecursionError}
    if exit_name == "stopped":
        task = asyncio.create_task(run)
        await asyncio.wait_for(entered.wait(), 5)
        await persist_request_stop(_THREAD)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    elif exc := exceptions.get(exit_name):
        with pytest.raises(exc):
            await run
    else:
        await run

    request, rows = await _records(store)
    assert [(row["run_id"], row["exit"], row["exit_code"]) for row in rows] == [
        (str(cfg["run_id"]), exit_name, code)
    ]
    assert request["state"] == request_state
    assert request["current_run_id"] is None
    assert bool(request["stopped_at"]) == (exit_name == "stopped")


def test_waiting_user_is_a_request_transition():
    from topdown_agent.agent.request_state import close_segment
    from topdown_agent.obs.segment_row import SegmentOutcome

    changes = close_segment("working", SegmentOutcome("waiting_user", "ESCALATED"), "2026-11-21T00:00:00Z")
    assert changes["state"] == "waiting_user"
    assert changes["last_exit_code"] == "ESCALATED"


@pytest.mark.parametrize("as_dict", [False, True])
async def test_missing_message_id_is_shared_by_graph_and_request(store, tmp_path, monkeypatch, as_dict):
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    message = {"role": "user", "content": "Hello"} if as_dict else HumanMessage(content="Hello")
    result = await graph.ainvoke(_input(message), _config())

    message_id = message.get("id") if as_dict else message.id
    assert message_id
    assert result["messages"][0].id == message_id
    assert result["request_id"] == f"req-{message_id}"
    request, rows = await _records(store, f"req-{message_id}")
    assert request["user_message_id"] == message_id
    assert len(rows) == 1


async def test_request_events_follow_committed_writes(store, tmp_path, monkeypatch):
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    observed = []
    from topdown_agent.agent.request_scope import segments
    from topdown_agent.obs.segment_row import SegmentOutcome

    async def step(state, config: RunnableConfig):
        observed.append(await anext(subscription))
        request, rows = await _records(store)
        assert request["state"] == "working"
        assert rows == []
        segments.current(config).outcome = SegmentOutcome("reply_done")
        return {}

    subscription = thread_events.subscribe()
    try:
        await asyncio.wait_for(_compile(step).ainvoke(_input(), _config()), 5)
        observed.append(await asyncio.wait_for(anext(subscription), 5))
    finally:
        await subscription.aclose()
    assert [(event.thread_id, event.topic) for event in observed] == [(_THREAD, "request")] * 2
    assert observed[0].version < observed[1].version
    request, rows = await _records(store)
    assert request["state"] == "done"
    assert len(rows) == 1
    await graph.ainvoke(_input(HumanMessage(content="New request", id="new")), _config())
    assert (await _records(store))[0]["state"] == "superseded"


@pytest.mark.parametrize("has_user", [False, True])
async def test_goal_worker_attaches_to_latest_request(store, tmp_path, monkeypatch, has_user):
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.") for _ in range(2)])
    if has_user:
        await graph.ainvoke(_input(), _config())
    await asyncio.to_thread(goal.create, _THREAD, "Analyze samples")
    notice_id = f"{goal.NOTICE_ID_PREFIX}worker"
    await graph.ainvoke(_input(HumanMessage(content="Goal follow-up", id=notice_id)), _config())

    request_id = _REQUEST if has_user else f"req-{notice_id}"
    request, rows = await _records(store, request_id)
    assert request["opened_by"] == ("user" if has_user else "goal")
    assert len(rows) == (2 if has_user else 1)
    assert rows[-1]["segment_kind"] == "goal_continue"


@pytest.mark.parametrize("has_user", [False, True])
async def test_goal_worker_without_active_goal_is_rejected(store, tmp_path, monkeypatch, has_user):
    from topdown_agent.agent import request_state

    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    if has_user:
        await graph.ainvoke(_input(), _config())
    notice_id = f"{goal.NOTICE_ID_PREFIX}inactive"
    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke(_input(HumanMessage(content="Goal follow-up", id=notice_id)), _config())


async def test_open_reconciles_lost_working_segment(store, tmp_path, monkeypatch):
    async with store.database.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": _REQUEST, "thread_id": _THREAD, "state": "working",
            "opened_by": "user", "user_message_id": "user-message", "current_run_id": "lost",
            "current_segment_kind": "user", "current_segment_started_at": "2026-11-21T00:00:00Z",
        })
    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    await graph.ainvoke(_input(HumanMessage(content="New request", id="new")), _config())
    previous, previous_rows = await _records(store)
    current, rows = await _records(store, "req-new")
    assert previous["state"] == "superseded"
    assert previous["last_exit_code"] == "SEGMENT_LOST"
    assert previous["current_run_id"] is None
    assert previous_rows == []
    assert current["state"] == "done"
    assert len(rows) == 1


@pytest.mark.parametrize(
    "column,enum_name",
    [("segment_kind", "SegmentKind"), ("exit", "SegmentExit"), ("state", "RequestState")],
)
def test_enum_sets_match_constants(column, enum_name):
    from topdown_agent.agent import request_state

    schema = Path("topdown_agent/db/schema.sql").read_text(encoding="utf-8")
    match = re.search(rf"\b{column}\s+IN\s+\(([^)]+)\)", schema)
    assert match
    schema_values = set(re.findall(r"'([^']+)'", match.group(1)))
    if column == "exit":
        # Legacy 'noop' stays in db/schema.sql outside L1-S3a/L1-S3b ownership.
        schema_values.discard("noop")
    assert schema_values == set(getattr(request_state, enum_name))


def test_history_only_and_noop_removed_from_request_state_enums():
    from topdown_agent.agent import request_state

    assert "HISTORY_ONLY" not in request_state.ExitCode.__members__
    assert "NOOP" not in request_state.SegmentExit.__members__


async def test_segments_cli_reads_only_the_selected_thread(store, tmp_path, monkeypatch, capsys):
    from scripts.ops import segments

    graph, _ = _agent(tmp_path, monkeypatch, [AIMessage(content="Answer.")])
    cfg = _config()
    await graph.ainvoke(_input(), cfg)
    database = state_db_file(tmp_path)
    monkeypatch.setattr("sys.argv", ["segments.py", "--db", str(database), "--thread-id", _THREAD])
    segments.main()
    assert [json.loads(line)["run_id"] for line in capsys.readouterr().out.splitlines()] == [str(cfg["run_id"])]

    missing = tmp_path / "absent.db"
    monkeypatch.setattr("sys.argv", ["segments.py", "--db", str(missing)])
    with pytest.raises(SystemExit, match="1"):
        segments.main()
    assert not missing.exists()


async def test_close_measures_disk_scratch_over_and_preserves_files(store, tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace

    from tests.helpers.state import seed_thread
    from topdown_agent.workspace import disk, layout

    ws = await seed_thread(store, _THREAD, tmp_path / "ws")
    scratch_file = layout.scratch_dir(ws, _THREAD) / "big.bin"
    scratch_file.parent.mkdir(parents=True, exist_ok=True)
    scratch_file.write_bytes(b"d" * 120)

    mutated = tuple(replace(d, soft_limit_bytes=50) if d.rel == "scratch" else d for d in layout.DIRS)
    monkeypatch.setattr(layout, "DIRS", mutated)
    monkeypatch.setattr(disk, "volume_usage", lambda _p: (1000 << 30, 100 << 30, 900 << 30))

    async def reply(_state, config: RunnableConfig):
        request_scope.segments.current(config).outcome = request_scope.SegmentOutcome("reply_done")
        return {}

    cfg = _config()
    await _compile(reply).ainvoke(_input(), cfg)
    request, rows = await _records(store)
    assert json.loads(rows[0]["anomaly_flags_json"]) == ["disk_scratch_over"]
    assert scratch_file.read_bytes() == b"d" * 120
    att = json.loads(request["attention_json"])
    assert att["kind"] == "disk_scratch_over"
    assert att["facts"]["top"] == [{"path": "big.bin", "bytes": 120}]
    assert att["facts"]["used_bytes"] == 120
    assert att["facts"]["limit_bytes"] == 50


async def test_close_skips_disk_without_workspace_and_is_fail_open(store, tmp_path: Path, monkeypatch) -> None:
    from tests.helpers.state import seed_thread
    from topdown_agent.workspace import disk

    called = False

    def spy_measure(*_args, **_kwargs):
        nonlocal called
        called = True
        raise RuntimeError("disk probe boom")

    monkeypatch.setattr(disk, "measure_workspace_disk", spy_measure)

    async def reply(_state, config: RunnableConfig):
        request_scope.segments.current(config).outcome = request_scope.SegmentOutcome("reply_done")
        return {}

    await _compile(reply).ainvoke(_input(), _config())
    assert called is False
    request, rows = await _records(store)
    assert request["state"] == "done" and len(rows) == 1

    await seed_thread(store, _THREAD, tmp_path / "ws")
    await _compile(reply).ainvoke(_input(HumanMessage(content="Next", id="user-message-2")), _config())
    assert called is True
    req2, rows2 = await _records(store, "req-user-message-2")
    assert req2["state"] == "done" and len(rows2) == 1
