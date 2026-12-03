"""Acceptance and attack-vector tests for memory write recording and finalize receipts."""
from __future__ import annotations

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command, interrupt

from scripts.e2e.agent_driver import invariants
from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import continuation, finalize, hooks, reason_steps, request_scope, run_wake, thread_stop
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.state import AgentState
from topdown_agent.obs.segment_row import SegmentOutcome
from topdown_agent.repos import agent_segments

_THREAD = "11111111-1111-1111-1111-111111111111"
_REQUEST = "req-user-mem-1"


@pytest.fixture
async def store(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    job_store = await make_job_store(tmp_path)
    monkeypatch.setattr(request_scope, "get_job_store", lambda: job_store, raising=False)
    yield job_store
    await job_store.close()


def _config(ui_lang: str = "zh", run_id: str | None = None) -> dict:
    return {
        "configurable": {"thread_id": _THREAD, "ui_lang": ui_lang},
        "run_id": run_id or str(uuid4()),
    }


def _compile_finalizing(database, prepare, *, checkpointer=None):
    adapter = SimpleNamespace(
        get_workspace_for_thread=AsyncMock(return_value=None),
        build_active_sweeps_block=AsyncMock(return_value=""),
    )
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", lambda _state: {})
    builder.add_node("finalize", finalize.make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "finalize")
    builder.add_edge("compact", "finalize")
    return request_scope.compile_agent_graph(builder, checkpointer=checkpointer, database=database)


def _memory_receipts(messages: list) -> list[AIMessage]:
    return [
        m for m in messages
        if isinstance(m, AIMessage)
        and isinstance(m.id, str)
        and m.id.startswith(finalize.MEMORY_RECEIPT_ID_PREFIX)
    ]


@pytest.mark.parametrize("op", ["create", "str_replace", "delete"])
@pytest.mark.parametrize("scope", ["user", "workspace"])
@pytest.mark.parametrize("lang", ["zh", "en"])
async def test_memory_receipt_appends_once_for_writes(store, monkeypatch, op: str, scope: str, lang: str):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(
            seg.run_id,
            _THREAD,
            {"op": op, "scope": scope, "name": "protocol-notes.md"},
        )
        return {"messages": [AIMessage(content="Done.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_finalizing(store.database, prepare)
    run_id = str(uuid4())
    user_text = "Remember this" if lang == "en" else "记住这个规则"
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content=user_text, id="user-mem-1")]},
        _config(ui_lang=lang, run_id=run_id),
    )

    receipts = _memory_receipts(result["messages"])
    assert len(receipts) == 1
    receipt = receipts[0]
    assert not receipt.id.startswith("do-not-render-")
    assert receipt.response_metadata.get("system_generated") is True
    assert not receipt.tool_calls
    text = str(receipt.content)
    assert "\n" not in text
    assert "protocol-notes.md" in text
    if lang == "zh":
        assert ("用户" if scope == "user" else "工作区") in text
        assert "设置 → 记忆" in text
    else:
        assert scope in text.lower()
        assert "Settings → Memory" in text

    assert run_wake._model_reply({
        "type": "ai",
        "id": receipt.id,
        "content": text,
        "tool_calls": [],
        "invalid_tool_calls": [],
        "response_metadata": receipt.response_metadata,
    }) is False

    async with store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == [{"op": op, "scope": scope, "name": "protocol-notes.md"}]
    assert invariants.segment_rows_complete([dict(rows[0])]) is True


async def test_no_receipt_when_no_write_or_only_view(store, monkeypatch):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "view", "scope": "user", "name": "pref.md"})
        return {"messages": [AIMessage(content="Read only.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_finalizing(store.database, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Inspect memory", id="user-mem-1")]},
        _config(ui_lang="en"),
    )

    assert _memory_receipts(result["messages"]) == []
    assert str(result["messages"][-1].content) == "Read only."
    async with store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == []


async def test_record_memory_op_lookup_fallback_and_miss_logs(store, caplog):
    recorded: list[tuple[str, str]] = []

    async def step(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, None, {"op": "create", "scope": "user", "name": "by-seg.md"})
        request_scope.record_memory_op(
            "unknown-seg", _THREAD, {"op": "str_replace", "scope": "workspace", "name": "by-thread.md"},
        )
        request_scope.record_memory_op(
            None, _THREAD, {"op": "delete", "scope": "workspace", "name": "by-thread-only.md"},
        )
        seg.outcome = SegmentOutcome(SegmentExit.REPLY_DONE)
        recorded.append((seg.run_id, seg.request_id))
        return {}

    builder = StateGraph(AgentState)
    builder.add_node("step", step)
    builder.add_edge(START, "step")
    graph = request_scope.compile_agent_graph(builder, database=store.database)

    await graph.ainvoke({"messages": [HumanMessage(content="Test", id="user-mem-1")]}, _config())
    with caplog.at_level(logging.WARNING):
        request_scope.record_memory_op(
            "missing-seg", "missing-thread", {"op": "create", "scope": "user", "name": "x.md"},
        )
    assert "missing-seg" in caplog.text or "missing-thread" in caplog.text

    async with store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(rows) == 1
    assert json.loads(rows[0]["memory_ops_json"]) == [
        {"op": "create", "scope": "user", "name": "by-seg.md"},
        {"op": "str_replace", "scope": "workspace", "name": "by-thread.md"},
        {"op": "delete", "scope": "workspace", "name": "by-thread-only.md"},
    ]


async def test_receipt_catches_up_after_approval_interrupt_and_never_duplicates(store, monkeypatch):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    approved_once = {"first_written": False}

    async def prepare(state, config):
        seg = request_scope.segments.current(config)
        last_msg = state["messages"][-1]
        sys_ev = (getattr(last_msg, "additional_kwargs", None) or {}).get("system_event")
        if isinstance(sys_ev, dict):
            if sys_ev.get("mode") == "continue":
                request_scope.record_memory_op(
                    seg.run_id, _THREAD, {"op": "delete", "scope": "workspace", "name": "third.md"},
                )
                return {"messages": [AIMessage(content="Wake with delete.", id=f"ai-{uuid4().hex}")]}
            return {"messages": [AIMessage(content="Wake without writes.", id=f"ai-{uuid4().hex}")]}
        if not approved_once["first_written"]:
            approved_once["first_written"] = True
            request_scope.record_memory_op(
                seg.run_id, _THREAD, {"op": "create", "scope": "workspace", "name": "first.md"},
            )
            seg.exit_hint = SegmentOutcome(SegmentExit.WAITING_APPROVAL)
        interrupt({"approval": "required"})
        request_scope.record_memory_op(
            seg.run_id, _THREAD, {"op": "str_replace", "scope": "user", "name": "second.md"},
        )
        seg.exit_hint = None
        return {"messages": [AIMessage(content="Approved and updated.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_finalizing(store.database, prepare, checkpointer=MemorySaver())
    cfg = _config(ui_lang="zh")

    # Segment 1: writes first.md then interrupts for approval before finalize.
    await graph.ainvoke({"messages": [HumanMessage(content="请保存规范并运行", id="user-mem-1")]}, cfg)
    snap1 = await graph.aget_state(cfg)
    assert _memory_receipts(snap1.values["messages"]) == []

    # Segment 2: approval_resume writes second.md and catches up first.md in one receipt.
    res2 = await graph.ainvoke(Command(resume=True), _config(ui_lang="zh"))
    receipts2 = _memory_receipts(res2["messages"])
    assert len(receipts2) == 1
    assert "first.md" in str(receipts2[0].content)
    assert "second.md" in str(receipts2[0].content)
    assert "设置 → 记忆" in str(receipts2[0].content)

    # Segment 3: wake with no writes on the same request does not repeat earlier writes.
    wake_no_write = HumanMessage(
        id="do-not-render-run-wake-w1",
        content="Wake",
        additional_kwargs={"system_event": {"v": 1, "kind": "run_wake", "mode": "report", "request_id": _REQUEST}},
    )
    res3 = await graph.ainvoke({"messages": [wake_no_write]}, _config(ui_lang="zh"))
    assert len(_memory_receipts(res3["messages"])) == 1

    # Segment 4: wake with a new write emits a new receipt containing only third.md.
    wake_with_write = HumanMessage(
        id="do-not-render-run-wake-w2",
        content="Wake 2",
        additional_kwargs={"system_event": {"v": 1, "kind": "run_wake", "mode": "continue", "request_id": _REQUEST}},
    )
    res4 = await graph.ainvoke({"messages": [wake_with_write]}, _config(ui_lang="zh"))
    receipts4 = _memory_receipts(res4["messages"])
    assert len(receipts4) == 2
    latest_text = str(receipts4[-1].content)
    assert "third.md" in latest_text
    assert "first.md" not in latest_text
    assert "second.md" not in latest_text


@pytest.mark.parametrize("early_mode", ["exit_hint", "stopped_check", "escalated"])
async def test_receipt_attaches_on_all_end_exits(store, monkeypatch, early_mode: str):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))

    if early_mode == "stopped_check":
        monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: AIMessage(content="nudge"))
        monkeypatch.setattr(thread_stop, "is_stopped", AsyncMock(return_value=True))
    else:
        monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "user", "name": "early.md"})
        update: dict = {"messages": [AIMessage(content="Ending early.", id=f"ai-{uuid4().hex}")]}
        if early_mode == "exit_hint":
            seg.exit_hint = SegmentOutcome(SegmentExit.ERROR, "LLM_CONNECTION")
        elif early_mode == "escalated":
            update["request_id"] = seg.request_id
            update["tool_failures"] = {
                "request_id": seg.request_id,
                "streaks": {},
                "escalated": {"tool": "bash", "error_code": "EXIT_2", "at": "2026-11-25T00:00:00Z"},
            }
        return update

    graph = _compile_finalizing(store.database, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="保存偏好", id="user-mem-1")]},
        _config(ui_lang="zh"),
    )
    receipts = _memory_receipts(result["messages"])
    assert len(receipts) == 1
    assert "early.md" in str(receipts[0].content)
    assert "设置 → 记忆" in str(receipts[0].content)


async def test_compact_loop_does_not_attach_receipt_until_end(store, monkeypatch):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))

    nudge_msg = AIMessage(
        content="Check again", id="do-not-render-task-continuation-1", additional_kwargs={"reply_check": True},
    )
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: nudge_msg)

    compact_snapshots: list[list[AIMessage]] = []

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "workspace", "name": "loop.md"})
        return {"messages": [AIMessage(content="Next, I will finish.", id=f"ai-{uuid4().hex}")]}

    def inspect_compact(state):
        compact_snapshots.append(_memory_receipts(state.get("messages") or []))
        return {"messages": [AIMessage(content="Final answer.", id=f"ai-{uuid4().hex}")]}

    adapter = SimpleNamespace(
        get_workspace_for_thread=AsyncMock(return_value=None),
        build_active_sweeps_block=AsyncMock(return_value=""),
    )
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", inspect_compact)
    builder.add_node("finalize", finalize.make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "finalize")
    builder.add_edge("compact", "finalize")
    graph = request_scope.compile_agent_graph(builder, database=store.database)

    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="请记录", id="user-mem-1")]},
        _config(ui_lang="zh"),
    )
    assert compact_snapshots == [[]]
    receipts = _memory_receipts(result["messages"])
    assert len(receipts) == 1
    assert "loop.md" in str(receipts[0].content)


async def test_multiple_writes_preserve_db_count_and_render_one_line_receipt(store, monkeypatch):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "workspace", "name": "a.md"})
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "str_replace", "scope": "workspace", "name": "a.md"})
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "str_replace", "scope": "workspace", "name": "a.md"})
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "str_replace", "scope": "user", "name": "prefs.md"})
        return {"messages": [AIMessage(content="Saved all updates.", id=f"ai-{uuid4().hex}")]}

    graph = _compile_finalizing(store.database, prepare)
    result = await graph.ainvoke(
        {"messages": [HumanMessage(content="Save updates", id="user-mem-1")]},
        _config(ui_lang="en"),
    )
    receipts = _memory_receipts(result["messages"])
    assert len(receipts) == 1
    text = str(receipts[0].content)
    assert "\n" not in text
    assert "a.md" in text and "prefs.md" in text
    assert "workspace" in text.lower() and "user" in text.lower()
    assert "Settings → Memory" in text

    async with store.database.read() as conn:
        rows = await agent_segments.for_request(conn, _REQUEST)
    assert len(json.loads(rows[0]["memory_ops_json"])) == 4


async def test_receipt_appender_fails_open_on_db_or_render_errors(store, monkeypatch, caplog):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    monkeypatch.setattr(agent_segments, "for_request", AsyncMock(side_effect=RuntimeError("db down")))

    async def prepare_db_fail(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "user", "name": "safe.md"})
        return {"messages": [AIMessage(content="Still ends.", id=f"ai-{uuid4().hex}")]}

    graph1 = _compile_finalizing(store.database, prepare_db_fail)
    with caplog.at_level(logging.ERROR, logger="topdown_agent.agent.finalize"):
        res1 = await graph1.ainvoke(
            {"messages": [HumanMessage(content="Save", id="user-mem-1")]},
            _config(ui_lang="zh"),
        )
    assert len(_memory_receipts(res1["messages"])) == 1
    assert "db down" in caplog.text

    monkeypatch.setattr(continuation, "language", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("lang boom")))

    async def prepare_outer_fail(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "user", "name": "ignored.md"})
        seg.exit_hint = SegmentOutcome(SegmentExit.STOPPED, ExitCode.USER_STOP)
        return {"messages": [AIMessage(content="Stopped.", id=f"ai-{uuid4().hex}")]}

    graph2 = _compile_finalizing(store.database, prepare_outer_fail)
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="topdown_agent.agent.finalize"):
        res2 = await graph2.ainvoke(
            {"messages": [HumanMessage(content="Save 2", id="user-mem-2")]},
            _config(ui_lang="zh"),
        )
    assert _memory_receipts(res2["messages"]) == []
    assert "lang boom" in caplog.text


def _model_view_ctx_and_blocks(messages):
    ctx = reason_steps.SegCtx(
        thread_id=_THREAD, approval_mode="auto", messages=messages, window_hint=None,
        is_new_user_turn=True, clear_denied={}, goal=None, ordinary=True, lang="en",
        context_all={}, session_id="s1", pending_approval=None, plan=None,
    )
    blocks = reason_steps.ContextBlocks(
        tree_yaml="", recent_ops_block="", failures_block="", listed=[],
        background_jobs_block="", canvas_summary="", workspace_root=None,
        data_roots=[], project_memory_index=None, unavailable_block="", hook_cwd=".",
    )
    return ctx, blocks


async def test_memory_receipt_kept_in_state_but_excluded_from_model_view(store, monkeypatch):
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *_a, **_kw: None)
    monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
    monkeypatch.setattr(continuation, "reply_check", lambda *_a, **_kw: None)

    async def prepare(_state, config):
        seg = request_scope.segments.current(config)
        request_scope.record_memory_op(seg.run_id, _THREAD, {"op": "create", "scope": "user", "name": "prefs.md"})
        return {"messages": [AIMessage(content="Saved your preference.", id="ai-turn-1")]}

    res1 = await _compile_finalizing(store.database, prepare).ainvoke(
        {"messages": [HumanMessage(content="Save my preference", id="user-turn-1")]},
        _config(ui_lang="en"),
    )
    assert len(_memory_receipts(res1["messages"])) == 1

    next_turn_messages = [
        *res1["messages"],
        HumanMessage(content="Next turn", id="user-turn-2"),
        AIMessage(
            content="该请求已被扩展检查拦下：policy", id="hook-blocked-1", response_metadata={"system_generated": True}
        ),
    ]
    ctx, blocks = _model_view_ctx_and_blocks(next_turn_messages)
    cfg = _config(ui_lang="en")
    seg2 = request_scope.Segment(
        thread_id=_THREAD, run_id=cfg["run_id"], kind=SegmentKind.USER, mode="continue", request_id="req-user-mem-2"
    )

    direct_view = continuation.with_continuation_view(next_turn_messages)
    request_scope.segments.register(seg2)
    try:
        compacted_model_view = await reason_steps.build_model_view(
            {"messages": next_turn_messages, "context": {}}, ctx, blocks, injected_blocks=[], config=cfg
        )
        cached_model_view = await reason_steps.build_model_view(
            {"messages": next_turn_messages, "llm_input_messages": next_turn_messages, "context": {}},
            ctx, blocks, injected_blocks=[], config=cfg,
        )
    finally:
        request_scope.segments.remove(seg2)

    for label, view in (
        ("with_continuation_view", direct_view),
        ("build_model_view(compacted)", compacted_model_view),
        ("build_model_view(cached)", cached_model_view),
    ):
        assert not any(
            str(getattr(m, "id", "") or "").startswith(finalize.MEMORY_RECEIPT_ID_PREFIX)
            for m in view
        ), f"receipt leaked into {label}"
        assert all("Settings → Memory" not in str(m.content) for m in view), f"receipt text leaked into {label}"
        assert not any(
            isinstance(prev, AIMessage) and isinstance(curr, AIMessage)
            for prev, curr in zip(view, view[1:], strict=False)
        ), f"adjacent assistant messages in {label}"
        assert any(getattr(m, "id", None) == "hook-blocked-1" for m in view), f"blocked hook dropped in {label}"


def test_normalize_memory_op_rejects_unknown_scope_and_logs(caplog):
    assert request_scope.normalize_memory_op({"op": "create", "scope": "user", "name": "a.md"}) == {
        "op": "create",
        "scope": "user",
        "name": "a.md",
    }
    assert request_scope.normalize_memory_op({"op": "str_replace", "scope": "workspace", "name": "b.md"}) == {
        "op": "str_replace",
        "scope": "workspace",
        "name": "b.md",
    }

    for bad_scope in ("project", "session", "global", "USER", "", None, 123):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="topdown_agent.agent.request_scope"):
            normalized = request_scope.normalize_memory_op({"op": "create", "scope": bad_scope, "name": "x.md"})
        assert normalized is None
        assert caplog.text, f"expected warning log for invalid scope {bad_scope!r}"

    seg = request_scope.Segment(
        thread_id=f"thr-{uuid4().hex}",
        run_id=f"seg-{uuid4().hex}",
        kind=SegmentKind.USER,
        mode="continue",
        request_id="req-bad-scope",
    )
    request_scope.segments.register(seg)
    try:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="topdown_agent.agent.request_scope"):
            bad_op = {"op": "create", "scope": "project", "name": "x.md"}
            request_scope.record_memory_op(seg.run_id, seg.thread_id, bad_op)
        assert seg.memory_ops == []
        assert caplog.text
    finally:
        request_scope.segments.remove(seg)
