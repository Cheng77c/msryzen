"""Contract tests for thread-fixed toolset binding, get_goal removal, and GOAL_NOT_ACTIVE (L2-7b)."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.request_scope import compile_agent_graph, compile_test_graph
from tests.helpers.state import make_job_store, make_thread_store, state_env
from tests.models.conftest import ANTHROPIC_RECORD, FAKE_KEY, record_dict, scaled
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.agent.tools import goal as goal_tools_mod
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.secrets import write_secret

TID = "11111111-1111-1111-1111-111111111111"


class _RecordingBound:
    def __init__(self, parent: _RecordingModel, tools: list[Any]) -> None:
        self._parent = parent
        self._names = [t.name for t in tools]
        self._schemas = [convert_to_openai_tool(t) for t in tools]

    async def ainvoke(self, _messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
        self._parent.invocations.append({
            "names": list(self._names),
            "tools_json": json.dumps(self._schemas, sort_keys=True, ensure_ascii=False),
        })
        return next(self._parent._replies, AIMessage(content="Done."))


class _RecordingModel:
    def __init__(self, replies: list[AIMessage]) -> None:
        self._replies = iter(replies)
        self.invocations: list[dict[str, Any]] = []

    def bind_tools(self, tools: Any, **_kwargs: Any) -> _RecordingBound:
        return _RecordingBound(self, list(tools))

    def bind(self, **_kwargs: Any) -> _RecordingModel:
        return self

    async def ainvoke(self, _messages: list[Any], _config: Any = None, **_kwargs: Any) -> AIMessage:
        self.invocations.append({"names": [], "tools_json": "[]"})
        return next(self._replies, AIMessage(content="Done."))


def _sse(name: str, data: dict[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


def _anthropic_ok_stream() -> bytes:
    start = _sse("message_start", {
        "type": "message_start",
        "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-haiku-5-5",
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 1},
        },
    })
    block = (
        _sse("content_block_start", {
            "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""},
        })
        + _sse("content_block_delta", {
            "type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"},
        })
        + _sse("content_block_stop", {"type": "content_block_stop", "index": 0})
    )
    end = _sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": 2},
    }) + _sse("message_stop", {"type": "message_stop"})
    return start + block + end


@pytest.fixture
async def anthropic_capture_server() -> AsyncIterator[tuple[TestServer, list[dict[str, Any]]]]:
    captured: list[dict[str, Any]] = []

    async def handle(request: web.Request) -> web.StreamResponse:
        captured.append(await request.json())
        resp = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(_anthropic_ok_stream())
        return resp

    app = web.Application()
    app.router.add_post("/v1/messages", handle)
    srv = TestServer(app, host="127.0.0.1")
    await srv.start_server()
    try:
        yield srv, captured
    finally:
        await srv.close()


def _make_adapter(tmp_path: Path) -> AgentAdapter:
    svc = Mock()
    svc.list_tools.return_value = []
    svc.locate.return_value = ("/bin/true", None)
    adapter = AgentAdapter(Mock(), svc, tmp_path / "ws")
    for meth in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, meth, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    return adapter


def _activate_test_anthropic(state_dir: Path, port: int) -> None:
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    rec = scaled(
        ModelRecord.model_validate(record_dict(
            ANTHROPIC_RECORD,
            base_url=f"http://127.0.0.1:{port}",
            capabilities={**ANTHROPIC_RECORD["capabilities"], "strict_tools": False},
        )),
        connect=0.5, idle=2.0, total=5.0,
    )
    factory.activate(
        ModelsConfig.model_construct(version=1, models={"main": rec, "aux": rec}),
        state_dir=state_dir,
        env_getter=lambda _k: None,
    )


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(var, raising=False)
        monkeypatch.delenv(var.lower(), raising=False)


def test_x1_tool_registry_and_built_tools_drop_get_goal_and_keep_update_goal(tmp_path: Path) -> None:
    """X1: TOOL_POLICY has 36 tools (13 read-only + 23 write), omits get_goal, and keeps update_goal."""
    tools = build_agent_tools(_make_adapter(tmp_path))
    by_name = {t.name: t for t in tools}
    read_only_count = sum(1 for pol in TOOL_POLICY.values() if pol.read_only)
    write_count = sum(1 for pol in TOOL_POLICY.values() if not pol.read_only)

    assert len(TOOL_POLICY) == 37
    assert (read_only_count, write_count) == (13, 24)
    assert "get_goal" not in TOOL_POLICY
    assert "update_goal" in TOOL_POLICY
    assert set(by_name) == set(TOOL_POLICY)
    assert "get_goal" not in by_name
    assert "update_goal" in by_name
    assert not hasattr(goal_tools_mod, "GetGoalSchema")
    assert "GOAL_NOT_ACTIVE" in by_name["update_goal"].description


@pytest.mark.asyncio
async def test_l1_prod_model_none_adjacent_requests_byte_identical_across_goal_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    anthropic_capture_server: tuple[TestServer, list[dict[str, Any]]],
) -> None:
    """L1: production model=None path sends byte-identical tools across ordinary, active goal, and closed goal."""
    state_dir = state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(goal_mode, "is_demo", lambda _tid: False)
    _clear_proxy_env(monkeypatch)

    srv, captured = anthropic_capture_server
    _activate_test_anthropic(state_dir, srv.port)
    store = await make_job_store(tmp_path)
    try:
        adapter = _make_adapter(tmp_path)
        compiled = compile_agent_graph(
            build_agent_graph(None, build_agent_tools(adapter), adapter),
            checkpointer=MemorySaver(),
            database=store.database,
        )
        tid = "t-l1-prod"
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u1", content="Hello")]},
            {"configurable": {"thread_id": tid, "ui_lang": "en"}, "run_id": uuid4()},
        )
        await asyncio.to_thread(goal_mode.create, tid, "Analyze sample")
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u2", content="Start goal")]},
            {"configurable": {"thread_id": tid, "ui_lang": "en"}, "run_id": uuid4()},
        )
        await asyncio.to_thread(goal_mode.set_status, tid, "complete", "done")
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u3", content="Follow up")]},
            {"configurable": {"thread_id": tid, "ui_lang": "en"}, "run_id": uuid4()},
        )
        # Closing segment must remain tool-less (D-617 ruling 3).
        await compiled.ainvoke(
            {"messages": [HumanMessage(
                id="u4", content="Summarize closure",
                additional_kwargs={"system_event": {"kind": "goal_closing", "mode": "report"}},
            )]},
            {"configurable": {"thread_id": tid, "ui_lang": "en"}, "run_id": uuid4()},
        )

        assert len(captured) == 4
        tool_payloads = [json.dumps(req["tools"], ensure_ascii=False) for req in captured[:3]]
        assert tool_payloads[0] == tool_payloads[1] == tool_payloads[2]
        names = [t["name"] for t in captured[0]["tools"]]
        assert names == sorted(names)
        assert "update_goal" in names and "get_goal" not in names
        assert not captured[3].get("tools")
    finally:
        factory.activate(None, state_dir=state_dir, env_getter=lambda _k: None)
        await store.close()


@pytest.mark.asyncio
async def test_l1_plan_switch_and_demo_mode_frozen_per_thread_and_fail_closed_on_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L1: plan_tool_enabled and demo_mode freeze per thread; is_demo()=None is never written."""
    state_dir = state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)

    store = await make_thread_store(tmp_path)
    try:
        adapter = _make_adapter(tmp_path)
        tools = build_agent_tools(adapter)
        model = _RecordingModel([AIMessage(content=f"r{i}") for i in range(8)])
        compiled = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())

        # Thread A starts ordinary (non-demo, plan_tool off), then both toggles flip on disk/DB.
        cfg_a = {"configurable": {"thread_id": "t-ord-a", "ui_lang": "en"}, "recursion_limit": 50}
        await compiled.ainvoke({"messages": [HumanMessage(id="a1", content="t1")]}, cfg_a)
        snap_a1 = await compiled.aget_state(cfg_a)
        assert snap_a1.values.get("demo_mode") is False
        assert snap_a1.values.get("plan_tool_enabled") is False

        cfg_yaml = state_dir / "config" / "app.yaml"
        cfg_yaml.parent.mkdir(parents=True, exist_ok=True)
        cfg_yaml.write_text("features:\n  plan_tool: true\n", encoding="utf-8")
        await store.set_workspace("t-ord-a", str(tmp_path / "ws"))
        await store.mark_demo("t-ord-a", str(tmp_path / "ws"))

        await compiled.ainvoke({"messages": [HumanMessage(id="a2", content="t2")]}, cfg_a)
        assert model.invocations[0]["tools_json"] == model.invocations[1]["tools_json"]
        assert "terminal" in model.invocations[1]["names"]
        assert "update_plan" not in model.invocations[1]["names"]

        # New Thread B picks up plan_tool=True and demo_mode=True, then keeps them if flipped back.
        await store.set_workspace("t-demo-b", str(tmp_path / "ws"))
        await store.mark_demo("t-demo-b", str(tmp_path / "ws"))
        cfg_b = {"configurable": {"thread_id": "t-demo-b", "ui_lang": "en"}, "recursion_limit": 50}
        await compiled.ainvoke({"messages": [HumanMessage(id="b1", content="t1")]}, cfg_b)
        snap_b1 = await compiled.aget_state(cfg_b)
        assert snap_b1.values.get("demo_mode") is True
        assert snap_b1.values.get("plan_tool_enabled") is True
        assert "terminal" not in model.invocations[2]["names"]
        assert "update_plan" in model.invocations[2]["names"]

        cfg_yaml.unlink()
        await compiled.ainvoke({"messages": [HumanMessage(id="b2", content="t2")]}, cfg_b)
        assert model.invocations[2]["tools_json"] == model.invocations[3]["tools_json"]

        # Unreadable identity (is_demo() -> None) must hide terminal fail-closed without freezing demo_mode.
        demo_state = {"val": None}
        monkeypatch.setattr(goal_mode, "is_demo", lambda _tid: demo_state["val"])
        cfg_c = {"configurable": {"thread_id": "t-unknown-c", "ui_lang": "en"}, "recursion_limit": 50}
        await compiled.ainvoke({"messages": [HumanMessage(id="c1", content="t1")]}, cfg_c)
        snap_c1 = await compiled.aget_state(cfg_c)
        assert "demo_mode" not in snap_c1.values
        assert "terminal" not in model.invocations[4]["names"]

        demo_state["val"] = True
        await compiled.ainvoke({"messages": [HumanMessage(id="c2", content="t2")]}, cfg_c)
        snap_c2 = await compiled.aget_state(cfg_c)
        assert snap_c2.values.get("demo_mode") is True
        assert "terminal" not in model.invocations[5]["names"]
        assert model.invocations[4]["tools_json"] == model.invocations[5]["tools_json"]
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"action": "set_requirements", "requirements": [
            {"excerpt": "x", "source": "objective", "check_kind": "judgment", "acceptance": "ok"},
        ]},
        {"action": "add_requirement", "excerpt": "x", "source": "objective", "check_kind": "judgment",
         "acceptance": "ok", "reason": "extra"},
        {"action": "propose_change", "req_id": "R1", "op": "retire", "reason": "obsolete"},
        {"action": "needs_user", "reason": "missing input"},
        {"action": "claim", "requirements": [
            {"id": "R1", "outcome": "met", "evidence": [
                {"kind": "run", "run_id": "r-1"},
                {"kind": "judgment", "text": "done", "refs": ["R1#0"]},
            ]},
        ]},
    ],
)
async def test_l2_update_goal_without_goal_returns_GOAL_NOT_ACTIVE(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any],
) -> None:
    """L2: every update_goal action returns GOAL_NOT_ACTIVE without propose_goal guidance when no goal exists."""
    state_env(monkeypatch, tmp_path)
    tool = next(t for t in goal_tools_mod.build_goal_tools(None) if t.name == "update_goal")
    env = json.loads(await tool.ainvoke(payload, {"configurable": {"thread_id": TID}}))
    assert env["ok"] is False
    assert env["error_code"] == "GOAL_NOT_ACTIVE"
    assert env["next_step"]
    assert "propose_goal" not in env["next_step"]


@pytest.mark.asyncio
async def test_l2_update_goal_non_active_statuses_and_graph_error_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2 & D-617: paused/ended return GOAL_NOT_ACTIVE; claim on complete keeps GOAL_ALREADY_COMPLETE."""
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(goal_mode, "is_demo", lambda _tid: False)
    tool = next(t for t in goal_tools_mod.build_goal_tools(None) if t.name == "update_goal")
    cfg = {"configurable": {"thread_id": TID}}
    claim_args = {
        "action": "claim",
        "requirements": [{
            "id": "R1", "outcome": "met",
            "evidence": [
                {"kind": "run", "run_id": "r-1"},
                {"kind": "judgment", "text": "x", "refs": ["R1#0"]},
            ],
        }],
    }

    await asyncio.to_thread(goal_mode.create, TID, "Test objective")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user pause")
    paused_claim = json.loads(await tool.ainvoke(claim_args, cfg))
    assert paused_claim["error_code"] == "GOAL_NOT_ACTIVE"

    await asyncio.to_thread(goal_mode.set_status, TID, "active")
    await asyncio.to_thread(goal_mode.set_status, TID, "complete", "done")
    complete_needs = json.loads(await tool.ainvoke({"action": "needs_user", "reason": "x"}, cfg))
    assert complete_needs["error_code"] == "GOAL_NOT_ACTIVE"
    complete_claim = json.loads(await tool.ainvoke(claim_args, cfg))
    assert complete_claim["error_code"] == "GOAL_ALREADY_COMPLETE"

    # Graph execution on ordinary thread answers update_goal with ToolMessage.status == "error".
    adapter = _make_adapter(tmp_path)
    tools = build_agent_tools(adapter)
    call_msg = AIMessage(content="", tool_calls=[{
        "name": "update_goal",
        "args": {"action": "needs_user", "reason": "blocked"},
        "id": "tc-ug",
        "type": "tool_call",
    }])
    model = _RecordingModel([call_msg, AIMessage(content="Continuing normally.")])
    compiled = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
    res = await compiled.ainvoke(
        {"messages": [HumanMessage(id="u-ord", content="Do task")]},
        {"configurable": {"thread_id": "t-ord-ug", "ui_lang": "en"}, "recursion_limit": 50},
    )
    tool_msg = next(m for m in res["messages"] if isinstance(m, ToolMessage) and m.tool_call_id == "tc-ug")
    assert tool_msg.status == "error"
    body = json.loads(tool_msg.content)
    assert body["ok"] is False and body["error_code"] == "GOAL_NOT_ACTIVE"
    assert "propose_goal" not in body["next_step"]


@pytest.mark.asyncio
async def test_propose_change_unknown_req_does_not_reference_get_goal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze proteomics data")
    tool = next(t for t in goal_tools_mod.build_goal_tools(None) if t.name == "update_goal")
    cfg = {"configurable": {"thread_id": TID}}
    await tool.ainvoke({
        "action": "set_requirements",
        "requirements": [{
            "excerpt": "Analyze proteomics data", "source": "objective",
            "check_kind": "judgment", "acceptance": "complete",
        }],
    }, cfg)
    err = json.loads(await tool.ainvoke({
        "action": "propose_change", "req_id": "R99", "op": "retire", "reason": "typo",
    }, cfg))
    assert err["ok"] is False and err["error_code"] == "INVALID_ARGUMENT"
    assert "get_goal" not in err["next_step"]
