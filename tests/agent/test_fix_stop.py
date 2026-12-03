"""Stop behavior tests for graph execution, continuation settlement, and resume."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from topdown_agent.agent import goal as goal_mode, hooks, request_state, run_wake, thread_stop
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.agent.tools.plan import build_plan_tools
from topdown_agent.agent.tool_registry import TOOL_POLICY, ToolPolicy
from tests.helpers.state import state_env
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.repos import agent_segments
from topdown_agent.runtime import state_db

TID = "11111111-1111-1111-1111-111111111111"
CFG = {"configurable": {"thread_id": TID, "ui_lang": "en"}}


def _review(status="continue", **kw):
    return {
        "status": status,
        "remaining": kw.get("remaining", ["finish analysis"]),
        "next_step": kw.get("next_step", "Complete the remaining step."),
        "blocker": "",
        "deliverables": [],
        "attempted": [],
        "candidate_consistent": True,
        "latest_only": False,
        "claimed_completed": [],
        "missing_from_evidence": [],
    }


@pytest.fixture
def env(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(hooks, "dispatch_title", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    for name in (
        "build_tree_context_cached",
        "build_recent_user_ops_block",
        "build_canvas_summary",
        "build_unresolved_failures_block",
        "build_active_sweeps_block",
    ):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    yield adapter, tmp_path


class BlockingScriptedModel:
    def __init__(self, on_call=None, on_review=None):
        self.on_call = on_call
        self.on_review = on_review
        self.calls = []
        self.reviews = 0

    def bind_tools(self, *args, **kwargs):
        return self

    def bind(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None, **kwargs):
        if any("Ordinary task completion review" in str(m.content) for m in messages):
            self.reviews += 1
            val = self.on_review(self.reviews, messages) if self.on_review else _review("complete", remaining=[])
            return AIMessage(content=json.dumps(val))
        self.calls.append(messages)
        if self.on_call:
            res = self.on_call(len(self.calls), messages)
            if asyncio.iscoroutine(res):
                return await res
            return res
        return AIMessage(content="Done.")


def _compile(adapter, model, extra_tools=()):
    tools = (
        build_file_tools(adapter)
        + build_plan_tools(adapter)
        + build_knowledge_tools(adapter)
        + list(extra_tools)
    )
    return compile_agent_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver(),
                               database=state_db.get_job_store().database)


async def test_in_flight_llm_aborted_immediately_on_user_stop(env, persist_request_stop):
    adapter, _ = env
    started = asyncio.Event()

    async def slow_model(idx, messages):
        started.set()
        await asyncio.sleep(30)
        return AIMessage(content="Should never return after stop")

    model = BlockingScriptedModel(on_call=slow_model)
    graph = _compile(adapter, model)

    run_task = asyncio.create_task(
        graph.ainvoke({"messages": [HumanMessage(content="Analyze sample", id="u1")]}, CFG)
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    await persist_request_stop(TID)
    thread_stop.cancel_active(TID)

    await asyncio.wait_for(run_task, timeout=2.0)
    assert len(model.calls) == 1
    assert model.reviews == 0
    async with state_db.get_job_store().database.read() as conn:
        segment, = await agent_segments.for_request(conn, "req-u1")
    assert (segment["exit"], segment["exit_code"]) == ("stopped", "USER_STOP")

    with pytest.raises(request_state.IllegalRequestTransition):
        await graph.ainvoke(None, CFG)
    assert len(model.calls) == 1
    assert await thread_stop.is_stopped(TID)


async def test_stop_during_long_tool_batch_writes_cancelled_and_stops(env, monkeypatch, persist_request_stop):
    adapter, _ = env
    monkeypatch.setitem(TOOL_POLICY, "slow_probe", ToolPolicy(risk="low", read_only=True))
    tool_started = asyncio.Event()

    async def slow_tool_fn(x: str) -> str:
        tool_started.set()
        await asyncio.sleep(30)
        return json.dumps({"ok": True, "kind": "result"})

    slow_tool = StructuredTool.from_function(
        coroutine=slow_tool_fn,
        name="slow_probe",
        description="Read-only probe for stop testing.",
    )

    def on_call(idx, messages):
        if idx == 1:
            return AIMessage(content="", tool_calls=[{"name": "slow_probe", "args": {"x": "1"}, "id": "tc1"}])
        return AIMessage(content="After tool")

    model = BlockingScriptedModel(on_call=on_call)
    graph = _compile(adapter, model, extra_tools=[slow_tool])

    run_task = asyncio.create_task(
        graph.ainvoke({"messages": [HumanMessage(content="Run probe", id="u1")]}, CFG)
    )
    await asyncio.wait_for(tool_started.wait(), timeout=2.0)
    await persist_request_stop(TID)
    thread_stop.cancel_active(TID)

    result = await asyncio.wait_for(run_task, timeout=2.0)
    assert len(model.calls) == 1
    last_msg = result["messages"][-1]
    assert last_msg.type == "tool"
    assert json.loads(last_msg.content)["error_code"] == "CANCELLED"
    assert await thread_stop.is_stopped(TID)


async def test_new_user_message_clears_stop_and_resumes_work(env, persist_request_stop):
    adapter, _ = env
    calls_text = []

    async def on_call(idx, messages):
        calls_text.append(idx)
        if idx == 1:
            await persist_request_stop(TID)
        return AIMessage(content=f"Reply {idx}")

    model = BlockingScriptedModel(
        on_call=on_call,
        on_review=lambda idx, m: _review("complete", remaining=[], next_step=""),
    )
    graph = _compile(adapter, model)

    await graph.ainvoke({"messages": [HumanMessage(content="First", id="u1")]}, CFG)
    assert await thread_stop.is_stopped(TID)
    assert len(calls_text) == 1

    res = await graph.ainvoke({"messages": [HumanMessage(content="Resume with new task", id="u2")]}, CFG)
    assert len(calls_text) == 2
    assert not await thread_stop.is_stopped(TID)
    assert res["messages"][-1].content == "Reply 2"


async def test_not_stopped_continuation_and_approval_equivalence(env, monkeypatch, plan_tool_on):
    adapter, _ = env
    plan = {"steps": [{"step": "step 1", "status": "pending"}]}

    def on_call(idx, messages):
        if idx == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "update_plan", "args": plan, "id": "plan1"}],
            )
        if idx == 2:
            return AIMessage(content="Draft before review")
        return AIMessage(content="Finished cleanly")

    review_calls = 0

    def on_review(idx, messages):
        nonlocal review_calls
        review_calls += 1
        if idx == 1:
            return _review("continue", remaining=["complete step 1"])
        return _review("complete", remaining=[], next_step="")

    model = BlockingScriptedModel(on_call=on_call, on_review=on_review)
    graph = _compile(adapter, model)

    res = await graph.ainvoke({"messages": [HumanMessage(content="Complete the task", id="u-equiv")]}, CFG)
    # Ordinary chat: no completion review and no resume; the reply is delivered as written.
    assert len(model.calls) == 2
    assert review_calls == 0
    assert res["messages"][-1].content == "Draft before review"
    assert not await thread_stop.is_stopped(TID)

    # HITL internal interrupt() (await_approval) must NOT mark user-stopped and must resume normally
    monkeypatch.setitem(TOOL_POLICY, "approval_probe", ToolPolicy(risk="high", read_only=True))

    async def probe_ok(x: str) -> str:
        return json.dumps({"ok": True, "kind": "result", "x": x})

    probe_tool = StructuredTool.from_function(coroutine=probe_ok, name="approval_probe", description="Approval probe.")

    def on_hitl(idx, messages):
        if idx == 1:
            return AIMessage(content="", tool_calls=[{"name": "approval_probe", "args": {"x": "ok"}, "id": "tc-hitl"}])
        return AIMessage(content="After approval")

    hitl_graph = _compile(
        adapter,
        BlockingScriptedModel(on_call=on_hitl, on_review=lambda idx, m: _review("complete", remaining=[], next_step="")),
        extra_tools=[probe_tool],
    )
    hitl_cfg = {"configurable": {"thread_id": "22222222-2222-2222-2222-222222222222", "ui_lang": "en"}}
    paused = await hitl_graph.ainvoke({"messages": [HumanMessage(content="Need approval", id="u-hitl")]}, hitl_cfg)
    assert paused.get("__interrupt__")
    assert not await thread_stop.is_stopped(hitl_cfg["configurable"]["thread_id"])
    approval_id = paused["__interrupt__"][0].value["approval_id"]
    resumed = await hitl_graph.ainvoke(
        Command(resume={"approved": True, "approval_id": approval_id}),
        hitl_cfg,
    )
    assert "After approval" in str(resumed["messages"][-1].content)
    assert not await thread_stop.is_stopped(hitl_cfg["configurable"]["thread_id"])
