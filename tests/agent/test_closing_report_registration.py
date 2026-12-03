"""A budget or brake that forces the closing reply must not leave an existing report unregistered.

Graph-level scenarios: a scripted model writes a report, keeps working until the step budget
brake closes the turn, and a recording create_artifact stands in for the artifact store."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import CFG as BASE_CFG
from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, state
from tests.helpers.request_scope import compile_test_graph
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools

REPORT = "analysis/analysis_report.html"
CFG = {"configurable": {"thread_id": "ordinary", "ui_lang": "en"}, "recursion_limit": 30}


@pytest.fixture
async def adapter(tmp_path, monkeypatch, file_workspace):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda tid: False)
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    await file_workspace(adapter, BASE_CFG["configurable"]["thread_id"])
    for name in ("build_tree_context_cached", "build_recent_user_ops_block",
                 "build_canvas_summary", "build_unresolved_failures_block", "build_active_sweeps_block"):
        setattr(adapter, name, AsyncMock(return_value=""))
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    return adapter


def _registrar(calls: list[dict]) -> StructuredTool:
    async def create_artifact(path: str, title: str, kind: str | None = None) -> str:
        calls.append({"path": path, "title": title})
        return json.dumps({"ok": True, "kind": "artifact", "data": {"title": title}})

    return StructuredTool.from_function(
        coroutine=create_artifact, name="create_artifact", description="Register a workspace file.",
    )


def _reads(n: int) -> list[AIMessage]:
    return [call("read_file", {"file_path": "analysis/in.txt"}, f"r{i}") for i in range(n)]


async def _run_to_budget(adapter, tmp_path, head: list[AIMessage]):
    (tmp_path / "analysis").mkdir(exist_ok=True)
    (tmp_path / "analysis/in.txt").write_text("x\n")
    calls: list[dict] = []
    model = ScriptedModel([*head, *_reads(30), AIMessage(content="Closing summary.")],
                          decision("complete", remaining=[], deliverables=[]))
    tools = [*build_file_tools(adapter), _registrar(calls)]
    graph = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
    result = await graph.ainvoke(state(), CFG)
    return result["messages"], calls


def _budget_closed(msgs) -> bool:
    return any((m.response_metadata or {}).get("goal_cap") for m in msgs if isinstance(m, AIMessage))


@pytest.mark.asyncio
async def test_step_budget_close_registers_the_existing_report(adapter, tmp_path):
    write = call("write_file", {"file_path": REPORT, "text": "<html><body>partial</body></html>"}, "w")
    msgs, calls = await _run_to_budget(adapter, tmp_path, [write])
    assert _budget_closed(msgs)
    assert [c["path"] for c in calls] == [REPORT]
    assert "auto-registered at budget end" in calls[0]["title"]
    # the registration is part of the transcript, before the closing reply
    names = [tc["name"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    assert names.count("create_artifact") == 1
    closing = next(
        i for i, m in enumerate(msgs) if isinstance(m, AIMessage) and (m.response_metadata or {}).get("goal_cap")
    )
    before = msgs[closing - 1]
    assert isinstance(before, ToolMessage) and before.name == "create_artifact"


@pytest.mark.asyncio
async def test_a_report_the_model_already_registered_is_not_registered_again(adapter, tmp_path):
    head = [
        call("write_file", {"file_path": REPORT, "text": "<html><body>done</body></html>"}, "w"),
        call("create_artifact", {"path": REPORT, "title": "Report"}, "c"),
    ]
    msgs, calls = await _run_to_budget(adapter, tmp_path, head)
    assert _budget_closed(msgs)
    assert [c["title"] for c in calls] == ["Report"]


@pytest.mark.asyncio
async def test_a_report_edited_after_registration_is_registered_again(adapter, tmp_path):
    head = [
        call("write_file", {"file_path": REPORT, "text": "<html><body>v1</body></html>"}, "w"),
        call("create_artifact", {"path": REPORT, "title": "Report"}, "c"),
        call("write_file", {"file_path": REPORT, "text": "<html><body>v2</body></html>"}, "w2"),
    ]
    msgs, calls = await _run_to_budget(adapter, tmp_path, head)
    assert _budget_closed(msgs)
    assert [c["title"] for c in calls][0] == "Report"
    assert "auto-registered at budget end" in calls[-1]["title"] and len(calls) == 2


@pytest.mark.asyncio
async def test_budget_close_without_any_report_registers_nothing(adapter, tmp_path):
    msgs, calls = await _run_to_budget(adapter, tmp_path, [])
    assert _budget_closed(msgs)
    assert calls == []


def test_soft_budget_warnings_tell_the_model_to_register_the_report_first():
    goal = {"status": "active", "budget": {}}
    for cause in (goal_mode.CAP_TOKENS_SOFT, goal_mode.CAP_TURN_CALLS):
        block = goal_mode.cap_block("soft", cause, 10**6, goal)
        assert "create_artifact" in block and "incomplete" in block
    hard = goal_mode.cap_block("hard", goal_mode.CAP_TOKENS, 1, goal)
    assert "auto-registered at budget end" in hard


def test_files_a_bash_command_only_reads_are_not_counted_as_written():
    from topdown_agent.agent import closing_report

    msgs = [
        call("bash", {"command": "cat analysis/analysis_report.html | head"}, "b1"),
        call("bash", {"command": "ls analysis/*report*.md"}, "b2"),
    ]
    assert closing_report.unregistered_report(msgs) is None


@pytest.mark.asyncio
async def test_a_failed_registration_injects_no_success_looking_pair():
    from topdown_agent.agent import closing_report

    async def refuse(path: str, title: str) -> str:
        return json.dumps({"ok": False, "error": {"code": "NOT_A_FILE"}})

    tool = StructuredTool.from_function(coroutine=refuse, name="create_artifact", description="x")
    msgs = [call("write_file", {"file_path": REPORT, "text": "<html></html>"}, "w")]
    assert await closing_report.register_before_closing(msgs, {"create_artifact": tool}, {}) == []
