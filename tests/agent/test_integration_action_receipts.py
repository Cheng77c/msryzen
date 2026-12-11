"""Workflow receipts expose the workspace integration route."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.edit_workflow import build_edit_workflow_tools
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.runtime.dag_normaliser import make_tab
from topdown_agent.runtime.graph_doc import empty_doc
from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision
from tests.agent.test_run_workflow import adapter
from tests.helpers.state import state_env
from tests.helpers.request_scope import compile_test_graph


@pytest.fixture
def drive(adapter, monkeypatch, tmp_path):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda tid: False)
    for name in ("build_background_jobs_block", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        monkeypatch.setattr(adapter, name, AsyncMock(return_value=""))

    async def run(name, args, mode="auto"):
        model = ScriptedModel([call(name, args, "operation"), AIMessage(content="The operation was checked.")],
                              decision("complete", remaining=[], next_step="", deliverables=[]))
        tools = build_edit_workflow_tools(adapter) + build_run_workflow_tools(adapter)
        graph = compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
        result = await graph.ainvoke({"messages": [HumanMessage(id="request", content="Prepare this tool integration.")],
            "approval_mode": mode},
            {"configurable": {"thread_id": "integration", "ui_lang": "en"}, "recursion_limit": 40})
        return [json.loads(m.content) for m in result["messages"] if isinstance(m, ToolMessage)]
    return run


def assert_route(receipt):
    text = json.dumps(receipt, ensure_ascii=False)
    for entry in ("tool-integration", "write_file", "find_tools", "run_workflow", "register_toolpack"):
        assert entry in text, f"integration receipt omitted executable route entry {entry}"
    route = receipt["data"]["integration"]
    assert [stage["action"] for stage in route["stages"]] == [
        "write_file", "find_tools", "run_workflow", "register_toolpack"]
    assert "load_skill" in route["next_step"] and route["skill"] == "tool-integration"


@pytest.mark.parametrize("mode", ["auto", "interactive"])
async def test_unknown_workflow_tool_returns_integration_route(drive, mode):
    receipts = await drive("edit_workflow", {"ops": [{"op": "add_step", "tool": "table_adapter"}]}, mode)
    assert receipts and receipts[0]["ok"] is False
    assert_route(receipts[0])


@pytest.mark.parametrize("mode", ["auto", "interactive"])
@pytest.mark.parametrize("batch", [False, True])
async def test_submit_unknown_workflow_tool_returns_integration_route(adapter, drive, mode, batch):
    doc = empty_doc()
    for ident in ("first", "second"):
        tab = make_tab(title=ident, origin="agent", edges=[], steps=[
            {"step_id": "assemble", "tool": "table_adapter", "params": {}}])
        tab.update(panel="bottom-up", tab_id=ident)
        doc["tabs"].append(tab)
    doc["active_tab_id"] = "first"
    await adapter._jm._store.save_graph_doc("integration", doc)
    args = {"action": "start", **({"tab_ids": ["first", "second"]} if batch else {"tab_id": "first"})}
    receipts = await drive("run_workflow", args, mode)
    assert receipts and receipts[0]["ok"] is False
    assert_route(receipts[0])
