"""Synthetic graph scenarios for ordinary task execution and stop receipts."""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from topdown_agent.agent import continuation, goal, run_wake
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.goal import build_goal_tools
from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state


async def test_failed_and_blocked_plan_steps_remain_outstanding(setup_graph, plan_tool_on):
    items = [{"step": "Transform the source", "status": "failed"},
             {"step": "Validate the output", "status": "blocked"}]
    graph, _ = setup_graph([call("update_plan", {"items": items}, "plan"),
        AIMessage(content="The transformation failed and validation remains blocked.")],
        decision("blocked", blocker="The attempted source read failed.", attempted=["attempted source read"]))
    result = await graph.ainvoke(state(), CFG)
    assert result.get("plan") == items, "failed work cannot be represented in the plan"
    receipts = [json.loads(m.content) for m in result["messages"] if isinstance(m, ToolMessage)]
    assert receipts[0]["ok"] and "已完成 0" in receipts[0]["message"]


