"""Additional boundaries for the two ordinary-continuation reviews."""
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import MemorySaver

from topdown_agent.agent import compaction, continuation, goal, hooks
from topdown_agent.agent.graph import _make_compact_node, build_agent_graph
from topdown_agent.agent.hooks.annotate import analyze_annotate
from tests.agent.test_compact_node import _NoTreeAdapter, _big_history
from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state


def unavailable_review():
    raise ValueError("synthetic completion check unavailable")


def observation(name, args, content, ident):
    return [call(name, args, ident), ToolMessage(name=name, content=content, tool_call_id=ident)]


async def test_annotation_waits_for_a_final_reply(setup_graph):
    auxiliary = Mock(ainvoke=AsyncMock(return_value=AIMessage(content="A short note.")))
    ctx = hooks.HookContext(thread_id="ordinary", state={}, config=CFG, adapter=setup_graph.adapter,
        messages=[HumanMessage(content="Please analyze the results (node ID: 00000000-0000-0000-0000-000000000001)")],
        ai_response=AIMessage(content="The analysis is pending."), bg_model=auxiliary, is_turn_final=False)
    setup_graph.adapter.update_agent_note = AsyncMock()
    await analyze_annotate(ctx)
    auxiliary.ainvoke.assert_not_awaited()
    await analyze_annotate(replace(ctx, is_turn_final=True))
    auxiliary.ainvoke.assert_awaited_once()


