"""Compile test graphs through the production entry point."""

from collections.abc import Callable
from typing import Any
from uuid import uuid4

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import Segment, compile_agent_graph, segments
from topdown_agent.agent.request_state import SegmentKind
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.db.connection import Database

database_for: Callable[[Checkpointer], Database] | None = None


def compile_test_graph(
    builder: StateGraph, *, checkpointer: Checkpointer = None
) -> CompiledStateGraph:
    """Compile with the current test's isolated database."""
    database = database_for(checkpointer) if database_for is not None else None
    return compile_agent_graph(builder, checkpointer=checkpointer, database=database)


def build_test_graph(
    model: BaseChatModel, tools: list[StableStructuredTool], adapter: AgentAdapter,
) -> CompiledStateGraph:
    """Build a test agent with in-memory checkpoints and an isolated request database."""
    return compile_test_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())


async def invoke_tools_node(node: Any, state: AgentState, config: RunnableConfig) -> Command:
    """Invoke the tools node with the segment normally supplied by a graph run."""
    thread_id = str((config.get("configurable") or {}).get("thread_id") or "")
    seg = Segment(thread_id, str(uuid4()), SegmentKind.OTHER, "continue", request_id="req-test")
    segments.register(seg)
    try:
        return await node.ainvoke(state, config)
    finally:
        segments.remove(seg)
