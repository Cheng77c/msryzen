from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.config.settings import DEFAULT_WORKSPACE_ROOT
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.state_db import data_dir, get_job_store
from topdown_agent.service.service import ToolService


async def _create_checkpointer(db_path: str) -> AsyncSqliteSaver:
    path = str(Path(db_path).expanduser().resolve(strict=False))
    await __import__("asyncio").to_thread(Path(path).parent.mkdir, parents=True, exist_ok=True)
    saver = AsyncSqliteSaver.from_conn_string(path)
    setup = getattr(saver, "setup", None)
    if callable(setup):
        result = setup()
        if inspect.isawaitable(result):
            await result
    return saver


async def create_agent(
    model: BaseChatModel,
    *,
    db_path: str | None = None,
    workspace_root: str = str(DEFAULT_WORKSPACE_ROOT),
) -> Any:
    """
    Factory: create a compiled LangGraph agent.

    Parameters
    ----------
    model:
        LangChain chat model (e.g. ChatAnthropic, ChatOpenAI).
    db_path:
        Path to the SQLite file used by the LangGraph checkpointer.
        Defaults to ``checkpoints.db`` in the state data directory.
    workspace_root:
        Root directory for job output directories.

    Returns
    -------
    compiled_graph

    Example
    -------
    ::

        from langchain_anthropic import ChatAnthropic

        agent = await create_agent(
            ChatAnthropic(model="claude-sonnet-4-6"),
        )

        config = {"configurable": {"thread_id": "user-alice:session-001"}}
        async for chunk in agent.astream(
            {"messages": [{"role": "user", "content": "Analyze this file"}]},
            config,
            stream_mode=["messages", "updates", "custom"],
        ):
            ...
    """
    ws_root = Path(workspace_root).resolve()
    await __import__("asyncio").to_thread(ws_root.mkdir, parents=True, exist_ok=True)

    checkpointer = await _create_checkpointer(db_path or str(data_dir() / "checkpoints.db"))
    svc = ToolService.auto()
    store = get_job_store()
    lineage = LineageStore()
    jm = JobManager(svc, ws_root, store, lineage)

    adapter = AgentAdapter(jm, svc, ws_root)
    tools = build_agent_tools(adapter)
    return compile_agent_graph(build_agent_graph(model, tools, adapter), checkpointer=checkpointer)


__all__ = ["create_agent"]
