from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
import pytest_asyncio
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Checkpointer

from tests.helpers import request_scope
from tests.helpers.state import state_db_file
from topdown_agent.agent import request_state, thread_stop
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.config import settings
from topdown_agent.db.connection import Database
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import state_db


@pytest_asyncio.fixture(autouse=True)
async def _isolate_compiled_graph_requests(tmp_path):
    databases: dict[MemorySaver | None, Database] = {}

    def database_for(checkpointer: Checkpointer) -> Database:
        # Each new memory saver represents an independent test conversation store.
        key = checkpointer if isinstance(checkpointer, MemorySaver) else None
        if key not in databases:
            databases[key] = Database(state_db_file(tmp_path / f"graph-requests-{len(databases)}"))
        return databases[key]

    default_workspace = tmp_path.with_name(f"{tmp_path.name}-backend")
    # Close the process stores after the test's monkeypatch fixture restores their getters.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(request_scope, "database_for", database_for)
        patch.setattr(settings, "DEFAULT_WORKSPACE_ROOT", default_workspace)
        yield
    for database in databases.values():
        await database.close()
    await state_db.aclose_stores()


@pytest_asyncio.fixture(autouse=True)
async def _register_goal_loop():
    from topdown_agent.agent import goal_store

    loop = asyncio.get_running_loop()
    goal_store.register_loop(loop)
    try:
        yield
    finally:
        goal_store.unregister_loop(loop)


@pytest.fixture
def persist_request_stop():
    async def persist(thread_id: str, *, user_message_id: str = "original") -> None:
        database = await thread_stop._request_database(thread_id)
        async with database.write() as tx:
            row = await agent_requests.latest(tx, thread_id)
            if row is None:
                row = await agent_requests.insert(tx, {
                    "thread_id": thread_id, "request_id": f"req-{user_message_id}", "state": "working",
                    "opened_by": "user", "user_message_id": user_message_id,
                })
            await agent_requests.transition(
                tx, row["request_id"], request_state.UserStop(isoformat_z()), expect_rev=row["rev"],
            )

    return persist


@pytest_asyncio.fixture
async def file_workspace(tmp_path_factory):
    """Select a workspace in a test database and return its tool-call config."""
    from tests.helpers.state import make_thread_store, seed_thread
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.workspace import WorkspaceResolver

    store = await make_thread_store(tmp_path_factory.mktemp("file-tool-state"))
    resolver = WorkspaceResolver(store)

    async def select(adapter, thread_id="file-tools", workspace=None):
        root = adapter._workspace_root if workspace is None else workspace
        await seed_thread(store, thread_id, root)
        if isinstance(adapter, AgentAdapter):
            adapter._resolver = resolver
        else:
            adapter.path_context = resolver.path_context
        return {"configurable": {"thread_id": thread_id}}

    yield select
    await store.close()


@pytest.fixture
def completed_ordinary_review(monkeypatch):
    """Give tests of other gates an explicit successful completion checker."""
    def install():
        from dataclasses import replace
        from unittest.mock import AsyncMock, Mock

        from langchain_core.messages import AIMessage

        from topdown_agent.agent import reason_steps

        original = reason_steps.select_model
        reviewer = Mock(ainvoke=AsyncMock(return_value=AIMessage(content=
            '{"status":"complete","remaining":[],"deliverables":[]}')))

        async def select(ctx, brake, config, bindings):
            selection = await original(ctx, brake, config, bindings)
            return replace(selection, model=reviewer) if selection.closing else selection

        monkeypatch.setattr(reason_steps, "select_model", select)
    return install


@pytest_asyncio.fixture(autouse=True)
async def _let_turn_end_hooks_finish():
    """Wait for the fire-and-forget turn-end work a graph run leaves behind.

    ``dispatch_turn_end`` spawns background observer tasks the graph never awaits.
    One of them opens the process-wide ThreadStore (an aiosqlite connection on a
    non-daemon thread). If the test ends while it is still inside
    ``aiosqlite.connect``, the loop teardown cancels it half way: the worker thread
    is already running but the connection was never stored, so nothing can close it
    and pytest hangs after its summary line.
    """
    yield
    from topdown_agent.agent.hooks import _bg_tasks

    for _ in range(5):
        pending = [t for t in _bg_tasks if not t.done()]
        if not pending:
            return
        await asyncio.wait(pending, timeout=10)


@pytest.fixture
def plan_tool_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Enable features.plan_tool in app.yaml under tmp_path for tests exercising update_plan."""
    raw = os.environ.get("STUDIO_STATE_DIR")
    state_dir = tmp_path / "state"
    if raw:
        candidate = Path(raw).resolve()
        if candidate.is_relative_to(tmp_path.resolve()):
            state_dir = candidate
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_dir))
    cfg = state_dir / "config" / "app.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("features:\n  plan_tool: true\n", encoding="utf-8")
    return cfg
