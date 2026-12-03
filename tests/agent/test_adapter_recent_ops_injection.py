"""BE-8: AgentAdapter.build_recent_user_ops_block returns <recent_user_ops>."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.user_ops_log import UserOpsLog


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest.fixture
def adapter(store: JobStore) -> AgentAdapter:
    jm = MagicMock()
    jm._store = store
    a = AgentAdapter.__new__(AgentAdapter)
    a._jm = jm
    return a


@pytest.mark.asyncio
async def test_block_empty_when_thread_id_missing(adapter: AgentAdapter) -> None:
    assert await adapter.build_recent_user_ops_block("") == ""


@pytest.mark.asyncio
async def test_block_empty_when_no_ops(adapter: AgentAdapter) -> None:
    assert await adapter.build_recent_user_ops_block("t-empty") == ""


@pytest.mark.asyncio
async def test_block_contains_recorded_ops(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    log = UserOpsLog(store)
    await log.record("t1", "draft_create", "n1", {"tool": "topfd"})
    await log.record("t1", "draft_run", "n1", {"run_id": "run-1"})

    block = await adapter.build_recent_user_ops_block("t1")
    assert block.startswith("<recent_user_ops>")
    assert block.endswith("</recent_user_ops>")
    # Newest first — draft_run appears before draft_create.
    assert block.index("draft_run") < block.index("draft_create")


@pytest.mark.asyncio
async def test_block_respects_limit(
    adapter: AgentAdapter, store: JobStore,
) -> None:
    log = UserOpsLog(store)
    for i in range(5):
        await log.record("t2", f"op_{i}", "n", {"i": i})
    block = await adapter.build_recent_user_ops_block("t2", limit=2)
    # Should include only the 2 newest (op_4, op_3); not op_0.
    assert "op_4" in block
    assert "op_3" in block
    assert "op_0" not in block
