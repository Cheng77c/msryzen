"""BE-6: recent_user_ops append + trim + recent()."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.user_ops_log import UserOpsLog


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest.mark.asyncio
async def test_record_and_recent_newest_first(store: JobStore) -> None:
    log = UserOpsLog(store)
    await log.record("t1", "draft_create", "n1", {"tool": "topfd"})
    await log.record("t1", "draft_edit", "n1", {"k": 1})
    await log.record("t1", "node_delete", "n1", {"cascade": False})

    ops = await log.recent("t1")
    assert len(ops) == 3
    assert [o["op"] for o in ops] == ["node_delete", "draft_edit", "draft_create"]
    assert ops[0]["node_id"] == "n1"
    assert ops[0]["detail"] == {"cascade": False}


@pytest.mark.asyncio
async def test_trim_to_50(store: JobStore) -> None:
    log = UserOpsLog(store)
    for i in range(51):
        await log.record("t1", "op_ix", f"n{i}", {"i": i})

    ops = await log.recent("t1", limit=200)
    assert len(ops) == 50
    # Newest (i=50) first; oldest kept row should be i=1.
    assert ops[0]["detail"] == {"i": 50}
    assert ops[-1]["detail"] == {"i": 1}


@pytest.mark.asyncio
async def test_thread_isolation(store: JobStore) -> None:
    log = UserOpsLog(store)
    await log.record("t1", "a", "n1", {})
    await log.record("t2", "b", "n1", {})
    assert [o["op"] for o in await log.recent("t1")] == ["a"]
    assert [o["op"] for o in await log.recent("t2")] == ["b"]


@pytest.mark.asyncio
async def test_record_ignores_empty_thread_id(store: JobStore) -> None:
    log = UserOpsLog(store)
    await log.record(None, "x", "n1", {})
    await log.record("", "y", "n1", {})
    assert await log.recent("") == []


@pytest.mark.asyncio
async def test_recent_respects_limit(store: JobStore) -> None:
    log = UserOpsLog(store)
    for i in range(10):
        await log.record("t1", "op", f"n{i}", {"i": i})
    ops = await log.recent("t1", limit=3)
    assert len(ops) == 3
    assert [o["detail"]["i"] for o in ops] == [9, 8, 7]
