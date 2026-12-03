"""State database fixtures for repository tests."""

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import Database


@pytest.fixture
async def state_db(tmp_path: Path) -> AsyncIterator[Database]:
    async with await open_state(tmp_path) as db:
        yield db


@pytest.fixture
async def seeded_request_id(state_db: Database) -> str:
    request_id = "req-message-a"
    now = isoformat_z()
    async with state_db.write() as tx:
        await tx.execute(
            "INSERT INTO agent_request "
            "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
            "VALUES (?, 'thread-a', 'working', 'user', 'message-a', ?, ?)",
            (request_id, now, now),
        )
    return request_id
