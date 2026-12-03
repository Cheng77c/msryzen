"""Exercise request persistence through caller-owned SQLite transactions."""

import json
import re
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from types import MappingProxyType

import pytest

from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.connection import Database
from topdown_agent.repos import agent_requests, agent_segments


def _request_values(message_id: str, thread_id: str = "thread-a") -> dict[str, str]:
    return {
        "request_id": f"req-{message_id}",
        "thread_id": thread_id,
        "opened_by": "user",
        "user_message_id": message_id,
        "state": "working",
    }


async def test_repo_columns_match_schema(state_db: Database) -> None:
    async with state_db.read() as conn:
        async with conn.execute("PRAGMA table_info(agent_request)") as cursor:
            request_columns = {row["name"] for row in await cursor.fetchall()}
        async with conn.execute("PRAGMA table_info(agent_segment)") as cursor:
            segment_columns = {row["name"] for row in await cursor.fetchall()}
        async with conn.execute(
            "SELECT sql FROM sqlite_schema WHERE type = 'trigger' AND name = 'trg_agent_request_rev'",
        ) as cursor:
            trigger = await cursor.fetchone()

    assert request_columns >= agent_requests._INSERT_COLUMNS
    assert request_columns >= agent_requests._UPDATE_COLUMNS
    assert segment_columns >= agent_segments._INSERT_COLUMNS
    assert trigger is not None
    update_of = re.search(
        r"\bAFTER\s+UPDATE\s+OF\s+(.*?)\s+ON\s+agent_request\b", trigger["sql"], re.IGNORECASE | re.DOTALL,
    )
    assert update_of is not None
    assert {column.strip() for column in update_of[1].split(",")} == agent_requests._REV_COLUMNS


async def test_request_insert_and_latest_by_thread(state_db: Database) -> None:
    earlier = isoformat_z(datetime(2026, 1, 1, tzinfo=UTC))
    later = isoformat_z(datetime(2026, 1, 2, tzinfo=UTC))
    async with state_db.read() as conn:
        assert await agent_requests.latest(conn, "thread-a") is None
        assert await agent_requests.get(conn, "missing") is None
    async with state_db.write() as tx:
        first = await agent_requests.insert(
            tx,
            MappingProxyType({**_request_values("message-1"), "created_at": earlier}),
        )
        assert first["rev"] == 0
        await agent_requests.compare_and_swap(tx, first["request_id"], {"state": "done"}, expect_rev=0)
        current = await agent_requests.insert(tx, {**_request_values("message-2"), "created_at": later})
        assert await agent_requests.get(tx, current["request_id"]) == current
        assert await agent_requests.latest(tx, "thread-a") == current
        await agent_requests.insert(tx, _request_values("message-3", "thread-b"))

    async with state_db.read() as conn:
        assert await agent_requests.latest(conn, "thread-a") == current
        previous = await agent_requests.get(conn, first["request_id"])
        assert previous is not None
        assert previous["state"] == "done"


async def test_latest_breaks_timestamp_ties_by_insertion(state_db: Database) -> None:
    created_at = isoformat_z(datetime(2026, 1, 1, tzinfo=UTC))
    async with state_db.write() as tx:
        await agent_requests.insert(
            tx, {**_request_values("message-z"), "state": "done", "created_at": created_at},
        )
        last = await agent_requests.insert(
            tx, {**_request_values("message-a"), "state": "done", "created_at": created_at},
        )
    async with state_db.read() as conn:
        assert await agent_requests.latest(conn, "thread-a") == last


async def test_request_cas_rejects_stale_rev(state_db: Database, seeded_request_id: str) -> None:
    async with state_db.read() as conn:
        snapshot = await agent_requests.get(conn, seeded_request_id)
    assert snapshot is not None
    async with state_db.write() as tx:
        winner = await agent_requests.compare_and_swap(
            tx, seeded_request_id, {"state": "waiting_approval"}, expect_rev=snapshot["rev"],
        )
    async with state_db.write() as tx:
        with pytest.raises(agent_requests.StaleRequestRevisionError):
            await agent_requests.compare_and_swap(
                tx, seeded_request_id, {"state": "waiting_background"}, expect_rev=snapshot["rev"],
            )
    async with state_db.read() as conn:
        assert await agent_requests.get(conn, seeded_request_id) == winner


async def test_cas_missing_request_raises_key_error(state_db: Database) -> None:
    async with state_db.write() as tx:
        with pytest.raises(KeyError) as missing:
            await agent_requests.compare_and_swap(tx, "missing", {"state": "done"}, expect_rev=0)
    assert missing.value.args == ("missing",)


async def test_request_update_increments_rev_by_one(state_db: Database, seeded_request_id: str) -> None:
    now = isoformat_z()
    async with state_db.write() as tx:
        opened = await agent_requests.compare_and_swap(
            tx,
            seeded_request_id,
            {"current_run_id": "run-a", "current_segment_kind": "user", "current_segment_started_at": now},
            expect_rev=0,
        )
        assert opened["rev"] == 1
        assert opened["current_run_id"] == "run-a"
        closed = await agent_requests.compare_and_swap(
            tx,
            seeded_request_id,
            {
                "state": "done",
                "current_run_id": None,
                "current_segment_kind": None,
                "current_segment_started_at": None,
                "last_exit": "reply_done",
                "last_exit_code": "COMPLETE",
                "ended_at": now,
                "updated_at": now,
            },
            expect_rev=opened["rev"],
        )
        assert closed["rev"] == 2
        assert closed["current_run_id"] is None
        assert closed["last_exit_code"] == "COMPLETE"
        assert closed["updated_at"] == now


@pytest.mark.parametrize(
    "changes",
    [{}, {"last_exit_code": "STALE"}, {"state": "done", "rev": 2}, {"state": "done", "thread_id": "other"}],
    ids=["empty", "no-trigger-column", "rev", "thread-id"],
)
async def test_request_cas_rejects_invalid_changes(
    state_db: Database, seeded_request_id: str, changes: Mapping[str, str | int],
) -> None:
    async with state_db.write() as tx:
        with pytest.raises(ValueError):
            await agent_requests.compare_and_swap(tx, seeded_request_id, changes, expect_rev=0)
        current = await agent_requests.get(tx, seeded_request_id)
        assert current is not None
        assert current["rev"] == 0
        assert current["state"] == "working"


@pytest.mark.parametrize("occupied_state", ["working", "waiting_approval", "waiting_background", "waiting_user"])
async def test_one_open_request_per_thread(state_db: Database, occupied_state: str) -> None:
    async with state_db.write() as tx:
        await agent_requests.insert(tx, {**_request_values("first"), "state": occupied_state})
        with pytest.raises(sqlite3.IntegrityError, match=r"UNIQUE constraint failed: agent_request.thread_id"):
            await agent_requests.insert(tx, _request_values("second"))


@pytest.mark.parametrize("state", ["stopped", "working"])
async def test_stopped_pair_constraint(state_db: Database, seeded_request_id: str, state: str) -> None:
    now = isoformat_z()
    async with state_db.write() as tx:
        with pytest.raises(sqlite3.IntegrityError, match=r"CHECK constraint failed: .*stopped_at"):
            await agent_requests.compare_and_swap(
                tx, seeded_request_id, {"state": state, "stopped_at": now if state == "working" else None},
                expect_rev=0,
            )
        stopped = await agent_requests.compare_and_swap(
            tx, seeded_request_id, {"state": "stopped", "stopped_at": now}, expect_rev=0,
        )
        assert stopped["stopped_at"] == now


async def test_check_fires_once_per_request(state_db: Database, seeded_request_id: str) -> None:
    async with state_db.write() as tx:
        assert await agent_requests.mark_check_fired(tx, seeded_request_id, "first")
        assert not await agent_requests.mark_check_fired(tx, seeded_request_id, "first")
        assert await agent_requests.mark_check_fired(tx, seeded_request_id, "second")
        other = await agent_requests.insert(tx, _request_values("other", "thread-b"))
        assert await agent_requests.mark_check_fired(tx, other["request_id"], "first")
    async with state_db.read() as conn:
        current = await agent_requests.get(conn, seeded_request_id)
        assert current is not None
        assert json.loads(current["checks_fired_json"]) == ["first", "second"]
        assert current["rev"] == 2


async def test_attention_persists_and_clears(state_db: Database, seeded_request_id: str) -> None:
    attention = {"kind": "step_limit", "details": {"steps": 3}}
    async with state_db.write() as tx:
        await agent_requests.set_attention(tx, seeded_request_id, MappingProxyType(attention))
    async with state_db.read() as conn:
        current = await agent_requests.get(conn, seeded_request_id)
        assert current is not None
        assert json.loads(current["attention_json"]) == attention
    async with state_db.write() as tx:
        await agent_requests.set_attention(tx, seeded_request_id, None)
        cleared = await agent_requests.get(tx, seeded_request_id)
        assert cleared is not None
        assert cleared["attention_json"] is None


async def test_latest_states_by_thread_returns_latest_and_handles_large_batches(state_db: Database) -> None:
    earlier = isoformat_z(datetime(2026, 1, 1, tzinfo=UTC))
    later = isoformat_z(datetime(2026, 1, 2, tzinfo=UTC))
    async with state_db.write() as tx:
        first = await agent_requests.insert(tx, {**_request_values("m1", "thread-a"), "created_at": earlier})
        await agent_requests.compare_and_swap(tx, first["request_id"], {"state": "done"}, expect_rev=0)
        second = await agent_requests.insert(tx, {**_request_values("m2", "thread-a"), "created_at": later})
        await agent_requests.compare_and_swap(tx, second["request_id"], {"state": "done"}, expect_rev=0)
        await agent_requests.insert(
            tx, {**_request_values("m3", "thread-a"), "state": "waiting_background", "created_at": later},
        )
        await agent_requests.insert(tx, {**_request_values("m4", "thread-b"), "state": "working"})
        stopped = await agent_requests.insert(tx, {**_request_values("m5", "thread-c"), "state": "done"})
        await agent_requests.compare_and_swap(
            tx, stopped["request_id"], {"state": "stopped", "stopped_at": later}, expect_rev=0,
        )

    async with state_db.read() as conn:
        assert await agent_requests.latest_states_by_thread(conn) == {
            "thread-a": "waiting_background",
            "thread-b": "working",
            "thread-c": "stopped",
        }
        assert await agent_requests.latest_states_by_thread(conn, []) == {}
        many_ids = [f"extra-{i}" for i in range(600)] + ["thread-a", "thread-c"]
        assert await agent_requests.latest_states_by_thread(conn, many_ids) == {
            "thread-a": "waiting_background",
            "thread-c": "stopped",
        }
