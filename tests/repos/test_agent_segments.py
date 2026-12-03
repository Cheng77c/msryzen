"""Exercise append-only segment storage and its SQLite constraints."""

import logging
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

import pytest

from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.connection import Database
from topdown_agent.repos import agent_requests, agent_segments


def _segment_values(run_id: str, request_id: str, thread_id: str = "thread-a") -> dict[str, object]:
    now = isoformat_z()
    return {
        "run_id": run_id,
        "request_id": request_id,
        "thread_id": thread_id,
        "segment_kind": "user",
        "started_at": now,
        "ended_at": now,
        "duration_ms": 0,
        "exit": "reply_done",
        "app_version": "test",
    }


async def test_segment_update_rejected_by_trigger(state_db: Database, seeded_request_id: str) -> None:
    async with state_db.write() as tx:
        assert await agent_segments.insert(tx, _segment_values("run-a", seeded_request_id))
        with pytest.raises(sqlite3.IntegrityError, match="agent_segment rows are written once"):
            await tx.execute("UPDATE agent_segment SET exit = 'error' WHERE run_id = ?", ("run-a",))
        (segment,) = await agent_segments.for_request(tx, seeded_request_id)
        assert segment["exit"] == "reply_done"


async def test_segment_sequence_is_per_request_and_ordered(state_db: Database, seeded_request_id: str) -> None:
    other_request = "req-other"
    async with state_db.write() as tx:
        await agent_requests.insert(
            tx, {"request_id": other_request, "thread_id": "thread-b", "state": "working", "opened_by": "wake"},
        )
        assert await agent_segments.insert(tx, MappingProxyType(_segment_values("run-z", seeded_request_id)))
        assert await agent_segments.insert(tx, _segment_values("run-b", other_request, "thread-b"))
        assert await agent_segments.insert(
            tx, {**_segment_values("run-a", seeded_request_id), "segment_mode": "report", "input_tokens": 23},
        )
    async with state_db.read() as conn:
        rows = await agent_segments.for_request(conn, seeded_request_id)
        assert [(row["run_id"], row["seq"]) for row in rows] == [("run-z", 1), ("run-a", 2)]
        assert rows[0]["segment_mode"] == "continue"
        assert rows[1]["segment_mode"] == "report"
        assert rows[1]["input_tokens"] == 23
        assert [row["seq"] for row in await agent_segments.for_request(conn, other_request)] == [1]
        assert await agent_segments.for_request(conn, "missing") == []


async def test_duplicate_segment_is_ignored_and_warns(
    state_db: Database, seeded_request_id: str, caplog: pytest.LogCaptureFixture,
) -> None:
    values = _segment_values("run-a", seeded_request_id)
    async with state_db.write() as tx:
        assert await agent_segments.insert(tx, values)
        assert not await agent_segments.insert(tx, {**values, "exit": "error"})
        assert await agent_segments.insert(tx, _segment_values("run-b", seeded_request_id))
        rows = await agent_segments.for_request(tx, seeded_request_id)
        assert [(row["exit"], row["seq"]) for row in rows] == [("reply_done", 1), ("reply_done", 2)]
    assert any(record.levelno == logging.WARNING and "run-a" in record.message for record in caplog.records)


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        ({"exit": "unknown"}, "CHECK"),
        ({"app_version": None}, "NOT NULL"),
        ({"request_id": "missing"}, "FOREIGN KEY"),
    ],
)
async def test_segment_insert_propagates_other_constraint_errors(
    state_db: Database, seeded_request_id: str, changes: Mapping[str, object], constraint: str,
) -> None:
    async with state_db.write() as tx:
        with pytest.raises(sqlite3.IntegrityError, match=f"{constraint} constraint failed"):
            await agent_segments.insert(tx, {**_segment_values("run-a", seeded_request_id), **changes})
        assert await agent_segments.for_request(tx, seeded_request_id) == []


@pytest.mark.parametrize("column", ["seq", "cause"])
async def test_segment_insert_rejects_caller_sequence_and_unknown_columns(
    state_db: Database, seeded_request_id: str, column: str,
) -> None:
    async with state_db.write() as tx:
        with pytest.raises(ValueError, match=column):
            await agent_segments.insert(tx, {**_segment_values("run-a", seeded_request_id), column: 1})


async def test_request_and_segment_roll_back_together(state_db: Database) -> None:
    request_id = "req-rollback"
    with pytest.raises(RuntimeError, match="abort close"):
        async with state_db.write() as tx:
            await agent_requests.insert(
                tx, {"request_id": request_id, "thread_id": "thread-a", "state": "working", "opened_by": "wake"},
            )
            assert await agent_segments.insert(tx, _segment_values("run-a", request_id))
            raise RuntimeError("abort close")
    async with state_db.read() as conn:
        assert await agent_requests.get(conn, request_id) is None
        assert await agent_segments.for_request(conn, request_id) == []


async def test_get_and_for_thread_read_segments(state_db: Database) -> None:
    base = datetime(2026, 1, 1, 10, 0, 0, tzinfo=UTC)
    async with state_db.write() as tx:
        await agent_requests.insert(
            tx, {"request_id": "req-1", "thread_id": "thread-a", "state": "done", "opened_by": "wake"},
        )
        await agent_requests.insert(
            tx, {"request_id": "req-2", "thread_id": "thread-b", "state": "done", "opened_by": "wake"},
        )
        await agent_segments.insert(tx, {
            **_segment_values("run-2", "req-1", "thread-a"),
            "started_at": isoformat_z(base + timedelta(seconds=5)),
            "ended_at": isoformat_z(base + timedelta(seconds=6)),
        })
        await agent_segments.insert(tx, {
            **_segment_values("run-1", "req-1", "thread-a"),
            "started_at": isoformat_z(base),
            "ended_at": isoformat_z(base + timedelta(seconds=1)),
        })
        await agent_segments.insert(tx, _segment_values("run-b", "req-2", "thread-b"))

    async with state_db.read() as conn:
        row = await agent_segments.get(conn, "run-1")
        assert row is not None and row["run_id"] == "run-1"
        assert await agent_segments.get(conn, "missing") is None
        rows = await agent_segments.for_thread(conn, "thread-a")
        assert [r["run_id"] for r in rows] == ["run-1", "run-2"]


async def test_list_requests_for_thread_paginates_with_before(state_db: Database) -> None:
    base = datetime(2026, 2, 1, 12, 0, 0, tzinfo=UTC)
    async with state_db.write() as tx:
        for idx in range(3):
            await agent_requests.insert(tx, {
                "request_id": f"req-{idx}", "thread_id": "thread-a",
                "state": "working" if idx == 2 else "done", "opened_by": "wake",
                "created_at": isoformat_z(base + timedelta(seconds=idx)),
            })
        await agent_requests.insert(tx, {
            "request_id": "req-other", "thread_id": "thread-b", "state": "done",
            "opened_by": "wake", "created_at": isoformat_z(base + timedelta(seconds=10)),
        })
        await agent_segments.insert(tx, _segment_values("run-0a", "req-0", "thread-a"))
        await agent_segments.insert(tx, _segment_values("run-0b", "req-0", "thread-a"))

    async with state_db.read() as conn:
        p1 = await agent_segments.list_requests_for_thread(conn, "thread-a", limit=2)
        assert [r["request_id"] for r in p1.requests] == ["req-2", "req-1"]
        assert p1.next_before == "req-1"
        assert p1.segments_by_request == {}

        p2 = await agent_segments.list_requests_for_thread(conn, "thread-a", limit=2, before=p1.next_before)
        assert [r["request_id"] for r in p2.requests] == ["req-0"]
        assert p2.next_before is None
        assert [s["run_id"] for s in p2.segments_by_request["req-0"]] == ["run-0a", "run-0b"]

        with pytest.raises(LookupError):
            await agent_segments.list_requests_for_thread(conn, "thread-a", before="req-other")


async def test_list_since_returns_segments_ordered_by_ended_at_and_run_id(state_db: Database) -> None:
    base = datetime(2026, 3, 1, 9, 0, 0, tzinfo=UTC)
    async with state_db.write() as tx:
        await agent_requests.insert(
            tx, {"request_id": "req-a", "thread_id": "thread-a", "state": "done", "opened_by": "wake"},
        )
        await agent_requests.insert(
            tx, {"request_id": "req-b", "thread_id": "thread-b", "state": "done", "opened_by": "wake"},
        )
        for rid, req, tid, sec in (
            ("r0", "req-a", "thread-a", 0),
            ("r2b", "req-b", "thread-b", 10),
            ("r2a", "req-a", "thread-a", 10),
            ("r3", "req-b", "thread-b", 20),
        ):
            ts = isoformat_z(base + timedelta(seconds=sec))
            await agent_segments.insert(tx, {
                **_segment_values(rid, req, tid),
                "started_at": ts, "ended_at": ts,
            })

    async with state_db.read() as conn:
        res = await agent_segments.list_since(conn, isoformat_z(base + timedelta(seconds=10)), limit=2)
        assert [s["run_id"] for s in res.segments] == ["r2a", "r2b"]
        assert set(res.requests_by_id) == {"req-a", "req-b"}
        res_thread = await agent_segments.list_since(
            conn, isoformat_z(base + timedelta(seconds=10)), limit=10, thread_id="thread-b",
        )
        assert [s["run_id"] for s in res_thread.segments] == ["r2b", "r3"]
