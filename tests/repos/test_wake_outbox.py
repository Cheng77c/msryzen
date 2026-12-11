"""Wake notices are written alongside job transitions in the caller's transaction."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from topdown_agent.common.timeutil import isoformat_z, utcnow
from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import Database, WriteTx
from topdown_agent.runtime import run_table


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
    async with await open_state(tmp_path) as db:
        yield db


async def _seed_request(tx: WriteTx, request_id: str, state: str = "waiting_background") -> None:
    now = utcnow()
    await tx.execute(
        "INSERT INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
        "VALUES (?, 'thread', ?, 'wake', ?, ?)",
        (request_id, state, now, now),
    )


async def _seed_run(
    tx: WriteTx, run_id: str, request_id: str | None, state: str = "RUNNING",
) -> None:
    await tx.execute(
        "INSERT INTO runs (run_id, kind, thread_id, request_id, state, submitted_at) "
        "VALUES (?, 'bash', 'thread', ?, ?, ?)",
        (run_id, request_id, state, utcnow()),
    )


async def test_enqueue_requires_caller_tx(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.read() as conn:
        with pytest.raises(TypeError, match="WriteTx"):
            await wake_outbox.enqueue(conn, notice_id="samples", thread_id="thread", event="samples_confirmed")
        assert await wake_outbox.pending(conn) == []


async def test_enqueue_rejects_unknown_context_key(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        with pytest.raises(TypeError, match="requst_id"):
            await wake_outbox.enqueue(
                tx, notice_id="notice", thread_id="thread", event="final", requst_id="request",
            )
        assert await wake_outbox.pending(tx) == []


async def test_enqueue_rejects_missing_required_context_key(
    database: Database, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.repos import wake_outbox

    # The current context is entirely optional, so exercise a required key here.
    context_type = wake_outbox._NoticeContext
    monkeypatch.setattr(context_type, "__required_keys__", frozenset({"request_id"}))
    monkeypatch.setattr(context_type, "__optional_keys__", context_type.__optional_keys__ - {"request_id"})
    async with database.write() as tx:
        with pytest.raises(TypeError, match="request_id"):
            await wake_outbox.enqueue(tx, notice_id="notice", thread_id="thread", event="final")
        assert await wake_outbox.pending(tx) == []


async def test_enqueue_accepts_valid_context(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job", "request", "COMPLETED")
        assert await wake_outbox.enqueue(
            tx, notice_id="job-a1-final", thread_id="thread", event="final", request_id="request", run_id="job",
        )
        rows = await wake_outbox.pending(tx)
    assert [(row["notice_id"], row["request_id"], row["run_id"]) for row in rows] == [
        ("job-a1-final", "request", "job"),
    ]


async def test_enqueue_and_run_transition_roll_back_together(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job", "request")

    with pytest.raises(RuntimeError, match="abort caller"):
        async with database.write() as tx:
            assert await run_table.apply_transition(tx, "job", "COMPLETED")
            assert await wake_outbox.enqueue(
                tx, notice_id="job-a1-final", thread_id="thread", request_id="request", run_id="job", event="final",
            )
            assert len(await wake_outbox.pending(tx)) == 1
            raise RuntimeError("abort caller")

    async with database.read() as conn:
        assert (await run_table.get_run(conn, run_id="job"))["state"] == "RUNNING"
        assert await wake_outbox.pending(conn) == []


async def test_concurrent_finish_single_is_last(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job-1", "request")
        await _seed_run(tx, "job-2", "request")

    async def finish(db: Database, run_id: str) -> None:
        async with db.write() as tx:
            assert await run_table.apply_transition(tx, run_id, "COMPLETED")
            assert await wake_outbox.enqueue(
                tx, notice_id=f"{run_id}-a1-final", thread_id="thread", request_id="request",
                run_id=run_id, event="final",
            )

    async with Database(database.db_path) as other:
        await asyncio.gather(finish(database, "job-1"), finish(other, "job-2"))

    async with database.read() as conn:
        rows = await wake_outbox.pending(conn)
    assert {row["run_id"] for row in rows} == {"job-1", "job-2"}
    assert sorted(row["is_last"] for row in rows) == [0, 1]


@pytest.mark.parametrize(("state", "is_last"), [
    ("QUEUED", 0), ("RUNNING", 0), ("CANCEL_REQUESTED", 0), ("NEEDS_DECISION", 1), ("INTERRUPTED", 1),
    ("COMPLETED", 1), ("FAILED", 1), ("CANCELLED", 1),
])
async def test_is_last_uses_request_and_in_flight_states(database: Database, state: str, is_last: int) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "earlier", "superseded")
        await _seed_request(tx, "latest")
        await _seed_run(tx, "finished", "earlier", "COMPLETED")
        await _seed_run(tx, "same-request", "earlier", state)
        await _seed_run(tx, "other-request", "latest")
        await wake_outbox.enqueue(
            tx, notice_id="finished-a1-final", thread_id="thread", request_id="earlier",
            run_id="finished", event="final",
        )
        rows = await wake_outbox.pending(tx)
    assert [row["is_last"] for row in rows] == [is_last]


async def test_goal_notice_is_last_with_jobs_in_flight(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job", "request")
        assert await wake_outbox.enqueue(
            tx, notice_id="goal-1-goal_continue", thread_id="thread", event="goal_continue", request_id="request",
        )
        rows = await wake_outbox.pending(tx)
    assert [(row["run_id"], row["is_last"]) for row in rows] == [(None, 1)]


async def test_is_last_excludes_the_running_job_itself(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job", "request", "RUNNING")
        assert await wake_outbox.enqueue(
            tx, notice_id="job-a1-progress", thread_id="thread", event="progress", request_id="request", run_id="job",
        )
        rows = await wake_outbox.pending(tx)
    assert [(row["run_id"], row["is_last"]) for row in rows] == [("job", 1)]


async def test_enqueue_same_notice_preserves_first_row(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_run(tx, "job", None, "COMPLETED")
        assert await wake_outbox.enqueue(
            tx, notice_id="job-a1-final", thread_id="thread", run_id="job", event="final",
            facts_json='{"name":"first"}',
        )
        assert not await wake_outbox.enqueue(
            tx, notice_id="job-a1-final", thread_id="thread", run_id="job", event="final",
            facts_json='{"name":"replacement"}',
        )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            await wake_outbox.enqueue(
                tx, notice_id="bad", thread_id="thread", event="final", facts_json="{",
            )
        rows = await wake_outbox.pending(tx)
    assert [(row["notice_id"], row["facts_json"], row["is_last"]) for row in rows] == [
        ("job-a1-final", '{"name":"first"}', 1),
    ]


@pytest.mark.parametrize("delivered_as", ["run", "history"])
async def test_mark_delivered_keeps_original_receipt(database: Database, delivered_as: str) -> None:
    from topdown_agent.repos import wake_outbox

    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with database.write() as tx:
        await wake_outbox.enqueue(tx, notice_id="notice", thread_id="thread", event="samples_confirmed")
        assert await wake_outbox.mark_delivered(tx, "notice", delivered_as, now=now)
        assert not await wake_outbox.mark_delivered(tx, "notice", delivered_as, now=now + timedelta(seconds=1))
        assert await wake_outbox.pending(tx) == []
        assert await wake_outbox.retry(tx, "notice", now=now, base_delay_seconds=1, max_delay_seconds=8) is None
        async with tx.execute("SELECT delivered_as, delivered_at, attempts FROM wake_outbox") as cursor:
            assert tuple(await cursor.fetchone()) == (delivered_as, isoformat_z(now), 0)


async def test_retry_increases_deadline_and_hides_notice_until_due(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with database.write() as tx:
        await wake_outbox.enqueue(tx, notice_id="notice", thread_id="thread", event="samples_confirmed")
        await wake_outbox.enqueue(tx, notice_id="other", thread_id="other", event="samples_confirmed")
        for attempts, delay in enumerate((2, 4, 8, 8), start=1):
            due = now + timedelta(seconds=delay)
            assert await wake_outbox.retry(tx, "notice", now=now, base_delay_seconds=2, max_delay_seconds=8) == (
                isoformat_z(due)
            )
            assert await wake_outbox.pending(tx, now=now, thread_id="thread") == []
            rows = await wake_outbox.pending(tx, now=due, thread_id="thread")
            assert [(row["notice_id"], row["attempts"]) for row in rows] == [("notice", attempts)]
            now = due


async def test_has_undelivered_includes_backed_off_notices(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with database.write() as tx:
        await wake_outbox.enqueue(tx, notice_id="notice", thread_id="thread", event="samples_confirmed")
        await wake_outbox.enqueue(tx, notice_id="other", thread_id="other", event="samples_confirmed")
        await wake_outbox.retry(tx, "notice", now=now, base_delay_seconds=2, max_delay_seconds=8)
        assert await wake_outbox.pending(tx, now=now, thread_id="thread") == []
        assert await wake_outbox.has_undelivered(tx, "thread")
        assert await wake_outbox.mark_delivered(tx, "notice", "history", now=now)

    async with database.read() as conn:
        assert not await wake_outbox.has_undelivered(conn, "thread")
        assert await wake_outbox.has_undelivered(conn, "other")


async def test_enqueue_formats_retry_deadline_in_utc(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    due = datetime(2026, 1, 1, 0, 0, 0, 123, tzinfo=UTC)
    offset = timezone(timedelta(hours=2))
    async with database.write() as tx:
        assert await wake_outbox.enqueue(
            tx, notice_id="notice", thread_id="thread", event="samples_confirmed", next_try_at=due.astimezone(offset),
        )
        assert await wake_outbox.pending(tx, now=due - timedelta(microseconds=1)) == []
        rows = await wake_outbox.pending(tx, now=due)
    assert [(row["notice_id"], row["next_try_at"]) for row in rows] == [("notice", isoformat_z(due))]


async def test_enqueue_rejects_string_retry_deadline(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        with pytest.raises(TypeError, match="next_try_at"):
            await wake_outbox.enqueue(
                tx, notice_id="notice", thread_id="thread", event="samples_confirmed", next_try_at="tomorrow",
            )
        assert not await wake_outbox.has_undelivered(tx, "thread")


async def test_drop_pending_goal_events_keeps_other_notices(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        for notice_id, thread_id, event in (
            ("continue", "thread", "goal_continue"),
            ("closing", "thread", "goal_closing"),
            ("delivered", "thread", "goal_closing"),
            ("job-notice", "thread", "samples_confirmed"),
            ("other-thread", "other", "goal_continue"),
        ):
            await wake_outbox.enqueue(
                tx, notice_id=notice_id, thread_id=thread_id, event=event,
                next_try_at=datetime(2100, 1, 1, tzinfo=UTC) if notice_id == "closing" else None,
            )
        await wake_outbox.mark_delivered(tx, "delivered", "run")
        assert await wake_outbox.drop_pending_goal_events(tx, "thread") == 2
        async with tx.execute("SELECT notice_id FROM wake_outbox") as cursor:
            assert {row[0] for row in await cursor.fetchall()} == {"delivered", "job-notice", "other-thread"}


async def test_undelivered_queries_include_backoff_and_dedup_run_ids(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    now = datetime(2026, 1, 1, tzinfo=UTC)
    async with database.write() as tx:
        await _seed_run(tx, "run-1", None, "COMPLETED")
        await _seed_run(tx, "run-2", None, "FAILED")
        await wake_outbox.enqueue(
            tx, notice_id="n1", thread_id="t-backoff", event="progress", run_id="run-1",
        )
        await wake_outbox.enqueue(
            tx, notice_id="n2", thread_id="t-backoff", event="final", run_id="run-1",
        )
        await wake_outbox.enqueue(
            tx, notice_id="n3", thread_id="t-backoff", event="final", run_id="run-2",
        )
        await wake_outbox.retry(tx, "n1", now=now, base_delay_seconds=60, max_delay_seconds=120)
        await wake_outbox.enqueue(
            tx, notice_id="n4", thread_id="t-null-run", event="samples_confirmed",
        )
        await wake_outbox.enqueue(
            tx, notice_id="n5", thread_id="t-done", event="samples_confirmed",
        )
        await wake_outbox.mark_delivered(tx, "n5", "history", now=now)

    async with database.read() as conn:
        assert await wake_outbox.undelivered_run_ids(conn, "t-backoff") == ["run-1", "run-2"]
        assert await wake_outbox.undelivered_run_ids(conn, "t-null-run") == []
        assert await wake_outbox.undelivered_run_ids(conn, "t-done") == []
        assert await wake_outbox.undelivered_threads(conn) == {"t-backoff", "t-null-run"}


async def _seed_tool_task(
    tx: WriteTx,
    task_id: str,
    request_id: str | None,
    status: str = "running",
    stage: str = "downloading",
) -> None:
    now = utcnow()
    finished = now if status in ("completed", "failed", "cancelled") else None
    effective_stage = "awaiting_user" if status == "awaiting_user" else stage
    await tx.execute(
        "INSERT INTO tool_tasks "
        "(task_id, kind, targets_json, thread_id, request_id, status, stage, created_at, updated_at, finished_at) "
        "VALUES (?, 'pack_acquire', '[\"pack-alpha\"]', 'thread', ?, ?, ?, ?, ?, ?)",
        (task_id, request_id, status, effective_stage, now, now, finished),
    )


@pytest.mark.parametrize("event", [
    "tool_acquire_completed",
    "tool_acquire_failed",
    "tool_acquire_awaiting_user",
])
async def test_enqueue_tool_acquire_events_requires_tool_task_id_and_null_run_id(
    database: Database, event: str,
) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job-1", "request", "COMPLETED")
        await _seed_tool_task(tx, "tool-1", "request", "completed", "done")
        assert await wake_outbox.enqueue(
            tx,
            notice_id=f"tool-1-a1-{event}",
            thread_id="thread",
            event=event,
            request_id="request",
            tool_task_id="tool-1",
        )
        # Duplicate notice_id preserves the first row and returns False.
        assert not await wake_outbox.enqueue(
            tx,
            notice_id=f"tool-1-a1-{event}",
            thread_id="thread",
            event=event,
            request_id="request",
            tool_task_id="tool-1",
            facts_json='{"dup":true}',
        )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            await wake_outbox.enqueue(
                tx, notice_id=f"bad-null-{event}", thread_id="thread", event=event,
            )
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            await wake_outbox.enqueue(
                tx,
                notice_id=f"bad-both-{event}",
                thread_id="thread",
                event=event,
                run_id="job-1",
                tool_task_id="tool-1",
            )
        rows = await wake_outbox.pending(tx)
    assert [(r["notice_id"], r["run_id"], r["tool_task_id"], r["is_last"]) for r in rows] == [
        (f"tool-1-a1-{event}", None, "tool-1", 1),
    ]


@pytest.mark.parametrize(("tool_status", "expected_is_last"), [
    ("queued", 0),
    ("running", 0),
    ("awaiting_user", 1),
    ("completed", 1),
    ("failed", 1),
    ("cancelled", 1),
])
async def test_is_last_for_run_considers_sibling_tool_tasks(
    database: Database, tool_status: str, expected_is_last: int,
) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job-1", "request", "COMPLETED")
        await _seed_tool_task(tx, "tool-1", "request", tool_status)
        await wake_outbox.enqueue(
            tx, notice_id="job-1-a1-final", thread_id="thread", event="final", request_id="request", run_id="job-1",
        )
        rows = await wake_outbox.pending(tx)
    assert [r["is_last"] for r in rows] == [expected_is_last]


@pytest.mark.parametrize(("run_state", "expected_is_last"), [
    ("QUEUED", 0),
    ("RUNNING", 0),
    ("CANCEL_REQUESTED", 0),
    ("NEEDS_DECISION", 1),
    ("INTERRUPTED", 1),
    ("COMPLETED", 1),
    ("FAILED", 1),
    ("CANCELLED", 1),
])
async def test_is_last_for_tool_task_considers_sibling_runs(
    database: Database, run_state: str, expected_is_last: int,
) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_run(tx, "job-1", "request", run_state)
        await _seed_tool_task(tx, "tool-1", "request", "completed", "done")
        await wake_outbox.enqueue(
            tx,
            notice_id="tool-1-a1-completed",
            thread_id="thread",
            event="tool_acquire_completed",
            request_id="request",
            tool_task_id="tool-1",
        )
        rows = await wake_outbox.pending(tx)
    assert [r["is_last"] for r in rows] == [expected_is_last]


async def test_goal_notice_remains_is_last_when_tool_task_in_flight(database: Database) -> None:
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "request")
        await _seed_tool_task(tx, "tool-1", "request", "running", "downloading")
        assert await wake_outbox.enqueue(
            tx, notice_id="goal-1-continue", thread_id="thread", event="goal_continue", request_id="request",
        )
        rows = await wake_outbox.pending(tx)
    assert [(r["run_id"], r["tool_task_id"], r["is_last"]) for r in rows] == [(None, None, 1)]

