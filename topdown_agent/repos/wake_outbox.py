"""Durable wake notices written inside the caller's job or segment transaction."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from sqlite3 import Row
from typing import Any, TypedDict, Unpack

from topdown_agent.common.timeutil import isoformat_z, utcnow
from topdown_agent.db.connection import ReadConn, WriteTx

TOOL_ACQUIRE_EVENTS = frozenset({
    "tool_acquire_completed",
    "tool_acquire_failed",
    "tool_acquire_awaiting_user",
})

_ENQUEUE_SQL = """
INSERT INTO wake_outbox (
    notice_id, thread_id, request_id, run_id, tool_task_id, event, is_last,
    facts_json, created_at, next_try_at
)
VALUES (
    :notice_id, :thread_id, :request_id, :run_id, :tool_task_id, :event,
    CASE
        WHEN :run_id IS NULL AND :tool_task_id IS NULL THEN 1
        WHEN :request_id IS NULL THEN 1
        ELSE NOT EXISTS (
            SELECT 1 FROM runs
            WHERE request_id = :request_id
              AND (:run_id IS NULL OR run_id <> :run_id)
              AND state IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED')
        ) AND NOT EXISTS (
            SELECT 1 FROM tool_tasks
            WHERE request_id = :request_id
              AND (:tool_task_id IS NULL OR task_id <> :tool_task_id)
              AND status IN ('queued', 'running')
        )
    END,
    :facts_json, :created_at, :next_try_at
)
ON CONFLICT(notice_id) DO NOTHING
"""


class _NoticeContext(TypedDict, total=False):
    """Optional job and scheduling context supplied by the caller."""

    request_id: str | None
    run_id: str | None
    tool_task_id: str | None
    next_try_at: datetime | None


async def enqueue(
    tx: WriteTx, *, notice_id: str, thread_id: str, event: str, facts_json: str = "{}",
    **context: Unpack[_NoticeContext],
) -> bool:
    """Append a notice using the caller's active write transaction.

    Use a deterministic notice ID that includes the job attempt or goal segment sequence.
    A duplicate returns False and preserves its row. Supply JSON facts and timezone-aware retry datetimes.
    Invalid context keys, deadline types, or a non-write handle raise TypeError. SQLite constraints propagate.

    Compute is_last from the runs and tool_tasks visible in this transaction when enqueue is called.
    Without either run_id or tool_task_id, is_last is always 1 so plan_wake can open a goal_continue segment.
    In batches such as interrupt_owned or tool-task reconciliation, transition each job and enqueue its notice
    before moving to the next job.
    """
    if not isinstance(tx, WriteTx):
        raise TypeError("enqueue requires a WriteTx from Database.write()")
    required_keys = _NoticeContext.__required_keys__
    allowed_keys = required_keys | _NoticeContext.__optional_keys__
    if unknown_keys := context.keys() - allowed_keys:
        raise TypeError(f"enqueue got unexpected context keys: {', '.join(sorted(unknown_keys))}")
    if missing_keys := required_keys - context.keys():
        raise TypeError(f"enqueue missing required context keys: {', '.join(sorted(missing_keys))}")
    next_try_at = context.get("next_try_at")
    if next_try_at is not None and not isinstance(next_try_at, datetime):
        raise TypeError("next_try_at must be a datetime or None")
    tool_task_id = context.get("tool_task_id")
    fields = {
        "notice_id": notice_id,
        "thread_id": thread_id,
        "event": event,
        "facts_json": facts_json,
        "request_id": context.get("request_id"),
        "run_id": context.get("run_id"),
        "tool_task_id": tool_task_id,
        "next_try_at": isoformat_z(next_try_at) if next_try_at is not None else None,
        "created_at": utcnow(),
    }
    async with tx.execute(_ENQUEUE_SQL, fields) as cursor:
        return cursor.rowcount == 1


async def pending(
    conn: ReadConn | WriteTx, *, now: datetime | None = None, thread_id: str | None = None,
) -> list[Row]:
    """Read due, undelivered notices in creation order, optionally for one thread."""
    async with conn.execute(
        """
        SELECT * FROM wake_outbox
        WHERE delivered_at IS NULL AND (next_try_at IS NULL OR next_try_at <= ?)
          AND (? IS NULL OR thread_id = ?)
        ORDER BY created_at, notice_id
        """,
        (isoformat_z(now), thread_id, thread_id),
    ) as cursor:
        return await cursor.fetchall()


async def has_undelivered(conn: ReadConn | WriteTx, thread_id: str) -> bool:
    """Return whether the thread has an undelivered notice, including during backoff."""
    async with conn.execute(
        "SELECT 1 FROM wake_outbox WHERE thread_id = ? AND delivered_at IS NULL LIMIT 1",
        (thread_id,),
    ) as cursor:
        return await cursor.fetchone() is not None


async def mark_delivered(
    tx: WriteTx, notice_id: str, delivered_as: str, *, now: datetime | None = None,
) -> bool:
    """Record the first successful delivery as 'run' or 'history' after its side effect."""
    async with tx.execute(
        """
        UPDATE wake_outbox SET delivered_at = ?, delivered_as = ?
        WHERE notice_id = ? AND delivered_at IS NULL
        """,
        (isoformat_z(now), delivered_as, notice_id),
    ) as cursor:
        return cursor.rowcount == 1


async def retry(
    tx: WriteTx,
    notice_id: str,
    *,
    base_delay_seconds: int,
    max_delay_seconds: int,
    now: datetime | None = None,
) -> str | None:
    """Increment the failure count and return the new canonical UTC deadline.

    The caller supplies positive exponential backoff bounds in seconds.
    Count from the later of now and the existing deadline to keep retries
    ordered. Missing or delivered rows return None.
    """
    if not 0 < base_delay_seconds <= max_delay_seconds:
        raise ValueError("retry requires 0 < base_delay_seconds <= max_delay_seconds")
    async with tx.execute(
        "SELECT attempts, next_try_at FROM wake_outbox WHERE notice_id = ? AND delivered_at IS NULL",
        (notice_id,),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None

    attempts, previous_deadline = row
    anchor = now if now is not None else datetime.now(UTC)
    if previous_deadline is not None:
        anchor = max(anchor, datetime.fromisoformat(previous_deadline))
    # Beyond this exponent the delay is already capped.
    exponent = min(attempts, max_delay_seconds.bit_length())
    delay = min(base_delay_seconds << exponent, max_delay_seconds)
    next_try_at = isoformat_z(anchor + timedelta(seconds=delay))
    async with tx.execute(
        "UPDATE wake_outbox SET attempts = attempts + 1, next_try_at = ? WHERE notice_id = ?",
        (next_try_at, notice_id),
    ):
        return next_try_at


async def drop_pending_goal_events(tx: WriteTx, thread_id: str) -> int:
    """Remove a thread's undelivered goal notices, including future retries."""
    async with tx.execute(
        """
        DELETE FROM wake_outbox
        WHERE thread_id = ? AND delivered_at IS NULL AND event IN ('goal_continue', 'goal_closing')
        """,
        (thread_id,),
    ) as cursor:
        return cursor.rowcount


async def undelivered_run_ids(conn: ReadConn | WriteTx, thread_id: str) -> list[str]:
    """Return distinct non-null run_ids with undelivered notices for ``thread_id``."""
    async with conn.execute(
        """
        SELECT run_id
        FROM wake_outbox
        WHERE thread_id = ? AND delivered_at IS NULL AND run_id IS NOT NULL
        GROUP BY run_id
        ORDER BY MIN(created_at), MIN(notice_id)
        """,
        (thread_id,),
    ) as cursor:
        return [str(row["run_id"]) for row in await cursor.fetchall()]


async def undelivered_threads(conn: ReadConn | WriteTx) -> set[str]:
    """Return every thread_id that currently has at least one undelivered notice."""
    async with conn.execute(
        "SELECT DISTINCT thread_id FROM wake_outbox WHERE delivered_at IS NULL",
    ) as cursor:
        return {str(row["thread_id"]) for row in await cursor.fetchall()}


async def update_undelivered_facts(
    tx: WriteTx, *, updates: Mapping[str, Any], notice_id: str | None = None,
    run_id: str | None = None, event: str | None = None,
) -> bool:
    """Merge ``updates`` into ``facts_json`` on a matching undelivered outbox row."""
    if not isinstance(tx, WriteTx):
        raise TypeError("update_undelivered_facts requires a WriteTx from Database.write()")
    if notice_id is not None:
        sql = "SELECT notice_id, facts_json FROM wake_outbox WHERE notice_id = ? AND delivered_at IS NULL"
        args: tuple[Any, ...] = (notice_id,)
    elif run_id is not None and event is not None:
        sql = (
            "SELECT notice_id, facts_json FROM wake_outbox "
            "WHERE run_id = ? AND event = ? AND delivered_at IS NULL ORDER BY created_at DESC, notice_id DESC LIMIT 1"
        )
        args = (run_id, event)
    else:
        return False
    async with tx.execute(sql, args) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return False
    try:
        parsed = json.loads(row["facts_json"] or "{}")
        facts = dict(parsed) if isinstance(parsed, dict) else {}
    except (ValueError, TypeError):
        facts = {}
    facts.update(updates)
    async with tx.execute(
        "UPDATE wake_outbox SET facts_json = ? WHERE notice_id = ? AND delivered_at IS NULL",
        (json.dumps(facts, ensure_ascii=False, default=str), row["notice_id"]),
    ) as cursor:
        return cursor.rowcount == 1
