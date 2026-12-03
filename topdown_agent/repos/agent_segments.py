"""Append-only storage and read-only queries for completed agent segments."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from sqlite3 import Row
from typing import Any

from topdown_agent.db.connection import ReadConn, WriteTx

logger = logging.getLogger(__name__)

_INSERT_COLUMNS = frozenset({
    "run_id",
    "request_id",
    "thread_id",
    "segment_kind",
    "segment_mode",
    "started_at",
    "ended_at",
    "duration_ms",
    "exit",
    "exit_code",
    "checks_fired_json",
    "memory_ops_json",
    "waiting_run_ids_json",
    "submitted_run_ids_json",
    "subagent_task_ids_json",
    "request_model",
    "response_models_json",
    "provider",
    "llm_calls",
    "tool_calls",
    "tool_calls_by_name_json",
    "tool_errors",
    "error_kinds_json",
    "max_repeat_call",
    "repeat_fingerprint",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cache_supported",
    "approvals_requested",
    "anomaly_flags_json",
    "app_version",
})


async def insert(tx: WriteTx, row: Mapping[str, Any]) -> bool:
    """Append a segment with the next sequence number in its request.

    Supply column values with JSON already encoded. Unknown columns and a
    caller-supplied seq raise ValueError. A repeated run_id logs a warning and
    returns False. Other database constraint violations propagate.
    """
    values = dict(row)
    unknown = values.keys() - _INSERT_COLUMNS
    if unknown:
        raise ValueError(f"Invalid agent_segment insert columns: {sorted(unknown)}")
    values.setdefault("request_id", None)
    columns = ", ".join(values)
    placeholders = ", ".join(f":{column}" for column in values)
    async with tx.execute(
        f"INSERT INTO agent_segment ({columns}, seq) "
        f"VALUES ({placeholders}, "
        "(SELECT COALESCE(MAX(seq), 0) + 1 FROM agent_segment WHERE request_id = :request_id)) "
        "ON CONFLICT(run_id) DO NOTHING",
        values,
    ) as cursor:
        inserted = cursor.rowcount == 1
    if not inserted:
        logger.warning("Agent segment already exists for run %s", values["run_id"])
    return inserted


async def get_by_run_id(conn: ReadConn | WriteTx, run_id: str) -> Row | None:
    """Return one completed segment row by LangGraph run_id, or None."""
    async with conn.execute("SELECT * FROM agent_segment WHERE run_id = ?", (run_id,)) as cursor:
        return await cursor.fetchone()


async def for_thread(conn: ReadConn | WriteTx, thread_id: str, *, since: str | None = None) -> list[Row]:
    """Return completed segment rows for a thread ordered by end timestamp."""
    if since is not None:
        async with conn.execute(
            "SELECT * FROM agent_segment WHERE thread_id = ? AND ended_at >= ? ORDER BY ended_at, run_id",
            (thread_id, since),
        ) as cursor:
            return await cursor.fetchall()
    async with conn.execute(
        "SELECT * FROM agent_segment WHERE thread_id = ? ORDER BY ended_at, run_id", (thread_id,),
    ) as cursor:
        return await cursor.fetchall()


async def for_request(conn: ReadConn | WriteTx, request_id: str) -> list[Row]:
    """Return all completed segments for a request in sequence order."""
    async with conn.execute(
        "SELECT * FROM agent_segment WHERE request_id = ? ORDER BY seq", (request_id,),
    ) as cursor:
        return await cursor.fetchall()


@dataclass(frozen=True, slots=True)
class ThreadRequestsPage:
    """One backward-paged slice of requests for a thread and their segments."""

    requests: list[Row]
    segments_by_request: dict[str, list[Row]]
    next_before: str | None


@dataclass(frozen=True, slots=True)
class SinceSegmentsPage:
    """Completed segments from a ``since`` query together with their requests."""

    segments: list[Row]
    requests_by_id: dict[str, Row]


async def get(conn: ReadConn | WriteTx, run_id: str) -> Row | None:
    """Return a completed segment by its ``run_id``, or ``None`` if absent."""
    async with conn.execute("SELECT * FROM agent_segment WHERE run_id = ?", (run_id,)) as cursor:
        return await cursor.fetchone()


async def _fetch_thread_requests(
    conn: ReadConn | WriteTx, thread_id: str, *, limit: int, before: str | None,
) -> list[Row]:
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if before is None:
        async with conn.execute(
            "SELECT * FROM agent_request WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?",
            (thread_id, limit + 1),
        ) as cursor:
            return await cursor.fetchall()
    async with conn.execute(
        "SELECT created_at, rowid FROM agent_request WHERE thread_id = ? AND request_id = ?",
        (thread_id, before),
    ) as cursor:
        cursor_row = await cursor.fetchone()
    if cursor_row is None:
        raise LookupError(f"Unknown request cursor: {before}")
    async with conn.execute(
        "SELECT * FROM agent_request "
        "WHERE thread_id = ? AND (created_at < ? OR (created_at = ? AND rowid < ?)) "
        "ORDER BY created_at DESC, rowid DESC LIMIT ?",
        (thread_id, cursor_row["created_at"], cursor_row["created_at"], cursor_row["rowid"], limit + 1),
    ) as cursor:
        return await cursor.fetchall()


async def _segments_for_requests(conn: ReadConn | WriteTx, request_ids: Sequence[str]) -> dict[str, list[Row]]:
    if not request_ids:
        return {}
    placeholders = ", ".join("?" for _ in request_ids)
    grouped: dict[str, list[Row]] = {}
    async with conn.execute(
        f"SELECT * FROM agent_segment WHERE request_id IN ({placeholders}) ORDER BY request_id, seq",
        list(request_ids),
    ) as cursor:
        for row in await cursor.fetchall():
            grouped.setdefault(str(row["request_id"]), []).append(row)
    return grouped


async def list_requests_for_thread(
    conn: ReadConn | WriteTx, thread_id: str, *, limit: int = 20, before: str | None = None,
) -> ThreadRequestsPage:
    """Return newest-first requests for a thread with their segments and ``next_before`` cursor."""
    rows = await _fetch_thread_requests(conn, thread_id, limit=limit, before=before)
    has_more = len(rows) > limit
    page = rows[:limit]
    next_before = str(page[-1]["request_id"]) if has_more and page else None
    segments_by_request = await _segments_for_requests(conn, [str(r["request_id"]) for r in page])
    return ThreadRequestsPage(requests=page, segments_by_request=segments_by_request, next_before=next_before)


async def list_since(
    conn: ReadConn | WriteTx, since: str, *, limit: int = 500, thread_id: str | None = None,
) -> SinceSegmentsPage:
    """Return completed segments with ``ended_at >= since`` ordered by ``(ended_at, run_id)``."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if thread_id is not None:
        sql = "SELECT * FROM agent_segment WHERE ended_at >= ? AND thread_id = ? ORDER BY ended_at, run_id LIMIT ?"
        params: tuple[object, ...] = (since, thread_id, limit)
    else:
        sql = "SELECT * FROM agent_segment WHERE ended_at >= ? ORDER BY ended_at, run_id LIMIT ?"
        params = (since, limit)
    async with conn.execute(sql, params) as cursor:
        segments = await cursor.fetchall()
    request_ids = list(dict.fromkeys(str(seg["request_id"]) for seg in segments))
    requests_by_id: dict[str, Row] = {}
    if request_ids:
        placeholders = ", ".join("?" for _ in request_ids)
        async with conn.execute(
            f"SELECT * FROM agent_request WHERE request_id IN ({placeholders})", request_ids,
        ) as cursor:
            for row in await cursor.fetchall():
                requests_by_id[str(row["request_id"])] = row
    return SinceSegmentsPage(segments=segments, requests_by_id=requests_by_id)
