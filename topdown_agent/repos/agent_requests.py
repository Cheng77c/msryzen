"""Storage primitives for agent requests and their revisions."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from sqlite3 import Row
from typing import Any, cast

from topdown_agent.agent import request_state
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.obs.segment_row import SegmentCounters, SegmentOutcome, SegmentRow, build_row
from topdown_agent.repos import agent_segments
from topdown_agent.repos._json import dump_json, load_json

logger = logging.getLogger(__name__)

_REV_COLUMNS = frozenset({
    "state",
    "current_run_id",
    "last_exit",
    "checks_fired_json",
    "attention_json",
    "stopped_at",
    "ended_at",
})
_UPDATE_COLUMNS = _REV_COLUMNS | {
    "current_segment_kind",
    "current_segment_started_at",
    "last_exit_code",
    "updated_at",
}
_INSERT_COLUMNS = _UPDATE_COLUMNS | {
    "request_id",
    "thread_id",
    "opened_by",
    "user_message_id",
    "created_at",
}


class StaleRequestRevisionError(RuntimeError):
    """The request no longer matches the revision supplied by the caller."""


async def latest(conn: ReadConn | WriteTx, thread_id: str) -> Row | None:
    """Return the most recently created request, breaking ties by insertion order."""
    async with conn.execute(
        "SELECT * FROM agent_request WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC LIMIT 1",
        (thread_id,),
    ) as cursor:
        return await cursor.fetchone()


async def get(conn: ReadConn | WriteTx, request_id: str) -> Row | None:
    """Return the request by ID, or None if there is no such request."""
    async with conn.execute("SELECT * FROM agent_request WHERE request_id = ?", (request_id,)) as cursor:
        return await cursor.fetchone()


async def _require_request(tx: WriteTx, request_id: str) -> Row:
    request = await get(tx, request_id)
    if request is None:
        raise KeyError(request_id)
    return request


async def insert(tx: WriteTx, row: Mapping[str, Any]) -> Row:
    """Insert and return a request with a database-assigned revision.

    Supply column values, with JSON columns already encoded. Missing creation and
    update timestamps default to the current UTC time. Unknown or managed columns
    raise ValueError, and database constraint violations propagate.
    """
    now = isoformat_z()
    values = {"created_at": now, "updated_at": now, **row}
    unknown = values.keys() - _INSERT_COLUMNS
    if unknown:
        raise ValueError(f"Invalid agent_request insert columns: {sorted(unknown)}")
    columns = ", ".join(values)
    placeholders = ", ".join(f":{column}" for column in values)
    async with tx.execute(
        f"INSERT INTO agent_request ({columns}) VALUES ({placeholders}) RETURNING *",
        values,
    ) as cursor:
        return cast(Row, await cursor.fetchone())


async def compare_and_swap(
    tx: WriteTx, request_id: str, changes: Mapping[str, Any], *, expect_rev: int,
) -> Row:
    """Apply column changes at the expected revision and return the updated row.

    JSON values must already be encoded. The update timestamp defaults to now.
    At least one column must fire the revision trigger. Invalid columns or a
    missing trigger column raise ValueError. An unknown request raises KeyError.
    A revision mismatch raises StaleRequestRevisionError.
    """
    values = dict(changes)
    unknown = values.keys() - _UPDATE_COLUMNS
    if unknown:
        raise ValueError(f"Invalid agent_request update columns: {sorted(unknown)}")
    if _REV_COLUMNS.isdisjoint(values):
        raise ValueError("An agent_request update must include a revision-triggering column")
    if "updated_at" not in values:
        values["updated_at"] = isoformat_z()
    assignments = ", ".join(f"{column} = :{column}" for column in values)
    async with tx.execute(
        f"UPDATE agent_request SET {assignments} WHERE request_id = :request_id AND rev = :expect_rev",
        {**values, "request_id": request_id, "expect_rev": expect_rev},
    ) as cursor:
        matched = cursor.rowcount != 0
    # RETURNING reports the revision before the AFTER UPDATE trigger.
    request = await _require_request(tx, request_id)
    if not matched:
        raise StaleRequestRevisionError(f"Request {request_id!r} has no row at revision {expect_rev}")
    return request


def snapshot(request: Row) -> request_state.RequestSnapshot:
    """Capture the state that a noop segment should restore."""
    last_exit = request["last_exit"]
    return request_state.RequestSnapshot(
        request_state.RequestState(request["state"]),
        request["stopped_at"],
        request["ended_at"],
        request_state.SegmentExit(last_exit) if last_exit is not None else None,
        request["last_exit_code"],
    )


async def transition(
    tx: WriteTx, request_id: str, event: request_state.RequestEvent, *, expect_rev: int | None,
) -> Row:
    """Apply one event at the expected revision, using None to expect no row."""
    request = await get(tx, request_id)
    if (request["rev"] if request is not None else None) != expect_rev:
        raise StaleRequestRevisionError(f"Request {request_id!r} has no row at revision {expect_rev}")
    try:
        changes = request_state.transition(snapshot(request) if request is not None else None, event)
    except request_state.IllegalRequestTransition as exc:
        logger.error("Illegal request transition for %s: %s", request_id, exc)
        raise
    if isinstance(event, request_state.OpenRequest):
        return await insert(tx, {
            **changes, "request_id": request_id, "thread_id": event.thread_id,
            "opened_by": event.opened_by, "user_message_id": event.user_message_id,
            "created_at": event.segment.started_at,
        })
    assert request is not None and expect_rev is not None
    if not changes:
        return request
    return await compare_and_swap(tx, request_id, changes, expect_rev=expect_rev)


async def working_requests(conn: ReadConn | WriteTx) -> list[Row]:
    """Read the requests that claim an active segment."""
    async with conn.execute("SELECT * FROM agent_request WHERE state = 'working'") as cursor:
        return list(await cursor.fetchall())


_LOST_OUTCOME = SegmentOutcome(request_state.SegmentExit.ERROR, request_state.ExitCode.SEGMENT_LOST)


@dataclass(frozen=True, slots=True)
class _LostSegment:
    run_id: str
    request_id: str
    thread_id: str
    kind: str
    mode: str
    started_at: datetime
    counters: SegmentCounters = field(default_factory=SegmentCounters)


def _parse_started_at(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


async def _lost_segment_row(request: Row, ended_at: datetime) -> SegmentRow | None:
    run_id = request["current_run_id"]
    kind = request["current_segment_kind"]
    started_raw = request["current_segment_started_at"]
    if not (run_id and kind and started_raw):
        return None
    mode = "report" if kind == request_state.SegmentKind.GOAL_CLOSING else "continue"
    seg = _LostSegment(run_id, request["request_id"], request["thread_id"], kind, mode, _parse_started_at(started_raw))
    return await asyncio.to_thread(build_row, seg, _LOST_OUTCOME, ended_at=ended_at)


async def reconcile_on_startup(tx: WriteTx, active_run_threads: set[str]) -> int:
    """Mark working requests without a live run as errors, record lost segments, and return count."""
    ended_at = datetime.now(UTC)
    event = request_state.ReconcileLost(isoformat_z(ended_at))
    count = 0
    for request in await working_requests(tx):
        if request["thread_id"] not in active_run_threads:
            row = await _lost_segment_row(request, ended_at)
            await transition(tx, request["request_id"], event, expect_rev=request["rev"])
            if row is not None:
                await agent_segments.insert(tx, row)
            count += 1
    return count


async def mark_check_fired(tx: WriteTx, request_id: str, name: str) -> bool:
    """Record a check name once per request, returning True when newly recorded.

    An unknown request raises KeyError. A stored value other than a JSON array
    raises ValueError.
    """
    request = await _require_request(tx, request_id)
    checks = load_json(request["checks_fired_json"], None)
    if not isinstance(checks, list):
        raise ValueError("checks_fired_json must contain an array")
    if name in checks:
        return False
    await compare_and_swap(
        tx, request_id, {"checks_fired_json": dump_json([*checks, name])}, expect_rev=request["rev"],
    )
    return True


async def set_attention(tx: WriteTx, request_id: str, attention: Mapping[str, Any] | None) -> None:
    """Store the latest attention payload or clear it with None.

    An unknown request raises KeyError.
    """
    request = await _require_request(tx, request_id)
    payload = dump_json(dict(attention)) if attention is not None else None
    await compare_and_swap(tx, request_id, {"attention_json": payload}, expect_rev=request["rev"])


async def _fetch_latest_states(
    conn: ReadConn | WriteTx, where_sql: str, params: Sequence[Any], out: dict[str, str],
) -> None:
    sql = (
        "SELECT thread_id, state FROM ("
        "SELECT thread_id, state, "
        "ROW_NUMBER() OVER (PARTITION BY thread_id ORDER BY created_at DESC, rowid DESC) AS rn "
        f"FROM agent_request{where_sql}"
        ") WHERE rn = 1"
    )
    async with conn.execute(sql, params) as cursor:
        for row in await cursor.fetchall():
            out[str(row["thread_id"])] = str(row["state"])


async def latest_states_by_thread(
    conn: ReadConn | WriteTx, thread_ids: Sequence[str] | None = None,
) -> dict[str, str]:
    """Return the latest request state per thread, breaking ties by insertion order."""
    states: dict[str, str] = {}
    if thread_ids is None:
        await _fetch_latest_states(conn, "", (), states)
        return states

    ids = list(dict.fromkeys(thread_ids))
    for start in range(0, len(ids), 500):
        chunk = ids[start : start + 500]
        placeholders = ",".join("?" for _ in chunk)
        await _fetch_latest_states(conn, f" WHERE thread_id IN ({placeholders})", chunk, states)
    return states
