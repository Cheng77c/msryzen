"""Caller-transaction storage for goals, requirements and evidence claims."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from sqlite3 import Row
from typing import Any

import aiosqlite

from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.bootstrap import sqlite_uri_path
from topdown_agent.db.connection import ReadConn, WriteTx

_REQ_NUM = re.compile(r"^R(\d+)$")

_ColumnValue = str | int | float | None
_GOAL_CHANGES = frozenset({
    "objective", "status", "cause", "wait_kind", "wait_params_json",
    "ledger_state", "ledger_version", "ledger_confirmed_by_user", "pending_changes_json",
    "budget_turns", "budget_seconds", "budget_tokens", "max_turn_calls",
    "turns", "active_seconds", "active_since", "tokens", "tokens_total_incl_cache", "tokens_while_paused",
    "auto_approvals", "declines", "retry_after", "controller_json", "agent_note", "usage_final_json",
})
_GOAL_CREATE_COLUMNS = _GOAL_CHANGES | {"goal_id", "thread_id"}
_REQUIREMENT_CREATE_COLUMNS = frozenset({
    "goal_id", "req_id", "ordinal", "excerpt", "source", "check_kind", "acceptance",
    "reason", "ambiguous", "interpretations_json", "added_by",
})
_CLAIM_CREATE_COLUMNS = frozenset({
    "claim_id", "goal_id", "segment_run_id", "ledger_version", "evidence_json", "signatures_json", "note",
})


def _check_columns(values: Mapping[str, _ColumnValue], allowed: frozenset[str]) -> None:
    invalid = values.keys() - allowed
    if invalid:
        raise ValueError(f"Columns cannot be written here: {', '.join(sorted(invalid))}")


async def create(tx: WriteTx, values: Mapping[str, _ColumnValue]) -> Row:
    """Insert a goal from schema columns and return its row with a new revision.

    Include the goal and thread IDs, objective and status, plus any fields the
    status requires. Timestamps and revision are owned by the repository.
    Unknown or read-only columns raise ValueError, and SQLite checks the row.
    """
    _check_columns(values, _GOAL_CREATE_COLUMNS)
    now = utcnow()
    fields = {**values, "created_at": now, "updated_at": now}
    columns = ", ".join(fields)
    placeholders = ", ".join(f":{column}" for column in fields)
    async with tx.execute(
        f"INSERT INTO goal ({columns}) VALUES ({placeholders}) RETURNING *", fields,
    ) as cursor:
        return await cursor.fetchone()


async def get(conn: ReadConn | WriteTx, goal_id: str) -> Row | None:
    """Read one goal by ID or return None."""
    async with conn.execute("SELECT * FROM goal WHERE goal_id = ?", (goal_id,)) as cursor:
        return await cursor.fetchone()


async def open_for_thread(conn: ReadConn | WriteTx, thread_id: str) -> Row | None:
    """Read the thread's open goal under the schema's open-goal constraint."""
    async with conn.execute(
        """
        SELECT * FROM goal
        WHERE thread_id = ? AND status IN ('active', 'paused', 'budget_paused', 'waiting_user')
        """,
        (thread_id,),
    ) as cursor:
        return await cursor.fetchone()


async def latest_for_thread(conn: ReadConn | WriteTx, thread_id: str) -> Row | None:
    """Read the latest goal for a thread, including closed goals."""
    async with conn.execute(
        """
        SELECT * FROM goal WHERE thread_id = ?
        ORDER BY
            CASE WHEN status IN ('active', 'paused', 'budget_paused', 'waiting_user') THEN 0 ELSE 1 END,
            created_at DESC,
            rowid DESC,
            goal_id DESC
        LIMIT 1
        """,
        (thread_id,),
    ) as cursor:
        return await cursor.fetchone()


async def save(tx: WriteTx, goal_id: str, expect_rev: int, changes: Mapping[str, _ColumnValue]) -> Row | None:
    """Apply a nonempty set of writable column changes and return the updated row.

    A missing goal or mismatched revision returns None. On success the
    revision advances by one. Invalid change columns raise ValueError.
    """
    _check_columns(changes, _GOAL_CHANGES)
    if not changes:
        raise ValueError("save requires at least one goal column")
    assignments = ", ".join(f"{column} = :{column}" for column in changes)
    fields = {**changes, "goal_id": goal_id, "expect_rev": expect_rev, "updated_at": utcnow()}
    async with tx.execute(
        f"""
        UPDATE goal SET rev = rev + 1, updated_at = :updated_at, {assignments}
        WHERE goal_id = :goal_id AND rev = :expect_rev
        RETURNING *
        """,
        fields,
    ) as cursor:
        return await cursor.fetchone()


async def delete_closed(tx: WriteTx, goal_id: str, expect_rev: int) -> bool:
    """Delete a closed goal and its children if the caller's revision still matches."""
    async with tx.execute(
        """
        SELECT 1 FROM goal WHERE goal_id = ? AND rev = ?
          AND status NOT IN ('active', 'paused', 'budget_paused', 'waiting_user')
        """,
        (goal_id, expect_rev),
    ) as cursor:
        if await cursor.fetchone() is None:
            return False
    await tx.execute("DELETE FROM goal_claim WHERE goal_id = ?", (goal_id,))
    await tx.execute("DELETE FROM goal_requirement WHERE goal_id = ?", (goal_id,))
    await tx.execute("DELETE FROM goal WHERE goal_id = ?", (goal_id,))
    return True


async def add_requirement(tx: WriteTx, values: Mapping[str, _ColumnValue]) -> Row:
    """Insert a goal requirement from its schema columns with the default status.

    Status and verification failures are writable through set_requirement_status.
    Unknown or read-only columns raise ValueError, and SQLite checks the row.
    """
    _check_columns(values, _REQUIREMENT_CREATE_COLUMNS)
    now = utcnow()
    fields = {**values, "added_at": now, "updated_at": now}
    columns = ", ".join(fields)
    placeholders = ", ".join(f":{column}" for column in fields)
    async with tx.execute(
        f"INSERT INTO goal_requirement ({columns}) VALUES ({placeholders}) RETURNING *", fields,
    ) as cursor:
        return await cursor.fetchone()


async def requirements(conn: ReadConn | WriteTx, goal_id: str) -> list[Row]:
    """Read all requirement rows for the goal in ledger order."""
    async with conn.execute(
        "SELECT * FROM goal_requirement WHERE goal_id = ? ORDER BY ordinal", (goal_id,),
    ) as cursor:
        return await cursor.fetchall()


async def active_requirements(conn: ReadConn | WriteTx, goal_id: str) -> list[Row]:
    """Read non-retired requirement rows for the goal in ledger order."""
    async with conn.execute(
        "SELECT * FROM goal_requirement WHERE goal_id = ? AND retired_at IS NULL ORDER BY ordinal",
        (goal_id,),
    ) as cursor:
        return await cursor.fetchall()


def _extra_goal_fields(
    extra_goal_changes: Mapping[str, _ColumnValue] | None,
) -> tuple[dict[str, _ColumnValue], list[str]]:
    extra = dict(extra_goal_changes or {})
    _check_columns(extra, _GOAL_CHANGES)
    return extra, [f"{col} = :{col}" for col in extra]


async def freeze_ledger(
    tx: WriteTx,
    goal_id: str,
    expect_rev: int,
    items: Sequence[Mapping[str, _ColumnValue]],
    *,
    confirmed_by_user: bool = False,
    extra_goal_changes: Mapping[str, _ColumnValue] | None = None,
) -> Row | None:
    """Atomically freeze a draft ledger and insert its initial requirements."""
    extra, extra_sets = _extra_goal_fields(extra_goal_changes)
    now = utcnow()
    fields: dict[str, _ColumnValue] = {
        **extra,
        "goal_id": goal_id,
        "expect_rev": expect_rev,
        "updated_at": now,
        "ledger_state": "frozen",
        "ledger_confirmed_by_user": 1 if confirmed_by_user else 0,
    }
    sets = ["rev = rev + 1", "updated_at = :updated_at",
            "ledger_state = :ledger_state", "ledger_confirmed_by_user = :ledger_confirmed_by_user", *extra_sets]
    async with tx.execute(
        f"""
        UPDATE goal
        SET {', '.join(sets)}
        WHERE goal_id = :goal_id AND rev = :expect_rev AND ledger_state = 'draft'
        RETURNING *
        """,
        fields,
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None
    for item in items:
        await add_requirement(tx, item)
    return row


async def append_requirement(
    tx: WriteTx,
    goal_id: str,
    expect_rev: int,
    item: Mapping[str, _ColumnValue],
    *,
    extra_goal_changes: Mapping[str, _ColumnValue] | None = None,
) -> tuple[Row, Row] | None:
    """Append one requirement to a frozen ledger when no claim is pending."""
    extra, extra_sets = _extra_goal_fields(extra_goal_changes)
    now = utcnow()
    sets = ["rev = rev + 1", "updated_at = :updated_at", "ledger_version = ledger_version + 1", *extra_sets]
    async with tx.execute(
        f"""
        UPDATE goal
        SET {', '.join(sets)}
        WHERE goal_id = :goal_id AND rev = :expect_rev AND ledger_state = 'frozen'
          AND NOT EXISTS (SELECT 1 FROM goal_claim WHERE goal_id = :goal_id AND state = 'pending')
        RETURNING *
        """,
        {**extra, "goal_id": goal_id, "expect_rev": expect_rev, "updated_at": now},
    ) as cursor:
        goal_row = await cursor.fetchone()
    if goal_row is None:
        return None
    req_row = await add_requirement(tx, item)
    return goal_row, req_row


async def _void_pending_claims(tx: WriteTx, goal_id: str, failure_code: str, now: str) -> None:
    await tx.execute(
        """
        UPDATE goal_claim
        SET state = 'void', verified_at = ?, failures_json = ?
        WHERE goal_id = ? AND state = 'pending'
        """,
        (now, json.dumps([failure_code]), goal_id),
    )


async def _apply_item_edits(
    tx: WriteTx, goal_id: str, items: Sequence[Mapping[str, Any]], now: str,
) -> None:
    existing = await requirements(tx, goal_id)
    active_ids = {str(r["req_id"]) for r in existing if r["retired_at"] is None}
    max_ord = max((int(r["ordinal"]) for r in existing), default=0)
    max_num = max(
        (int(m.group(1)) for r in existing if (m := _REQ_NUM.match(str(r["req_id"])))),
        default=0,
    )
    kept_ids = {str(it["req_id"]) for it in items if it.get("req_id") and str(it["req_id"]) in active_ids}
    for req_id in active_ids - kept_ids:
        await tx.execute(
            "UPDATE goal_requirement SET retired_at = ?, updated_at = ? WHERE goal_id = ? AND req_id = ?",
            (now, now, goal_id, req_id),
        )
    for offset, item in enumerate(items, start=1):
        ordinal = max_ord + offset
        req_id = str(item.get("req_id") or "")
        if req_id and req_id in active_ids:
            interps = item.get("interpretations_json")
            await tx.execute(
                """
                UPDATE goal_requirement
                SET ordinal = ?, excerpt = ?, source = ?, check_kind = ?, acceptance = ?,
                    reason = ?, ambiguous = ?, interpretations_json = ?, retired_at = NULL, updated_at = ?
                WHERE goal_id = ? AND req_id = ?
                """,
                (
                    ordinal, item["excerpt"], item["source"], item["check_kind"], item["acceptance"],
                    item.get("reason"), int(bool(item.get("ambiguous"))), interps, now, goal_id, req_id,
                ),
            )
        else:
            max_num += 1
            await add_requirement(tx, {
                "goal_id": goal_id,
                "req_id": f"R{max_num}",
                "ordinal": ordinal,
                "excerpt": item["excerpt"],
                "source": item.get("source") or "user",
                "check_kind": item["check_kind"],
                "acceptance": item["acceptance"],
                "reason": item.get("reason"),
                "ambiguous": int(bool(item.get("ambiguous"))),
                "interpretations_json": item.get("interpretations_json"),
                "added_by": item.get("added_by") or "user",
            })


async def edit_ledger(
    tx: WriteTx,
    goal_id: str,
    expect_rev: int,
    *,
    items: Sequence[Mapping[str, Any]] | None = None,
    confirmed_by_user: bool | None = None,
    extra_goal_changes: Mapping[str, _ColumnValue] | None = None,
) -> Row | None:
    """Confirm or edit requirements in one transaction, voiding pending claims on edit."""
    extra, extra_sets = _extra_goal_fields(extra_goal_changes)
    now = utcnow()
    sets = ["rev = rev + 1", "updated_at = :updated_at", *extra_sets]
    fields: dict[str, _ColumnValue] = {**extra, "goal_id": goal_id, "expect_rev": expect_rev, "updated_at": now}
    if confirmed_by_user is not None:
        fields["ledger_confirmed_by_user"] = 1 if confirmed_by_user else 0
        sets.append("ledger_confirmed_by_user = :ledger_confirmed_by_user")
    if items is not None:
        sets.extend(["ledger_state = 'frozen'", "ledger_version = ledger_version + 1"])
    async with tx.execute(
        f"UPDATE goal SET {', '.join(sets)} WHERE goal_id = :goal_id AND rev = :expect_rev RETURNING *",
        fields,
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        return None
    if items is not None:
        await _apply_item_edits(tx, goal_id, items, now)
        await _void_pending_claims(tx, goal_id, "ledger_changed", now)
    elif confirmed_by_user:
        await tx.execute(
            "UPDATE goal_requirement SET ambiguous = 0, updated_at = ? "
            "WHERE goal_id = ? AND retired_at IS NULL AND ambiguous = 1",
            (now, goal_id),
        )
    return row


async def set_requirement_status(
    tx: WriteTx, goal_id: str, req_id: str, status: str, failures_json: str,
) -> Row | None:
    """Store a verification status and its JSON failures, returning the updated row if present."""
    async with tx.execute(
        """
        UPDATE goal_requirement SET status = ?, last_failures_json = ?, updated_at = ?
        WHERE goal_id = ? AND req_id = ?
        RETURNING *
        """,
        (status, failures_json, utcnow(), goal_id, req_id),
    ) as cursor:
        return await cursor.fetchone()


async def insert_claim(tx: WriteTx, values: Mapping[str, _ColumnValue], *, expect_rev: int) -> Row | None:
    """Insert a pending claim and return it if the goal revision still matches.

    Supply claim, goal and segment IDs, ledger version and serialized evidence
    and signatures. A duplicate pending claim raises SQLite IntegrityError.
    Unknown or read-only columns raise ValueError.
    """
    _check_columns(values, _CLAIM_CREATE_COLUMNS)
    fields = {"note": None, **values, "claimed_at": utcnow(), "expect_rev": expect_rev}
    async with tx.execute(
        """
        INSERT INTO goal_claim (
            claim_id, goal_id, segment_run_id, ledger_version, evidence_json, signatures_json, note, claimed_at
        )
        SELECT :claim_id, goal_id, :segment_run_id, :ledger_version,
               :evidence_json, :signatures_json, :note, :claimed_at
        FROM goal WHERE goal_id = :goal_id AND rev = :expect_rev
        RETURNING *
        """,
        fields,
    ) as cursor:
        return await cursor.fetchone()


async def pending_claim(conn: ReadConn | WriteTx, goal_id: str) -> Row | None:
    """Read the goal's single pending claim or return None."""
    async with conn.execute(
        "SELECT * FROM goal_claim WHERE goal_id = ? AND state = 'pending'", (goal_id,),
    ) as cursor:
        return await cursor.fetchone()


async def pending_claims_with_completed_segment(conn: ReadConn | WriteTx) -> list[Row]:
    """Read pending claims whose originating segment row is already persisted (D-522)."""
    async with conn.execute(
        """
        SELECT c.* FROM goal_claim c
        JOIN agent_segment s ON s.run_id = c.segment_run_id
        WHERE c.state = 'pending'
        ORDER BY c.claimed_at, c.rowid, c.claim_id
        """,
    ) as cursor:
        return await cursor.fetchall()


async def claims_for_goal(conn: ReadConn | WriteTx, goal_id: str) -> list[Row]:
    """Read the goal's claim history, most recent first."""
    async with conn.execute(
        "SELECT * FROM goal_claim WHERE goal_id = ? ORDER BY claimed_at DESC, claim_id DESC", (goal_id,),
    ) as cursor:
        return await cursor.fetchall()


async def record_claim_result(
    tx: WriteTx,
    claim_id: str,
    expect_rev: int,
    *,
    state: str,
    proposed_label: str | None = None,
    failures_json: str = "[]",
) -> Row | None:
    """Record a non-pending result on a pending claim at the expected goal revision.

    Missing, stale or resolved claims return None. Call within the transaction
    that records any accompanying goal and requirement changes.
    """
    async with tx.execute(
        """
        UPDATE goal_claim SET state = ?, proposed_label = ?, failures_json = ?, verified_at = ?
        WHERE claim_id = ? AND state = 'pending'
          AND EXISTS (SELECT 1 FROM goal WHERE goal_id = goal_claim.goal_id AND rev = ?)
        RETURNING *
        """,
        (state, proposed_label, failures_json, utcnow(), claim_id, expect_rev),
    ) as cursor:
        return await cursor.fetchone()


async def run_ro[T](database: Path, fn: Callable[[Any], Awaitable[T]]) -> T:
    """Run an async read-only callback against an existing SQLite database file."""
    resolved = sqlite_uri_path(database.resolve())
    async with aiosqlite.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=2.0) as conn:
        conn.row_factory = sqlite3.Row
        return await fn(conn)
