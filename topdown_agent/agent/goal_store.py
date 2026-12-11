"""SQLite persistence and sync-to-async bridge for goals."""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.agent import goal_state
from topdown_agent.agent.goal_state import (
    ACTIVE,
    ExtendBudget,
    GoalConflictError,
    GoalError,
    UserEnd,
    UserPause,
    UserResume,
    transition,
)
from topdown_agent.common.timeutil import isoformat_z, utcnow
from topdown_agent.db.bootstrap import ensure_open, sqlite_uri_path
from topdown_agent.db.connection import Database, WriteTx
from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.platform_layer import proc
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import state_db, thread_events

logger = logging.getLogger(__name__)

TURN_CALL_LIMIT = 60
SYNC_WRITE_TIMEOUT_S = 15.0
_BRIDGE_POLL_S = 0.05
_OPEN_STATUSES_SQL = "('active', 'paused', 'budget_paused', 'waiting_user')"
_OPEN_DB_STATUSES = goal_state.OPEN_STATUSES
_CLOSED_DB_STATUSES = goal_state.TERMINAL_STATUSES
_WAIT_KINDS = goal_state.WAIT_KINDS
_USAGE_FINAL_STATUSES = goal_state.USAGE_FINAL_STATUSES
_CONTROLLER_OPTIONAL_KEYS = goal_state.CONTROLLER_OPTIONAL_KEYS
_KNOWN_RUNTIME_KEYS = goal_state.KNOWN_RUNTIME_KEYS

_ORIG_GET_JOB_STORE = state_db.get_job_store
_ORIG_TIME = time.time
_SYNC_LOCK = threading.Lock()
_TEST_LOOP: asyncio.AbstractEventLoop | None = None


def validate_thread_id(thread_id: str) -> str:
    """Validate thread identifier bounds before touching storage."""
    try:
        check_ident(thread_id, "thread id")
    except PathBoundsError as exc:
        raise GoalError(f"bad thread id {thread_id!r}") from exc
    return thread_id


def _database() -> Database:
    if state_db.get_job_store is not _ORIG_GET_JOB_STORE:
        return state_db.get_job_store().database
    return state_db._shared_database()


_ORIG_DATABASE = _database


def db_path() -> Path:
    """Return the resolved state SQLite database path without mutating shared stores."""
    if state_db.get_job_store is not _ORIG_GET_JOB_STORE:
        return state_db.get_job_store().database.db_path
    return Path(state_db.studio_db_path()).resolve()


def _connect_ro(database: Path) -> sqlite3.Connection:
    resolved = sqlite_uri_path(database.resolve())
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True, timeout=2.0)
    conn.row_factory = sqlite3.Row
    return conn


def register_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Register a test event loop for off-loop sync write dispatch."""
    global _TEST_LOOP
    _TEST_LOOP = loop


def unregister_loop(loop: asyncio.AbstractEventLoop) -> None:
    """Unregister a previously registered test event loop."""
    global _TEST_LOOP
    if _TEST_LOOP is loop:
        _TEST_LOOP = None


def _resolve_target_loop() -> asyncio.AbstractEventLoop | None:
    main = proc._MAIN_LOOP
    if main is not None:
        if main.is_closed() or not main.is_running():
            raise RuntimeError("Main event loop is closed or stopped; cannot run sync goal write")
        return main
    if _TEST_LOOP is not None:
        if _TEST_LOOP.is_closed():
            raise RuntimeError("Registered test event loop is closed; cannot dispatch synchronous goal write")
        if _TEST_LOOP.is_running():
            return _TEST_LOOP
    return None


def _resolve_db_paths(current: Database | None, want_raw: Path) -> tuple[Path | None, Path]:
    return (current.db_path.resolve(strict=False) if current is not None else None), want_raw.resolve(strict=False)


def _same_db(
    current: Database | None, expected: Path, cur_real: Path | None, want_raw: Path, want_real: Path,
) -> bool:
    if current is None:
        return False
    if current.matches_path(expected) or cur_real == expected:
        return True
    return want_real == expected and current.matches_path(want_raw)


async def _resolve_main_db(expected_path: Path | None) -> Database:
    if _database is not _ORIG_DATABASE or expected_path is None:
        return _database()
    if state_db.get_job_store is not _ORIG_GET_JOB_STORE:
        return state_db.get_job_store().database
    current = state_db._database
    if current is not None and current.matches_path(expected_path):
        return current
    want_raw = Path(os.path.normpath(state_db.studio_db_path()))
    cur_real, want_real = await asyncio.to_thread(_resolve_db_paths, current, want_raw)
    current = state_db._database
    db = current if _same_db(current, expected_path, cur_real, want_raw, want_real) else Database(expected_path)
    db.remember_path(expected_path)
    if want_real == expected_path:
        db.remember_path(want_raw)
    state_db._database = db
    return db


async def _exec_on_db(
    action: Callable[[Database], Awaitable[Any]],
    expected_path: Path | None = None,
) -> Any:
    db = await _resolve_main_db(expected_path)
    if not db.is_open:
        await ensure_open(db)
    return await action(db)


async def _exec_transient(path: Path, action: Callable[[Database], Awaitable[Any]]) -> Any:
    temp_db = Database(path)
    await ensure_open(temp_db)
    try:
        return await action(temp_db)
    finally:
        await temp_db.close()


def _await_write_future(future: concurrent.futures.Future[Any], target: asyncio.AbstractEventLoop) -> Any:
    deadline = time.monotonic() + SYNC_WRITE_TIMEOUT_S
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            future.cancel()
            raise TimeoutError(f"Synchronous goal write timed out after {SYNC_WRITE_TIMEOUT_S}s")
        try:
            return future.result(timeout=min(_BRIDGE_POLL_S, remaining))
        except concurrent.futures.TimeoutError:
            if target.is_closed() or not target.is_running():
                future.cancel()
                raise RuntimeError("Target event loop stopped while synchronous goal write was in progress") from None
        except concurrent.futures.CancelledError:
            raise RuntimeError("Target event loop cancelled synchronous goal write") from None


def _run_write(action: Callable[[Database], Awaitable[Any]]) -> Any:
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is not None:
        raise RuntimeError("Synchronous goal write called on an active event loop; run via asyncio.to_thread()")
    target = _resolve_target_loop()
    if target is not None:
        expected_path = None if state_db.get_job_store is not _ORIG_GET_JOB_STORE else db_path()
        try:
            future = asyncio.run_coroutine_threadsafe(_exec_on_db(action, expected_path), target)
        except RuntimeError as exc:
            raise RuntimeError("Registered event loop closed while submitting synchronous goal write") from exc
        return _await_write_future(future, target)
    with _SYNC_LOCK:
        db = _database()
        if db.is_open:
            return asyncio.run(action(db))
        return asyncio.run(_exec_transient(db.db_path, action))


def _iso_to_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _ts_to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return isoformat_z(datetime.fromtimestamp(float(value), UTC))


def _parse_json(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return copy.deepcopy(fallback)
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, type(fallback)) else copy.deepcopy(fallback)
    except ValueError:
        return copy.deepcopy(fallback)


def _pause_cause(goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None) -> str:
    prev_cause = str(prev_row["cause"]) if prev_row is not None and prev_row["cause"] else None
    prev_status = str(prev_row["status"]) if prev_row is not None else None
    return goal_state.resolve_pause_cause(goal, prev_cause, prev_status)


def _now_iso(now_ts: float) -> str:
    return (_ts_to_iso(now_ts) or utcnow()) if time.time is not _ORIG_TIME else utcnow()


def _active_timing(
    goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None, status: str, now_ts: float,
    *, timed: bool = False,
) -> tuple[float, str | None]:
    if timed:
        base = max(0.0, float(goal.get("active_seconds") or 0.0))
        since = goal.get("active_since")
        return base, (_ts_to_iso(since) or _now_iso(now_ts)) if status == ACTIVE else None
    if prev_row is None:
        base = max(0.0, float(goal.get("active_seconds") or 0.0))
        if status != ACTIVE:
            return base, None
        since = goal.get("active_since") if goal.get("active_since") is not None else goal.get("created_at")
        return base, (_ts_to_iso(since) or _now_iso(now_ts)) if since is not None else _now_iso(now_ts)
    prev_status, base = str(prev_row["status"]), max(0.0, float(prev_row["active_seconds"] or 0.0))
    if prev_status == ACTIVE and status != ACTIVE:
        prev_since = _iso_to_ts(prev_row["active_since"])
        return base + (max(0.0, now_ts - prev_since) if prev_since is not None else 0.0), None
    if prev_status != ACTIVE and status == ACTIVE:
        return base, _now_iso(now_ts)
    return (base, prev_row["active_since"] or _now_iso(now_ts)) if status == ACTIVE else (base, None)


def _wait_fields(goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None) -> tuple[str, str | None]:
    prev_kind = str(prev_row["wait_kind"]) if prev_row is not None and prev_row["wait_kind"] else None
    prev_params = str(prev_row["wait_params_json"]) if prev_row is not None and prev_row["wait_params_json"] else None
    return goal_state.resolve_wait_fields(goal, prev_kind, prev_params)


def _usage_final_json(
    goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None, status: str, active_seconds: float,
) -> str | None:
    if status not in _USAGE_FINAL_STATUSES:
        return None
    if isinstance(usage := goal.get("usage_final"), Mapping):
        return json.dumps(dict(usage), ensure_ascii=False)
    if prev_row is not None and str(prev_row["status"]) == status and prev_row["usage_final_json"]:
        return str(prev_row["usage_final_json"])
    return json.dumps(goal_state.build_usage_final(goal, active_seconds=active_seconds), ensure_ascii=False)


def _db_status_fields(
    goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None, *, timed: bool = False,
) -> dict[str, Any]:
    status = str(goal.get("status") or ACTIVE)
    if status not in _OPEN_DB_STATUSES and status not in _CLOSED_DB_STATUSES:
        raise GoalError(f"unsupported goal status: {status}")
    active_seconds, active_since = _active_timing(goal, prev_row, status, time.time(), timed=timed)
    wait_kind, wait_params_json = _wait_fields(goal, prev_row) if status == "waiting_user" else (None, None)
    return {
        "status": status,
        "cause": _pause_cause(goal, prev_row) if status == "paused" else None,
        "wait_kind": wait_kind,
        "wait_params_json": wait_params_json,
        "active_seconds": active_seconds,
        "active_since": active_since,
        "usage_final_json": _usage_final_json(goal, prev_row, status, active_seconds),
    }


def _claim_to_dict(claim_row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": str(claim_row["claim_id"]),
        "ledger_version": int(claim_row["ledger_version"]),
        "claimed_at": str(claim_row["claimed_at"]),
        "note": claim_row["note"],
    }


def _row_to_goal(row: Mapping[str, Any], claim_row: Mapping[str, Any] | None) -> dict[str, Any]:
    ctrl = _parse_json(row["controller_json"], {})
    created_at = ctrl.get("created_at")
    if created_at is None:
        created_at = _iso_to_ts(row["created_at"]) or 0.0
    updated_at = _iso_to_ts(row["updated_at"]) or created_at
    agent_note = row["agent_note"] if row["agent_note"] else None
    goal: dict[str, Any] = {
        "goal_id": row["goal_id"],
        "thread_id": row["thread_id"],
        "objective": row["objective"],
        "status": str(row["status"]),
        "cause": row["cause"],
        "wait_kind": row["wait_kind"],
        "wait_params": _parse_json(row["wait_params_json"], {}) if row["wait_params_json"] else None,
        "created_at": created_at,
        "updated_at": updated_at,
        "assistant_id": ctrl.get("assistant_id") or "topdown_agent",
        "config": ctrl.get("config") or {"configurable": {}},
        "budget": {
            "max_turns": row["budget_turns"],
            "max_hours": float(row["budget_seconds"]) / 3600.0 if row["budget_seconds"] is not None else None,
            "max_turn_calls": row["max_turn_calls"],
            "max_tokens": row["budget_tokens"],
        },
        "turns": int(row["turns"]),
        "active_seconds": float(row["active_seconds"] or 0.0),
        "active_since": _iso_to_ts(row["active_since"]),
        "tokens": int(row["tokens"]),
        "tokens_total_incl_cache": int(row["tokens_total_incl_cache"] or 0),
        "tokens_while_paused": (
            int(row["tokens_while_paused"] or 0) if "tokens_while_paused" in set(row.keys()) else 0
        ),
        "auto_approvals": int(row["auto_approvals"]),
        "declines": int(row["declines"] or 0),
        "error_streak": int(ctrl.get("error_streak") or 0),
        "empty_streak": int(ctrl.get("empty_streak") or 0),
        "reason": agent_note or "",
        "agent_note": agent_note,
        "usage_final": _parse_json(row["usage_final_json"], {}) if row["usage_final_json"] else None,
        "origin": ctrl.get("origin"),
        "rev": int(row["rev"]),
        "ledger_state": str(row["ledger_state"]),
        "ledger_version": int(row["ledger_version"]),
        "ledger_confirmed_by_user": bool(row["ledger_confirmed_by_user"]),
        "pending_changes": _parse_json(row["pending_changes_json"], []),
    }
    if row["retry_after"] is not None:
        goal["retry_after"] = _iso_to_ts(row["retry_after"])
    if ctrl.get("demo"):
        goal["demo"] = True
    for key in _CONTROLLER_OPTIONAL_KEYS:
        if key in ctrl:
            goal[key] = ctrl[key]
    for key, value in ctrl.items():
        if key not in _KNOWN_RUNTIME_KEYS:
            goal[key] = value
    if claim_row is not None:
        goal["completion_claim"] = _claim_to_dict(claim_row)
    return goal


def _resolve_agent_note(goal: Mapping[str, Any], prev_row: Mapping[str, Any] | None) -> str | None:
    prev_note = (prev_row["agent_note"] or None) if prev_row is not None else None
    return goal_state.resolve_agent_note(goal, prev_note, has_prev=prev_row is not None)


def _shared_goal_columns(
    goal: Mapping[str, Any],
    prev_row: Mapping[str, Any] | None,
) -> dict[str, Any]:
    clean = dict(goal)
    timed = bool(clean.pop("_timing_applied", False))
    budget = clean.get("budget") or {}
    row_created_ts = _iso_to_ts(prev_row["created_at"]) if prev_row is not None else None
    ctrl = goal_state.build_controller_payload(clean, row_created_ts)
    max_hours = budget.get("max_hours")
    max_calls = budget.get("max_turn_calls")
    fields = _db_status_fields(clean, prev_row, timed=timed)
    tokens = int(clean.get("tokens") or 0)
    incl = clean.get("tokens_total_incl_cache")
    fields.update({
        "objective": clean["objective"],
        "budget_turns": int(budget["max_turns"]) if budget.get("max_turns") is not None else None,
        "budget_seconds": float(max_hours) * 3600.0 if max_hours is not None else None,
        "budget_tokens": int(budget["max_tokens"]) if budget.get("max_tokens") is not None else None,
        "max_turn_calls": int(max_calls) if max_calls is not None else TURN_CALL_LIMIT,
        "turns": int(clean.get("turns") or 0),
        "tokens": tokens,
        "tokens_total_incl_cache": tokens if incl is None else int(incl),
        "tokens_while_paused": int(clean.get("tokens_while_paused") or 0),
        "auto_approvals": int(clean.get("auto_approvals") or 0),
        "declines": int(clean.get("declines") or 0),
        "retry_after": _ts_to_iso(clean.get("retry_after")),
        "controller_json": json.dumps(ctrl, ensure_ascii=False),
        "agent_note": _resolve_agent_note(clean, prev_row),
    })
    return fields


def _goal_changes(goal: Mapping[str, Any], prev_row: Mapping[str, Any]) -> dict[str, Any]:
    return _shared_goal_columns(goal, prev_row)


def _create_values(goal: Mapping[str, Any]) -> dict[str, Any]:
    values = _shared_goal_columns(goal, None)
    values["goal_id"] = goal["goal_id"]
    values["thread_id"] = goal["thread_id"]
    return values


async def _persist_update_row(
    tx: WriteTx, prev_row: Mapping[str, Any], prev_claim: Mapping[str, Any] | None, goal: Mapping[str, Any],
) -> Any:
    changes = _goal_changes(goal, prev_row)
    if prev_claim is not None and str(changes["status"]) in _CLOSED_DB_STATUSES:
        await goals_repo.record_claim_result(
            tx, str(prev_claim["claim_id"]), int(prev_row["rev"]), state="superseded",
        )
    return await goals_repo.save(tx, str(prev_row["goal_id"]), int(prev_row["rev"]), changes)


async def _persist_update(tx: WriteTx, prev_row: Mapping[str, Any], prev_claim: Mapping[str, Any] | None,
                          goal: Mapping[str, Any]) -> dict[str, Any] | None:
    saved = await _persist_update_row(tx, prev_row, prev_claim, goal)
    if saved is None:
        return None
    claim_after = await goals_repo.pending_claim(tx, str(saved["goal_id"]))
    return _row_to_goal(saved, claim_after)


def _query_goal_row_ro(conn: sqlite3.Connection, thread_id: str, *, include_ended: bool) -> sqlite3.Row | None:
    row = conn.execute(
        f"SELECT * FROM goal WHERE thread_id = ? AND status IN {_OPEN_STATUSES_SQL}",
        (thread_id,),
    ).fetchone()
    if row is not None:
        return row
    row = conn.execute(
        "SELECT * FROM goal WHERE thread_id = ? ORDER BY created_at DESC, rowid DESC, goal_id DESC LIMIT 1",
        (thread_id,),
    ).fetchone()
    if row is None or (not include_ended and row["status"] == "ended"):
        return None
    return row


def _load_row_ro(thread_id: str, *, include_ended: bool) -> dict | None:
    validate_thread_id(thread_id)
    database = db_path()
    if not database.is_file():
        return None
    try:
        with closing(_connect_ro(database)) as conn:
            row = _query_goal_row_ro(conn, thread_id, include_ended=include_ended)
            if row is None:
                return None
            claim_row = conn.execute(
                "SELECT * FROM goal_claim WHERE goal_id = ? AND state = 'pending'",
                (row["goal_id"],),
            ).fetchone()
            return _row_to_goal(row, claim_row)
    except (sqlite3.Error, OSError, ValueError):
        logger.debug("goal: unreadable goal for %s", thread_id, exc_info=True)
        return None


def load(thread_id: str) -> dict | None:
    """Load the thread's latest non-ended goal via a read-only SQLite connection."""
    return _load_row_ro(thread_id, include_ended=False)


def load_latest(thread_id: str) -> dict | None:
    """Load the thread's latest goal including ended rows for GET /threads/{id}/goal."""
    return _load_row_ro(thread_id, include_ended=True)


def load_pending() -> list[dict]:
    """Load open goals (or latest non-ended goals) across threads."""
    database = db_path()
    if not database.is_file():
        return []
    try:
        with closing(_connect_ro(database)) as conn:
            rows = conn.execute(
                f"SELECT g.* FROM goal g WHERE g.status != 'ended' AND ("
                f"g.status IN {_OPEN_STATUSES_SQL} OR ("
                f"NOT EXISTS (SELECT 1 FROM goal o WHERE o.thread_id = g.thread_id "
                f"AND o.status IN {_OPEN_STATUSES_SQL}) "
                f"AND g.goal_id = (SELECT g2.goal_id FROM goal g2 WHERE g2.thread_id = g.thread_id "
                f"ORDER BY g2.created_at DESC, g2.rowid DESC, g2.goal_id DESC LIMIT 1))) "
                f"ORDER BY g.created_at, g.rowid, g.goal_id"
            ).fetchall()
            out: list[dict] = []
            for row in rows:
                claim_row = conn.execute(
                    "SELECT * FROM goal_claim WHERE goal_id = ? AND state = 'pending'",
                    (row["goal_id"],),
                ).fetchone()
                out.append(_row_to_goal(row, claim_row))
            return out
    except (sqlite3.Error, OSError, ValueError):
        logger.exception("goal: unreadable goals table")
        return []


def _query_demo_flag(conn: sqlite3.Connection, thread_id: str) -> bool:
    from topdown_agent.runtime.demo_sessions import _missing_demo_table

    try:
        row = conn.execute("SELECT 1 FROM demo_sessions WHERE thread_id = ?", (thread_id,)).fetchone()
    except sqlite3.OperationalError as exc:
        if _missing_demo_table(exc):
            return False
        raise
    return row is not None


def is_demo(thread_id: str) -> bool | None:
    """Return whether ``thread_id`` is a demo session, or None when unreadable."""
    from topdown_agent.runtime.demo_sessions import _database_present

    try:
        database = db_path()
        if not _database_present(database):
            return False
        with closing(_connect_ro(database)) as conn:
            return _query_demo_flag(conn, thread_id)
    except (sqlite3.Error, OSError):
        return None


async def _enqueue_continue_tx(tx: WriteTx, thread_id: str, row: Mapping[str, Any]) -> None:
    from topdown_agent.agent.goal_controller import enqueue_goal_event_tx
    await enqueue_goal_event_tx(tx, thread_id, str(row["goal_id"]), "goal_continue", seq=int(row["rev"]))


def _kick_delivery(thread_id: str) -> None:
    from topdown_agent.agent import wake_delivery
    wake_delivery.kick(thread_id)


async def _open_or_latest(tx: WriteTx, thread_id: str) -> Mapping[str, Any] | None:
    return await goals_repo.open_for_thread(tx, thread_id) or await goals_repo.latest_for_thread(tx, thread_id)


async def _ensure_slot_for_create(tx: WriteTx, thread_id: str) -> None:
    existing = await goals_repo.open_for_thread(tx, thread_id)
    if existing is not None and str(existing["status"]) in _OPEN_DB_STATUSES:
        raise GoalError("this conversation already has an unfinished goal")


def create(goal: Mapping[str, Any]) -> dict:
    """Insert a new active goal in a transaction and enqueue goal_continue unless origin-bound."""
    thread_id = validate_thread_id(str(goal["thread_id"]))

    async def _do(db: Database) -> dict:
        async with db.write() as tx:
            await _ensure_slot_for_create(tx, thread_id)
            row = await goals_repo.create(tx, _create_values(goal))
            if not goal.get("origin"):
                await _enqueue_continue_tx(tx, thread_id, row)
            return _row_to_goal(row, None)

    created = _run_write(_do)
    thread_events.publish(thread_id, "goal")
    if not goal.get("origin"):
        _kick_delivery(thread_id)
    return created


def update(
    thread_id: str,
    change: Callable[[dict], Any],
    *,
    goal_id: str | None = None,
) -> dict | None:
    """Apply ``change`` to the thread's latest non-ended goal in a DB transaction."""
    validate_thread_id(thread_id)

    async def _do(db: Database) -> tuple[dict | None, bool]:
        async with db.write() as tx:
            row = await _open_or_latest(tx, thread_id)
            if row is None or row["status"] == "ended":
                return None, False
            if goal_id is not None and row["goal_id"] != goal_id:
                return None, False
            prev_claim = await goals_repo.pending_claim(tx, str(row["goal_id"]))
            current = _row_to_goal(row, prev_claim)
            candidate = copy.deepcopy(current)
            if change(candidate) is False:
                return current, False
            updated = await _persist_update(tx, row, prev_claim, candidate)
            return updated, updated is not None

    result, changed = _run_write(_do)
    if changed:
        thread_events.publish(thread_id, "goal")
    return result


async def _purge_row_tx(tx: WriteTx, row: Mapping[str, Any]) -> bool:
    rev = int(row["rev"])
    if row["status"] in _OPEN_DB_STATUSES:
        pending = await goals_repo.pending_claim(tx, str(row["goal_id"]))
        if pending is not None:
            await goals_repo.record_claim_result(tx, str(pending["claim_id"]), rev, state="superseded")
        saved = await goals_repo.save(
            tx, str(row["goal_id"]), rev,
            {"status": "ended", "cause": None, "wait_kind": None, "wait_params_json": None, "active_since": None},
        )
        if saved is None:
            return False
        rev = int(saved["rev"])
    return await goals_repo.delete_closed(tx, str(row["goal_id"]), rev)


async def _delete_row_tx(tx: WriteTx, row: Mapping[str, Any]) -> bool:
    if row["status"] in _OPEN_DB_STATUSES:
        raise GoalError(f"cannot delete {row['status']} goal; end it first")
    return await goals_repo.delete_closed(tx, str(row["goal_id"]), int(row["rev"]))


def end_goal(thread_id: str) -> dict | None:
    """End the thread's open goal in one transaction and clear pending goal outbox rows."""
    validate_thread_id(thread_id)
    missing: list[str] = []

    async def _do(db: Database) -> dict | None:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, thread_id)
            if row is None:
                latest = await goals_repo.latest_for_thread(tx, thread_id)
                missing.append("missing" if latest is None else str(latest["status"]))
                return None
            await wake_outbox.drop_pending_goal_events(tx, thread_id)
            return await _apply_row_transition(tx, row, UserEnd())

    ended = _run_write(_do)
    if missing:
        raise GoalError("no goal on this thread" if missing[0] == "missing" else f"goal is already {missing[0]}")
    if ended is not None:
        thread_events.publish(thread_id, "goal")
    return ended


def _delete_thread_goals(thread_id: str, *, allow_open: bool) -> None:
    validate_thread_id(thread_id)
    remover = _purge_row_tx if allow_open else _delete_row_tx

    async def _do(db: Database) -> bool:
        async with db.write() as tx:
            if not allow_open and (open_row := await goals_repo.open_for_thread(tx, thread_id)) is not None:
                raise GoalError(f"cannot delete {open_row['status']} goal; end it first")
            deleted = False
            while (row := await goals_repo.latest_for_thread(tx, thread_id)) is not None:
                if not await remover(tx, row):
                    break
                deleted = True
            return deleted

    if _run_write(_do):
        thread_events.publish(thread_id, "goal")


def delete_terminal(thread_id: str) -> None:
    """Delete closed goals for ``thread_id`` inside one transaction; refuse any open goal."""
    _delete_thread_goals(thread_id, allow_open=False)


def delete(thread_id: str) -> None:
    """Delete all persisted goals for ``thread_id`` inside one transaction."""
    _delete_thread_goals(thread_id, allow_open=True)


async def _closing_turn_in_flight(tx: WriteTx, thread_id: str) -> bool:
    req = await agent_requests.latest(tx, thread_id)
    if req is not None and req["state"] == "working" and req["current_segment_kind"] == "goal_closing":
        return True
    q = "SELECT 1 FROM wake_outbox WHERE thread_id = ? AND event = 'goal_closing' AND delivered_at IS NULL LIMIT 1"
    async with tx.execute(q, (thread_id,)) as cursor:
        return await cursor.fetchone() is not None


async def _apply_row_transition(tx: WriteTx, row: Mapping[str, Any], event: Any) -> dict | None:
    prev_claim = await goals_repo.pending_claim(tx, str(row["goal_id"]))
    current = _row_to_goal(row, prev_claim)
    next_goal = transition(current, event, now=time.time()).goal
    assert next_goal is not None
    return await _persist_update(tx, row, prev_claim, next_goal)


def extend_goal(thread_id: str, extend: Mapping[str, Any]) -> dict:
    """Extend a budget_paused goal's limits and enqueue goal_continue in one CAS tx."""
    validate_thread_id(thread_id)
    deltas = goal_state.validate_extend(extend)

    async def _do(db: Database) -> dict:
        async with db.write() as tx:
            row = await _open_or_latest(tx, thread_id)
            if row is None:
                raise GoalError("no goal on this thread")
            if await _closing_turn_in_flight(tx, thread_id):
                raise GoalConflictError("closing turn is pending or in flight")
            updated = await _apply_row_transition(tx, row, ExtendBudget(deltas))
            if updated is None:
                raise GoalConflictError("goal was concurrently updated; retry")
            await _enqueue_continue_tx(tx, thread_id, updated)
            return updated

    resumed = _run_write(_do)
    thread_events.publish(thread_id, "goal")
    _kick_delivery(thread_id)
    return resumed


def resume_manifest_wait(thread_id: str) -> dict | None:
    """Auto-resume a goal waiting on sample_manifest confirmation or discard."""
    if not thread_id:
        return None
    validate_thread_id(thread_id)

    async def _do(db: Database) -> tuple[dict | None, bool]:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, thread_id)
            if row is None or row["status"] != goal_state.WAITING_USER or row["wait_kind"] != "sample_manifest":
                return None, False
            updated = await _apply_row_transition(tx, row, UserResume())
            if updated is not None:
                await _enqueue_continue_tx(tx, thread_id, updated)
            return updated, updated is not None

    resumed, changed = _run_write(_do)
    if changed:
        thread_events.publish(thread_id, "goal")
        _kick_delivery(thread_id)
    return resumed


async def pause_on_stop_tx(tx: WriteTx, thread_id: str) -> tuple[dict | None, bool]:
    """Pause an active goal and drop pending goal outbox rows inside caller's write tx."""
    if not thread_id:
        return None, False
    validate_thread_id(thread_id)
    await wake_outbox.drop_pending_goal_events(tx, thread_id)
    row = await _open_or_latest(tx, thread_id)
    if row is None or row["status"] == "ended" or str(row["status"]) != ACTIVE:
        return (None if row is None or row["status"] == "ended" else _row_to_goal(row, None)), False
    updated = await _apply_row_transition(tx, row, UserPause(cause="stop"))
    return updated, updated is not None


def pause_on_stop(thread_id: str) -> dict | None:
    """Pause an active goal synchronously when explicitly stopped."""
    if not thread_id:
        return None

    async def _do(db: Database) -> tuple[dict | None, bool]:
        async with db.write() as tx:
            return await pause_on_stop_tx(tx, thread_id)

    result, changed = _run_write(_do)
    if changed:
        thread_events.publish(thread_id, "goal")
    return result


def new_goal_dict(
    thread_id: str, objective: str, config: dict | None, budget: dict[str, Any],
    *, meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct the canonical initial runtime dictionary for a new goal."""
    options = meta or {}
    goal = transition(
        None,
        goal_state.CreateGoal(
            goal_id=uuid.uuid4().hex, thread_id=thread_id, objective=objective, budget=budget,
            assistant_id=str(options.get("assistant_id") or "topdown_agent"), config=config,
            origin=options.get("origin"), demo=bool(options.get("demo") or is_demo(thread_id)),
        ),
        now=time.time(),
    ).goal
    assert goal is not None
    return goal
