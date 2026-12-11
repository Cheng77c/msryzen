"""Persistence, state transitions, crash reconciliation, and wake tests for repos/tool_tasks."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import Database, WriteTx


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
    async with await open_state(tmp_path) as db:
        yield db


async def _seed_request(
    tx: WriteTx, request_id: str, thread_id: str = "t-1", state: str = "waiting_background",
) -> None:
    now = utcnow()
    await tx.execute(
        "INSERT INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
        "VALUES (?, ?, ?, 'wake', ?, ?)",
        (request_id, thread_id, state, now, now),
    )


async def test_tool_tasks_crud_and_write_tx_enforcement(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo

    spec = repo.NewToolTask(
        task_id="tool-1",
        kind="pack_acquire",
        targets=("pack-alpha",),
        message="Queued",
        thread_id="t-1",
        request_id="req-1",
        owner_pid=4242,
    )
    async with database.read() as conn:
        with pytest.raises(TypeError, match="WriteTx"):
            await repo.insert(conn, spec)  # type: ignore[arg-type]  # test runtime guard

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        row = await repo.insert(tx, spec)
        assert row["task_id"] == "tool-1"
        assert row["status"] == "queued"
        assert row["stage"] == "queued"
        assert row["attempt"] == 1
        assert row["recoverable"] == 0
        assert json.loads(row["targets_json"]) == ["pack-alpha"]

        updated = await repo.update_running(
            tx, "tool-1", repo.ProgressPatch(stage="downloading", downloaded_bytes=64, total_bytes=128),
        )
        assert updated is not None
        assert updated["status"] == "running"
        assert updated["stage"] == "downloading"
        assert updated["downloaded_bytes"] == 64
        assert updated["total_bytes"] == 128

    async with database.read() as conn:
        fetched = await repo.get(conn, "tool-1")
        assert fetched is not None and fetched["stage"] == "downloading"
        listed = await repo.list_recent(conn, thread_id="t-1")
        assert [r["task_id"] for r in listed] == ["tool-1"]


async def test_schema_constraints_reject_invalid_tool_task_rows(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        with pytest.raises(sqlite3.IntegrityError, match="CHECK constraint failed"):
            await repo.insert(
                tx,
                repo.NewToolTask(
                    task_id="tool-bad-req",
                    kind="pack_acquire",
                    targets=("pack-alpha",),
                    thread_id=None,
                    request_id="req-1",
                ),
            )
        await repo.insert(
            tx,
            repo.NewToolTask(task_id="tool-stage", kind="pack_acquire", targets=("pack-alpha",)),
        )
        with pytest.raises(ValueError, match="running stage"):
            await repo.update_running(tx, "tool-stage", repo.ProgressPatch(stage="awaiting_user"))


@pytest.mark.parametrize(
    ("stage", "expected_code", "expected_recoverable"),
    [
        ("queued", "TASK_INTERRUPTED_RECOVERABLE", 1),
        ("downloading", "TASK_INTERRUPTED_RECOVERABLE", 1),
        ("verifying", "TASK_INTERRUPTED_RECOVERABLE", 1),
        ("extracting", "TASK_INTERRUPTED_DIRTY", 0),
        ("installing_runtime", "TASK_INTERRUPTED_DIRTY", 0),
        ("reloading", "TASK_INTERRUPTED_DIRTY", 0),
    ],
)
async def test_reconcile_on_startup_classifies_crash_stage_and_enqueues_wake(
    database: Database,
    stage: str,
    expected_code: str,
    expected_recoverable: int,
) -> None:
    from topdown_agent.repos import tool_tasks as repo
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await repo.insert(
            tx,
            repo.NewToolTask(
                task_id="tool-crash",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-1",
                request_id="req-1",
                owner_pid=99999,
            ),
        )
        if stage != "queued":
            await repo.update_running(tx, "tool-crash", repo.ProgressPatch(stage=stage))  # type: ignore[arg-type]  # parametrized stage

    async with database.write() as tx:
        reconciled = await repo.reconcile_on_startup(tx)
        second = await repo.reconcile_on_startup(tx)

    assert len(reconciled) == 1
    assert second == []
    item = reconciled[0]
    assert item.task_id == "tool-crash"
    assert item.previous_stage == stage
    assert item.error_code == expected_code
    assert item.recoverable is bool(expected_recoverable)
    assert item.wake_enqueued is True

    async with database.read() as conn:
        row = await repo.get(conn, "tool-crash")
        assert row is not None
        assert row["status"] == "failed"
        assert row["stage"] == "error"
        assert row["error_code"] == expected_code
        assert row["recoverable"] == expected_recoverable
        assert row["finished_at"] is not None

        notices = await wake_outbox.pending(conn, thread_id="t-1")
        assert len(notices) == 1
        assert notices[0]["event"] == "tool_acquire_failed"
        assert notices[0]["run_id"] is None
        assert notices[0]["tool_task_id"] == "tool-crash"
        assert notices[0]["request_id"] == "req-1"
        assert notices[0]["is_last"] == 1
        facts = json.loads(notices[0]["facts_json"])
        assert facts["interrupted_stage"] == stage
        assert facts["error_code"] == expected_code
        assert facts["recoverable"] is bool(expected_recoverable)


async def test_reconcile_preserves_awaiting_user_and_active_tasks(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        for tid in ("tool-wait", "tool-live"):
            await repo.insert(
                tx,
                repo.NewToolTask(
                    task_id=tid,
                    kind="pack_acquire",
                    targets=("pack-alpha",),
                    thread_id="t-1",
                    request_id="req-1",
                ),
            )
        await repo.update_running(tx, "tool-live", repo.ProgressPatch(stage="downloading"))
        row, enqueued = await repo.transition_awaiting_user(
            tx,
            "tool-wait",
            repo.AwaitingUserSpec(reason="manual_download", payload={"url": "https://example.org/pkg"}),
        )
        assert row is not None and enqueued is True

    async with database.write() as tx:
        reconciled = await repo.reconcile_on_startup(tx, active_task_ids={"tool-live"})

    assert reconciled == []
    async with database.read() as conn:
        wait_row = await repo.get(conn, "tool-wait")
        live_row = await repo.get(conn, "tool-live")
        assert wait_row is not None and wait_row["status"] == "awaiting_user"
        assert wait_row["stage"] == "awaiting_user"
        assert wait_row["finished_at"] is None
        assert live_row is not None and live_row["status"] == "running"
        notices = await wake_outbox.pending(conn, thread_id="t-1")
        assert [(n["tool_task_id"], n["event"]) for n in notices] == [("tool-wait", "tool_acquire_awaiting_user")]


async def test_reconcile_batch_assigns_single_is_last_for_same_request(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        for tid in ("tool-a", "tool-b"):
            await repo.insert(
                tx,
                repo.NewToolTask(
                    task_id=tid,
                    kind="pack_acquire",
                    targets=("pack-alpha",),
                    thread_id="t-1",
                    request_id="req-1",
                ),
            )
            await repo.update_running(tx, tid, repo.ProgressPatch(stage="extracting"))

    async with database.write() as tx:
        reconciled = await repo.reconcile_on_startup(tx)

    assert len(reconciled) == 2
    async with database.read() as conn:
        notices = await wake_outbox.pending(conn, thread_id="t-1")
    assert sorted(n["is_last"] for n in notices) == [0, 1]


async def test_concurrent_terminal_finish_vs_cancel_single_winner_no_spurious_wake(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await repo.insert(
            tx,
            repo.NewToolTask(
                task_id="tool-race",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-1",
                request_id="req-1",
            ),
        )
        await repo.update_running(tx, "tool-race", repo.ProgressPatch(stage="verifying"))

    async def complete_task(db: Database) -> tuple[bool, bool]:
        async with db.write() as tx:
            row, woke = await repo.finish(
                tx,
                "tool-race",
                repo.TerminalOutcome(status="completed", stage="done", message="Done", result={"ok": True}),
            )
            return row is not None, woke

    async def cancel_task(db: Database) -> tuple[bool, bool]:
        async with db.write() as tx:
            row, woke = await repo.finish(
                tx,
                "tool-race",
                repo.TerminalOutcome(status="cancelled", stage="cancelled", message="Cancelled"),
            )
            return row is not None, woke

    async with Database(database.db_path) as other:
        (comp_won, comp_woke), (canc_won, canc_woke) = await asyncio.gather(
            complete_task(database), cancel_task(other),
        )

    assert comp_won != canc_won
    assert canc_woke is False
    async with database.read() as conn:
        row = await repo.get(conn, "tool-race")
        notices = await wake_outbox.pending(conn, thread_id="t-1")
    assert row is not None
    if comp_won:
        assert row["status"] == "completed"
        assert comp_woke is True
        assert [n["event"] for n in notices] == ["tool_acquire_completed"]
    else:
        assert row["status"] == "cancelled"
        assert comp_woke is False
        assert notices == []


async def test_awaiting_user_dedup_and_resume_increments_attempt(database: Database) -> None:
    from topdown_agent.repos import tool_tasks as repo
    from topdown_agent.repos import wake_outbox

    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await repo.insert(
            tx,
            repo.NewToolTask(
                task_id="tool-dup",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-1",
                request_id="req-1",
            ),
        )
        first_row, first_woke = await repo.transition_awaiting_user(
            tx, "tool-dup", repo.AwaitingUserSpec(reason="license"),
        )
        dup_row, dup_woke = await repo.transition_awaiting_user(
            tx, "tool-dup", repo.AwaitingUserSpec(reason="license"),
        )
        assert first_row is not None and first_woke is True
        assert dup_row is None and dup_woke is False

        resumed = await repo.resume_awaiting_user(tx, "tool-dup")
        assert resumed is not None
        assert resumed["status"] == "queued"
        assert resumed["attempt"] == 2
        assert resumed["awaiting_reason"] is None

        second_row, second_woke = await repo.transition_awaiting_user(
            tx, "tool-dup", repo.AwaitingUserSpec(reason="confirm_path"),
        )
        assert second_row is not None and second_woke is True

    async with database.read() as conn:
        notices = await wake_outbox.pending(conn, thread_id="t-1")
    assert len(notices) == 2
    assert notices[0]["notice_id"] != notices[1]["notice_id"]
    assert all(n["event"] == "tool_acquire_awaiting_user" for n in notices)
