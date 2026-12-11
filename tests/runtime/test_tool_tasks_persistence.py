"""End-to-end tests for persisted ToolTaskManager, restart reconciliation, cancel races, and wake delivery."""
from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.agent import run_wake, wake, wake_delivery
from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.bootstrap import open_state
from topdown_agent.db.connection import Database, WriteTx
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.repos import wake_outbox
from topdown_agent.runtime import run_table
from topdown_agent.runtime.tool_tasks import (
    TaskAwaitingUser,
    ToolTaskContext,
    ToolTaskManager,
)


class _FakeThreadsClient:
    def __init__(self, state_messages: list[dict[str, Any]] | None = None) -> None:
        self.messages: list[dict[str, Any]] = list(state_messages or [])
        self.updates: list[tuple[str, dict[str, Any]]] = []

    async def get(self, thread_id: str) -> dict[str, Any]:
        return {"thread_id": thread_id, "metadata": {"ui_lang": "en", "assistant_id": "topdown_agent"}}

    async def get_state(self, _thread_id: str) -> dict[str, Any]:
        return {"values": {"messages": list(self.messages)}, "tasks": [], "interrupts": []}

    async def update_state(self, thread_id: str, values: dict[str, Any]) -> None:
        self.updates.append((thread_id, values))
        self.messages.extend(values.get("messages") or [])


class _FakeRunsClient:
    def __init__(self, threads: _FakeThreadsClient) -> None:
        self._threads = threads
        self.created: list[dict[str, Any]] = []
        self.active: list[dict[str, Any]] = []

    async def list(self, _thread_id: str, *, limit: int = 20) -> list[dict[str, Any]]:
        return list(self.active[:limit])

    async def create(
        self,
        thread_id: str,
        assistant_id: str,
        *,
        input: dict[str, Any],
        config: dict[str, Any],
        multitask_strategy: str,
    ) -> dict[str, Any]:
        entry = {
            "thread_id": thread_id,
            "assistant_id": assistant_id,
            "input": input,
            "config": config,
            "multitask_strategy": multitask_strategy,
        }
        self.created.append(entry)
        self._threads.messages.extend(input.get("messages") or [])
        return {"run_id": f"lg-run-{len(self.created)}"}


class _FakeSdkClient:
    def __init__(self, state_messages: list[dict[str, Any]] | None = None) -> None:
        self.threads = _FakeThreadsClient(state_messages)
        self.runs = _FakeRunsClient(self.threads)


@pytest.fixture
async def database(tmp_path: Path) -> AsyncIterator[Database]:
    async with await open_state(tmp_path) as db:
        yield db


async def _seed_request(
    tx: WriteTx, request_id: str, thread_id: str = "t-acq", state: str = "waiting_background",
) -> None:
    now = utcnow()
    await tx.execute(
        "INSERT INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
        "VALUES (?, ?, ?, 'wake', ?, ?)",
        (request_id, thread_id, state, now, now),
    )


async def _wait_status(
    mgr: ToolTaskManager, task_id: str, statuses: set[str], *, timeout: float = 5.0,
) -> Any:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        snap = await mgr.get_async(task_id)
        if snap is not None and snap.status in statuses:
            return snap
        await asyncio.sleep(0.01)
    raise AssertionError(f"task {task_id} did not reach {statuses} within {timeout}s")


@pytest.mark.asyncio
async def test_persisted_manager_awaiting_user_survives_restart_then_resumes_and_wakes(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")

    mgr = ToolTaskManager(db=database)

    def needs_license(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("verifying", "Checking license")
        ctx.request_user_action(reason="license_required", payload={"license_url": "https://example.org/license"})
        return {}

    snap = await mgr.submit_async(
        "pack_acquire", ("pack-alpha",), needs_license, thread_id="t-acq", request_id="req-1",
    )
    paused = await _wait_status(mgr, snap.task_id, {"awaiting_user"})
    assert paused.stage == "awaiting_user"
    assert paused.awaiting_reason == "license_required"
    assert paused.awaiting_payload == {"license_url": "https://example.org/license"}
    assert paused.finished_at is None

    # Simulate process restart with a fresh manager sharing the same database.
    restarted = ToolTaskManager(db=database)
    reconciled = await restarted.reconcile_on_startup(database)
    assert reconciled == []
    after_restart = await restarted.get_async(snap.task_id)
    assert after_restart is not None
    assert after_restart.status == "awaiting_user"
    assert after_restart.stage == "awaiting_user"
    listed_after = await restarted.list_tasks_async(thread_id="t-acq")
    assert [t.task_id for t in listed_after] == [snap.task_id]

    # Deliver the awaiting_user wake notice.
    sdk = _FakeSdkClient()
    counts = await wake_delivery.deliver_pending(database, client=sdk, thread_id="t-acq")
    assert counts == {"run": 1}
    assert len(sdk.runs.created) == 1
    msg = sdk.runs.created[0]["input"]["messages"][0]
    assert wake.tool_acquire_notice("tool_acquire_awaiting_user", "en") in msg["content"]
    sys_ev = msg["additional_kwargs"]["system_event"]
    assert sys_ev["kind"] == "run_wake"
    assert sys_ev["event"] == "tool_acquire_awaiting_user"
    assert sys_ev["job_kind"] == "tool_acquire"
    assert sys_ev["job_id"] == snap.task_id
    assert sys_ev["mode"] == "continue"

    # Resume after user confirms license; completion must preserve byte progress and emit a distinct wake notice.
    def _finish_worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.report_progress(256, 256)
        ctx.set_stage("extracting", "Extracting")
        return {"installed": True}

    resumed = await restarted.resume_async(snap.task_id, _finish_worker)
    assert resumed is not None and resumed.attempt == 2
    done = await _wait_status(restarted, snap.task_id, {"completed"})
    assert done.stage == "done"
    assert done.downloaded_bytes == 256
    assert done.total_bytes == 256
    assert done.result == {"installed": True}

    counts2 = await wake_delivery.deliver_pending(database, client=sdk, thread_id="t-acq")
    assert counts2 == {"run": 1}
    assert len(sdk.runs.created) == 2
    msg2 = sdk.runs.created[1]["input"]["messages"][0]
    assert wake.tool_acquire_notice("tool_acquire_completed", "en") in msg2["content"]
    assert msg2["additional_kwargs"]["system_event"]["event"] == "tool_acquire_completed"


@pytest.mark.asyncio
async def test_extracting_stage_is_durably_committed_before_simulated_crash_reconcile(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")

    entered_extracting = threading.Event()
    release_worker = threading.Event()

    def worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("extracting", "Unpacking archive")
        entered_extracting.set()
        release_worker.wait(timeout=3.0)
        return {"ok": True}

    mgr = ToolTaskManager(db=database)
    snap = await mgr.submit_async(
        "pack_acquire", ("pack-alpha",), worker, thread_id="t-acq", request_id="req-1",
    )
    assert await asyncio.to_thread(entered_extracting.wait, 3.0)

    # Confirm the stage is already durable in SQLite before the worker exits.
    async with database.read() as conn:
        db_row = await tool_tasks_repo.get(conn, snap.task_id)
    assert db_row is not None and db_row["stage"] == "extracting"

    # Simulate a brand-new process reconciling while old worker is orphaned.
    fresh_mgr = ToolTaskManager(db=database)
    reconciled = await fresh_mgr.reconcile_on_startup(database)
    assert len(reconciled) == 1
    assert reconciled[0].error_code == "TASK_INTERRUPTED_DIRTY"
    assert reconciled[0].recoverable is False

    # Even if the old worker later unblocks, it must not overwrite failed -> completed or emit completed wake.
    release_worker.set()
    await asyncio.sleep(0.05)

    async with database.read() as conn:
        final_row = await tool_tasks_repo.get(conn, snap.task_id)
        pending = await wake_outbox.pending(conn, thread_id="t-acq")
    assert final_row is not None
    assert final_row["status"] == "failed"
    assert final_row["error_code"] == "TASK_INTERRUPTED_DIRTY"
    assert [r["event"] for r in pending] == ["tool_acquire_failed"]

    sdk = _FakeSdkClient()
    counts = await wake_delivery.deliver_pending(database, client=sdk, thread_id="t-acq")
    assert counts == {"run": 1}
    msg = sdk.runs.created[0]["input"]["messages"][0]
    assert wake.tool_acquire_notice("tool_acquire_failed", "en") in msg["content"]
    assert '"TASK_INTERRUPTED_DIRTY"' in msg["content"]


@pytest.mark.asyncio
async def test_concurrent_cancel_and_awaiting_user_cancel_consistency(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")

    mgr = ToolTaskManager(db=database)
    started = threading.Event()

    def slow_worker(ctx: ToolTaskContext) -> dict[str, Any]:
        ctx.set_stage("downloading", "Downloading")
        started.set()
        for _ in range(100):
            ctx.cancel_event.wait(0.02)
            ctx.check_cancelled()
        return {"ok": True}

    snap = await mgr.submit_async(
        "pack_acquire", ("pack-alpha",), slow_worker, thread_id="t-acq", request_id="req-1",
    )
    assert await asyncio.to_thread(started.wait, 3.0)

    c1, c2 = await asyncio.gather(mgr.cancel_async(snap.task_id), mgr.cancel_async(snap.task_id))
    assert c1 is not None and c2 is not None
    done = await _wait_status(mgr, snap.task_id, {"cancelled"})
    assert done.status == "cancelled"
    assert done.stage == "cancelled"
    async with database.read() as conn:
        assert await wake_outbox.pending(conn, thread_id="t-acq") == []

    # Cancelling an awaiting_user task transitions it immediately to cancelled in DB.
    wait_snap = await mgr.submit_async(
        "pack_acquire",
        ("pack-beta",),
        lambda _ctx: (_ for _ in ()).throw(TaskAwaitingUser(reason="manual_download")),
        thread_id="t-acq",
        request_id="req-1",
    )
    await _wait_status(mgr, wait_snap.task_id, {"awaiting_user"})
    cancelled_a, cancelled_b = await asyncio.gather(
        mgr.cancel_async(wait_snap.task_id), mgr.cancel_async(wait_snap.task_id),
    )
    assert cancelled_a is not None and cancelled_a.status == "cancelled"
    assert cancelled_b is not None and cancelled_b.status == "cancelled"
    assert await mgr.resume_async(wait_snap.task_id, lambda _ctx: {}) is None


@pytest.mark.asyncio
async def test_null_run_id_wake_coexists_with_run_wake_and_deduplicates(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await run_table.insert_run(
            tx,
            run_id="run-1",
            kind="bash",
            thread_id="t-acq",
            request_id="req-1",
            notify=True,
        )
        await tool_tasks_repo.insert(
            tx,
            tool_tasks_repo.NewToolTask(
                task_id="tool-1",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-acq",
                request_id="req-1",
            ),
        )
        # Tool task completes while run-1 is still QUEUED -> tool notice gets is_last=0.
        _, woke_tool = await tool_tasks_repo.finish(
            tx,
            "tool-1",
            tool_tasks_repo.TerminalOutcome(status="completed", stage="done", message="Done", result={"ok": True}),
        )
        assert woke_tool is True
        # Now run-1 finishes -> run notice gets is_last=1.
        await run_table.apply_transition(tx, "run-1", run_table.RUNNING)
        await run_table.apply_transition(tx, "run-1", run_table.COMPLETED)
        await wake_outbox.enqueue(
            tx,
            notice_id="run-1-a1-final",
            thread_id="t-acq",
            request_id="req-1",
            run_id="run-1",
            event="final",
            facts_json=json.dumps({"job_id": "run-1", "job_kind": "bash", "status": "COMPLETED"}),
        )

    sdk = _FakeSdkClient()
    counts = await wake_delivery.deliver_pending(database, client=sdk, thread_id="t-acq")
    assert counts == {"history": 1, "run": 1}
    # First notice (tool_acquire_completed, is_last=0) went to history; second (run-1 final, is_last=1) started a run.
    assert len(sdk.threads.updates) == 1
    hist_msg = sdk.threads.updates[0][1]["messages"][0]
    assert hist_msg["additional_kwargs"]["system_event"]["event"] == "tool_acquire_completed"
    assert hist_msg["additional_kwargs"]["system_event"]["is_last"] is False
    assert len(sdk.runs.created) == 1
    run_msg = sdk.runs.created[0]["input"]["messages"][0]
    assert run_msg["additional_kwargs"]["system_event"]["event"] == "final"
    assert run_msg["additional_kwargs"]["system_event"]["job_id"] == "run-1"
    assert run_msg["additional_kwargs"]["system_event"]["is_last"] is True

    # Duplicate delivery attempt when message_id is already in thread state does not create another run.
    async with database.write() as tx:
        await tool_tasks_repo.insert(
            tx,
            tool_tasks_repo.NewToolTask(
                task_id="tool-dup-deliv",
                kind="pack_acquire",
                targets=("pack-beta",),
                thread_id="t-acq",
                request_id="req-1",
            ),
        )
        await tool_tasks_repo.finish(
            tx,
            "tool-dup-deliv",
            tool_tasks_repo.TerminalOutcome(status="completed", stage="done", message="Done"),
        )
    async with database.read() as conn:
        pending = await wake_outbox.pending(conn, thread_id="t-acq")
    assert len(pending) == 1
    nid = str(pending[0]["notice_id"])
    sdk.threads.messages.append({"type": "human", "id": f"{wake.NOTICE_ID_PREFIX}{nid}", "content": "already here"})
    res = await wake_delivery.deliver_row(database, pending[0], client=sdk)
    assert res == "already_delivered"
    assert len(sdk.runs.created) == 1


@pytest.mark.asyncio
async def test_stale_awaiting_user_notice_after_resume_delivers_to_history(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await tool_tasks_repo.insert(
            tx,
            tool_tasks_repo.NewToolTask(
                task_id="tool-stale",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-acq",
                request_id="req-1",
            ),
        )
        await tool_tasks_repo.transition_awaiting_user(
            tx, "tool-stale", tool_tasks_repo.AwaitingUserSpec(reason="license"),
        )
        # Task resumes to attempt 2 before the attempt-1 awaiting_user notice is delivered.
        await tool_tasks_repo.resume_awaiting_user(tx, "tool-stale")

    sdk = _FakeSdkClient()
    counts = await wake_delivery.deliver_pending(database, client=sdk, thread_id="t-acq")
    assert counts == {"history": 1}
    assert sdk.runs.created == []
    assert len(sdk.threads.updates) == 1


@pytest.mark.asyncio
async def test_run_wake_resume_reconciles_crashed_tool_tasks(database: Database) -> None:
    async with database.write() as tx:
        await _seed_request(tx, "req-1")
        await tool_tasks_repo.insert(
            tx,
            tool_tasks_repo.NewToolTask(
                task_id="tool-boot",
                kind="pack_acquire",
                targets=("pack-alpha",),
                thread_id="t-acq",
                request_id="req-1",
            ),
        )
        await tool_tasks_repo.update_running(tx, "tool-boot", tool_tasks_repo.ProgressPatch(stage="extracting"))

    fake_store = type("FakeStore", (), {"database": database})()
    sdk = _FakeSdkClient()
    try:
        pending_count = await run_wake.resume(lambda: fake_store, client=sdk)
        assert pending_count >= 1
        async with database.read() as conn:
            row = await tool_tasks_repo.get(conn, "tool-boot")
        assert row is not None and row["status"] == "failed"
        assert row["error_code"] == "TASK_INTERRUPTED_DIRTY"
    finally:
        await run_wake.shutdown()
