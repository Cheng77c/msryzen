"""L3-S3 Step 1 (write-side) tests for transactional wake_outbox enqueueing and job events."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import goal_ledger, run_wake
from topdown_agent.agent.tools import run_workflow as run_workflow_tool
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import run_table, thread_events
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore


class _FakeSvc:
    def get_run_status(self, _node_id: str) -> None:
        return None


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[JobStore]:
    s = await make_job_store(tmp_path)
    await seed_thread(s, "th-main")
    yield s
    await s.close()


async def _seed_request(store: JobStore, thread_id: str, request_id: str, state: str = "waiting_background") -> None:
    async with store.transaction() as tx:
        await agent_requests.insert(
            tx,
            {
                "request_id": request_id,
                "thread_id": thread_id,
                "state": state,
                "opened_by": "user",
                "user_message_id": f"msg-{request_id}",
            },
        )


async def _seed_run(
    store: JobStore,
    *,
    run_id: str,
    thread_id: str = "th-main",
    request_id: str | None = None,
    notify: bool = False,
    tab_id: str | None = None,
    state: str = run_table.RUNNING,
    metadata: dict[str, Any] | None = None,
    owner_pid: int | None = None,
    owner_ctime: float | None = None,
) -> None:
    await store.create_run(
        run_id=run_id,
        thread_id=thread_id,
        panel="bottom-up",
        tab_id=tab_id,
        job_group_id=f"grp-{run_id}",
        plan={"steps": [{"step_id": "s1", "tool": "toppic"}], "samples": {"enabled": ["A", "B"]}},
        metadata=metadata or {"name": f"run {run_id}"},
        request_id=request_id,
    )
    if state != run_table.QUEUED:
        await store.transition_run(run_id=run_id, to=run_table.RUNNING)
        if state != run_table.RUNNING:
            await store.transition_run(run_id=run_id, to=state)
    async with store.transaction() as tx:
        if owner_pid is not None:
            await tx.execute(
                "UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = ?",
                (owner_pid, owner_ctime, run_id),
            )
    if notify:
        async with store.transaction() as tx:
            await run_table.mark_notify(tx, run_id=run_id)


async def _outbox_rows(store: JobStore, thread_id: str | None = None) -> list[dict[str, Any]]:
    async with store.read() as conn:
        sql = "SELECT * FROM wake_outbox"
        args: tuple[Any, ...] = ()
        if thread_id is not None:
            sql += " WHERE thread_id = ?"
            args = (thread_id,)
        sql += " ORDER BY rowid"
        async with conn.execute(sql, args) as cur:
            return [dict(r) for r in await cur.fetchall()]


@pytest.mark.asyncio
async def test_s3_acc2_concurrent_finish_same_request_single_is_last(store: JobStore) -> None:
    await _seed_request(store, "th-main", "req-concurrent")
    await _seed_run(store, run_id="r-1", request_id="req-concurrent", notify=True, tab_id="t1")
    await _seed_run(store, run_id="r-2", request_id="req-concurrent", notify=True, tab_id="t2")

    res = await asyncio.gather(
        store.finish_run("r-1", aggregate_status="COMPLETED"),
        store.finish_run("r-2", aggregate_status="COMPLETED"),
    )
    assert res == [True, True]

    rows = [r for r in await _outbox_rows(store, "th-main") if r["request_id"] == "req-concurrent"]
    assert len(rows) == 2
    assert {r["event"] for r in rows} == {"final"}
    assert [r["is_last"] for r in rows].count(1) == 1
    assert [r["is_last"] for r in rows].count(0) == 1


@pytest.mark.asyncio
async def test_s3_acc3_interleaved_requests_independent_is_last(store: JobStore) -> None:
    await seed_thread(store, "th-other")
    await _seed_request(store, "th-main", "req-a", state="waiting_background")
    await _seed_request(store, "th-other", "req-b", state="working")
    await _seed_run(store, run_id="a1", thread_id="th-main", request_id="req-a", notify=True, tab_id="ta1")
    await _seed_run(store, run_id="a2", thread_id="th-main", request_id="req-a", notify=True, tab_id="ta2")
    await _seed_run(store, run_id="b1", thread_id="th-other", request_id="req-b", notify=True, tab_id="tb1")
    await _seed_run(store, run_id="b2", thread_id="th-other", request_id="req-b", notify=True, tab_id="tb2")

    assert await store.finish_run("a1", aggregate_status="COMPLETED")
    assert await store.finish_run("b1", aggregate_status="COMPLETED")
    assert await store.finish_run("b2", aggregate_status="COMPLETED")
    assert await store.finish_run("a2", aggregate_status="COMPLETED")

    by_run = {r["run_id"]: r["is_last"] for r in await _outbox_rows(store)}
    assert by_run == {"a1": 0, "b1": 0, "b2": 1, "a2": 1}


@pytest.mark.asyncio
async def test_s3_acc7_store_wrappers_publish_jobs_under_1s_and_kick_after_commit(store: JobStore) -> None:
    await _seed_request(store, "th-main", "req-pub")
    await _seed_run(store, run_id="r-pub", request_id="req-pub", notify=True, tab_id="tp", state=run_table.QUEUED)

    kicks: list[str] = []
    unregister = run_table.register_outbox_kick(kicks.append)
    sub = thread_events.subscribe()
    try:
        t0 = time.monotonic()
        assert await store.transition_run(run_id="r-pub", to=run_table.RUNNING) is True
        ev_run = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_run.thread_id, ev_run.topic) == ("th-main", "jobs")
        assert time.monotonic() - t0 < 1.0
        assert kicks == []

        offer = {"failed": [{"step_id": "s1", "sample_key": "B"}], "skipped_steps": [], "options": ["retry_failed"]}
        assert await store.enter_decision("r-pub", offer) is True
        ev_dec = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_dec.thread_id, ev_dec.topic) == ("th-main", "jobs")
        assert kicks == ["th-main"]

        kicks.clear()
        out = await store.decide_run("r-pub", "retry_failed", expect_pass=1)
        assert out["repeat"] is False
        ev_resume = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_resume.thread_id, ev_resume.topic) == ("th-main", "jobs")
        assert kicks == []

        # Repeating the same decision changes nothing and emits no event.
        again = await store.decide_run("r-pub", "retry_failed", expect_pass=1)
        assert again["repeat"] is True

        # Rolled-back failure must not publish or kick.
        with pytest.raises(run_table.IllegalRunTransition):
            await store.transition_run(run_id="r-pub", to=run_table.QUEUED)
        assert kicks == []

        t1 = time.monotonic()
        assert await store.finish_run("r-pub", aggregate_status="COMPLETED") is True
        ev_fin = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_fin.thread_id, ev_fin.topic) == ("th-main", "jobs")
        assert time.monotonic() - t1 < 1.0
        assert kicks == ["th-main"]

        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(anext(sub), timeout=0.05)
    finally:
        unregister()
        await sub.aclose()


@pytest.mark.asyncio
async def test_s3_e3_deterministic_notice_id_and_ruling1_decision_rounds(store: JobStore) -> None:
    await _seed_request(store, "th-main", "req-dec")
    await _seed_run(store, run_id="r-dec", request_id="req-dec", notify=True, tab_id="td")

    offer1 = {"failed": [{"step_id": "s1", "sample_key": "A"}], "skipped_steps": [], "options": ["retry_failed"]}
    offer2 = {"failed": [{"step_id": "s1", "sample_key": "B"}], "skipped_steps": [], "options": ["retry_failed"]}

    assert await store.enter_decision("r-dec", offer1) is True
    await store.decide_run("r-dec", "retry_failed", expect_pass=1)
    assert await store.enter_decision("r-dec", offer2) is True

    # Attempt does not increment on decide, yet both decision rounds produce distinct notices.
    row = await store.get_run(run_id="r-dec")
    assert row is not None and row["attempt"] == 1
    notices = [r for r in await _outbox_rows(store, "th-main") if r["event"] == "needs_decision"]
    assert len(notices) == 2
    assert len({r["notice_id"] for r in notices}) == 2

    # N3 revert after another decide also emits a distinct notice rather than colliding with pass 1.
    await store.decide_run("r-dec", "retry_failed", expect_pass=2)
    assert await store.enter_decision("r-dec", {}, revert=True) is True
    notices_after = [r for r in await _outbox_rows(store, "th-main") if r["event"] == "needs_decision"]
    assert len(notices_after) == 3

    # Replay dedup (E-3): deterministic notice_id skips duplicate insertion without error.
    async with store.transaction() as tx:
        assert not await wake_outbox.enqueue(
            tx,
            notice_id=notices_after[0]["notice_id"],
            thread_id="th-main",
            event="needs_decision",
            request_id="req-dec",
            run_id="r-dec",
        )


@pytest.mark.asyncio
async def test_s3_e5_is_last_query_uses_request_state_index(store: JobStore) -> None:
    await _seed_request(store, "th-main", "req-idx")
    await _seed_run(store, run_id="r-idx", request_id="req-idx", notify=True, tab_id="ti")
    assert await store.finish_run("r-idx", aggregate_status="COMPLETED") is True
    rows = await _outbox_rows(store, "th-main")
    assert len(rows) == 1 and rows[0]["is_last"] == 1

    async with store.read() as conn, conn.execute(
        "EXPLAIN QUERY PLAN "
        "SELECT NOT EXISTS ("
        "SELECT 1 FROM runs WHERE request_id = ? AND run_id <> ? "
        "AND state IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED')"
        ")",
        ("req-idx", "r-idx"),
    ) as cur:
        details = " ".join(str(r[3]) for r in await cur.fetchall())
    assert "idx_runs_request_state" in details
    assert "SCAN runs" not in details


@pytest.mark.asyncio
async def test_s3_ruling2_mark_notify_and_backfill_when_already_terminal(
    store: JobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_request(store, "th-main", "req-arm")
    await _seed_run(store, run_id="r-arm", request_id="req-arm", notify=False, tab_id="ta")
    before = await store.get_run(run_id="r-arm")
    assert before is not None
    assert (before["kind"], before["notify"], before["attempt"]) == ("workflow", 0, 1)

    # Already completed while notify=0 -> no outbox row yet.
    assert await store.finish_run("r-arm", aggregate_status="COMPLETED") is True
    assert await _outbox_rows(store, "th-main") == []

    kicks: list[str] = []
    unregister = run_table.register_outbox_kick(kicks.append)
    try:
        armed = await run_wake.arm(
            None,
            job_id="grp-r-arm",
            thread_id="th-main",
            config=None,
            report=None,
            get_store=lambda: store,
        )
        assert armed is True
    finally:
        unregister()

    after = await store.get_run(run_id="r-arm")
    assert after is not None and after["notify"] == 1
    outbox = await _outbox_rows(store, "th-main")
    assert len(outbox) == 1
    assert outbox[0]["event"] == "final"
    assert outbox[0]["is_last"] == 1
    facts = json.loads(outbox[0]["facts_json"])
    assert (facts["kind"], facts["state"], facts["job_group_id"], facts["attempt"]) == (
        "workflow", "COMPLETED", "grp-r-arm", 1,
    )
    assert kicks == ["th-main"]


@pytest.mark.asyncio
async def test_s3_ruling2_d200_shutdown_and_crash_notify_all_request_runs(
    store: JobStore, tmp_path: Path,
) -> None:
    from topdown_agent.runtime import supervision

    await _seed_request(store, "th-main", "req-fg")
    pid, ctime = supervision.self_owner()
    await _seed_run(
        store,
        run_id="r-shut",
        request_id="req-fg",
        notify=False,
        tab_id="t-shut",
        owner_pid=pid,
        owner_ctime=ctime,
    )
    await _seed_run(
        store,
        run_id="r-noreq",
        request_id=None,
        notify=False,
        tab_id="t-noreq",
        owner_pid=pid,
        owner_ctime=ctime,
    )
    await _seed_run(
        store,
        run_id="r-crash",
        request_id="req-fg",
        notify=False,
        tab_id="t-crash",
        owner_pid=2**22 + 9999,
        owner_ctime=1.0,
    )

    jm = JobManager(service=_FakeSvc(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    kicks: list[str] = []
    unregister = run_table.register_outbox_kick(kicks.append)
    sub = thread_events.subscribe()
    try:
        moved = await jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
        assert set(moved) == {"r-shut", "r-noreq"}
        ev_shut = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_shut.thread_id, ev_shut.topic) == ("th-main", "jobs")
        assert kicks == ["th-main"]

        kicks.clear()
        settled = await jm.recover_tab_runs()
        assert settled == ["r-crash"]
        ev_crash = await asyncio.wait_for(anext(sub), timeout=1.0)
        assert (ev_crash.thread_id, ev_crash.topic) == ("th-main", "jobs")
        assert kicks == ["th-main"]
    finally:
        unregister()
        await sub.aclose()

    rows = await _outbox_rows(store, "th-main")
    by_run = {r["run_id"]: r for r in rows}
    assert set(by_run) == {"r-shut", "r-crash"}
    assert all(r["event"] == "interrupted" for r in rows)
    assert json.loads(by_run["r-shut"]["facts_json"])["error_code"] == "BACKEND_SHUTDOWN"
    assert json.loads(by_run["r-crash"]["facts_json"])["error_code"] == "BACKEND_CRASH"


@pytest.mark.asyncio
async def test_s3_cancel_request_jobs_transitions_and_returns_count(store: JobStore) -> None:
    await _seed_request(store, "th-main", "req-c", state="waiting_background")
    await _seed_request(store, "th-main", "req-other", state="done")
    await _seed_run(store, run_id="c-q", request_id="req-c", notify=True, tab_id="t1", state=run_table.QUEUED)
    await _seed_run(store, run_id="c-r", request_id="req-c", notify=True, tab_id="t2", state=run_table.RUNNING)
    await _seed_run(store, run_id="c-d", request_id="req-c", notify=True, tab_id="t3", state=run_table.RUNNING)
    await store.enter_decision("c-d", {"failed": [], "skipped_steps": [], "options": ["retry_failed"]})
    await _seed_run(store, run_id="c-i", request_id="req-c", notify=True, tab_id="t4", state=run_table.RUNNING)
    await store.transition_run(run_id="c-i", to=run_table.INTERRUPTED, error_code=run_table.BACKEND_SHUTDOWN)
    await _seed_run(
        store, run_id="c-cr", request_id="req-c", notify=True, tab_id="t5", state=run_table.CANCEL_REQUESTED,
    )
    await _seed_run(store, run_id="c-done", request_id="req-c", notify=True, tab_id="t6", state=run_table.COMPLETED)
    await _seed_run(store, run_id="o-r", request_id="req-other", notify=True, tab_id="t7", state=run_table.RUNNING)

    with pytest.raises(ValueError):
        async with store.transaction() as tx:
            await run_table.cancel_request_jobs(tx, "req-c", cast(Any, "bogus"))

    async with store.transaction() as tx:
        moved = await run_table.cancel_request_jobs(tx, "req-c", "goal_end")
    assert moved == 4

    states = {rid: (await store.get_run(run_id=rid))["state"] for rid in (
        "c-q", "c-r", "c-d", "c-i", "c-cr", "c-done", "o-r",
    )}
    assert states == {
        "c-q": "CANCEL_REQUESTED",
        "c-r": "CANCEL_REQUESTED",
        "c-d": "CANCELLED",
        "c-i": "CANCELLED",
        "c-cr": "CANCEL_REQUESTED",
        "c-done": "COMPLETED",
        "o-r": "RUNNING",
    }
    assert (await store.get_run(run_id="c-d"))["cancel_reason"] == "goal_end"
    assert (await store.get_run(run_id="c-q"))["cancel_reason"] == "goal_end"
    finals = [r for r in await _outbox_rows(store, "th-main") if r["event"] == "final" and r["request_id"] == "req-c"]
    assert {r["run_id"] for r in finals} == {"c-d", "c-i", "c-done"}
    cancelled_finals = {
        r["run_id"] for r in finals if json.loads(r["facts_json"])["state"] == "CANCELLED"
    }
    assert cancelled_finals == {"c-d", "c-i"}


@pytest.mark.asyncio
async def test_s3_ruling5_batch_each_run_notice_and_last_has_sibling_jobs(
    store: JobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_request(store, "th-main", "req-batch")
    for rid, tab in (("b-1", "tab-a"), ("b-2", "tab-b"), ("b-3", "tab-c")):
        await _seed_run(
            store,
            run_id=rid,
            request_id="req-batch",
            notify=False,
            tab_id=tab,
            metadata={"batch_id": "batch-1", "name": f"workflow {tab}"},
        )

    armed = await run_wake.arm(
        None,
        job_id="batch_batch-1",
        thread_id="th-main",
        config=None,
        report=None,
        batch=[
            {"tab_id": "tab-a", "job_group_id": "grp-b-1"},
            {"tab_id": "tab-b", "job_group_id": "grp-b-2"},
            {"tab_id": "tab-c", "job_group_id": "grp-b-3"},
        ],
        get_store=lambda: store,
    )
    assert armed is True

    assert await store.finish_run("b-1", aggregate_status="COMPLETED") is True
    assert await store.finish_run("b-2", aggregate_status="FAILED", reason="boom") is True
    assert await store.finish_run("b-3", aggregate_status="COMPLETED") is True

    rows = await _outbox_rows(store, "th-main")
    assert len(rows) == 3
    assert [r["is_last"] for r in rows] == [0, 0, 1]
    facts_first = json.loads(rows[0]["facts_json"])
    facts_second = json.loads(rows[1]["facts_json"])
    facts_last = json.loads(rows[2]["facts_json"])
    assert "sibling_jobs" not in facts_first
    assert "sibling_jobs" not in facts_second
    siblings = facts_last["sibling_jobs"]
    assert [(s["run_id"], s["tab_id"], s["state"]) for s in siblings] == [
        ("b-1", "tab-a", "COMPLETED"),
        ("b-2", "tab-b", "FAILED"),
        ("b-3", "tab-c", "COMPLETED"),
    ]


@pytest.mark.asyncio
async def test_s3_goal_next_runs_pending_and_run_workflow_detached_cleanup(store: JobStore) -> None:
    text = goal_ledger._NEXT_RUNS_PENDING.lower()
    assert "interrupted" in text
    assert "resubmit" in text or "decide" in text
    assert "DETACHED" not in run_workflow_tool._FAILED

    class _DummyAdapter:
        def __init__(self, s: JobStore) -> None:
            self._jm = type("JM", (), {"_store": s})()

        async def cancel(self, _id: str) -> bool:
            return False

    tools = {t.name: t for t in run_workflow_tool.build_run_workflow_tools(_DummyAdapter(store))}
    res = json.loads(await tools["run_workflow"].ainvoke(
        {"action": "cancel", "target": "job_group", "id": "grp-missing"},
        {"configurable": {"thread_id": "th-main"}},
    ))
    assert res["error_code"] == "JOB_NOT_CANCELLABLE"
    assert "DETACHED" not in res["message"]


# ── L3-S3 Step 2: Delivery loop, routing, crash dedup, backoff, deletion & restart ──


class _DeliveryFakeClient:
    """In-memory LangGraph SDK stub tracking runs, state updates, and errors."""

    def __init__(self) -> None:
        self.created: list[dict] = []
        self.updates: list[dict] = []
        self.messages: list[dict] = []
        self.runs_on_thread: list[dict] = []
        self.create_error: Exception | None = None
        self.metadata: dict = {"assistant_id": "agent", "ui_lang": "en"}
        parent = self

        class _Runs:
            async def list(self, thread_id: str, limit: int = 20) -> list[dict]:
                return list(parent.runs_on_thread)[:limit]

            async def create(self, thread_id: str, assistant_id: str, **kw) -> dict:
                if parent.create_error is not None:
                    raise parent.create_error
                parent.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                msgs = (kw.get("input") or {}).get("messages") or []
                parent.messages.extend(msgs)
                return {"run_id": f"lg-run-{len(parent.created)}", "status": "success"}

        class _Threads:
            async def get(self, thread_id: str) -> dict:
                return {"thread_id": thread_id, "metadata": dict(parent.metadata)}

            async def get_state(self, thread_id: str) -> dict:
                return {"values": {"messages": list(parent.messages)}, "tasks": []}

            async def update_state(self, thread_id: str, values: dict) -> None:
                parent.updates.append({"thread_id": thread_id, **values})
                parent.messages.extend(values.get("messages") or [])

            async def delete(self, thread_id: str) -> None:
                return None

        self.runs = _Runs()
        self.threads = _Threads()


async def _seed_delivery_run(
    store, thread_id: str, request_id: str, run_id: str, *, state: str = "COMPLETED", attempt: int = 1,
) -> None:
    now = "2026-11-21T00:00:00Z"
    async with store.database.write() as tx:
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request "
            "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
            "VALUES (?, ?, 'waiting_background', 'user', ?, ?, ?)",
            (request_id, thread_id, f"u-{request_id}", now, now),
        )
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, panel, "
            "state, attempt, notify, submitted_at) "
            "VALUES (?, 'workflow', ?, ?, ?, 'bottom-up', ?, ?, 1, ?)",
            (run_id, thread_id, request_id, f"grp-{run_id}", state, attempt, now),
        )


async def test_acc1_and_e1_crash_before_mark_delivered_deduplicates_across_20_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake, wake_delivery
    from topdown_agent.runtime import thread_events

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        tid = "t-e1"
        await _seed_delivery_run(store, tid, "req-e1", "run-e1")
        nid = "run-e1-a1-final"
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx,
                notice_id=nid,
                thread_id=tid,
                request_id="req-e1",
                run_id="run-e1",
                event="final",
                facts_json=json.dumps({
                    "event": "final", "request_id": "req-e1", "job_id": "grp-run-e1",
                    "job_kind": "workflow", "status": "COMPLETED", "attempt": 1, "is_last": True,
                }),
            )
        client = _DeliveryFakeClient()
        # E-1: place the already-opened wake run as the 20th entry in runs.list(limit=20).
        client.runs_on_thread = [
            {"run_id": f"other-{i}", "status": "success", "kwargs": {"input": {"messages": []}}}
            for i in range(19)
        ] + [{
            "run_id": "already-opened",
            "status": "success",
            "kwargs": {"input": {"messages": [{"id": f"{wake.NOTICE_ID_PREFIX}{nid}"}]}},
        }]
        events = []
        sub = thread_events.subscribe()
        try:
            await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
            events.append(await asyncio.wait_for(anext(sub), timeout=1.0))
        finally:
            await sub.aclose()
        assert client.created == [] and client.updates == []
        async with (
            store.database.read() as conn,
            conn.execute("SELECT delivered_as, delivered_at FROM wake_outbox WHERE notice_id = ?", (nid,)) as cur,
        ):
            row = await cur.fetchone()
        assert row["delivered_as"] == "run" and row["delivered_at"] is not None
        assert len(events) == 1 and events[0].topic == "wake" and events[0].thread_id == tid
        assert run_wake.pending_for(tid) is False
    finally:
        await store.close()


async def test_acc4_deliver_history_on_attempt_advanced_and_run_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import thread_events

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        tid = "t-c4"
        await _seed_delivery_run(store, tid, "req-c4", "run-adv", state="RUNNING", attempt=2)
        async with store.database.write() as tx:
            await tx.execute("UPDATE agent_request SET state = 'working' WHERE request_id = 'req-c4'")
            await wake_outbox.enqueue(
                tx,
                notice_id="run-adv-a1-interrupted",
                thread_id=tid,
                request_id="req-c4",
                run_id="run-adv",
                event="interrupted",
                facts_json=json.dumps({
                    "event": "interrupted", "request_id": "req-c4", "job_id": "grp-run-adv",
                    "job_kind": "workflow", "status": "INTERRUPTED", "attempt": 1, "is_last": True,
                }),
            )
        client = _DeliveryFakeClient()
        sub = thread_events.subscribe()
        try:
            await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
            ev1 = await asyncio.wait_for(anext(sub), timeout=1.0)
        finally:
            await sub.aclose()
        assert client.created == [] and len(client.updates) == 1
        assert ev1.topic == "wake" and ev1.thread_id == tid
        async with (
            store.database.read() as conn,
            conn.execute(
                "SELECT delivered_as, delivered_at FROM wake_outbox WHERE notice_id = ?",
                ("run-adv-a1-interrupted",),
            ) as cur,
        ):
            row = await cur.fetchone()
        assert row["delivered_as"] == "history" and row["delivered_at"] is not None

        # Next: normal final completion routes to runs.create(multitask_strategy='reject').
        async with store.database.write() as tx:
            await tx.execute(
                "UPDATE agent_request SET state = 'done', ended_at = created_at WHERE request_id = 'req-c4'",
            )
        await _seed_delivery_run(store, tid, "req-c4-2", "run-ok", state="COMPLETED", attempt=1)
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx,
                notice_id="run-ok-a1-final",
                thread_id=tid,
                request_id="req-c4-2",
                run_id="run-ok",
                event="final",
                facts_json=json.dumps({
                    "event": "final", "request_id": "req-c4-2", "job_id": "grp-run-ok",
                    "job_kind": "workflow", "status": "COMPLETED", "attempt": 1, "is_last": True,
                }),
            )
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.created) == 1
        assert client.created[0]["multitask_strategy"] == "reject"
    finally:
        await store.close()


async def test_acc4_priority_order_delivers_job_events_before_goal_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        tid = "t-prio"
        await _seed_delivery_run(store, tid, "req-p", "run-p", state="COMPLETED", attempt=1)
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx,
                notice_id="goal-first-enqueued",
                thread_id=tid,
                request_id="req-p",
                event="goal_continue",
                facts_json=json.dumps({
                    "event": "goal_continue", "request_id": "req-p", "is_last": True,
                }),
            )
            await wake_outbox.enqueue(
                tx,
                notice_id="job-second-enqueued",
                thread_id=tid,
                request_id="req-p",
                run_id="run-p",
                event="final",
                facts_json=json.dumps({
                    "event": "final", "request_id": "req-p", "job_id": "grp-run-p",
                    "job_kind": "workflow", "status": "COMPLETED", "attempt": 1, "is_last": True,
                }),
            )
        client = _DeliveryFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.created) == 1
        assert client.created[0]["input"]["messages"][0]["id"] == "do-not-render-run-wake-job-second-enqueued"
    finally:
        await store.close()


async def _assert_deleting_thread_skipped(store, client) -> None:
    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import deletion_gate

    deletion_gate.mark("t-del")
    try:
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert [c["thread_id"] for c in client.created] == ["t-keep"]
        async with (
            store.database.read() as conn,
            conn.execute("SELECT attempts, delivered_at FROM wake_outbox WHERE notice_id = 'del-n'") as cur,
        ):
            row = await cur.fetchone()
        assert row["attempts"] == 0 and row["delivered_at"] is None
    finally:
        deletion_gate.unmark("t-del")


async def test_acc5_and_e4_deleting_thread_skipped_until_cleared_or_session_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.runtime._session_seed import seed_session
    from tests.runtime._session_seed import write as seed_write
    from topdown_agent.runtime import deletion_gate, session_delete

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    gone_tid = "t-wake-outbox-gone"
    try:
        await _seed_delivery_run(store, "t-del", "req-del", "run-del")
        await _seed_delivery_run(store, "t-keep", "req-keep", "run-keep")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="del-n", thread_id="t-del", request_id="req-del", run_id="run-del", event="final",
                facts_json=json.dumps({"event": "final", "request_id": "req-del", "job_id": "grp-run-del",
                                       "job_kind": "workflow", "status": "COMPLETED", "is_last": True}),
            )
            await wake_outbox.enqueue(
                tx, notice_id="keep-n", thread_id="t-keep", request_id="req-keep", run_id="run-keep", event="final",
                facts_json=json.dumps({"event": "final", "request_id": "req-keep", "job_id": "grp-run-keep",
                                       "job_kind": "workflow", "status": "COMPLETED", "is_last": True}),
            )
        client = _DeliveryFakeClient()
        await _assert_deleting_thread_skipped(store, client)

        # Acc 5: deleting a session removes its wake_outbox rows and leaves no run_wake dir.
        raw = seed_write(tmp_path / "raw" / "s.mzML", b"raw")
        seed_session(
            Path(store._db_path), gone_tid, tmp_path / "files",
            uploads=tmp_path / "up", raw=raw, tag="g", with_sweep=False,
        )
        await session_delete.delete(session_delete.Services(store, client=client, sleep=lambda _: None), gone_tid)
        async with store.database.read() as conn:
            assert not await wake_outbox.has_undelivered(conn, gone_tid)
            async with conn.execute("SELECT COUNT(*) FROM wake_outbox WHERE thread_id = ?", (gone_tid,)) as cur:
                assert (await cur.fetchone())[0] == 0
        assert run_wake.pending_for(gone_tid) is False
        assert not (Path(store._db_path).parent / "run_wake").exists()
    finally:
        deletion_gate._deleted.discard(gone_tid)
        await store.close()


async def test_acc6_retry_increments_attempts_and_advances_next_try_monotonically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "BASE_BACKOFF_SECONDS", 2)
    monkeypatch.setattr(wake_delivery, "MAX_BACKOFF_SECONDS", 60)
    store = await make_job_store(tmp_path)
    try:
        tid = "t-retry"
        await _seed_delivery_run(store, tid, "req-r", "run-r")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="retry-n", thread_id=tid, request_id="req-r", run_id="run-r", event="final",
                facts_json=json.dumps({"event": "final", "request_id": "req-r", "job_id": "grp-run-r",
                                       "job_kind": "workflow", "status": "COMPLETED", "is_last": True}),
            )
        client = _DeliveryFakeClient()
        client.create_error = RuntimeError("transient outage")

        sel = "SELECT attempts, next_try_at, delivered_at FROM wake_outbox WHERE notice_id = 'retry-n'"
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        async with store.database.read() as conn, conn.execute(sel) as cur:
            r1 = await cur.fetchone()
        assert r1["attempts"] == 1 and r1["next_try_at"] is not None and r1["delivered_at"] is None

        # Not due yet: calling deliver_pending immediately must not retry before next_try_at.
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        async with (
            store.database.read() as conn,
            conn.execute("SELECT attempts FROM wake_outbox WHERE notice_id = 'retry-n'") as cur,
        ):
            assert (await cur.fetchone())["attempts"] == 1

        # Make due and fail a second time -> attempts=2, next_try_at advances strictly monotonically.
        due_sql = "UPDATE wake_outbox SET next_try_at = '2000-01-01T00:00:00+00:00' WHERE notice_id = 'retry-n'"
        async with store.database.write() as tx:
            await tx.execute(due_sql)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        async with store.database.read() as conn, conn.execute(sel) as cur:
            r2 = await cur.fetchone()
        assert r2["attempts"] == 2 and r2["next_try_at"] > r1["next_try_at"] and r2["delivered_at"] is None

        # Once recovered and due, delivery succeeds.
        client.create_error = None
        async with store.database.write() as tx:
            await tx.execute(due_sql)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.created) == 1
        assert run_wake.pending_for(tid) is False
    finally:
        await store.close()


async def test_cross_restart_recovery_for_runs_and_autosearch_without_obligation_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    client = _DeliveryFakeClient()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    store = await make_job_store(tmp_path)
    try:
        # Part A: workflow run finishes while backend is down -> resume recovers via wake_outbox.
        await _seed_delivery_run(store, "t-rst-run", "req-rst", "run-rst", state="RUNNING", attempt=1)
        await run_wake.shutdown()
        await store.finish_run(run_id="run-rst", aggregate_status="COMPLETED")
        assert run_wake.pending_for("t-rst-run") is True

        # Part B: AutoSearch dead/stopped during downtime recovers at resume() alongside runs,
        # while a live detached runner stays RUNNING across resume() and delivers via outbox on completion.
        from topdown_agent.runtime.experimentalist import agent_bridge as bridge
        from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

        exp = ExperimentalistStore(store)
        out_dir = tmp_path / "autosearch_out"
        live_dir = tmp_path / "autosearch_live"
        for d, tid in ((out_dir, "t-rst-as"), (live_dir, "t-rst-as-live")):
            d.mkdir(parents=True, exist_ok=True)
            (d / "results.json").write_text(json.dumps({"stop_reason": "baseline_failed"}), encoding="utf-8")
            await seed_thread(store, tid, tmp_path)
        await exp.insert_run(
            "as-rst", "{}", state="RUNNING", thread_id="t-rst-as", outputs_dir=str(out_dir), wake={"notify": 1},
        )
        await exp.insert_run(
            "as-live", "{}", state="RUNNING", thread_id="t-rst-as-live", outputs_dir=str(live_dir), wake={"notify": 1},
        )
        pid_states = {"autosearch_out": "dead", "autosearch_live": "alive"}
        monkeypatch.setattr(bridge, "_runner_pid_state", lambda d: pid_states.get(Path(d).name, "absent"))
        resumed = await run_wake.resume(lambda: store, client=client)
        assert resumed >= 2
        assert (await store.get_run(run_id="as-live"))["state"] == run_table.RUNNING
        deadline = time.monotonic() + 5.0
        while (run_wake.pending_for("t-rst-run") or run_wake.pending_for("t-rst-as")) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not run_wake.pending_for("t-rst-run") and not run_wake.pending_for("t-rst-as")
        delivered_threads = {c["thread_id"] for c in client.created}
        assert {"t-rst-run", "t-rst-as"} <= delivered_threads

        pid_states["autosearch_live"] = "dead"
        await exp.update_run_state("as-live", "ABORTED", finished_at=True, expected_state="RUNNING")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (
            "t-rst-as-live" not in {c["thread_id"] for c in client.created} or run_wake.pending_for("t-rst-as-live")
        ):
            await asyncio.sleep(0.02)
        assert "t-rst-as-live" in {c["thread_id"] for c in client.created}
        assert not (Path(store._db_path).parent / "run_wake").exists()
    finally:
        await run_wake.shutdown()
        await store.close()


async def test_deleted_obligation_symbols_and_sync_pending_for_and_run_workflow_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from topdown_agent.agent import wake_delivery
    from topdown_agent.runtime import session_data, session_delete

    for sym in ("_dir", "_path", "_write", "_remove", "_load_all", "_workers",
                "POLL_SECONDS", "_TERMINAL", "_FAILED", "_spawn", "_keep", "deliver", "drop_thread"):
        assert not hasattr(run_wake, sym), f"obsolete symbol {sym} still on run_wake"
    assert inspect.iscoroutinefunction(run_wake.pending_for) is False
    assert all(fs.name != "run_wake" for fs in session_data.FILE_STORES)
    assert "agent/run_wake.py" not in session_data.STATE_DIR_USERS
    assert "remove_run_wake" not in session_delete.REMOVERS
    assert callable(wake_delivery.start)
    assert not hasattr(wake_delivery, "_load_all")


async def test_run_workflow_background_arm_delivers_batch_via_outbox_without_report_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect

    from tests.helpers.state import seed_thread
    from topdown_agent.agent import wake_delivery
    from topdown_agent.agent.tools import run_workflow as rw
    from topdown_agent.runtime.models import NodeFact

    src = inspect.getsource(rw)
    assert "report=_report" not in src
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-rw", tmp_path)
        await _seed_delivery_run(store, "t-rw", "req-rw", "run-b1", state="RUNNING", attempt=1)
        await _seed_delivery_run(store, "t-rw", "req-rw", "run-b2", state="RUNNING", attempt=1)
        await store.ensure_lineage_root("rt-rw", str(tmp_path / "a.raw"), thread_id="t-rw")
        await store.insert_node(NodeFact(
            node_id="n-rw", root_id="rt-rw", parent_node_id=None, job_group_id="grp-run-b2",
            tool="toppic", status="COMPLETED", output_files=[],
        ))
        await store.finish_run(run_id="run-b1", aggregate_status="COMPLETED")
        await store.finish_run(run_id="run-b2", aggregate_status="COMPLETED")
        client = _DeliveryFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.updates) == 1 and len(client.created) == 1
        assert client.updates[0]["messages"][0]["additional_kwargs"]["system_event"]["is_last"] is False
        assert client.created[0]["input"]["messages"][0]["additional_kwargs"]["system_event"]["is_last"] is True
    finally:
        await run_wake.shutdown()
        await store.close()


async def test_pending_for_closes_readonly_sqlite_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pending_for closes its read-only SQLite connection rather than leaking an open handle."""
    import sqlite3

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    closed: list[bool] = []
    real_connect = sqlite3.connect

    class _ConnProxy:
        def __init__(self, inner: sqlite3.Connection) -> None:
            self._inner = inner

        def __enter__(self) -> _ConnProxy:
            self._inner.__enter__()
            return self

        def __exit__(self, *args: Any) -> Any:
            return self._inner.__exit__(*args)

        def execute(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.execute(*args, **kwargs)

        def close(self) -> None:
            closed.append(True)
            self._inner.close()

    seen_uris: list[str] = []
    uri_paths: list[Path] = []
    real_uri_path = run_wake.sqlite_uri_path

    def _connect(target: str, *args: Any, **kwargs: Any) -> _ConnProxy:
        seen_uris.append(target)
        return _ConnProxy(real_connect(target, *args, **kwargs))

    def _spy_uri_path(p: Path) -> Path:
        uri_paths.append(p)
        return real_uri_path(p)

    try:
        monkeypatch.setattr(run_wake.sqlite3, "connect", _connect)
        monkeypatch.setattr(run_wake, "sqlite_uri_path", _spy_uri_path)
        assert run_wake.pending_for("t-close") is False
        assert closed == [True]
        assert len(uri_paths) == 1 and seen_uris and "%3F" not in seen_uris[0]
    finally:
        await run_wake.shutdown()
        await store.close()
