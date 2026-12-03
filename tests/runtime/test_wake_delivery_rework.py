"""Regression tests for L3-S3 double-review rework (D-265)."""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import run_wake, wake_delivery
from topdown_agent.runtime.models import NodeFact


class _ThreadFakeClient:
    """Minimal LangGraph client supporting per-thread message capture and optional blocking."""

    def __init__(self, *, block_threads: dict[str, asyncio.Event] | None = None) -> None:
        self.created: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.block_threads = block_threads or {}
        self.entered: set[str] = set()
        parent = self

        class _Runs:
            async def list(self, _thread_id: str, limit: int = 20) -> list[dict[str, Any]]:
                del limit
                return []

            async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
                parent.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
                msgs = (kw.get("input") or {}).get("messages") or []
                parent.messages.setdefault(thread_id, []).extend(msgs)
                return {"run_id": f"lg-{len(parent.created)}", "status": "success"}

        class _Threads:
            async def get(self, thread_id: str) -> dict[str, Any]:
                return {"thread_id": thread_id, "metadata": {}}

            async def get_state(self, thread_id: str) -> dict[str, Any]:
                parent.entered.add(thread_id)
                gate = parent.block_threads.get(thread_id)
                if gate is not None:
                    await gate.wait()
                return {"values": {"messages": list(parent.messages.get(thread_id, []))}, "tasks": []}

            async def update_state(self, thread_id: str, values: dict[str, Any]) -> None:
                parent.updates.append({"thread_id": thread_id, **values})
                parent.messages.setdefault(thread_id, []).extend(values.get("messages") or [])

        self.runs = _Runs()
        self.threads = _Threads()


async def _seed_run(
    store: Any, thread_id: str, req_id: str, run_id: str, *, state: str = "COMPLETED", notify: int = 1,
) -> None:
    now = "2026-11-21T00:00:00Z"
    async with store.database.write() as tx:
        await tx.execute("INSERT OR IGNORE INTO threads (thread_id) VALUES (?)", (thread_id,))
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request "
            "(request_id, thread_id, state, opened_by, user_message_id, created_at, updated_at) "
            "VALUES (?, ?, 'waiting_background', 'user', ?, ?, ?)",
            (req_id, thread_id, f"u-{req_id}", now, now),
        )
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, panel, "
            "state, attempt, notify, submitted_at) "
            "VALUES (?, 'workflow', ?, ?, ?, 'bottom-up', ?, 1, ?, ?)",
            (run_id, thread_id, req_id, f"grp-{run_id}", state, notify, now),
        )


@pytest.mark.asyncio
async def test_rework_p0_pending_node_does_not_hang_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-pend", tmp_path)
        await _seed_run(store, "t-pend", "req-pend", "run-pend", state="RUNNING", notify=1)
        await store.ensure_lineage_root("rt-pend", "/a.raw", thread_id="t-pend")
        await store.insert_node(NodeFact(
            node_id="nd-pend", root_id="rt-pend", parent_node_id=None,
            job_group_id="grp-run-pend", tool="topfd", status="PENDING",
        ))
        await store.finish_run(run_id="run-pend", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        res = await asyncio.wait_for(
            wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store),
            timeout=3.0,
        )
        assert res.get("run") == 1
        assert [c["thread_id"] for c in client.created] == ["t-pend"]
        assert not run_wake.pending_for("t-pend")
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_draft_child_does_not_hang_delivery_and_keeps_completed_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-draft", tmp_path)
        await _seed_run(store, "t-draft", "req-draft", "run-draft", state="RUNNING", notify=1)
        await store.ensure_lineage_root("rt-draft", "/a.raw", thread_id="t-draft")
        await store.insert_node(NodeFact(
            node_id="nd-done", root_id="rt-draft", parent_node_id=None,
            job_group_id="grp-run-draft", tool="topfd", status="COMPLETED",
        ))
        await store.insert_draft_node(NodeFact(
            node_id="nd-draft", root_id="rt-draft", parent_node_id="nd-done",
            job_group_id="grp-run-draft", tool="toppic", status="DRAFT",
        ))
        await store.finish_run(run_id="run-draft", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        res = await asyncio.wait_for(
            wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store),
            timeout=3.0,
        )
        assert res.get("run") == 1
        msg = client.created[0]["input"]["messages"][0]
        body = json.loads(msg["content"].split("\n", 1)[1])
        assert body["status"] == "COMPLETED"
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_running_node_on_one_thread_does_not_block_other_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        for tid in ("t-stuck", "t-other"):
            await seed_thread(store, tid, tmp_path)
        await _seed_run(store, "t-stuck", "req-s", "run-s", state="RUNNING", notify=1)
        await _seed_run(store, "t-other", "req-o", "run-o", state="RUNNING", notify=1)
        await store.ensure_lineage_root("rt-s", "/s.raw", thread_id="t-stuck")
        await store.ensure_lineage_root("rt-o", "/o.raw", thread_id="t-other")
        await store.insert_node(NodeFact(
            node_id="nd-s", root_id="rt-s", parent_node_id=None,
            job_group_id="grp-run-s", tool="topfd", status="RUNNING",
        ))
        await store.insert_node(NodeFact(
            node_id="nd-o", root_id="rt-o", parent_node_id=None,
            job_group_id="grp-run-o", tool="topfd", status="COMPLETED",
        ))
        await store.finish_run(run_id="run-s", aggregate_status="COMPLETED")
        await store.finish_run(run_id="run-o", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        await asyncio.wait_for(
            wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store),
            timeout=3.0,
        )
        assert {"t-stuck", "t-other"} == {c["thread_id"] for c in client.created}
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_scheduler_stalled_thread_does_not_block_other_thread_within_5s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    gate = asyncio.Event()
    client = _ThreadFakeClient(block_threads={"t-stuck": gate})
    try:
        for tid in ("t-stuck", "t-other"):
            await seed_thread(store, tid, tmp_path)
        await _seed_run(store, "t-stuck", "req-s", "run-s", state="RUNNING", notify=1)
        await _seed_run(store, "t-other", "req-o", "run-o", state="RUNNING", notify=1)
        monkeypatch.setattr(run_wake, "_client", lambda: client)
        wake_delivery.start(lambda: store, client=client)

        await store.finish_run(run_id="run-s", aggregate_status="COMPLETED")
        for _ in range(100):
            if "t-stuck" in client.entered:
                break
            await asyncio.sleep(0.01)
        assert "t-stuck" in client.entered

        t0 = time.monotonic()
        await store.finish_run(run_id="run-o", aggregate_status="COMPLETED")
        for _ in range(400):
            if any(c["thread_id"] == "t-other" for c in client.created):
                break
            await asyncio.sleep(0.01)
        assert any(c["thread_id"] == "t-other" for c in client.created)
        assert time.monotonic() - t0 < 5.0
    finally:
        gate.set()
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_enrich_timeout_falls_back_to_db_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-to", tmp_path)
        await _seed_run(store, "t-to", "req-to", "run-to", state="RUNNING", notify=1)
        await store.ensure_lineage_root("rt-to", "/a.raw", thread_id="t-to")
        await store.insert_node(NodeFact(
            node_id="nd-to", root_id="rt-to", parent_node_id=None,
            job_group_id="grp-run-to", tool="topfd", status="COMPLETED",
        ))
        await store.finish_run(run_id="run-to", aggregate_status="COMPLETED")

        async def _slow_envelope(_get_store: Any, _ob: dict[str, Any]) -> dict[str, Any]:
            await asyncio.sleep(5.0)
            return {}

        monkeypatch.setattr(wake_delivery, "ENRICH_TIMEOUT_SECONDS", 0.05)
        monkeypatch.setattr(run_wake, "_envelope_from_store", _slow_envelope)
        client = _ThreadFakeClient()
        res = await asyncio.wait_for(
            wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store),
            timeout=2.0,
        )
        assert res.get("run") == 1
        assert [c["thread_id"] for c in client.created] == ["t-to"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_historic_terminal_sweep_not_rewoken_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    out_dir = tmp_path / "sweep_old"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"stop_reason": "baseline_failed"}), encoding="utf-8")
    (out_dir / "runner.done").touch()
    try:
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO roots (root_id, kind, abs_path, created_at) "
                "VALUES ('r-old', 'workspace', ?, '2026-11-20T00:00:00Z')",
                (str(tmp_path),),
            )
            await tx.execute(
                "INSERT INTO sweep_runs (run_id, config_json, state, created_at, finished_at, thread_id, "
                "outputs_root_id, outputs_rel) VALUES ('sw-old', '{}', 'ABORTED', '2026-11-20T00:00:00Z', "
                "'2026-11-20T01:00:00Z', 't-old', 'r-old', 'sweep_old')",
            )
        client = _ThreadFakeClient()
        client.messages["t-old"] = [
            {"id": "do-not-render-run-wake-sweep_sw-old", "type": "human", "content": "old report"},
        ]
        resumed = await run_wake.resume(lambda: store, client=client)
        await asyncio.sleep(0.1)
        assert resumed == 0
        assert client.created == []
        assert not run_wake.pending_for("t-old")
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p0_resume_attaches_new_active_states_in_background_without_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.repos import wake_outbox
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    exp = ExperimentalistStore(store)
    try:
        runs = (("sw-live", "RUNNING"), ("sw-ap", "AWAITING_APPROVAL"),
                ("sw-fb", "FALLBACK_TAKEN"), ("sw-dead", "RUNNING"))
        for rid, st in runs:
            out = tmp_path / rid
            out.mkdir(exist_ok=True)
            await seed_thread(store, f"t-{rid}", tmp_path)
            await exp.insert_run(
                rid, "{}", state=st, thread_id=f"t-{rid}", outputs_dir=str(out), wake={"notify": 1},
            )
        monkeypatch.setattr(bridge, "_runner_pid_state", lambda d: "dead" if Path(d).name == "sw-dead" else "alive")
        client = _ThreadFakeClient()
        t0 = time.monotonic()
        resumed = await asyncio.wait_for(run_wake.resume(lambda: store, client=client), timeout=1.0)
        assert resumed == 1
        assert time.monotonic() - t0 < 1.0
        assert (await store.get_run(run_id="sw-live"))["state"] == "RUNNING"
        assert (await store.get_run(run_id="sw-ap"))["state"] == "NEEDS_DECISION"
        assert (await store.get_run(run_id="sw-fb"))["state"] == "RUNNING"
        assert (await store.get_run(run_id="sw-dead"))["state"] == "INTERRUPTED"
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="sw-ap-fin", thread_id="t-sw-ap", event="final", request_id=None, run_id=None,
                facts_json=json.dumps({"job_kind": "autosearch", "run_id": "sw-ap", "status": "COMPLETED"}),
            )
        # Active AWAITING_APPROVAL sweep suppresses stale outbox notice cleanly.
        res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res.get("history") == 1
        assert not any(c.get("thread_id") == "t-sw-ap" for c in client.created)
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_shutdown_defers_interrupted_notice_to_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import task_lifecycle

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    client = _ThreadFakeClient()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    try:
        await seed_thread(store, "t-sd", tmp_path)
        await _seed_run(store, "t-sd", "req-sd", "run-sd", state="RUNNING", notify=1)
        wake_delivery.start(lambda: store, client=client)

        task_lifecycle.begin_shutdown()
        await store.transition_run(run_id="run-sd", to="INTERRUPTED", error_code="BACKEND_SHUTDOWN")
        await asyncio.sleep(0.15)
        assert client.created == []
        wake_delivery.ensure_started(lambda: store, client=client)
        assert client.created == []
        await run_wake.shutdown()
        wake_delivery.ensure_started(lambda: store, client=client)
        assert wake_delivery._STATE.loop_task is None
        assert client.created == [] and run_wake.pending_for("t-sd")

        monkeypatch.setattr(task_lifecycle, "_stopping_loop", None)
        assert wake_delivery.ensure_started(lambda: store, client=client) is None
        resumed = await run_wake.resume(lambda: store, client=client)
        assert resumed == 1
        for _ in range(100):
            if client.created:
                break
            await asyncio.sleep(0.01)
        assert [c["thread_id"] for c in client.created] == ["t-sd"]
    finally:
        monkeypatch.setattr(task_lifecycle, "_stopping_loop", None)
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_ensure_started_refuses_shutdown_and_closed_shared_store_not_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import state_db, task_lifecycle

    state_env(monkeypatch, tmp_path)
    store = state_db.get_job_store()
    await wake_delivery.resolve_database(None)
    client = _ThreadFakeClient()
    try:
        wake_delivery.start(None, client=client)
        await asyncio.sleep(0.02)
        await state_db.aclose_stores()
        wake_delivery.kick()
        await asyncio.sleep(0.1)
        assert state_db._database is None
        assert state_db.get_job_store.cache_info().currsize == 0

        await run_wake.shutdown()
        task_lifecycle.begin_shutdown()
        wake_delivery.ensure_started(client=client)
        assert wake_delivery._STATE.loop_task is None
    finally:
        monkeypatch.setattr(task_lifecycle, "_stopping_loop", None)
        await run_wake.shutdown()
        await state_db.aclose_stores()
        del store


@pytest.mark.asyncio
async def test_rework_p1_suspend_thread_waits_for_inflight_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    gate = asyncio.Event()
    entered = asyncio.Event()
    base_client = _ThreadFakeClient(block_threads={"t-e4": gate})
    orig_get_state = base_client.threads.get_state

    async def _signal_get_state(thread_id: str) -> dict[str, Any]:
        entered.set()
        return await orig_get_state(thread_id)

    monkeypatch.setattr(base_client.threads, "get_state", _signal_get_state)
    try:
        await seed_thread(store, "t-e4", tmp_path)
        await _seed_run(store, "t-e4", "req-e4", "run-e4", state="RUNNING", notify=1)
        await store.finish_run(run_id="run-e4", aggregate_status="COMPLETED")

        deliver_task = asyncio.create_task(
            wake_delivery.deliver_pending(store.database, client=base_client, get_store=lambda: store),
        )
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        suspend_task = asyncio.create_task(run_wake.suspend_thread("t-e4"))
        await asyncio.sleep(0.05)
        assert not suspend_task.done()
        gate.set()
        await asyncio.wait_for(asyncio.gather(deliver_task, suspend_task), timeout=2.0)
        assert [c["thread_id"] for c in base_client.created] == ["t-e4"]
    finally:
        gate.set()
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_system_event_has_request_id_job_kind_and_runs_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-se", tmp_path)
        now = "2026-11-21T00:00:00Z"
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request (request_id, thread_id, state, opened_by, user_message_id, "
                "created_at, updated_at) VALUES ('req-1', 't-se', 'waiting_background', 'user', 'u1', ?, ?)",
                (now, now),
            )
            await tx.execute(
                "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, panel, state, "
                "attempt, notify, metadata_json, submitted_at) "
                "VALUES (?, 'workflow', ?, ?, ?, 'bottom-up', 'RUNNING', 1, 1, ?, ?)",
                ("rx", "t-se", "req-1", "grp-rx", json.dumps({"name": "Workflow rx"}), now),
            )
        await store.finish_run(run_id="rx", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        msg = client.created[0]["input"]["messages"][0]
        assert msg["additional_kwargs"]["system_event"] == {
            "v": 1,
            "kind": "run_wake",
            "request_id": "req-1",
            "mode": "continue",
            "job_id": "rx",
            "job_kind": "workflow",
            "event": "final",
            "status": "COMPLETED",
            "name": "Workflow rx",
            "count": 1,
            "is_last": True,
        }
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_superseded_request_wake_routes_report_with_old_request_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import HumanMessage

    from topdown_agent.agent import request_scope

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-sup", tmp_path)
        now1, now2 = "2026-11-21T00:00:00Z", "2026-11-21T00:01:00Z"
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request (request_id, thread_id, state, opened_by, user_message_id, "
                "created_at, updated_at) VALUES ('req-old', 't-sup', 'superseded', 'user', 'u1', ?, ?)",
                (now1, now1),
            )
            await tx.execute(
                "INSERT INTO agent_request (request_id, thread_id, state, opened_by, user_message_id, "
                "created_at, updated_at) VALUES ('req-new', 't-sup', 'working', 'user', 'u2', ?, ?)",
                (now2, now2),
            )
            await tx.execute(
                "INSERT INTO runs (run_id, kind, thread_id, request_id, job_group_id, panel, state, "
                "attempt, notify, submitted_at) "
                "VALUES ('run-sup', 'workflow', 't-sup', 'req-old', 'grp-sup', 'bottom-up', 'RUNNING', 1, 1, ?)",
                (now1,),
            )
        await store.finish_run(run_id="run-sup", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        msg = client.created[0]["input"]["messages"][0]
        sys_ev = msg["additional_kwargs"]["system_event"]
        assert sys_ev["request_id"] == "req-old" and sys_ev["mode"] == "report" and sys_ev["job_id"] == "run-sup"
        human = HumanMessage(content=msg["content"], id=msg["id"], additional_kwargs=msg["additional_kwargs"])
        kind, mode = request_scope.classify_input({"messages": [human]})
        assert kind == request_scope.SegmentKind.WAKE and mode == "report"
        seg = request_scope.Segment(
            thread_id="t-sup", run_id="seg-wake", kind=kind, mode=mode, database=store.database,
        )
        req_row = await request_scope._start_request(store.database, seg, {"messages": [human]})
        assert req_row["opened_by"] == "wake" and req_row["request_id"] != "req-new"
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_cancel_request_jobs_publishes_kicks_and_cancels_live_handles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import run_table, supervision, thread_events
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    class _CancelHandle:
        def __init__(self) -> None:
            self.cancelled = False

        def cancel(self) -> bool:
            self.cancelled = True
            return True

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    jm = JobManager(object(), tmp_path, store, LineageStore())
    try:
        await seed_thread(store, "t-crj", tmp_path)
        await _seed_run(store, "t-crj", "req-crj", "r-live", state="RUNNING", notify=1)
        pid, ctime = supervision.self_owner()
        async with store.database.write() as tx:
            await tx.execute("UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = 'r-live'", (pid, ctime))
        await _seed_run(store, "t-crj", "req-crj", "r-int", state="RUNNING", notify=1)
        await store.transition_run(run_id="r-int", to="INTERRUPTED", error_code="BACKEND_SHUTDOWN")
        await store.ensure_lineage_root("rt-crj", "/a.raw", thread_id="t-crj")
        await store.insert_node(NodeFact(
            node_id="nd-crj", root_id="rt-crj", parent_node_id=None,
            job_group_id="grp-r-live", tool="toppic", status="RUNNING",
        ))
        handle = _CancelHandle()
        jm._active_handles["nd-crj"] = handle
        runner_gate = asyncio.Event()
        runner_task = asyncio.create_task(runner_gate.wait())
        jm.pipeline_tables.tasks["grp-r-live"] = runner_task

        kicks: list[str | None] = []
        unsub = run_table.register_outbox_kick(lambda tid: kicks.append(tid))
        sub = thread_events.subscribe()
        try:
            moved = await jm.cancel_request_jobs("req-crj", "goal_end")
            ev = await asyncio.wait_for(anext(sub), timeout=1.0)
        finally:
            await sub.aclose()
            unsub()
        assert moved == 2
        assert handle.cancelled is True
        assert runner_task.cancelled() is True
        assert ev.thread_id == "t-crj" and ev.topic == "jobs"
        assert "t-crj" in kicks
        assert (await store.get_run(run_id="r-int"))["state"] == "CANCELLED"
        assert (await store.get_run(run_id="r-live"))["state"] in ("CANCEL_REQUESTED", "CANCELLED")
        assert (await store.get_node("nd-crj")).status == "CANCEL_REQUESTED"
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p2_ui_lang_persists_across_shutdown_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    client = _ThreadFakeClient()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    try:
        await seed_thread(store, "t-zh", tmp_path)
        await _seed_run(store, "t-zh", "req-zh", "run-zh", state="RUNNING", notify=0)
        assert await run_wake.arm(
            None, job_id="grp-run-zh", thread_id="t-zh",
            config={"configurable": {"ui_lang": "zh"}}, report=None, get_store=lambda: store,
        )
        await run_wake.shutdown()
        await store.finish_run(run_id="run-zh", aggregate_status="COMPLETED")
        await run_wake.resume(lambda: store, client=client)
        for _ in range(100):
            if client.created:
                break
            await asyncio.sleep(0.01)
        assert len(client.created) == 1
        assert client.created[0]["config"] == {"configurable": {"ui_lang": "zh"}}
        assert client.created[0]["input"]["messages"][0]["content"].startswith("[平台通知")
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p2_conversion_is_last_false_when_sibling_run_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    _ = bridge
    _ = ExperimentalistStore
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    client = _ThreadFakeClient()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    try:
        await seed_thread(store, "t-conv", tmp_path)
        await _seed_run(store, "t-conv", "req-conv", "run-wf", state="RUNNING", notify=1)
        await store.create_job_run(
            run_id="conversion_1", kind="conversion", thread_id="t-conv", request_id="req-conv",
            options={"notify": 1, "metadata": {"task_id": "conversion_1", "output_path": "out.tsv", "ui_lang": "en"}},
        )
        await store.finish_run("conversion_1", aggregate_status="COMPLETED")
        wake_delivery.ensure_started(lambda: store, client=client, poll_immediately=True)
        for _ in range(100):
            if client.updates:
                break
            await asyncio.sleep(0.01)
        async with store.database.read() as conn, conn.execute(
            "SELECT is_last, delivered_as FROM wake_outbox WHERE run_id = 'conversion_1'",
        ) as cur:
            r = await cur.fetchone()
        assert r is not None
        assert r["is_last"] == 0
        assert r["delivered_as"] == "history"
        assert len(client.updates) == 1 and client.created == []
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p2_autosearch_is_last_false_when_sibling_run_inflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    monkeypatch.setattr(bridge, "_runner_pid_state", lambda _d: "dead")
    store = await make_job_store(tmp_path)
    out_dir = tmp_path / "as_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    client = _ThreadFakeClient()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    try:
        await seed_thread(store, "t-as", tmp_path)
        await _seed_run(store, "t-as", "req-as", "run-wf", state="RUNNING", notify=1)
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            "sw-sib", "{}", state="RUNNING", thread_id="t-as", outputs_dir=str(out_dir),
            wake={"request_id": "req-as", "notify": 1, "ui_lang": "zh"},
        )
        (out_dir / "results.json").write_text(json.dumps({"stop_reason": "cycle_cap_hit"}), encoding="utf-8")
        await exp.update_run_state("sw-sib", "COMPLETED", finished_at=True, expected_state="RUNNING")
        (out_dir / "runner.done").touch()
        wake_delivery.ensure_started(lambda: store, client=client, poll_immediately=True)
        for _ in range(150):
            if client.updates:
                break
            await asyncio.sleep(0.01)
        async with store.database.read() as conn, conn.execute(
            "SELECT is_last, facts_json, delivered_as FROM wake_outbox "
            "WHERE run_id = 'sw-sib' ORDER BY rowid DESC LIMIT 1",
        ) as cur:
            row = await cur.fetchone()
        assert row is not None
        facts = json.loads(row["facts_json"])
        assert row["is_last"] == 0 and facts["ui_lang"] == "zh"
        assert row["delivered_as"] == "history" and client.created == []
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_batch_compare_triggered_only_on_last_sibling_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import compare as compare_mod

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    calls: list[dict[str, Any]] = []

    async def _fake_compare(_store: Any, thread_id: str, **kw: Any) -> dict[str, Any]:
        calls.append({"thread_id": thread_id, **kw})
        return {"files": {"md": "/g/.run/compare/B1/compare.md", "json": "/g/.run/compare/B1/compare.json"}}

    monkeypatch.setattr(compare_mod, "compare", _fake_compare)
    try:
        await seed_thread(store, "t-bat", tmp_path)
        now = "2026-11-21T00:00:00Z"
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request (request_id, thread_id, state, opened_by, user_message_id, "
                "created_at, updated_at) VALUES ('req-bat', 't-bat', 'waiting_background', 'user', 'u-bat', ?, ?)",
                (now, now),
            )
        for idx, tab in enumerate(("tab-a", "tab-b", "tab-c"), 1):
            await store.create_run(
                run_id=f"rb-{idx}", thread_id="t-bat", panel="bottom-up", tab_id=tab,
                job_group_id=f"grp-rb-{idx}", plan={"steps": []},
                metadata={"batch_id": "bat-1", "name": f"run {tab}"}, request_id="req-bat",
            )
            await store.transition_run(run_id=f"rb-{idx}", to="RUNNING")
        assert await run_wake.arm(
            None, job_id="batch_bat-1", thread_id="t-bat", config=None, report=None,
            batch=[{"tab_id": t, "job_group_id": f"grp-rb-{i}"} for i, t in enumerate(("tab-a", "tab-b", "tab-c"), 1)],
            get_store=lambda: store,
        )
        for idx in range(1, 4):
            await store.finish_run(run_id=f"rb-{idx}", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.updates) == 2 and len(client.created) == 1
        assert calls == [{
            "thread_id": "t-bat", "tab_ids": ["tab-a", "tab-b", "tab-c"],
            "runs": ["grp-rb-1", "grp-rb-2", "grp-rb-3"], "write": True,
        }]
        last_msg = client.created[0]["input"]["messages"][0]
        assert "/g/.run/compare/B1/compare.md" in last_msg["content"]
        assert last_msg["additional_kwargs"]["system_event"]["job_id"] == "rb-3"
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p1_batch_compare_failure_does_not_block_wake_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime import compare as compare_mod

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)

    async def _boom_compare(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise RuntimeError("disk full")

    monkeypatch.setattr(compare_mod, "compare", _boom_compare)
    try:
        await seed_thread(store, "t-berr", tmp_path)
        now = "2026-11-21T00:00:00Z"
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO agent_request (request_id, thread_id, state, opened_by, user_message_id, "
                "created_at, updated_at) VALUES ('req-berr', 't-berr', 'waiting_background', 'user', 'u-be', ?, ?)",
                (now, now),
            )
        for idx, tab in enumerate(("tab-1", "tab-2"), 1):
            await store.create_run(
                run_id=f"re-{idx}", thread_id="t-berr", panel="bottom-up", tab_id=tab,
                job_group_id=f"grp-re-{idx}", plan={"steps": []},
                metadata={"batch_id": "bat-err"}, request_id="req-berr",
            )
            await store.transition_run(run_id=f"re-{idx}", to="RUNNING")
            async with store.database.write() as tx:
                await tx.execute("UPDATE runs SET notify = 1 WHERE run_id = ?", (f"re-{idx}",))
        for idx in (1, 2):
            await store.finish_run(run_id=f"re-{idx}", aggregate_status="COMPLETED")
        client = _ThreadFakeClient()
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert len(client.created) == 1
        assert "compare_error" in client.created[0]["input"]["messages"][0]["content"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_rework_p2_e1_dedup_via_threads_get_state_beyond_20_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import wake
    from topdown_agent.repos import wake_outbox

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, "t-e1b", tmp_path)
        await _seed_run(store, "t-e1b", "req-e1b", "r-old", state="COMPLETED", notify=1)
        nid = "r-old-a1-final"
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id=nid, thread_id="t-e1b", request_id="req-e1b", run_id="r-old", event="final",
                facts_json=json.dumps({
                    "event": "final", "request_id": "req-e1b", "job_id": "r-old", "job_kind": "workflow",
                    "status": "COMPLETED", "attempt": 1, "is_last": True,
                }),
            )
        client = _ThreadFakeClient()
        # 25 recent unrelated runs push the prior notice past the runs.list(limit=20) window.
        recent = [
            {"run_id": f"recent-{i}", "status": "success", "kwargs": {"input": {"messages": []}}}
            for i in range(25)
        ]
        monkeypatch.setattr(client.runs, "list", AsyncMock(return_value=recent[:20]))
        client.messages["t-e1b"] = [{"id": f"{wake.NOTICE_ID_PREFIX}{nid}", "type": "human", "content": "old"}]
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert client.created == [] and client.updates == []
        async with store.database.read() as conn, conn.execute(
            "SELECT delivered_as FROM wake_outbox WHERE notice_id = ?", (nid,),
        ) as cur:
            assert (await cur.fetchone())["delivered_as"] == "run"
    finally:
        await run_wake.shutdown()
        await store.close()
