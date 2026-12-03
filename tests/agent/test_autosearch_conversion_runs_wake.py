"""D-434 tests: autosearch/conversion runs lifecycle, outbox enrichment, startup reap, and observer cleanup."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.agent.test_run_wake import _Client
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import finalize as finalize_mod
from topdown_agent.agent import run_wake, wake_delivery
from topdown_agent.api import sweeps as sweeps_api
from topdown_agent.repos import agent_requests, wake_outbox
from topdown_agent.runtime import run_table
from topdown_agent.runtime.experimentalist import agent_bridge as bridge
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.supervision import self_owner


class _DummySvc:
    def list_tools(self):
        return []

    def locate(self, spec):
        return "/bin/true", None


async def _pending_outbox(store, thread_id: str) -> list[dict]:
    async with store.read() as conn:
        rows = await wake_outbox.pending(conn, thread_id=thread_id)
    return [dict(r) for r in rows]


async def _wait_for_created(client: _Client, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        if client.created:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for wake delivery after {timeout}s")


@pytest.mark.asyncio
async def test_autosearch_paused_interrupt_owned_and_resume_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    out = ws / "autosearch_runs" / "as-life"
    out.mkdir(parents=True)
    try:
        await seed_thread(store, "t-life", ws)
        exp = ExperimentalistStore(store)
        await exp.insert_run("as-life", "{}", state="CREATED", thread_id="t-life", outputs_dir=str(out))
        await store.create_job_run(run_id="conv-life", kind="conversion", thread_id="t-life", options={"notify": 1})
        r_as = await store.get_run(run_id="as-life")
        assert r_as is not None and r_as["kind"] == "autosearch" and r_as["state"] == run_table.QUEUED

        await exp.mark_started("as-life")
        assert (await store.get_run(run_id="as-life"))["state"] == run_table.RUNNING

        pid, ctime = self_owner()
        async with store.transaction() as tx:
            moved = await run_table.interrupt_owned(tx, pid, ctime, run_table.BACKEND_SHUTDOWN)
        assert "conv-life" in moved and "as-life" not in moved
        assert (await store.get_run(run_id="as-life"))["state"] == run_table.RUNNING

        await exp.update_run_state("as-life", "PAUSED", expected_state="RUNNING")
        paused = await store.get_run(run_id="as-life")
        assert paused is not None and paused["state"] == run_table.INTERRUPTED
        assert [r for r in await _pending_outbox(store, "t-life") if r["run_id"] == "as-life"] == []

        await exp.mark_started("as-life")
        resumed = await store.get_run(run_id="as-life")
        assert resumed is not None and resumed["state"] == run_table.RUNNING and resumed["attempt"] == 2
    finally:
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("req_state", ["stopped", "error"])
async def test_autosearch_stop_or_error_and_downtime_completion_wake_via_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, req_state: str,
) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    out = ws / "autosearch_runs" / f"as-{req_state}"
    out.mkdir(parents=True)
    client = _Client()
    rid = f"as-{req_state}"
    try:
        await seed_thread(store, "t-stop", ws)
        async with store.transaction() as tx:
            req_row = await agent_requests.insert(tx, {
                "thread_id": "t-stop", "request_id": f"req-{req_state}", "state": "working",
                "opened_by": "user", "user_message_id": "u-stop",
            })
            await agent_requests.insert(tx, {
                "thread_id": "t-stop", "request_id": "req-later", "state": "done",
                "opened_by": "user", "user_message_id": "u-later",
            })
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            rid, json.dumps({"run_id": rid}), state="RUNNING", thread_id="t-stop", outputs_dir=str(out),
            wake={"request_id": f"req-{req_state}", "notify": 1},
        )
        async with store.transaction() as tx:
            changes = {"state": req_state, **({"stopped_at": "2026-11-23T00:00:01Z"} if req_state == "stopped" else {})}
            await agent_requests.compare_and_swap(
                tx, f"req-{req_state}", changes, expect_rev=req_row["rev"],
            )

        orig_update = exp.update_run_state
        results_present_at_complete: list[bool] = []

        async def _check_order(run_id, state, **kw):
            if state == "COMPLETED":
                results_present_at_complete.append((out / "results.json").is_file())
            return await orig_update(run_id, state, **kw)

        monkeypatch.setattr(exp, "update_run_state", _check_order)
        ctrl = RunController.__new__(RunController)
        ctrl.config = SimpleNamespace(run_id=rid, thread_id="t-stop", validation="holdout", final_full_run=False)
        ctrl.store = exp
        ctrl.output_dir = out
        ctrl.baselines = {}
        ctrl.stages = []
        ctrl._clock = lambda: 1.0
        ctrl._wall_mark = 1.0
        ctrl._baseline_budget_exhausted = True
        ctrl._budget = SimpleNamespace(
            wall_remaining_hours=1.0, max_wall_clock_hours=2.0, used_cpu_hours=0.0,
            used_wall_clock_hours=0.0, max_cpu_hours=10.0, any_hard_wall_hit=False,
        )
        ctrl._state = RunState(run_id=rid, cycle_id=0)
        ctrl.checkpoint = SimpleNamespace(save=lambda _s: None)
        ctrl._cycle_loop = AsyncMock(return_value=CycleStop.CYCLE_CAP_HIT)
        ctrl._write_results = lambda r: (out / "results.json").write_text(
            json.dumps({"run_id": rid, "stop_reason": r, "verification": {"decision": "default"}}), encoding="utf-8",
        )
        await ctrl.start(max_cycles=1)
        assert results_present_at_complete == [True]

        (out / "runner.done").touch()
        monkeypatch.setattr(bridge, "_runner_pid_state", lambda _d: "dead")
        res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res.get("run") == 1 and len(client.created) == 1
        msg = client.created[0]["input"]["messages"][0]
        se = msg["additional_kwargs"]["system_event"]
        assert se["request_id"] == f"req-{req_state}" and se["job_kind"] == "autosearch"
        assert "cycle_cap_hit" in msg["content"] and "COMPLETED" in msg["content"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_startup_recovery_keeps_live_autosearch_and_reaps_dead_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "AUTOSEARCH_POLL_SECONDS", 0.01)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    live_dir = ws / "autosearch_runs" / "as-live"
    dead_dir = ws / "autosearch_runs" / "as-dead"
    live_dir.mkdir(parents=True)
    dead_dir.mkdir(parents=True)
    client = _Client()
    try:
        await seed_thread(store, "t-boot", ws)
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            "as-live", "{}", state="RUNNING", thread_id="t-boot", outputs_dir=str(live_dir), wake={"notify": 1},
        )
        await exp.insert_run(
            "as-dead", "{}", state="RUNNING", thread_id="t-boot", outputs_dir=str(dead_dir), wake={"notify": 1},
        )
        async with store.transaction() as tx:
            await tx.execute("UPDATE runs SET owner_pid = 999999 WHERE run_id IN ('as-live', 'as-dead')")

        monkeypatch.setattr(bridge, "_runner_pid_state", lambda p: "alive" if Path(p).name == "as-live" else "dead")
        active = await store.list_active_run_records()
        assert [r["run_id"] for r in active if r["kind"] == "autosearch"] == []

        jm = JobManager(service=_DummySvc(), workspace_root=ws, store=store, lineage_store=LineageStore())
        assert await jm.recover_tab_runs() == []
        assert (await jm.reconcile_orphan(run_id="as-live"))["outcome"] != "closed"
        assert (await store.get_run(run_id="as-live"))["state"] == run_table.RUNNING

        await asyncio.wait_for(run_wake.resume(lambda: store, client=client), timeout=5.0)
        assert (await store.get_run(run_id="as-live"))["state"] == run_table.RUNNING
        assert (await exp.get_run("as-live"))["state"] == "RUNNING"
        assert (await store.get_run(run_id="as-dead"))["state"] == run_table.INTERRUPTED
        assert (await exp.get_run("as-dead"))["state"] == "INTERRUPTED"

        await _wait_for_created(client, timeout=5.0)
        assert len(client.created) == 1
        assert "INTERRUPTED" in client.created[0]["input"]["messages"][0]["content"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_panel_resume_clears_request_id_and_notify_so_end_does_not_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    out = ws / "autosearch_runs" / "as-panel"
    out.mkdir(parents=True)
    (out / "config.yaml").write_text("run_id: as-panel\n", encoding="utf-8")
    client = _Client()
    try:
        await seed_thread(store, "t-panel", ws)
        async with store.transaction() as tx:
            await agent_requests.insert(tx, {
                "thread_id": "t-panel", "request_id": "req-panel-old", "state": "done",
                "opened_by": "user", "user_message_id": "u-panel",
            })
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            "as-panel", "{}", state="RUNNING", thread_id="t-panel", outputs_dir=str(out),
            wake={"request_id": "req-panel-old", "notify": 1},
        )
        await exp.mark_interrupted("as-panel", "dead_process")
        async with store.transaction() as tx:
            await wake_outbox.mark_delivered(tx, "as-panel-a1-interrupted", "run")

        async def _fake_respawn(**_kw):
            (out / "queue.json").write_text('{"queued": true}', encoding="utf-8")
            return 5555

        monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
        monkeypatch.setattr(bridge, "_respawn_runner", _fake_respawn)
        monkeypatch.setattr(
            sweeps_api, "get_sweep_manager",
            AsyncMock(return_value=bridge.SweepManager(exp, Path(store._db_path), out.parent)),
        )
        await sweeps_api.resume_sweep("as-panel", max_cycles=None)
        run_row = await store.get_run(run_id="as-panel")
        assert run_row is not None and run_row["notify"] == 0 and run_row["request_id"] is None
        assert run_row["attempt"] == 2 and run_row["state"] == run_table.RUNNING

        (out / "results.json").write_text(json.dumps({"stop_reason": "cycle_cap_hit"}), encoding="utf-8")
        await exp.update_run_state("as-panel", "COMPLETED", finished_at=True, expected_state="CREATED")
        assert await _pending_outbox(store, "t-panel") == []
        res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res == {} and client.created == []
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_conversion_restart_and_delivery_enrich_from_runs_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    client = _Client()
    try:
        await seed_thread(store, "t-conv-enr", ws)
        await store.create_job_run(
            run_id="conversion_rst", kind="conversion", thread_id="t-conv-enr",
            options={
                "notify": 1,
                "metadata": {
                    "task_id": "conversion_rst",
                    "output_path": "out/lib.tsv",
                    "source_path": "in.parquet",
                    "submitted_at": "2026-11-23T00:00:00Z",
                    "submitted": "Library conversion of in.parquet to out/lib.tsv",
                },
            },
        )
        pid, ctime = self_owner()
        async with store.transaction() as tx:
            moved = await run_table.interrupt_owned(tx, pid, ctime, run_table.BACKEND_SHUTDOWN)
        assert moved == ["conversion_rst"]

        res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res.get("run") == 1 and len(client.created) == 1
        text = client.created[0]["input"]["messages"][0]["content"]
        assert "interrupted" in text and "out/lib.tsv" in text and "conversion_rst" in text
    finally:
        await run_wake.shutdown()
        await store.close()


def test_transitional_observers_removed() -> None:
    removed = (
        "_job_observers", "_autosearch_observers", "arm_autosearch",
        "_observe_autosearch", "_observe_task", "_reattach_active_sweeps",
        "has_active_request_observer", "_observer_requests", "_pending_resume_threads",
    )
    for name in removed:
        assert not hasattr(run_wake, name), f"transitional observer symbol still present: {name}"
    src = Path(finalize_mod.__file__).read_text(encoding="utf-8")
    assert "build_active_sweeps_block" not in src
    assert not hasattr(run_table, "find_autosearch_run")
    assert not hasattr(run_table, "parse_metadata") and hasattr(run_table, "_parse_metadata")
    assert not hasattr(run_table, "maybe_enqueue_notice") and hasattr(run_table, "_maybe_enqueue_notice")


@pytest.mark.asyncio
async def test_stale_attempt1_notice_superseded_after_attempt2_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws, out = tmp_path / "ws", tmp_path / "out_dup"
    ws.mkdir()
    out.mkdir()
    client = _Client()
    try:
        await seed_thread(store, "t-dup", ws)
        async with store.transaction() as tx:
            await agent_requests.insert(tx, {
                "thread_id": "t-dup", "request_id": "req-dup", "state": "waiting_background",
                "opened_by": "user", "user_message_id": "u-dup",
            })
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            "as-dup", "{}", state="RUNNING", thread_id="t-dup", outputs_dir=str(out),
            wake={"notify": 1, "request_id": "req-dup"},
        )
        (out / "results.json").write_text(json.dumps({"stop_reason": "cycle_cap_hit"}), encoding="utf-8")
        await exp.update_run_state("as-dup", "COMPLETED", finished_at=True, expected_state="RUNNING")

        # Resume opens attempt 2 row as-dup:a2 before attempt 1's outbox notice is delivered.
        await exp.mark_started("as-dup")
        (out / "results.json").write_text(json.dumps({"stop_reason": "goal_reached"}), encoding="utf-8")
        await exp.update_run_state("as-dup", "COMPLETED", finished_at=True, expected_state="COMPLETED")

        pending = await _pending_outbox(store, "t-dup")
        assert {r["notice_id"] for r in pending} == {"as-dup-a1-final", "as-dup:a2-a2-final"}
        for r in pending:
            assert "sweep_run_id" not in json.loads(r["facts_json"])

        res = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res.get("run") == 1 and res.get("history") == 1 and len(client.created) == 1
        assert "goal_reached" in client.created[0]["input"]["messages"][0]["content"]
        async with store.read() as conn, conn.execute(
            "SELECT delivered_as FROM wake_outbox WHERE notice_id = 'as-dup-a1-final'",
        ) as cur:
            assert (await cur.fetchone())["delivered_as"] == "history"
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_autosearch_mirror_handles_terminal_resume_requeue_and_illegal_transitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws, out = tmp_path / "ws", tmp_path / "out_mirror"
    ws.mkdir()
    out.mkdir()
    client = _Client()
    try:
        await seed_thread(store, "t-mir", ws)
        async with store.transaction() as tx:
            await agent_requests.insert(tx, {
                "thread_id": "t-mir", "request_id": "req-mir", "state": "waiting_background",
                "opened_by": "user", "user_message_id": "u-mir",
            })
        exp = ExperimentalistStore(store)
        await exp.insert_run(
            "as-mir", "{}", state="CREATED", thread_id="t-mir", outputs_dir=str(out),
            wake={"notify": 1, "request_id": "req-mir"},
        )
        # Re-writing CREATED -> CREATED keeps QUEUED instead of fast-forwarding RUNNING -> QUEUED.
        await exp.update_run_state("as-mir", "CREATED", expected_state="CREATED")
        assert (await store.get_run(run_id="as-mir"))["state"] == run_table.QUEUED

        # Advance to COMPLETED, deliver wake, then PAUSED/CREATED mirror calls must skip cleanly.
        await exp.mark_started("as-mir")
        (out / "results.json").write_text(json.dumps({"stop_reason": "cycle_cap_hit"}), encoding="utf-8")
        await exp.update_run_state("as-mir", "COMPLETED", finished_at=True, expected_state="RUNNING")
        assert (await store.get_run(run_id="as-mir"))["state"] == run_table.COMPLETED
        res1 = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res1.get("run") == 1 and "cycle_cap_hit" in client.created[0]["input"]["messages"][0]["content"]
        await exp.update_run_state("as-mir", "PAUSED", expected_state="COMPLETED")
        await exp.update_run_state("as-mir", "CREATED", clear_finished_at=True, expected_state="PAUSED")
        assert (await store.get_run(run_id="as-mir"))["state"] == run_table.COMPLETED

        # Resuming a completed sweep opens a new attempt row instead of mutating COMPLETED -> RUNNING.
        await exp.mark_started("as-mir")
        assert (await store.get_run(run_id="as-mir"))["state"] == run_table.COMPLETED
        attempt2 = await store.get_run(run_id="as-mir:a2")
        assert attempt2 is not None and attempt2["state"] == run_table.RUNNING and attempt2["attempt"] == 2
        await exp.update_run_state("as-mir", "ABORTED", finished_at=True, expected_state="RUNNING")
        assert (await store.get_run(run_id="as-mir:a2"))["state"] == run_table.FAILED
        res2 = await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store)
        assert res2.get("run") == 1 and len(client.created) == 2
        assert "ABORTED" in client.created[1]["input"]["messages"][0]["content"]
        await exp.update_run_state("as-mir", "PAUSED", expected_state="ABORTED")
        assert (await store.get_run(run_id="as-mir:a2"))["state"] == run_table.FAILED
        assert await _pending_outbox(store, "t-mir") == []
    finally:
        await run_wake.shutdown()
        await store.close()
