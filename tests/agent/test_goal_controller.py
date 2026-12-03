"""Stage 1 tests for goal_controller pure logic, GOAL_PAUSED, goal_end cancel, and outbox delivery."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tests.helpers.state import make_job_store, state_db_file, state_env
from tests.runtime._session_seed import ins, root
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_ledger, goal_progress, request_scope, run_wake, wake
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.tools import bash_ops
from topdown_agent.api import deps
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import deletion_gate, state_db

TID = "11111111-1111-1111-1111-111111111111"


def _seg_row(**over):
    base = {
        "run_id": "run-1",
        "request_id": "req-1",
        "thread_id": TID,
        "segment_kind": SegmentKind.GOAL_CONTINUE,
        "segment_mode": "continue",
        "started_at": "2027-01-01T00:00:00Z",
        "ended_at": "2027-01-01T00:01:00Z",
        "duration_ms": 60_000,
        "exit": SegmentExit.REPLY_DONE,
        "exit_code": None,
        "checks_fired_json": "[]",
        "memory_ops_json": "[]",
        "waiting_run_ids_json": "[]",
        "submitted_run_ids_json": "[]",
        "subagent_task_ids_json": "[]",
        "request_model": "test-model",
        "response_models_json": "[]",
        "provider": "openai",
        "llm_calls": 1,
        "tool_calls": 1,
        "tool_calls_by_name_json": '{"bash": 1}',
        "tool_errors": 0,
        "error_kinds_json": "{}",
        "max_repeat_call": 0,
        "repeat_fingerprint": None,
        "input_tokens": 1200,
        "output_tokens": 300,
        "cache_read_tokens": 200,
        "approvals_requested": 0,
        "anomaly_flags_json": "[]",
        "app_version": "test",
    }
    base.update(over)
    return base


def _active_goal(now: float = 1000.0, **over):
    g = {
        "goal_id": "g-1",
        "thread_id": TID,
        "objective": "Finish analysis",
        "status": "active",
        "created_at": now - 60.0,
        "updated_at": now - 10.0,
        "active_since": now - 10.0,
        "active_seconds": 5.0,
        "turns": 0,
        "tokens": 0,
        "tokens_total_incl_cache": 0,
        "tokens_while_paused": 0,
        "auto_approvals": 0,
        "declines": 0,
        "error_streak": 0,
        "empty_streak": 0,
        "llm_error_streak": 0,
        "stall_streak": 0,
        "budget": {"max_turns": 10, "max_hours": 1.0, "max_turn_calls": 60, "max_tokens": 10_000},
        "ledger_state": "frozen",
    }
    g.update(over)
    return g


def test_account_idempotency_turns_tokens_report_mode_and_clock_jump():
    from topdown_agent.agent import goal_controller

    now = 1000.0
    g = _active_goal(now=now)
    row = _seg_row(run_id="run-a", segment_kind=SegmentKind.GOAL_CONTINUE, segment_mode="continue")
    after_one = goal_controller.account(g, row, now=now)
    assert after_one["turns"] == 1
    assert after_one["tokens"] == (1200 - 200) + 300
    assert after_one["tokens_total_incl_cache"] == 1500
    assert after_one["tokens_while_paused"] == 0
    assert after_one["active_seconds"] == pytest.approx(15.0)

    # Idempotent replay for same run_id does not double count.
    after_replay = goal_controller.account(after_one, row, now=now + 5.0)
    assert after_replay["turns"] == 1
    assert after_replay["tokens"] == 1300
    assert after_replay["tokens_total_incl_cache"] == 1500

    # Merged wake+continue increments turns by 1.
    g2 = goal_controller.account(
        after_one,
        _seg_row(run_id="run-wake", segment_kind=SegmentKind.WAKE, segment_mode="continue",
                 input_tokens=200, output_tokens=50, cache_read_tokens=0),
        now=now,
    )
    assert g2["turns"] == 2
    assert g2["tokens"] == 1550

    # User, goal_closing, and wake(report) segments do not increment turns.
    g3 = goal_controller.account(
        g2,
        _seg_row(run_id="run-user", segment_kind=SegmentKind.USER, segment_mode="continue",
                 input_tokens=100, output_tokens=50, cache_read_tokens=0),
        now=now,
    )
    assert g3["turns"] == 2

    # Report mode or non-active status books uncached tokens into tokens_while_paused only.
    paused = _active_goal(now=now, status="paused", cause="user", active_since=None, active_seconds=20.0)
    g_rep = goal_controller.account(
        paused,
        _seg_row(run_id="run-rep", segment_kind=SegmentKind.WAKE, segment_mode="report",
                 input_tokens=500, output_tokens=100, cache_read_tokens=100),
        now=now,
    )
    assert g_rep["tokens"] == 0
    assert g_rep["tokens_total_incl_cache"] == 0
    assert g_rep["tokens_while_paused"] == 500
    assert g_rep["turns"] == 0

    # Backward wall-clock jump clamps active duration delta to 0.
    jumped = goal_controller.account(_active_goal(now=now, active_since=now + 500.0, active_seconds=42.0), row, now=now)
    assert jumped["active_seconds"] == pytest.approx(42.0)


def test_account_active_at_start_and_recomputes_usage_final():
    from topdown_agent.agent import goal_controller

    started = "2027-01-01T00:00:00Z"
    started_ts = datetime(2027, 1, 1, 0, 0, tzinfo=UTC).timestamp()

    # Goal became waiting_user mid-segment (updated_at >= started_at): counts as active and updates usage_final.
    left_mid = _active_goal(
        now=started_ts + 20.0,
        status="waiting_user",
        wait_kind="needs_user",
        active_since=None,
        active_seconds=12.0,
        updated_at=started_ts + 10.0,
        turns=1,
        tokens=200,
        tokens_total_incl_cache=250,
        usage_final={
            "turns": 1, "active_seconds": 12.0, "tokens": 200,
            "tokens_total_incl_cache": 250, "auto_approvals": 0, "declines": 0,
        },
    )
    row_mid = _seg_row(
        run_id="run-mid-1", started_at=started,
        segment_kind=SegmentKind.GOAL_CONTINUE, segment_mode="continue",
        input_tokens=500, output_tokens=100, cache_read_tokens=50,
    )
    after = goal_controller.account(left_mid, row_mid, now=started_ts + 20.0)
    assert after["turns"] == 2
    assert after["tokens"] == 750
    assert after["tokens_total_incl_cache"] == 850
    assert after["tokens_while_paused"] == 0
    assert after["usage_final"]["turns"] == 2
    assert after["usage_final"]["tokens"] == 750
    assert after["usage_final"]["tokens_total_incl_cache"] == 850

    replayed = goal_controller.account(after, row_mid, now=started_ts + 25.0)
    assert replayed == after

    # Goal left active BEFORE segment started (updated_at < started_at): goes to tokens_while_paused.
    left_before = _active_goal(
        now=started_ts, status="paused", cause="user", active_since=None, updated_at=started_ts - 10.0,
    )
    after_before = goal_controller.account(
        left_before,
        _seg_row(run_id="run-pre", started_at=started, segment_kind=SegmentKind.USER, segment_mode="continue",
                 input_tokens=300, output_tokens=50, cache_read_tokens=0),
        now=started_ts + 5.0,
    )
    assert after_before["tokens"] == 0 and after_before["tokens_total_incl_cache"] == 0
    assert after_before["tokens_while_paused"] == 350

    # Report mode still books to tokens_while_paused even when updated_at >= started_at.
    after_rep = goal_controller.account(
        after,
        _seg_row(run_id="run-rep-2", started_at=started, segment_kind=SegmentKind.WAKE, segment_mode="report",
                 input_tokens=400, output_tokens=50, cache_read_tokens=0),
        now=started_ts + 30.0,
    )
    assert after_rep["tokens"] == 750 and after_rep["tokens_while_paused"] == 450
    assert after_rep["usage_final"]["tokens"] == 750


def test_decide_matrix_escalated_llm_and_budget():
    from topdown_agent.agent import goal_controller

    now_dt = datetime(2027, 1, 1, 0, 1, tzinfo=UTC)
    now_ts = now_dt.timestamp()

    dec_esc = goal_controller.decide(
        _active_goal(now=now_ts),
        _seg_row(exit=SegmentExit.WAITING_USER, exit_code=ExitCode.ESCALATED),
        {},
        now=now_dt,
    )
    assert dec_esc.goal["status"] == "waiting_user"
    assert dec_esc.goal["wait_kind"] == "repeat_call"
    assert dec_esc.goal["wait_params"]["exit_code"] == ExitCode.ESCALATED
    assert dec_esc.action == "goal_closing"

    dec_unavail = goal_controller.decide(
        _active_goal(now=now_ts),
        _seg_row(exit=SegmentExit.ERROR, exit_code="LLM_RATE_LIMIT"),
        {"retry_after": 30.0},
        now=now_dt,
    )
    assert dec_unavail.goal["status"] == "paused"
    assert dec_unavail.goal["cause"] == "model_unavailable"
    assert dec_unavail.goal["retry_after"] == pytest.approx(now_ts + 30.0)
    assert dec_unavail.action is None

    dec_capped = goal_controller.decide(
        _active_goal(now=now_ts),
        _seg_row(exit=SegmentExit.ERROR, exit_code="LLM_RATE_LIMIT"),
        {"retry_after": 999_999.0},
        now=now_dt,
    )
    assert dec_capped.goal["retry_after"] == pytest.approx(now_ts + goal_controller.LLM_RETRY_HINT_MAX)

    dec_tr1 = goal_controller.decide(
        _active_goal(now=now_ts), _seg_row(exit=SegmentExit.ERROR, exit_code="LLM_CONNECTION"), {}, now=now_dt,
    )
    assert dec_tr1.goal["status"] == "active" and dec_tr1.goal["llm_error_streak"] == 1
    assert dec_tr1.action == "goal_continue"
    assert dec_tr1.next_try_at is not None and dec_tr1.next_try_at >= now_dt + timedelta(seconds=119)

    dec_tr3 = goal_controller.decide(
        _active_goal(now=now_ts, llm_error_streak=2),
        _seg_row(exit=SegmentExit.ERROR, exit_code="LLM_CONNECTION"),
        {"retry_after": 30.0},
        now=now_dt,
    )
    assert dec_tr3.goal["status"] == "paused" and dec_tr3.goal["cause"] == "model_unavailable"
    assert dec_tr3.goal.get("retry_after") is not None and dec_tr3.goal["retry_after"] > now_ts
    assert dec_tr3.action is None

    dec_te = goal_controller.decide(
        _active_goal(now=now_ts, error_streak=2),
        _seg_row(exit=SegmentExit.ERROR, exit_code="LLM_BAD_REQUEST"),
        {},
        now=now_dt,
    )
    assert dec_te.goal["status"] == "paused" and dec_te.goal["cause"] == "turn_errors" and dec_te.action is None


def test_decide_matrix_budget_waits_claim_and_manifests():
    from topdown_agent.agent import goal_controller

    now_dt = datetime(2027, 1, 1, 0, 1, tzinfo=UTC)
    now_ts = now_dt.timestamp()

    dec_tok = goal_controller.decide(
        _active_goal(now=now_ts, tokens=10_500),
        _seg_row(exit=SegmentExit.LIMIT, exit_code="CAP_TOKENS"),
        {"acted": True},
        now=now_dt,
    )
    assert dec_tok.goal["status"] == "budget_paused" and dec_tok.action is None
    dec_turns = goal_controller.decide(
        _active_goal(now=now_ts, turns=10), _seg_row(exit=SegmentExit.REPLY_DONE), {"acted": True}, now=now_dt,
    )
    assert dec_turns.goal["status"] == "budget_paused" and dec_turns.action == "goal_closing"

    for ex, code in (
        (SegmentExit.WAITING_BACKGROUND, None),
        (SegmentExit.WAITING_APPROVAL, None),
        (SegmentExit.STOPPED, ExitCode.USER_STOP),
    ):
        dec = goal_controller.decide(_active_goal(now=now_ts), _seg_row(exit=ex, exit_code=code), {}, now=now_dt)
        assert dec.action is None

    assert goal_controller.decide(
        _active_goal(now=now_ts, completion_claim={"id": "c-1"}),
        _seg_row(exit=SegmentExit.REPLY_DONE),
        {"acted": True, "has_pending_claim": True},
        now=now_dt,
    ).action == "schedule_verify"

    dec_man = goal_controller.decide(
        _active_goal(now=now_ts),
        _seg_row(exit=SegmentExit.REPLY_DONE),
        {"acted": True, "pending_manifests": ["batch-1"]},
        now=now_dt,
    )
    assert dec_man.goal["status"] == "waiting_user" and dec_man.goal["wait_kind"] == "sample_manifest"
    assert dec_man.action == "goal_closing"

    dec_cont = goal_controller.decide(
        _active_goal(now=now_ts),
        _seg_row(exit=SegmentExit.REPLY_DONE),
        {"acted": True, "snapshot": goal_progress.empty_snapshot()},
        now=now_dt,
    )
    assert dec_cont.goal["status"] == "active" and dec_cont.action == "goal_continue"
    assert goal_controller.notice_id("g-1", 4, "goal_continue") == "g-1-4-goal_continue"


def test_should_deliver_and_paused_report_block():
    from topdown_agent.agent import goal_controller

    assert goal_controller.should_deliver_goal_event("goal_continue", {"status": "active"}) is True
    assert goal_controller.should_deliver_goal_event(
        "goal_continue", {"status": "active", "completion_claim": {"id": "c-1"}},
    ) is False
    assert goal_controller.should_deliver_goal_event(
        "goal_continue", {"status": "active"}, has_pending_claim=True,
    ) is False
    assert goal_controller.should_deliver_goal_event(
        "goal_continue", {"status": "active"}, waiting_background=True,
    ) is False
    assert goal_controller.should_deliver_goal_event(
        "goal_closing", {"status": "complete", "completion_claim": {"id": "c-1"}}, waiting_background=True,
    ) is True
    for st in ("paused", "budget_paused", "waiting_user", "complete", "ended"):
        assert goal_controller.should_deliver_goal_event("goal_continue", {"status": st}) is False
        expected_close = st in {"budget_paused", "waiting_user", "complete"}
        assert goal_controller.should_deliver_goal_event("goal_closing", {"status": st}) is expected_close
    assert goal_controller.should_deliver_goal_event("goal_continue", None) is False
    assert goal_controller.should_deliver_goal_event("goal_closing", {"status": "active"}) is False
    assert goal_controller.should_deliver_goal_event("goal_closing", None) is False

    blk = goal_controller.paused_report_block({"status": "budget_paused", "limit": "tokens"})
    low = blk.lower()
    assert "budget_paused" in blk and "tokens" in blk
    assert "report" in low
    for fact_term in ("goal_paused", "run_workflow", "sweep", "library", "bash"):
        assert fact_term in low
    for imperative in ("report only", "do not start", "do not launch", "wait for the user"):
        assert imperative not in low


@pytest.mark.asyncio
async def test_goal_paused_refusal_for_compute_and_background_bash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_env(monkeypatch, tmp_path)
    (tmp_path / "ws").mkdir(exist_ok=True)
    await asyncio.to_thread(goal_mode.create, TID, "Analyze samples")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")

    seg = request_scope.Segment(thread_id=TID, run_id="run-rep-1", kind=SegmentKind.WAKE, mode="report")
    request_scope.segments.register(seg)
    try:
        cfg = {"configurable": {"thread_id": TID}}
        for kind in ("workflow", "autosearch", "conversion", "bash"):
            refusal = await goal_ledger.compute_launch_refusal(cfg, kind)
            assert refusal is not None and refusal["error_code"] == "GOAL_PAUSED", (kind, refusal)
            assert refusal.get("needs_human") is True

        adapter = SimpleNamespace(
            _workspace_root=str(tmp_path / "ws"), _jm=None,
            get_workspace_for_thread=AsyncMock(return_value=None),
        )
        monkeypatch.setattr(
            bash_ops, "run_sandboxed",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("should refuse")),
        )
        res_bg = json.loads(await bash_ops._invoke_bash(adapter, "echo hi", None, True, cfg))
        assert res_bg["error_code"] == "GOAL_PAUSED" and res_bg.get("needs_human") is True

        # Active goal does NOT block bash with GOAL_REQUIREMENTS_FIRST even with draft ledger.
        await asyncio.to_thread(goal_mode.set_status, TID, "active")
        seg.mode = "continue"
        assert await goal_ledger.compute_launch_refusal(cfg, "bash") is None
    finally:
        request_scope.segments.remove(seg)


def test_post_goal_end_cancels_request_jobs_via_job_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi import FastAPI

    from topdown_agent.api.goal import router as goal_router
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.lineage import LineageStore

    state_env(monkeypatch, tmp_path)
    (tmp_path / "ws").mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    deps.clear_sweep_manager()
    deletion_gate.clear()

    async def _seed_run_and_node() -> tuple[str, str, JobManager]:
        db_path = state_db_file(tmp_path)
        js = state_db.get_job_store()
        await js.initialize()
        req_id = f"req-{TID}"
        async with js.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": req_id, "thread_id": TID, "state": "waiting_background",
                "opened_by": "user", "user_message_id": "m-1",
            })
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys=ON")
        ws_id = root(conn, "ws-end", tmp_path / "ws")
        ins(conn, "threads", thread_id=TID, workspace_root_id=ws_id, created_at="2027-01-01T00:00:00Z")
        ins(conn, "lineage_roots", root_id="root-end", thread_id=TID, input_root_id=ws_id,
            input_rel="in.mzML", created_at="2027-01-01T00:00:00Z", tree_generation=1)
        ins(conn, "nodes", node_id="node-end", root_id="root-end", job_group_id="grp-end", tool="toppic",
            status="RUNNING", submitted_at="2027-01-01T00:00:00Z", params_json="{}", params_fingerprint="fp",
            output_root_id=ws_id, output_rel="jobs/node-end", parent_version=0)
        ins(conn, "runs", run_id="run-end-1", job_group_id="grp-end", kind="workflow", state="RUNNING",
            thread_id=TID, request_id=req_id, panel="bottom-up", notify=1,
            submitted_at="2027-01-01T00:00:00Z", owner_pid=999999, owner_ctime=1)
        conn.commit()
        conn.close()
        jm = JobManager(object(), tmp_path / "ws", js, LineageStore())
        return req_id, "run-end-1", jm

    try:
        goal_mode.create(TID, "End cleanly")
        req_id, run_id, jm = asyncio.run(_seed_run_and_node())
        deps.set_job_manager(jm)
        called: list[tuple[str, str]] = []
        orig_cancel = jm.cancel_request_jobs

        async def _spy_cancel(rid: str, actor: str = "goal_end") -> int:
            called.append((rid, actor))
            return await orig_cancel(rid, actor=actor)

        monkeypatch.setattr(jm, "cancel_request_jobs", _spy_cancel)
        test_app = FastAPI()
        test_app.include_router(goal_router)
        with TestClient(test_app) as client:
            r = client.post(f"/threads/{TID}/goal/end", json={"cancel_runs": True})
        assert r.status_code == 200, r.text
        assert (req_id, "goal_end") in called
        conn = sqlite3.connect(state_db_file(tmp_path))
        run_row = conn.execute("SELECT state FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        conn.close()
        assert run_row is not None and run_row[0] in ("CANCEL_REQUESTED", "CANCELLED")
    finally:
        deps.clear_job_manager()
        asyncio.run(goal_mode.shutdown())
        asyncio.run(state_db.aclose_stores())
        deps.clear_sweep_manager()
        deletion_gate.clear()


def _fake_delivery_client():
    created_runs: list[dict] = []
    state_updates: list[dict] = []

    class _FakeRuns:
        async def list(self, thread_id: str, limit: int = 20):
            return []

        async def create(
            self, thread_id: str, assistant_id: str, *, input: dict, config: dict, multitask_strategy: str,
        ):
            created_runs.append({"thread_id": thread_id, "input": input, "config": config})
            return {"run_id": f"lg-{len(created_runs)}"}

    class _FakeThreads:
        async def get(self, thread_id: str):
            return {"thread_id": thread_id, "metadata": {"ui_lang": "en"}}

        async def get_state(self, thread_id: str):
            return {"values": {"messages": []}}

        async def update_state(self, thread_id: str, values: dict):
            state_updates.append(values)

    return SimpleNamespace(runs=_FakeRuns(), threads=_FakeThreads()), created_runs, state_updates


@pytest.mark.asyncio
async def test_wake_and_delivery_goal_continue_closing_and_staleness(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    fake_client, created_runs, state_updates = _fake_delivery_client()
    monkeypatch.setattr(run_wake, "_client", lambda: fake_client)

    try:
        assert wake.plan_wake(
            {"event": "goal_closing", "request_id": "r1", "is_last": True},
            {"request_id": "r1", "state": "waiting_user"}, "r1",
            {"goal_id": "g1", "status": "waiting_user"}, attempt_advanced=False,
        ) == wake.WakePlan(deliver="run", mode="report", objective=False)
        assert wake.plan_wake(
            {"event": "goal_continue", "request_id": "r1", "is_last": True},
            {"request_id": "r1", "state": "done"}, "r1",
            {"goal_id": "g1", "status": "paused"}, attempt_advanced=False,
        ).deliver != "run"

        g_live = await asyncio.to_thread(goal_mode.create, TID, "Analyze")
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="gc-stale", thread_id=TID, request_id=None,
                event="goal_continue", facts_json=json.dumps({"goal_id": g_live["goal_id"]}),
            )
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert created_runs == [] and state_updates == []
        async with store.database.read() as conn:
            assert await wake_outbox.has_undelivered(conn, TID) is False

        await asyncio.to_thread(goal_mode.set_status, TID, "active")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(
                tx, notice_id="gclose-stale", thread_id=TID, request_id=None, event="goal_closing",
            )
            await wake_outbox.enqueue(tx, notice_id="gc-live", thread_id=TID, request_id=None, event="goal_continue")
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(created_runs) == 1
        msg = created_runs[0]["input"]["messages"][0]
        assert msg["additional_kwargs"]["system_event"]["kind"] == "goal_continue"
        assert msg["additional_kwargs"]["system_event"]["mode"] == "continue"

        created_runs.clear()
        await asyncio.to_thread(goal_mode.set_status, TID, "complete")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(tx, notice_id="gclose-ok", thread_id=TID, request_id=None, event="goal_closing")
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(created_runs) == 1
        cmsg = created_runs[0]["input"]["messages"][0]
        assert cmsg["additional_kwargs"]["system_event"]["kind"] == "goal_closing"
        assert cmsg["additional_kwargs"]["system_event"]["mode"] == "report"
        assert "complete" in cmsg["content"].lower()
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_pending_claims_with_completed_segment_query(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        g1 = await asyncio.to_thread(goal_mode.create, TID, "Goal one")
        g2 = await asyncio.to_thread(goal_mode.create, "22222222-2222-2222-2222-222222222222", "Goal two")
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-seg", "thread_id": TID, "opened_by": "goal", "state": "done",
            })
            await agent_segments.insert(tx, _seg_row(run_id="seg-done", request_id="req-seg"))
            r1 = await goals_repo.get(tx, g1["goal_id"])
            r2 = await goals_repo.get(tx, g2["goal_id"])
            assert r1 is not None and r2 is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "cl-with-seg", "goal_id": g1["goal_id"], "segment_run_id": "seg-done",
                "ledger_version": 0, "evidence_json": "{}", "signatures_json": "{}",
            }, expect_rev=int(r1["rev"]))
            await goals_repo.insert_claim(tx, {
                "claim_id": "cl-no-seg", "goal_id": g2["goal_id"], "segment_run_id": "seg-missing",
                "ledger_version": 0, "evidence_json": "{}", "signatures_json": "{}",
            }, expect_rev=int(r2["rev"]))
        async with store.database.read() as conn:
            rows = await goals_repo.pending_claims_with_completed_segment(conn)
        assert [r["claim_id"] for r in rows] == ["cl-with-seg"]
    finally:
        await store.close()
