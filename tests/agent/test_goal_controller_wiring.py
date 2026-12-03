"""Stage 2 tests for goal_controller request_scope wiring, tx atomicity, and worker removal."""
from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph

from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import (
    continuation,
    goal_controller,
    goal_ledger,
    goal_verify,
    hooks,
    reason_steps,
    request_scope,
    request_state,
    run_wake,
    thread_stop,
    wake,
    wake_delivery,
)
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent.finalize import make_finalize_node
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.agent.state import AgentState
from topdown_agent.models.errors import ModelCallError
from topdown_agent.obs.usage import Usage
from topdown_agent.repos import agent_requests, agent_segments, wake_outbox
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import session_data, session_delete, state_db

TID = "11111111-1111-1111-1111-111111111111"


def _seg_row(run_id: str, request_id: str) -> dict:
    return {
        "run_id": run_id, "request_id": request_id, "thread_id": TID,
        "segment_kind": "goal_continue", "segment_mode": "continue",
        "started_at": "2027-01-01T00:00:00Z", "ended_at": "2027-01-01T00:01:00Z",
        "duration_ms": 60_000, "exit": "reply_done", "exit_code": None,
        "checks_fired_json": "[]", "memory_ops_json": "[]",
        "waiting_run_ids_json": "[]", "submitted_run_ids_json": "[]",
        "subagent_task_ids_json": "[]", "request_model": None,
        "response_models_json": "[]", "provider": None,
        "llm_calls": 0, "tool_calls": 0, "tool_calls_by_name_json": "{}",
        "tool_errors": 0, "error_kinds_json": "{}", "max_repeat_call": 0,
        "repeat_fingerprint": None, "input_tokens": 0, "output_tokens": 0,
        "cache_read_tokens": 0, "approvals_requested": 0,
        "anomaly_flags_json": "[]", "app_version": "test",
    }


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
async def test_segment_end_exception_before_commit_rolls_back_all_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §10 #4 / D-522 #3: failure right before commit rolls back segment, request, goal, outbox."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Analyze proteomics", origin="u-init")

        class _InjectedCommitBoom(RuntimeError):
            pass

        orig_enqueue = wake_outbox.enqueue

        async def _boom_after_writes(tx, *args, **kwargs):
            await orig_enqueue(tx, *args, **kwargs)
            raise _InjectedCommitBoom("simulated crash before commit")

        monkeypatch.setattr(wake_outbox, "enqueue", _boom_after_writes)

        async def _work(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.input_tokens = 300
            seg.counters.output_tokens = 100
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="ok")]}

        builder = StateGraph(AgentState)
        builder.add_node("work", _work)
        builder.add_edge(START, "work")
        graph = request_scope.compile_agent_graph(builder, database=store.database)

        with pytest.raises(_InjectedCommitBoom):
            await graph.ainvoke(
                {"messages": [HumanMessage(id="u-atom", content="Start")]},
                {"configurable": {"thread_id": TID}, "run_id": "run-atom-1"},
            )
        async with store.database.read() as conn:
            assert await agent_segments.get_by_run_id(conn, "run-atom-1") is None
            req = await agent_requests.latest(conn, TID)
            assert req is None or req["state"] == "working"
            assert await wake_outbox.has_undelivered(conn, TID) is False
        loaded = goal_mode.load(TID)
        assert loaded is not None and loaded["turns"] == 0 and loaded["tokens"] == 0
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_controller_runs_in_close_on_error_and_recursion_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L1 A17: request_scope._close sees inserted agent_segment row and handles errors."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Analyze proteomics", origin="u-init")

        async def _hit_rec(_state, config):
            request_scope.segments.current(config).counters.input_tokens = 200
            raise GraphRecursionError("limit")

        b1 = StateGraph(AgentState)
        b1.add_node("work", _hit_rec)
        b1.add_edge(START, "work")
        g1 = request_scope.compile_agent_graph(b1, database=store.database)
        with pytest.raises(GraphRecursionError):
            await g1.ainvoke(
                {"messages": [HumanMessage(id="u-rec", content="Go")]},
                {"configurable": {"thread_id": TID}, "run_id": "run-rec-1"},
            )
        async with store.database.read() as conn:
            assert await agent_segments.get_by_run_id(conn, "run-rec-1") is not None
            assert await wake_outbox.has_undelivered(conn, TID) is True
        assert goal_mode.load(TID)["tokens"] == 200

        async def _hit_llm(_state, config):
            raise ModelCallError("rate_limit", retry_owner="none", retry_after_s=30.0)

        import time as _time

        before_rl = _time.time()
        b2 = StateGraph(AgentState)
        b2.add_node("work", _hit_llm)
        b2.add_edge(START, "work")
        g2 = request_scope.compile_agent_graph(b2, database=store.database)
        with pytest.raises(ModelCallError):
            await g2.ainvoke(
                {"messages": [HumanMessage(id="u-llm", content="Go again")]},
                {"configurable": {"thread_id": TID}, "run_id": "run-llm-1"},
            )
        paused = goal_mode.load(TID)
        assert paused["status"] == "paused" and paused["cause"] == "model_unavailable"
        assert paused.get("retry_after") is not None
        assert before_rl + 29.0 <= paused["retry_after"] <= before_rl + 35.0
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_merged_wake_continue_and_two_jobs_interleaved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §10 #1, #2 & §8.2 #3: two jobs interleaved open 1 merged wake+continue segment."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        g = await asyncio.to_thread(goal_mode.create, TID, "Analyze interleaved jobs")

        injected_seen: list[str] = []
        monkeypatch.setattr(hooks, "gather_injections", AsyncMock(side_effect=lambda *_a: []))

        async def _run_seg(state, config):
            seg = request_scope.segments.current(config)
            ctx = await reason_steps.segment_view(state, config)
            hook_out = reason_steps.HookOutcome(
                blocked_command=None, gate_base={}, hook_ctx=SimpleNamespace(config=config),
                ctx_all={}, ctx_update={}, injected_blocks=(),
            )
            injected_seen.extend(await reason_steps.assemble_injections(ctx, None, hook_out))
            seg.counters.input_tokens = 150
            seg.counters.output_tokens = 50
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="reported")]}

        builder = StateGraph(AgentState)
        builder.add_node("work", _run_seg)
        builder.add_edge(START, "work")
        compiled = request_scope.compile_agent_graph(builder, database=store.database)

        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-jobs", "thread_id": TID, "opened_by": "user",
                "user_message_id": "m-jobs", "state": "waiting_background",
            })
            await tx.execute(
                "INSERT INTO runs (run_id, kind, panel, job_group_id, thread_id, request_id, state, "
                "notify, submitted_at) VALUES "
                "('j1', 'workflow', 'bottom-up', 'grp-1', ?, 'req-jobs', 'COMPLETED', 1, '2027-01-01T00:00:00Z'),"
                "('j2', 'workflow', 'bottom-up', 'grp-2', ?, 'req-jobs', 'RUNNING', 1, '2027-01-01T00:00:00Z')",
                (TID, TID),
            )
            await wake_outbox.enqueue(
                tx, notice_id="n-j1", thread_id=TID, request_id="req-jobs", run_id="j1",
                event="final", facts_json=json.dumps({"job_id": "j1", "status": "COMPLETED"}),
            )
            await tx.execute("UPDATE runs SET state = 'COMPLETED' WHERE run_id = 'j2'")
            await wake_outbox.enqueue(
                tx, notice_id="n-j2", thread_id=TID, request_id="req-jobs", run_id="j2",
                event="final", facts_json=json.dumps({"job_id": "j2", "status": "COMPLETED"}),
            )

        fake_client, created_runs, updates = _fake_delivery_client()
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(updates) == 1 and len(created_runs) == 1
        msg = created_runs[0]["input"]["messages"][0]
        sys_ev = msg["additional_kwargs"]["system_event"]
        assert sys_ev["kind"] == "run_wake" and sys_ev["mode"] == "continue"
        assert "j1" in msg["content"] or "j2" in msg["content"] or "COMPLETED" in msg["content"]

        await compiled.ainvoke(
            created_runs[0]["input"], {"configurable": {"thread_id": TID}, "run_id": "run-merged-1"},
        )
        assert any("## Active goal" in b and "Analyze interleaved jobs" in b for b in injected_seen)
        assert any("## Continue" in b or "## 继续" in b for b in injected_seen)
        async with store.database.read() as conn:
            segs = await agent_segments.for_request(conn, "req-jobs")
        assert len(segs) == 1 and segs[0]["run_id"] == "run-merged-1"
        after = goal_mode.load(TID)
        assert after is not None and after["goal_id"] == g["goal_id"]
        assert after["turns"] == 1 and after["tokens"] == 200
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_crash_before_continuation_delivers_once_and_user_priority_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §8.2 #5 & §10 #3, #5: crash before continuation delivers once with idempotent turns."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Analyze crash recovery")

        async def _seg(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.input_tokens = 100
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="ok")]}

        b = StateGraph(AgentState)
        b.add_node("work", _seg)
        b.add_edge(START, "work")
        compiled = request_scope.compile_agent_graph(b, database=store.database)

        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u-c1", content="Start")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-c-user"},
        )
        assert goal_mode.load(TID)["turns"] == 0
        async with store.database.read() as conn:
            pending = await wake_outbox.pending(conn, thread_id=TID)
        assert [r["event"] for r in pending] == ["goal_continue"]

        fake_client, created_runs, _ = _fake_delivery_client()
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(created_runs) == 1

        await compiled.ainvoke(
            created_runs[0]["input"], {"configurable": {"thread_id": TID}, "run_id": "run-c-cont"},
        )
        assert goal_mode.load(TID)["turns"] == 1
        async with store.database.read() as conn:
            row = await agent_segments.get_by_run_id(conn, "run-c-cont")
        replayed = goal_controller.account(goal_mode.load(TID), dict(row))
        assert replayed["turns"] == 1 and replayed["tokens"] == 200
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_ra2_4_user_message_beats_pending_goal_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-542 ra2-4 / L7 §10 #3: racing user run preempts pending goal_continue and runs first."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Prioritize user")
        fake_client, created_runs, _ = _fake_delivery_client()
        busy_client = SimpleNamespace(
            runs=SimpleNamespace(
                list=AsyncMock(return_value=[{"run_id": "u-active", "status": "running"}]),
                create=fake_client.runs.create,
            ),
            threads=fake_client.threads,
        )
        res = await wake_delivery.deliver_pending(
            store.database, client=busy_client, get_store=lambda: store, thread_id=TID,
        )
        assert res.get("busy") == 1 and created_runs == []

        async def _user_seg(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.input_tokens = 80
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="user handled")]}

        b = StateGraph(AgentState)
        b.add_node("work", _user_seg)
        b.add_edge(START, "work")
        compiled = request_scope.compile_agent_graph(b, database=store.database)
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u-prio", content="Handle this first")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-user-first"},
        )
        assert goal_mode.load(TID)["turns"] == 0 and goal_mode.load(TID)["tokens"] == 80
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(created_runs) == 1
        await compiled.ainvoke(
            created_runs[0]["input"], {"configurable": {"thread_id": TID}, "run_id": "run-cont-after"},
        )
        async with store.database.read() as conn:
            u_row = await agent_segments.get_by_run_id(conn, "run-user-first")
            c_row = await agent_segments.get_by_run_id(conn, "run-cont-after")
        assert u_row is not None and c_row is not None and u_row["ended_at"] <= c_row["started_at"]
        assert u_row["segment_kind"] == "user" and c_row["segment_kind"] == "goal_continue"
        assert goal_mode.load(TID)["turns"] == 1
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_verification_pause_end_and_restart_pending_claim_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §8.2 #1, #2: pause/end during verify does not overwrite status; resume recovers claim."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        g = await asyncio.to_thread(goal_mode.create, TID, "Verify goal")
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-v", "thread_id": TID, "opened_by": "goal", "state": "done",
            })
            await agent_segments.insert(tx, _seg_row("run-v-1", "req-v"))
            gr = await goals_repo.get(tx, g["goal_id"])
            assert gr is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "cl-restart", "goal_id": g["goal_id"], "segment_run_id": "run-v-1",
                "ledger_version": 0, "evidence_json": "{}", "signatures_json": "{}",
            }, expect_rev=int(gr["rev"]))

        async def _fake_verify(db, *, goal_row, claim_row, workspace):
            return goal_verify.ClaimVerifyResult(
                claim_id=str(claim_row["claim_id"]), claim_state="failed", proposed_label=None,
                needs_user=False, requirements=(),
                failures=(goal_verify.FailureRecord(None, "MISSING", "not ready"),),
                feedback_text="Missing deliverable",
            )

        monkeypatch.setattr(goal_verify, "verify_claim", _fake_verify)
        kicked: list[str | None] = []
        monkeypatch.setattr(wake_delivery, "kick", lambda tid=None: kicked.append(tid))

        assert await goal_mode.resume() >= 1
        assert TID in kicked
        async with store.database.read() as conn:
            pending = await wake_outbox.pending(conn, thread_id=TID)
        assert [r["event"] for r in pending] == ["goal_continue"]

        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
        async with store.database.write() as tx:
            gr2 = await goals_repo.get(tx, g["goal_id"])
            assert gr2 is not None
            await goals_repo.insert_claim(tx, {
                "claim_id": "cl-paused", "goal_id": g["goal_id"], "segment_run_id": "run-v-1",
                "ledger_version": 0, "evidence_json": "{}", "signatures_json": "{}",
            }, expect_rev=int(gr2["rev"]))

        async def _pass_verify(db, *, goal_row, claim_row, workspace):
            return goal_verify.ClaimVerifyResult(
                claim_id=str(claim_row["claim_id"]), claim_state="passed", proposed_label="complete",
                needs_user=False, requirements=(), failures=(),
            )

        await goal_verify.verify_and_apply_pending_claim(
            store.database, goal_id=g["goal_id"], workspace=tmp_path, verifier=_pass_verify,
        )
        assert goal_mode.load(TID)["status"] == "paused"
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_escalated_waiting_user_then_resume_opens_goal_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-522 #1, #4: ESCALATED puts goal waiting_user(repeat_call)+closing; resume opens continue."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Handle escalation")

        step = {"n": 0}

        async def _esc(_state, config):
            step["n"] += 1
            if step["n"] == 1:
                request_scope.segments.current(config).outcome = request_scope.SegmentOutcome(
                    SegmentExit.WAITING_USER, ExitCode.ESCALATED,
                )
                return {}
            request_scope.segments.current(config).exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="resumed ok")]}

        b = StateGraph(AgentState)
        b.add_node("work", _esc)
        b.add_edge(START, "work")
        g = request_scope.compile_agent_graph(b, database=store.database)
        await g.ainvoke(
            {"messages": [HumanMessage(id="u-esc", content="Go")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-esc-1"},
        )
        loaded = goal_mode.load(TID)
        assert loaded["status"] == "waiting_user" and loaded["wait_kind"] == "repeat_call"
        assert loaded["wait_params"]["exit_code"] == ExitCode.ESCALATED

        with pytest.raises(request_state.IllegalRequestTransition):
            async with store.database.write() as tx:
                req = await agent_requests.latest(tx, TID)
                await agent_requests.transition(
                    tx, req["request_id"],
                    request_state.OpenSegment(
                        "r-fail", SegmentKind.GOAL_CONTINUE, "2027-01-01T00:02:00Z", goal_active=False,
                    ),
                    expect_rev=req["rev"],
                )

        await asyncio.to_thread(goal_ledger.apply_api_patch_sync, TID, {
            "status": "active", "has_extend": False, "extend": None, "ledger": None, "accept_closure": False,
        })
        async with store.database.read() as conn:
            pending = await wake_outbox.pending(conn, thread_id=TID)
        assert any(r["event"] == "goal_continue" for r in pending)
        await g.ainvoke(
            {"messages": [HumanMessage(
                id=f"{wake.NOTICE_ID_PREFIX}resume", content="Continue",
                additional_kwargs={"system_event": {
                    "v": 1, "kind": "goal_continue", "mode": "continue", "request_id": "req-u-esc",
                }},
            )]},
            {"configurable": {"thread_id": TID}, "run_id": "run-esc-resume"},
        )
        async with store.database.read() as conn:
            req_after = await agent_requests.get(conn, "req-u-esc")
        assert req_after["state"] == "done" and req_after["current_run_id"] is None
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_session_delete_abort_preserves_outbox_and_forget_or_stop_clears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-522 #2: suspend+_abort delivers once; suspend+forget & stop_by_user clear outbox."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        g = await asyncio.to_thread(goal_mode.create, TID, "Deletion safety", origin="u-abort")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(tx, notice_id="gc-abort", thread_id=TID, request_id=None, event="goal_continue")
        kicks: list[str | None] = []
        monkeypatch.setattr(wake_delivery, "kick", lambda tid=None: kicks.append(tid))
        await goal_mode.suspend(TID)
        async with store.database.read() as conn:
            assert await wake_outbox.has_undelivered(conn, TID) is True

        sv = SimpleNamespace(store=store, client=object(), sweep_manager=AsyncMock())
        monkeypatch.setattr(run_wake, "resume", AsyncMock(return_value=0))
        await session_delete._abort(sv, TID, {})
        assert TID in kicks
        async with store.database.read() as conn:
            assert await wake_outbox.has_undelivered(conn, TID) is True

        fake_client, abort_runs, _ = _fake_delivery_client()
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        await wake_delivery.deliver_pending(store.database, client=fake_client, get_store=lambda: store, thread_id=TID)
        assert len(abort_runs) == 1

        async with store.database.write() as tx:
            await wake_outbox.enqueue(tx, notice_id="gc-stop", thread_id=TID, request_id=None, event="goal_continue")
        monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))
        await thread_stop.stop_by_user(TID)
        async with store.database.read() as conn:
            assert await wake_outbox.has_undelivered(conn, TID) is False

        await asyncio.to_thread(goal_mode.set_status, TID, "ended")
        await asyncio.to_thread(goal_mode.create, TID, "Forget cleanup")
        await asyncio.to_thread(goal_mode.set_status, TID, "ended")
        async with store.database.write() as tx:
            await wake_outbox.enqueue(tx, notice_id="gc-del", thread_id=TID, request_id=None, event="goal_continue")
        await goal_mode.forget(TID)
        inv = await session_data.collect(store, TID, with_sizes=False)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT OR IGNORE INTO roots (root_id, kind, abs_path, created_at) "
                "VALUES ('r-del', 'workspace', ?, '2027-01-01T00:00:00Z')",
                (str(tmp_path / "ws"),),
            )
            await tx.execute(
                "INSERT OR IGNORE INTO threads (thread_id, workspace_root_id, created_at) "
                "VALUES (?, 'r-del', '2027-01-01T00:00:00Z')", (TID,),
            )
        await session_data.delete_rows(store, TID, inv)
        async with store.database.read() as conn:
            assert await wake_outbox.has_undelivered(conn, TID) is False
        assert goal_mode.load(TID) is None and g["goal_id"] != ""
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_oneshot_finalize_check_adds_no_segment_and_worker_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §10 #6, #7 / D-542 ra2-4: goal suppresses reply_check; ordinary oneshot hits once with 1 seg."""
    from topdown_agent.agent import goal_store

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Check oneshot")
        monkeypatch.setattr(hooks, "dispatch_gate", AsyncMock(return_value=hooks.GateOutcome()))
        monkeypatch.setattr(run_wake, "pending_for", lambda _t: False)

        calls = {"n": 0, "checked": 0}

        def _check(*_a, **_k):
            calls["checked"] += 1
            return "Check missing output"

        monkeypatch.setattr(continuation, "reply_check", _check)

        async def _reason(_state):
            calls["n"] += 1
            return {"messages": [AIMessage(content="first" if calls["n"] == 1 else "second")]}

        adapter = SimpleNamespace(
            get_workspace_for_thread=AsyncMock(return_value=None),
            build_active_sweeps_block=AsyncMock(return_value=""),
        )
        builder = StateGraph(AgentState)
        builder.add_node("reason", _reason)
        builder.add_node("compact", lambda _s: {})
        builder.add_node("finalize", make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
        builder.add_edge(START, "reason")
        builder.add_edge("reason", "finalize")
        builder.add_conditional_edges("compact", lambda _s: "reason", {"reason": "reason"})
        compiled = request_scope.compile_agent_graph(builder, database=store.database)

        # Goal present -> ordinary=False, reply_check does NOT fire.
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u-chk-goal", content="Run")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-chk-goal"},
        )
        assert calls == {"n": 1, "checked": 0}
        async with store.database.read() as conn:
            g_rows = await agent_segments.for_request(conn, "req-u-chk-goal")
        assert len(g_rows) == 1 and g_rows[0]["checks_fired_json"] == "[]"

        # Goal ended -> ordinary=True, reply_check triggers once without adding a 'check' segment.
        await asyncio.to_thread(goal_store.end_goal, TID)
        await compiled.ainvoke(
            {"messages": [HumanMessage(id="u-chk-ord", content="Run")]},
            {"configurable": {"thread_id": TID}, "run_id": "run-chk-ord"},
        )
        assert calls == {"n": 3, "checked": 1}
        async with store.database.read() as conn:
            rows = await agent_segments.for_request(conn, "req-u-chk-ord")
        assert len(rows) == 1 and rows[0]["segment_kind"] == "user"
        assert "unkept_promise" in json.loads(rows[0]["checks_fired_json"])

        for removed in (
            "_supervise", "_busy", "_first_turn_is_the_users", "arm", "_workers", "_rearm",
            "POLL_SECONDS", "FIRST_TURN_GRACE_SECONDS", "book_call", "flush_pending",
            "_pending", "pending_tokens", "mark_cut", "TURN_KEY", "blocked_by_stop",
        ):
            assert not hasattr(goal_mode, removed), f"{removed} must be deleted from goal.py"
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_report_mode_paused_block_and_live_counters_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """L7 §5.5 & §9.2: report mode injects paused block; live SegmentCounters triggers CAP_TOKENS."""
    state_env(monkeypatch, tmp_path)
    g = await asyncio.to_thread(goal_mode.create, TID, "Paused report check", max_tokens=100)
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    paused_g = goal_mode.load(TID)

    seg = request_scope.Segment(thread_id=TID, run_id="run-rep-inj", kind=SegmentKind.WAKE, mode="report")
    request_scope.segments.register(seg)
    try:
        cfg = {"configurable": {"thread_id": TID}}
        ctx = reason_steps.SegCtx(
            thread_id=TID, approval_mode="auto", messages=[HumanMessage(content="w")],
            window_hint=None, is_new_user_turn=False, clear_denied={}, goal=paused_g,
            ordinary=False, lang="en", context_all={}, session_id="s-1",
            pending_approval=None, plan=None,
        )
        hook_out = reason_steps.HookOutcome(
            blocked_command=None, gate_base={}, hook_ctx=SimpleNamespace(config=cfg),
            ctx_all={}, ctx_update={}, injected_blocks=(),
        )
        monkeypatch.setattr(hooks, "gather_injections", AsyncMock(side_effect=lambda *_a: []))
        blocks = await reason_steps.assemble_injections(ctx, None, hook_out)
        assert any("paused" in b.lower() and "report" in b.lower() for b in blocks)

        await asyncio.to_thread(goal_mode.set_status, TID, "active")
        seg.mode = "continue"
        seg.counters.add_model_response("m", "m", "p", Usage(input_tokens=120, output_tokens=10, cache_read_tokens=0))
        brake = await reason_steps.compute_brake(replace(ctx, goal=goal_mode.load(TID)), cfg)
        assert brake is not None and brake.kind == "tokens" and brake.level == "hard"
        assert g["goal_id"] != ""
    finally:
        request_scope.segments.remove(seg)

    closing_seg = request_scope.Segment(
        thread_id=TID, run_id="run-closing-no-paused", kind=SegmentKind.GOAL_CLOSING, mode="report",
    )
    request_scope.segments.register(closing_seg)
    try:
        closing_blocks = await reason_steps.assemble_injections(
            replace(ctx, goal=paused_g), None, hook_out,
        )
        assert not any("paused goal" in b.lower() for b in closing_blocks)
    finally:
        request_scope.segments.remove(closing_seg)
        await state_db.aclose_stores()


async def _invoke_sys_node(db, run_id: str, req_id: str, fn, *, mode: str = "continue") -> None:
    kind = "run_wake" if mode == "report" else "goal_continue"
    b = StateGraph(AgentState)
    b.add_node("work", fn)
    b.add_edge(START, "work")
    compiled = request_scope.compile_agent_graph(b, database=db)
    await compiled.ainvoke(
        {"messages": [HumanMessage(
            id=f"{wake.NOTICE_ID_PREFIX}{run_id}", content="Go",
            additional_kwargs={"system_event": {"v": 1, "kind": kind, "mode": mode, "request_id": req_id}},
        )]},
        {"configurable": {"thread_id": TID}, "run_id": run_id},
    )


@pytest.mark.asyncio
async def test_mid_segment_update_goal_waiting_user_books_tokens_and_usage_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-541 rb-1: continue turning waiting_user via update_goal books active tokens & usage_final."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Wait via update_goal", origin="u-1")
        await asyncio.to_thread(
            goal_mode.update, TID, lambda g: g.__setitem__("block_reports", ["pre-1", "pre-2"]),
        )
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-wait", "thread_id": TID, "opened_by": "goal", "state": "done",
            })

        async def _leave_via_update_goal(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.add_model_response(
                "m", "m", "p", Usage(input_tokens=1000, output_tokens=200, cache_read_tokens=100),
            )
            await goal_ledger.execute_update_goal(None, config, {"action": "needs_user", "reason": "Need user file"})
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="waiting on user")]}

        async def _report_wake(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.add_model_response(
                "m", "m", "p", Usage(input_tokens=400, output_tokens=50, cache_read_tokens=0),
            )
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="report summary")]}

        await _invoke_sys_node(store.database, "run-mid-wait", "req-wait", _leave_via_update_goal)
        after_wait = goal_mode.load(TID)
        assert after_wait["status"] == "waiting_user" and after_wait["turns"] == 1
        assert after_wait["tokens"] == 1100 and after_wait["tokens_total_incl_cache"] == 1200
        assert after_wait["tokens_while_paused"] == 0
        assert after_wait["usage_final"]["turns"] == 1 and after_wait["usage_final"]["tokens"] == 1100
        assert after_wait["usage_final"]["tokens_total_incl_cache"] == 1200

        await _invoke_sys_node(store.database, "run-mid-rep", "req-wait", _report_wake, mode="report")
        after_rep = goal_mode.load(TID)
        assert after_rep["tokens"] == 1100 and after_rep["tokens_while_paused"] == 450
        assert after_rep["usage_final"]["tokens"] == 1100 and after_rep["turns"] == 1

        async with store.database.read() as conn:
            wait_row = dict(await agent_segments.get_by_run_id(conn, "run-mid-wait"))
        assert goal_controller.account(after_rep, wait_row) == after_rep
    finally:
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_mid_segment_patch_paused_books_active_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """D-541 rb-1: continue segment paused mid-turn via PATCH still books active tokens."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await asyncio.to_thread(goal_mode.create, TID, "Pause via PATCH", origin="u-2")
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-patch", "thread_id": TID, "opened_by": "goal", "state": "done",
            })

        async def _leave_via_patch(_state, config):
            seg = request_scope.segments.current(config)
            seg.counters.add_model_response(
                "m", "m", "p", Usage(input_tokens=600, output_tokens=100, cache_read_tokens=50),
            )
            await asyncio.to_thread(goal_ledger.apply_api_patch_sync, TID, {
                "status": "paused", "has_extend": False, "extend": None, "ledger": None, "accept_closure": False,
            })
            seg.exit_hint = request_scope.SegmentOutcome(SegmentExit.REPLY_DONE)
            return {"messages": [AIMessage(content="paused cleanly")]}

        await _invoke_sys_node(store.database, "run-mid-patch", "req-patch", _leave_via_patch)
        after_patch = goal_mode.load(TID)
        assert after_patch["status"] == "paused" and after_patch["cause"] == "user"
        assert after_patch["turns"] == 1 and after_patch["tokens"] == 650
        assert after_patch["tokens_total_incl_cache"] == 700 and after_patch["tokens_while_paused"] == 0
    finally:
        await store.close()
        await state_db.aclose_stores()
