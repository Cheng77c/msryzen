"""Acceptance tests for L7 §4 progress fingerprint, verified wait, repeat call, and stuck detection."""
from __future__ import annotations

import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psutil
import pytest

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_controller, goal_progress, goal_state, wake_delivery
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import run_table, state_db
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from topdown_agent.service.models import ToolResult
from topdown_agent.workspace import ledger as ws_ledger

TID = "thread-progress"


def _ts(offset_s: float = 0.0) -> str:
    return isoformat_z(datetime.now(UTC) + timedelta(seconds=offset_s))


async def _snap(created: dict[str, Any], ws: Any = None) -> dict[str, Any]:
    return await goal_progress.capture_state_snapshot(
        TID, created["goal_id"], created_at=created["created_at"], workspace=ws,
    )


async def _seed_workflow_run(
    store: Any,
    ws: Any,
    *,
    run_id: str,
    job_group_id: str,
    node_id: str,
    input_path: Any,
    params: dict[str, Any],
    final_state: str,
    submitted_offset_s: float = 0.0,
    owner_pid: int | None = None,
    owner_ctime: float | None = None,
) -> None:
    await store.ensure_lineage_root("root-main", str(input_path), thread_id=TID)
    specs = [InputSpec(path=str(input_path), input_type=InputType.PRIMARY, name="raw")]
    async with store.database.write() as tx:
        await run_table.insert_run(
            tx, run_id=run_id, job_group_id=job_group_id, thread_id=TID,
            panel="top-down", state=run_table.RUNNING, submitted_at=_ts(submitted_offset_s),
        )
        if owner_pid is not None:
            await tx.execute(
                "UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = ?",
                (owner_pid, owner_ctime, run_id),
            )
    out_dir = ws / ".msryzen" / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    await store.insert_node(
        NodeFact(
            node_id=node_id, root_id="root-main", parent_node_id=None,
            job_group_id=job_group_id, tool="topfd", inputs=specs, params=params,
            output_dir=str(out_dir),
        )
    )
    await store.update_node_running(node_id, run_id)
    if final_state == run_table.COMPLETED:
        out_file = out_dir / "result.msalign"
        out_file.write_text("msalign\n", encoding="utf-8")
        await store.finalize_node(
            node_id,
            ToolResult(
                tool="topfd", run_id=run_id, status="completed", output_dir=str(out_dir),
                output_files=(str(out_file),), params_used=params, exit_code=0,
                started_at=_ts(submitted_offset_s), finished_at=_ts(submitted_offset_s + 1.0),
                duration_seconds=1.0,
            ),
        )
    elif final_state == run_table.FAILED:
        await store.finalize_node(
            node_id,
            ToolResult(
                tool="topfd", run_id=run_id, status="failed", output_dir=str(out_dir),
                output_files=(), params_used=params, exit_code=1,
                error_code="TOOL_FAILED", error_message="failed",
                started_at=_ts(submitted_offset_s), finished_at=_ts(submitted_offset_s + 1.0),
                duration_seconds=1.0,
            ),
        )
    if final_state in run_table.FINAL_STATES:
        async with store.database.write() as tx:
            await run_table.apply_transition(tx, run_id, final_state)


async def _insert_segment(
    store: Any,
    *,
    run_id: str,
    req_id: str = "req-1",
    exit_name: str = "reply_done",
    waiting_ids: list[str] | None = None,
    max_repeat_call: int = 0,
    repeat_fingerprint: str | None = None,
    tool_calls: int = 1,
) -> None:
    now = _ts()
    async with store.database.write() as tx:
        await tx.execute(
            "INSERT OR IGNORE INTO agent_request "
            "(request_id, thread_id, state, opened_by, created_at, updated_at) "
            "VALUES (?, ?, 'done', 'goal', ?, ?)",
            (req_id, TID, now, now),
        )
        await agent_segments.insert(
            tx,
            {
                "run_id": run_id,
                "request_id": req_id,
                "thread_id": TID,
                "segment_kind": "goal_continue",
                "segment_mode": "continue",
                "started_at": now,
                "ended_at": now,
                "duration_ms": 100,
                "exit": exit_name,
                "waiting_run_ids_json": json.dumps(waiting_ids or []),
                "tool_calls": tool_calls,
                "max_repeat_call": max_repeat_call,
                "repeat_fingerprint": repeat_fingerprint,
                "app_version": "0.1.0",
            },
        )


def _make_worker_client(on_turn: Any) -> Any:
    messages: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []

    class _Runs:
        async def list(self, thread_id: str, limit: int = 10, offset: int = 0) -> list[dict[str, Any]]:
            return list(reversed(runs))[offset : offset + limit]

        async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
            msg = kw["input"]["messages"][0]
            messages.append({"type": "human", "id": msg["id"], "content": msg["content"]})
            n = len(runs) + 1
            out = on_turn(n, msg, messages) or {}
            if out.get("ai_messages"):
                messages.extend(out["ai_messages"])
            else:
                messages.append({"type": "ai", "id": f"ai-{n}", "content": out.get("text", "working")})
            run = {
                "run_id": out.get("run_id", f"seg-{n}"),
                "status": out.get("status", "success"),
                "created_at": _ts(),
                "kwargs": {"input": kw["input"]},
            }
            runs.append(run)
            return {"run_id": run["run_id"]}

        async def join(self, thread_id: str, run_id: str) -> dict[str, Any]:
            return {}

        async def get(self, thread_id: str, run_id: str) -> dict[str, Any]:
            return next(r for r in runs if r["run_id"] == run_id)

    class _Threads:
        async def get(self, thread_id: str) -> dict[str, Any]:
            return {"metadata": {}}

        async def get_state(self, thread_id: str) -> dict[str, Any]:
            return {"values": {"messages": messages}, "tasks": []}

    sdk = SimpleNamespace(runs=_Runs(), threads=_Threads())
    sdk.messages = messages
    sdk.runs_list = runs
    return sdk


@pytest.mark.asyncio
async def test_resubmitting_completed_or_running_run_is_not_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-DATA-1")
        created = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")
        snap0 = await _snap(created, ws)

        await _seed_workflow_run(
            store, ws, run_id="r1", job_group_id="jg-1", node_id="n1",
            input_path=raw, params={"k": 1}, final_state=run_table.COMPLETED, submitted_offset_s=1.0,
        )
        snap1 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap0, snap1).has_progress is True

        await _seed_workflow_run(
            store, ws, run_id="r2", job_group_id="jg-2", node_id="n2",
            input_path=raw, params={"k": 1}, final_state=run_table.COMPLETED, submitted_offset_s=2.0,
        )
        snap2 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap1, snap2).has_progress is False

        await _seed_workflow_run(
            store, ws, run_id="r3", job_group_id="jg-3", node_id="n3",
            input_path=raw, params={"k": 2}, final_state=run_table.RUNNING, submitted_offset_s=3.0,
        )
        snap3 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap2, snap3).has_progress is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_inplace_input_rewrite_after_completed_run_makes_rerun_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-V1")
        goal = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")

        await _seed_workflow_run(
            store, ws, run_id="r1", job_group_id="jg-1", node_id="n1",
            input_path=raw, params={"k": 1}, final_state=run_table.COMPLETED, submitted_offset_s=1.0,
        )
        facts1 = await goal_progress.gather_turn_facts(
            TID, goal, run_id=None, messages=[], after_message_id=None, workspace=ws,
        )
        assert goal_progress.apply_turn_accounting(goal, facts1) is None
        assert goal["stall_streak"] == 0

        # Rewrite input in place on turn 2; recorded fingerprint for r1 must keep v1.
        st = raw.stat()
        raw.write_bytes(b"RAW-V2-UPDATED")
        os.utime(raw, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        facts2 = await goal_progress.gather_turn_facts(
            TID, goal, run_id=None, messages=[], after_message_id=None, workspace=ws,
        )
        assert goal_progress.apply_turn_accounting(goal, facts2) is None
        assert goal["stall_streak"] == 1

        # Re-submitting with same params against rewritten input on turn 3 must count as progress.
        await _seed_workflow_run(
            store, ws, run_id="r2", job_group_id="jg-2", node_id="n2",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=2.0,
        )
        facts3 = await goal_progress.gather_turn_facts(
            TID, goal, run_id=None, messages=[], after_message_id=None, workspace=ws,
        )
        assert goal_progress.apply_turn_accounting(goal, facts3) is None
        assert goal["stall_streak"] == 0
    finally:
        await store.close()


async def _run_accounting_turn(goal: dict[str, Any], ws: Any) -> None:
    facts = await goal_progress.gather_turn_facts(
        TID, goal, run_id=None, messages=[], after_message_id=None, workspace=ws,
    )
    assert goal_progress.apply_turn_accounting(goal, facts) is None


@pytest.mark.asyncio
async def test_excluded_duplicate_running_run_terminal_and_outputs_not_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-DATA")
        goal = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")

        await _seed_workflow_run(
            store, ws, run_id="r1", job_group_id="jg-1", node_id="n1",
            input_path=raw, params={"k": 1}, final_state=run_table.COMPLETED, submitted_offset_s=1.0,
        )
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 0

        await _seed_workflow_run(
            store, ws, run_id="r2", job_group_id="jg-2", node_id="n2",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=2.0,
        )
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 1
        assert "r2" in (goal["progress_snapshot"].get("excluded_run_ids") or ())

        # Transitioning excluded r2 to COMPLETED (with its node output) must not reset stall_streak.
        out_dir = ws / ".msryzen" / "runs" / "r2"
        out_file = out_dir / "result.msalign"
        out_file.write_text("dup-out\n", encoding="utf-8")
        await store.finalize_node(
            "n2",
            ToolResult(
                tool="topfd", run_id="r2", status="completed", output_dir=str(out_dir),
                output_files=(str(out_file),), params_used={"k": 1}, exit_code=0,
                started_at=_ts(2.0), finished_at=_ts(3.0), duration_seconds=1.0,
            ),
        )
        async with store.database.write() as tx:
            await run_table.apply_transition(tx, "r2", run_table.COMPLETED)
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 2
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_async_second_retry_running_and_terminal_not_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-DATA")
        goal = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")

        await _seed_workflow_run(
            store, ws, run_id="f1", job_group_id="jg-f1", node_id="nf1",
            input_path=raw, params={"k": 9}, final_state=run_table.FAILED, submitted_offset_s=1.0,
        )
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 0

        await _seed_workflow_run(
            store, ws, run_id="f2", job_group_id="jg-f2", node_id="nf2",
            input_path=raw, params={"k": 9}, final_state=run_table.FAILED, submitted_offset_s=2.0,
        )
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 0

        await _seed_workflow_run(
            store, ws, run_id="f3", job_group_id="jg-f3", node_id="nf3",
            input_path=raw, params={"k": 9}, final_state=run_table.RUNNING, submitted_offset_s=3.0,
        )
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 1
        assert "f3" in (goal["progress_snapshot"].get("excluded_run_ids") or ())

        async with store.database.write() as tx:
            await run_table.apply_transition(tx, "f3", run_table.FAILED)
        await _run_accounting_turn(goal, ws)
        assert goal["stall_streak"] == 2
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_resubmitting_same_params_while_run_still_running_is_not_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-DATA")
        created = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")
        snap0 = await _snap(created, ws)

        await _seed_workflow_run(
            store, ws, run_id="r1-run", job_group_id="jg-r1", node_id="nr1",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=1.0,
        )
        snap1 = await goal_progress.capture_state_snapshot(
            TID, created["goal_id"], created_at=created["created_at"], workspace=ws, prev_snapshot=snap0,
        )
        assert goal_progress.evaluate_progress(snap0, snap1).has_progress is True

        await _seed_workflow_run(
            store, ws, run_id="r2-run", job_group_id="jg-r2", node_id="nr2",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=2.0,
        )
        snap2 = await goal_progress.capture_state_snapshot(
            TID, created["goal_id"], created_at=created["created_at"], workspace=ws, prev_snapshot=snap1,
        )
        assert goal_progress.evaluate_progress(snap1, snap2).has_progress is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_failed_run_first_retry_counts_as_progress_second_retry_does_not(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW-DATA")
        created = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")
        snap0 = await _snap(created, ws)

        await _seed_workflow_run(
            store, ws, run_id="f1", job_group_id="jg-f1", node_id="nf1",
            input_path=raw, params={"k": 9}, final_state=run_table.FAILED, submitted_offset_s=1.0,
        )
        snap1 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap0, snap1).has_progress is True

        await _seed_workflow_run(
            store, ws, run_id="f2", job_group_id="jg-f2", node_id="nf2",
            input_path=raw, params={"k": 9}, final_state=run_table.FAILED, submitted_offset_s=2.0,
        )
        snap2 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap1, snap2).has_progress is True

        await _seed_workflow_run(
            store, ws, run_id="f3", job_group_id="jg-f3", node_id="nf3",
            input_path=raw, params={"k": 9}, final_state=run_table.FAILED, submitted_offset_s=3.0,
        )
        snap3 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap2, snap3).has_progress is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_running_to_completed_run_counts_as_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "sample.mzML"
        raw.write_bytes(b"RAW")
        created = await asyncio.to_thread(goal_mode.create, TID, "Analyze sample")
        await _seed_workflow_run(
            store, ws, run_id="r-prog", job_group_id="jg-p", node_id="np",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=1.0,
        )
        snap_running = await _snap(created, ws)
        async with store.database.write() as tx:
            await run_table.apply_transition(tx, "r-prog", run_table.COMPLETED)
        snap_done = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap_running, snap_done).has_progress is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_report_rewrite_counts_as_progress_while_reads_and_unrelated_files_do_not(
    tmp_path, monkeypatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        created = await asyncio.to_thread(goal_mode.create, TID, "Write report")
        snap0 = await _snap(created, ws)

        report = ws / "report.md"
        report.write_text("# Draft 1\n", encoding="utf-8")
        ws_ledger.record_write(ws, TID, report, "write_file")
        snap1 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap0, snap1).has_progress is True

        # Modifying an untracked large workspace file does not affect state fingerprint S.
        unrelated = ws / "huge_untracked.bin"
        unrelated.write_bytes(b"X" * 4096)
        snap2 = await _snap(created, ws)
        assert snap2["digest"] == snap1["digest"]
        assert goal_progress.evaluate_progress(snap1, snap2).has_progress is False

        st = report.stat()
        report.write_text("# Draft 2 with updated analysis\n", encoding="utf-8")
        os.utime(report, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
        snap3 = await _snap(created, ws)
        assert goal_progress.evaluate_progress(snap2, snap3).has_progress is True
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_claim_failure_count_alone_is_not_progress(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TID)
        created = await asyncio.to_thread(goal_mode.create, TID, "Check requirement")
        gid = created["goal_id"]
        adapter = SimpleNamespace(_workspace_root=tmp_path)
        tools = {t.name: t for t in build_goal_tools(adapter)}
        cfg = {"configurable": {"thread_id": TID}}
        await tools["update_goal"].ainvoke(
            {
                "action": "set_requirements",
                "requirements": [{
                    "id": "R1", "excerpt": "Check requirement", "source": "objective",
                    "check_kind": "run", "acceptance": "Run completes",
                }],
            },
            config=cfg,
        )
        snap_frozen = await _snap(created)

        now = _ts(1.0)
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT INTO goal_claim (claim_id, goal_id, segment_run_id, ledger_version, evidence_json, "
                "signatures_json, state, failures_json, claimed_at, verified_at) "
                "VALUES ('c1', ?, 'seg-1', 0, '[]', '{}', 'failed', ?, ?, ?)",
                (gid, json.dumps([{"req_id": "R1", "code": "run_not_terminal"}]), now, now),
            )
            await tx.execute(
                "UPDATE goal_requirement SET status = 'failed', updated_at = ? WHERE goal_id = ? AND req_id = 'R1'",
                (now, gid),
            )
        snap_failed_1 = await _snap(created)
        assert goal_progress.evaluate_progress(snap_frozen, snap_failed_1).has_progress is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_verified_wait_process_liveness_self_pid_reuse_and_queued(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-prog", "thread_id": TID, "state": "working", "opened_by": "goal",
            })
        raw = ws / "raw.mzML"
        raw.write_bytes(b"RAW")
        my_pid = os.getpid()
        my_ctime = psutil.Process(my_pid).create_time()

        await _seed_workflow_run(
            store, ws, run_id="r-live-self", job_group_id="jg-ls", node_id="nls",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING,
            owner_pid=my_pid, owner_ctime=my_ctime,
        )
        await _seed_workflow_run(
            store, ws, run_id="r-pid-reused", job_group_id="jg-pr", node_id="npr",
            input_path=raw, params={"k": 2}, final_state=run_table.RUNNING,
            owner_pid=my_pid, owner_ctime=my_ctime - 3600.0,
        )
        await _seed_workflow_run(
            store, ws, run_id="r-queued", job_group_id="jg-q", node_id="nq",
            input_path=raw, params={"k": 3}, final_state=run_table.RUNNING,
            owner_pid=my_pid, owner_ctime=my_ctime,
        )
        async with store.database.write() as tx:
            await tx.execute("UPDATE runs SET state = 'QUEUED' WHERE run_id = 'r-queued'")

        await _insert_segment(
            store, run_id="seg-live", req_id="req-1", exit_name="waiting_background", waiting_ids=["r-live-self"],
        )
        await _insert_segment(
            store, run_id="seg-reused", req_id="req-1", exit_name="waiting_background", waiting_ids=["r-pid-reused"],
        )
        await _insert_segment(
            store, run_id="seg-queued", req_id="req-1", exit_name="waiting_background", waiting_ids=["r-queued"],
        )
        await _insert_segment(
            store, run_id="seg-reply", req_id="req-1", exit_name="reply_done", waiting_ids=["r-live-self"],
        )

        async with store.database.read() as conn:
            live_row = await agent_segments.get_by_run_id(conn, "seg-live")
            assert await goal_progress.is_verified_wait(conn, live_row) is True
            reused_row = await agent_segments.get_by_run_id(conn, "seg-reused")
            assert await goal_progress.is_verified_wait(conn, reused_row) is False
            queued_row = await agent_segments.get_by_run_id(conn, "seg-queued")
            assert await goal_progress.is_verified_wait(conn, queued_row) is False
            reply_row = await agent_segments.get_by_run_id(conn, "seg-reply")
            assert await goal_progress.is_verified_wait(conn, reply_row) is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_verified_wait_rejects_nonexistent_pid(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-prog", "thread_id": TID, "state": "working", "opened_by": "goal",
            })
        raw = ws / "raw.mzML"
        raw.write_bytes(b"RAW")
        base_pid = max(psutil.pids()) + 1000
        dead_pid = next(p for p in range(base_pid, base_pid + 4000) if not psutil.pid_exists(p))
        my_ctime = psutil.Process(os.getpid()).create_time()
        assert goal_progress.is_owner_alive(dead_pid, my_ctime) is False
        await _seed_workflow_run(
            store, ws, run_id="r-dead-pid", job_group_id="jg-dp", node_id="ndp",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING,
            owner_pid=dead_pid, owner_ctime=my_ctime,
        )
        await _insert_segment(
            store, run_id="seg-dead-pid", req_id="req-dp",
            exit_name="waiting_background", waiting_ids=["r-dead-pid"],
        )
        async with store.database.read() as conn:
            dead_row = await agent_segments.get_by_run_id(conn, "seg-dead-pid")
            assert await goal_progress.is_verified_wait(conn, dead_row) is False
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_verified_wait_autosearch_heartbeat_freshness(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TID)
        now = datetime.now(UTC)
        fresh_hb = isoformat_z(now - timedelta(seconds=20))
        stale_hb = isoformat_z(now - timedelta(seconds=120))
        async with store.database.write() as tx:
            for rid, hb, sweep_state in [
                ("as-fresh", fresh_hb, "RUNNING"),
                ("as-stale", stale_hb, "RUNNING"),
                ("as-paused", fresh_hb, "PAUSED"),
            ]:
                await run_table.insert_run(tx, run_id=rid, kind="autosearch", thread_id=TID, state=run_table.RUNNING)
                await tx.execute(
                    "INSERT INTO sweep_runs (run_id, thread_id, config_json, state, created_at, heartbeat_at) "
                    "VALUES (?, ?, '{}', ?, ?, ?)",
                    (rid, TID, sweep_state, isoformat_z(now - timedelta(seconds=200)), hb),
                )
        for seg_id, wait_id in [
            ("seg-as-fresh", "as-fresh"),
            ("seg-as-stale", "as-stale"),
            ("seg-as-paused", "as-paused"),
        ]:
            await _insert_segment(
                store, run_id=seg_id, req_id="req-2", exit_name="waiting_background", waiting_ids=[wait_id],
            )

        now_ts = now.timestamp()
        async with store.database.read() as conn:
            fresh_row = await agent_segments.get_by_run_id(conn, "seg-as-fresh")
            stale_row = await agent_segments.get_by_run_id(conn, "seg-as-stale")
            paused_row = await agent_segments.get_by_run_id(conn, "seg-as-paused")
            assert await goal_progress.is_verified_wait(conn, fresh_row, now=now_ts) is True
            assert await goal_progress.is_verified_wait(conn, stale_row, now=now_ts) is False
            assert await goal_progress.is_verified_wait(conn, paused_row, now=now_ts) is False
    finally:
        await store.close()


async def _settle_client_segment(
    store: Any,
    run: dict[str, Any],
    new_msgs: list[dict[str, Any]],
    after_id: str,
    ws: Path,
    *,
    existing_seg_row: dict[str, Any] | None = None,
) -> None:
    if existing_seg_row is None:
        ev = run["kwargs"]["input"]["messages"][0]["additional_kwargs"]["system_event"]
        acted = goal_progress.is_acted(new_msgs, after_id)
        seg_row: dict[str, Any] = {
            "run_id": run["run_id"],
            "request_id": "req-prog",
            "thread_id": TID,
            "segment_kind": ev["kind"],
            "segment_mode": ev["mode"],
            "started_at": _ts(),
            "ended_at": _ts(1.0),
            "duration_ms": 1000,
            "exit": "reply_done",
            "exit_code": None,
            "waiting_run_ids_json": "[]",
            "tool_calls": 1 if acted else 0,
            "app_version": "0.1.0",
        }
    else:
        seg_row = dict(existing_seg_row)
        acted = goal_progress.is_acted(new_msgs, after_id, seg_row=seg_row)
    delta_counts, delta_tools = goal_progress.extract_tool_repeats(new_msgs, after_id, ws)
    seg_stub = SimpleNamespace(
        thread_id=TID,
        counters=SimpleNamespace(error_kinds={}, repeat_counts=lambda: {}),
        retry_after=None,
    )
    prep = await goal_controller.prepare_segment_end(store.database, seg_stub, seg_row)
    assert prep is not None
    obs = {
        **prep.observations,
        "acted": acted,
        "repeat_deltas": delta_counts,
        "repeat_tools": delta_tools,
    }
    full_prep = goal_controller.SegmentEndPrep(prep.goal_id, TID, obs)
    async with store.database.write() as tx:
        if existing_seg_row is None:
            await agent_segments.insert(tx, seg_row)
        await goal_controller.apply_segment_end(tx, seg_row, full_prep)


@pytest.mark.asyncio
async def test_repeat_call_factual_nudge_at_3_and_pause_at_4(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    goal_controller.set_adapter_provider(lambda: adapter)
    try:
        await seed_thread(store, TID, tmp_path)
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-prog", "thread_id": TID, "state": "working", "opened_by": "goal",
            })
        await asyncio.to_thread(goal_mode.create, TID, "Investigate peak")

        def on_turn(n: int, _msg: dict[str, Any], _msgs: list[dict[str, Any]]) -> dict[str, Any]:
            if n > 4:
                return {"text": "paused wrapup"}
            arg_path = "./data.tsv" if n == 3 else "data.tsv"
            tc = {"name": "read_file", "id": f"tc-{n}", "args": {"file_path": arg_path}}
            tr = {"type": "tool", "tool_call_id": f"tc-{n}", "name": "read_file", "content": json.dumps({"ok": True})}
            return {"ai_messages": [{"type": "ai", "id": f"ai-{n}", "tool_calls": [tc]}, tr]}

        client = _make_worker_client(on_turn)
        for _ in range(10):
            prev_runs, prev_msgs = len(client.runs_list), len(client.messages)
            await wake_delivery.deliver_pending(
                store.database, client=client, get_store=lambda: store, thread_id=TID,
            )
            if len(client.runs_list) == prev_runs:
                break
            run = client.runs_list[-1]
            after_id = run["kwargs"]["input"]["messages"][0]["id"]
            await _settle_client_segment(store, run, client.messages[prev_msgs:], after_id, tmp_path)
    finally:
        goal_controller.set_adapter_provider(None)
        await goal_mode.shutdown()
        await store.close()
        await state_db.aclose_stores()

    final = await asyncio.to_thread(goal_mode.load, TID)
    assert final is not None and final["status"] == "waiting_user" and final["wait_kind"] == "repeat_call"
    texts = [r["kwargs"]["input"]["messages"][0]["content"] for r in client.runs_list]
    assert "read_file" in texts[3] and "3" in texts[3]
    assert "Decide now" not in texts[3] and "Either" not in texts[3]
    assert "waiting_user (repeat_call)" in texts[-1]

    resumed = goal_state.transition(final, goal_state.UserResume(), now=final["updated_at"] + 10.0).goal
    assert not resumed.get("repeat_call_counts")
    assert resumed["stall_streak"] == 0


async def _drive_wait_then_stall(store: Any, client: Any, ws: Path, goal_id: str) -> None:
    for idx in range(15):
        prev_runs, prev_msgs = len(client.runs_list), len(client.messages)
        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=TID)
        if len(client.runs_list) == prev_runs:
            break
        run = client.runs_list[-1]
        after_id = run["kwargs"]["input"]["messages"][0]["id"]
        existing = None
        if idx == 0:
            async with store.database.read() as conn:
                existing = dict(await agent_segments.get_by_run_id(conn, "seg-1"))
        await _settle_client_segment(store, run, client.messages[prev_msgs:], after_id, ws, existing_seg_row=existing)
        if idx == 0:
            assert (await asyncio.to_thread(goal_mode.load, TID))["stall_streak"] == 0
            async with store.database.write() as tx:
                await goal_controller.enqueue_goal_event_tx(tx, TID, goal_id, "goal_continue", seq="wake-after-bg")


@pytest.mark.asyncio
async def test_no_progress_factual_nudge_at_4_and_verified_wait_holds_streak(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        async with store.database.write() as tx:
            await agent_requests.insert(tx, {
                "request_id": "req-prog", "thread_id": TID, "state": "working", "opened_by": "goal",
            })
        raw = ws / "raw.mzML"
        raw.write_bytes(b"RAW")
        my_pid = os.getpid()
        my_ctime = psutil.Process(my_pid).create_time()
        await _seed_workflow_run(
            store, ws, run_id="r-bg", job_group_id="jg-bg", node_id="nbg",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING,
            submitted_offset_s=0.1, owner_pid=my_pid, owner_ctime=my_ctime,
        )

        created = await asyncio.to_thread(goal_mode.create, TID, "Wait then stall")
        async with store.database.read() as conn:
            snap0 = await goal_progress.capture_state_snapshot(
                TID, created["goal_id"], created_at=created["created_at"], workspace=ws, conn=conn,
            )
        await asyncio.to_thread(goal_mode.update, TID, lambda g: g.__setitem__("progress_snapshot", snap0))

        def on_turn(n: int, _msg: dict[str, Any], _msgs: list[dict[str, Any]]) -> dict[str, Any]:
            if n == 1:
                call = {"name": "bash", "id": "c1", "args": {"cmd": "ps"}}
                return {"run_id": "seg-1", "ai_messages": [{"type": "ai", "id": "a1", "tool_calls": [call]}]}
            if n <= 9:
                call = {"name": "read_file", "id": f"c{n}", "args": {"file_path": f"f{n}.txt"}}
                body = json.dumps({"ok": True})
                receipt = {"type": "tool", "tool_call_id": f"c{n}", "name": "read_file", "content": body}
                ai = {"type": "ai", "id": f"a{n}", "tool_calls": [call]}
                return {"run_id": f"seg-{n}", "ai_messages": [ai, receipt]}
            return {"text": "wrapup"}

        # Pre-seed segment 1 row so controller sees waiting_background and holds stall_streak.
        await _insert_segment(
            store, run_id="seg-1", req_id="req-bg", exit_name="waiting_background", waiting_ids=["r-bg"],
        )
        client = _make_worker_client(on_turn)
        await _drive_wait_then_stall(store, client, ws, created["goal_id"])

        final = await asyncio.to_thread(goal_mode.load, TID)
        assert final is not None and final["status"] == "waiting_user" and final["wait_kind"] == "no_progress"
        assert final["turns"] == 9
        texts = [r["kwargs"]["input"]["messages"][0]["content"] for r in client.runs_list]
        assert "4" in texts[5] and "Decide now" not in texts[5]
    finally:
        await goal_mode.shutdown()
        await store.close()
        await state_db.aclose_stores()


@pytest.mark.asyncio
async def test_segment_end_snapshot_uses_controller_created_at_not_row_insert_stamp(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, TID)
        raw = ws / "raw.mzML"
        raw.write_bytes(b"RAW")
        await _seed_workflow_run(
            store, ws, run_id="r-late", job_group_id="jg-late", node_id="nlate",
            input_path=raw, params={"k": 1}, final_state=run_table.RUNNING, submitted_offset_s=30.0,
        )
        created = await asyncio.to_thread(goal_mode.create, TID, "Row stamp later than returned created_at")
        # The run is submitted after the controller created_at (30s margin) but before the forced row stamp (60s),
        # so only a snapshot cutoff taken from the row stamp drops it.
        async with store.database.write() as tx:
            await tx.execute("UPDATE goal SET created_at = ? WHERE goal_id = ?", (_ts(60.0), created["goal_id"]))
        async with store.database.read() as conn:
            snap0 = await goal_progress.capture_state_snapshot(
                TID, created["goal_id"], created_at=created["created_at"], workspace=ws, conn=conn,
            )
        assert "r-late" in snap0["runs"]

        seg_row = {
            "run_id": "seg-stamp", "request_id": "req-stamp", "thread_id": TID,
            "segment_kind": "goal_continue", "segment_mode": "continue",
            "started_at": _ts(), "ended_at": _ts(1.0), "duration_ms": 1000, "exit": "reply_done",
            "exit_code": None, "waiting_run_ids_json": "[]", "tool_calls": 1, "app_version": "0.1.0",
        }
        seg_stub = SimpleNamespace(
            thread_id=TID, counters=SimpleNamespace(error_kinds={}, repeat_counts=lambda: {}), retry_after=None,
        )
        prep = await goal_controller.prepare_segment_end(store.database, seg_stub, seg_row)
        assert prep is not None
        assert "r-late" in prep.observations["snapshot"]["runs"]
    finally:
        await goal_mode.shutdown()
        await store.close()
        await state_db.aclose_stores()


def test_count_goal_turns_filters_segment_kind_and_deduplicates_by_run_id() -> None:
    rows = [
        {"run_id": "r1", "segment_kind": "user", "segment_mode": "continue"},
        {"run_id": "r2", "segment_kind": "goal_continue", "segment_mode": "continue"},
        {"run_id": "r2", "segment_kind": "goal_continue", "segment_mode": "continue"},
        {"run_id": "r3", "segment_kind": "wake", "segment_mode": "continue"},
        {"run_id": "r4", "segment_kind": "wake", "segment_mode": "report"},
        {"run_id": "r5", "segment_kind": "approval_resume", "segment_mode": "continue"},
        {"run_id": "r6", "segment_kind": "goal_closing", "segment_mode": "report"},
        {"run_id": "r7", "segment_kind": "other", "segment_mode": "continue"},
        {"run_id": "r8", "segment_kind": "goal_continue", "segment_mode": "continue"},
    ]
    assert goal_progress.count_goal_turns(rows) == 3


def test_missing_after_message_id_returns_empty_and_preserves_empty_turn_detection(tmp_path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    history = [
        {"type": "human", "id": "prev-turn", "content": "continue"},
        {"type": "ai", "id": "a1", "tool_calls": [{"name": "read_file", "id": "c1", "args": {"file_path": "a.tsv"}}]},
        {"type": "tool", "tool_call_id": "c1", "name": "read_file", "content": json.dumps({"ok": True})},
    ]
    counts, tools = goal_progress.extract_tool_repeats(history, after_message_id="missing-turn-id", workspace=ws)
    assert counts == {} and tools == {}
    assert goal_progress.is_acted(history, after_message_id="missing-turn-id") is False


def test_repeat_call_distinguishes_ok_and_error_code(tmp_path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    ok_msgs = [
        {"type": "ai", "id": "a1", "tool_calls": [{"name": "read_file", "id": "c1", "args": {"file_path": "a.tsv"}}]},
        {"type": "tool", "tool_call_id": "c1", "name": "read_file", "content": json.dumps({"ok": True})},
        {"type": "ai", "id": "a2", "tool_calls": [{"name": "read_file", "id": "c2", "args": {"file_path": "./a.tsv"}}]},
        {"type": "tool", "tool_call_id": "c2", "name": "read_file", "content": json.dumps({"ok": True})},
        {"type": "ai", "id": "a3", "tool_calls": [{"name": "read_file", "id": "c3", "args": {"file_path": "a.tsv"}}]},
        {"type": "tool", "tool_call_id": "c3", "name": "read_file",
         "content": json.dumps({"ok": False, "error_code": "NOT_FOUND"})},
    ]
    counts, tools = goal_progress.extract_tool_repeats(ok_msgs, workspace=ws)
    assert sorted(counts.values()) == [1, 2]
    assert all(name == "read_file" for name in tools.values())


@pytest.mark.asyncio
async def test_agent_segments_for_thread_feeds_count_goal_turns(tmp_path, monkeypatch) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TID)
        await _insert_segment(store, run_id="s-1", req_id="req-t1", exit_name="reply_done")
        await _insert_segment(store, run_id="s-2", req_id="req-t1", exit_name="reply_done")
        async with store.database.read() as conn:
            rows = await agent_segments.for_thread(conn, TID)
        assert len(rows) == 2
        assert goal_progress.count_goal_turns(rows) == 2
    finally:
        await store.close()
