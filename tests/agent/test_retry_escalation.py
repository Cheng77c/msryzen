"""Acceptance and attack-vector tests for checkpointed per-request retry escalation."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langgraph.graph import START, StateGraph

from tests.agent.test_batch_invariants import _ai, _answered, _graph, _register, _state, _tool, assert_no_orphans
from tests.agent.test_goal_progress import TID as GP_TID
from tests.agent.test_goal_progress import _insert_segment, _make_worker_client
from tests.agent.test_web_tools import _search_tool
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import anomaly, goal_controller, hooks, request_scope, retry_ledger, wake, wake_delivery
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent.finalize import make_finalize_node
from topdown_agent.agent.request_scope import Segment
from topdown_agent.agent.request_state import ExitCode, SegmentExit
from topdown_agent.agent.state import AgentState
from topdown_agent.agent.tools import web as web_tools
from topdown_agent.api.app import app
from topdown_agent.obs.segment_row import SegmentCounters
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import state_db


def _err_msg(
    tool: str,
    code: str,
    message: str = "failed",
    *,
    tc_id: str = "c1",
    field: str | None = None,
    needs_human: bool | None = None,
) -> ToolMessage:
    payload: dict[str, object] = {
        "ok": False,
        "kind": "error",
        "error_code": code,
        "message": message,
        "next_step": "Adjust input.",
    }
    if field is not None:
        payload["field"] = field
    if needs_human is not None:
        payload["needs_human"] = needs_human
    return ToolMessage(content=json.dumps(payload), tool_call_id=tc_id, name=tool, status="error")


def _bash_msg(tc_id: str, output: str, exit_code: int) -> ToolMessage:
    footer = (
        f"[Command succeeded with exit code {exit_code}]"
        if exit_code == 0
        else f"[Command failed with exit code {exit_code}]"
    )
    body = f"{output}\n{footer}" if output else footer
    return ToolMessage(content=body, tool_call_id=tc_id, name="bash")


@pytest.mark.asyncio
async def test_r1_compaction_does_not_reset_retry_ledger(tmp_path: Path, monkeypatch) -> None:
    """R1: dropping failed ToolMessages from messages must not lose retry_ledger counts."""
    _register(monkeypatch, "w_fail", read_only=False)
    calls: list[str] = []
    err = {"ok": False, "kind": "error", "error_code": "RUNTIME_ERROR", "message": "disk full"}
    compiled = _graph(
        tmp_path,
        monkeypatch,
        [_tool("w_fail", err, calls=calls)],
        [
            _ai([("w_fail", {"x": 1}, "c1")]),
            _ai([("w_fail", {"x": 1}, "c2")]),
            AIMessage(content="continuing"),
            _ai([("w_fail", {"x": 1}, "c3")]),
            AIMessage(content="escalated to user"),
        ],
    )
    cfg = {"configurable": {"thread_id": "r1-compact"}}
    await compiled.ainvoke(
        {**_state("go"), "messages": [HumanMessage(content="go", id="u-r1")]},
        cfg,
    )
    snap = await compiled.aget_state(cfg)
    assert len(calls) == 2

    drop = [RemoveMessage(id=m.id) for m in snap.values["messages"] if isinstance(m, (AIMessage, ToolMessage)) and m.id]
    await compiled.aupdate_state(cfg, {"messages": drop})
    wake = HumanMessage(
        id="wake-r1",
        content="wake",
        additional_kwargs={
            "system_event": {
                "v": 1,
                "kind": "run_wake",
                "request_id": "req-u-r1",
                "mode": "continue",
                "job_id": "job-r1",
                "job_kind": "workflow",
                "event": "final",
                "status": "COMPLETED",
                "name": "job",
                "count": 1,
                "is_last": True,
            }
        },
    )
    await compiled.ainvoke({"messages": [wake]}, cfg)
    snap2 = await compiled.aget_state(cfg)
    assert len(calls) == 2, "3rd identical attempt after compaction must pre-escalate without running"
    assert _answered(snap2.values["messages"])["c3"] == "ESCALATED"
    assert snap2.values["tool_failures"]["escalated"]["tool"] == "w_fail"


@pytest.mark.asyncio
async def test_r2_parallel_batch_counts_each_key_at_most_once(tmp_path: Path, monkeypatch) -> None:
    """R2: multiple failing calls with the same key in one batch increment count at most once."""
    _register(monkeypatch, "read_probe", read_only=True)
    calls: list[str] = []
    err = {"ok": False, "kind": "error", "error_code": "NOT_FOUND", "message": "missing path"}
    compiled = _graph(
        tmp_path,
        monkeypatch,
        [_tool("read_probe", err, calls=calls)],
        [
            _ai([
                ("read_probe", {"path": "a.txt"}, "c1"),
                ("read_probe", {"path": "b.txt"}, "c2"),
                ("read_probe", {"path": "c.txt"}, "c3"),
            ]),
            AIMessage(content="done"),
        ],
    )
    cfg = {"configurable": {"thread_id": "r2-batch"}}
    await compiled.ainvoke({**_state("read three"), "request_id": "req-r2"}, cfg)
    snap = await compiled.aget_state(cfg)
    assert_no_orphans(snap.values["messages"], "r2")
    assert len(calls) == 3
    assert _answered(snap.values["messages"]) == {"c1": "NOT_FOUND", "c2": "NOT_FOUND", "c3": "NOT_FOUND"}
    tf = snap.values["tool_failures"]
    assert tf["escalated"] is None
    assert [entry["count"] for entry in tf["streaks"].values()] == [1]


def test_r3_different_field_does_not_escalate_but_normalized_reason_merges() -> None:
    """R3: distinct non-empty fields stay separate; without field, normalized messages merge."""
    ledger: dict[str, object] | None = None
    for idx, fld in enumerate(("scope", "scope", "target"), start=1):
        tc = {"id": f"f{idx}", "name": "edit_workflow", "args": {"step": idx}}
        ledger, msgs = retry_ledger.record_batch(
            ledger,
            request_id="req-f",
            calls=[tc],
            messages=[_err_msg("edit_workflow", "INVALID_ARGUMENT", f"bad {fld}", tc_id=tc["id"], field=fld)],
        )
        assert json.loads(msgs[0].content).get("needs_human") is not True
    assert ledger is not None and ledger["escalated"] is None

    ledger_norm: dict[str, object] | None = None
    for idx in (1, 2, 3):
        tc = {"id": f"n{idx}", "name": "read_file", "args": {"file_path": f"/tmp/f{idx}.tsv"}}
        msg = _err_msg("read_file", "NOT_FOUND", f"No such file /tmp/f{idx}.tsv at line {idx * 10}", tc_id=tc["id"])
        ledger_norm, msgs = retry_ledger.record_batch(
            ledger_norm, request_id="req-n", calls=[tc], messages=[msg]
        )
    assert ledger_norm is not None and ledger_norm["escalated"]["tool"] == "read_file"
    assert json.loads(msgs[0].content)["needs_human"] is True


@pytest.mark.asyncio
async def test_r4_post_escalation_blocks_same_tool_allows_other_and_resets_on_new_request(
    tmp_path: Path, monkeypatch
) -> None:
    """R4: escalated tool is blocked at gate; other tools work; same request wake retains; new request resets."""
    _register(monkeypatch, "w_fail", read_only=False)
    _register(monkeypatch, "r_ok", read_only=True)
    fail_calls: list[str] = []
    ok_calls: list[str] = []
    err = {"ok": False, "kind": "error", "error_code": "RUNTIME_ERROR", "message": "boom"}
    compiled = _graph(
        tmp_path,
        monkeypatch,
        [_tool("w_fail", err, calls=fail_calls), _tool("r_ok", calls=ok_calls)],
        [
            _ai([("w_fail", {"k": 1}, "t1")]),
            _ai([("w_fail", {"k": 2}, "t2")]),
            _ai([("w_fail", {"k": 3}, "t3")]),
            _ai([("w_fail", {"k": 99}, "t4"), ("r_ok", {}, "t5")]),
            AIMessage(content="waiting user"),
        ],
    )
    cfg = {"configurable": {"thread_id": "r4-gate"}}
    await compiled.ainvoke({**_state("go"), "messages": [HumanMessage(content="go", id="u-r4")]}, cfg)
    snap = await compiled.aget_state(cfg)
    assert_no_orphans(snap.values["messages"], "r4")
    answered = _answered(snap.values["messages"])
    assert answered["t4"] == "ESCALATED"
    assert answered["t5"] == "OK"
    assert len(fail_calls) == 3, "t4 with changed args after escalation must be blocked at gate"
    assert len(ok_calls) == 1

    # Wake segment on the same request retains escalated ledger.
    assert retry_ledger.gate_escalation_verdict(
        snap.values["tool_failures"], request_id="req-u-r4", tool_name="w_fail"
    ) is not None
    # New user request resets tool_failures completely.
    assert retry_ledger.gate_escalation_verdict(
        snap.values["tool_failures"], request_id="req-u-b", tool_name="w_fail"
    ) is None
    reset_ledger = retry_ledger.ensure_ledger(snap.values["tool_failures"], "req-u-b")
    assert reset_ledger == {"request_id": "req-u-b", "streaks": {}, "escalated": None}


def test_unexecuted_refusals_do_not_escalate_while_executed_immediate_ones_do() -> None:
    """Unexecuted refusals with needs_human are skipped before immediate escalation check."""
    ledger: dict[str, object] | None = None
    for idx, code in enumerate(["APPROVAL_REJECTED", "PERMISSION_DENIED", "BATCH_CONFLICT", "ESCALATED"], start=1):
        tc = {"id": f"skip-{idx}", "name": "bash", "args": {"commands": "rm -rf /tmp/x"}}
        ledger, msgs = retry_ledger.record_batch(
            ledger,
            request_id="req-skip",
            calls=[tc],
            messages=[_err_msg("bash", code, "blocked", tc_id=tc["id"], needs_human=True)],
        )
        assert msgs[0].tool_call_id == tc["id"]
    assert ledger is not None and ledger["streaks"] == {} and ledger["escalated"] is None

    for tool_name, code, nh in [("task", "SUBAGENT_LIMIT", None), ("topfd", "AUTH_REQUIRED", True)]:
        tc = {"id": f"imm-{code}", "name": tool_name, "args": {"a": 1}}
        out_ledger, msgs = retry_ledger.record_batch(
            None,
            request_id="req-imm",
            calls=[tc],
            messages=[_err_msg(tool_name, code, "fatal", tc_id=tc["id"], needs_human=nh)],
        )
        assert out_ledger["escalated"]["tool"] == tool_name
        assert out_ledger["escalated"]["error_code"] == code
        env = json.loads(msgs[0].content)
        assert env["needs_human"] is True
        assert "stop retrying" in env["next_step"].lower()


def test_bash_nonzero_exit_counts_and_skips_readonly_exit_1() -> None:
    """Bash exit != 0 counts as EXIT_<n> (status unchanged); read-only exit=1 neither counts nor clears."""
    ledger: dict[str, object] | None = None
    for idx in (1, 2):
        tc = {"id": f"b{idx}", "name": "bash", "args": {"commands": f"python run{idx}.py"}}
        ledger, msgs = retry_ledger.record_batch(
            ledger,
            request_id="req-bash",
            calls=[tc],
            messages=[_bash_msg(tc["id"], f"ValueError on pid {1000 + idx}", 2)],
        )
        assert msgs[0].status != "error"
        assert "[Escalated:" not in str(msgs[0].content)
    assert ledger is not None and ledger["escalated"] is None
    assert [e["count"] for e in ledger["streaks"].values()] == [2]

    # Read-only grep returning 1 must neither count nor clear bash streaks.
    tc_grep = {"id": "grep1", "name": "bash", "args": {"commands": "grep missing file.txt"}}
    ledger, _ = retry_ledger.record_batch(
        ledger, request_id="req-bash", calls=[tc_grep], messages=[_bash_msg("grep1", "", 1)]
    )
    assert [e["count"] for e in ledger["streaks"].values()] == [2]
    assert ledger["escalated"] is None

    # 3rd failure with different command runs and escalates with stop-retrying notice before footer.
    tc3 = {"id": "b3", "name": "bash", "args": {"commands": "python run3.py"}}
    ledger, msgs3 = retry_ledger.record_batch(
        ledger,
        request_id="req-bash",
        calls=[tc3],
        messages=[_bash_msg("b3", "ValueError on pid 9999", 2)],
    )
    assert ledger["escalated"] is not None and ledger["escalated"]["error_code"] == "EXIT_2"
    assert "[Escalated:" in str(msgs3[0].content)
    assert "[Command failed with exit code 2]" in str(msgs3[0].content)

    # Exit 0 clears bash streaks on a fresh request.
    l2, _ = retry_ledger.record_batch(
        None,
        request_id="req-b2",
        calls=[{"id": "bf", "name": "bash", "args": {"commands": "make"}}],
        messages=[_bash_msg("bf", "build failed", 2)],
    )
    l2, _ = retry_ledger.record_batch(
        l2,
        request_id="req-b2",
        calls=[{"id": "bo", "name": "bash", "args": {"commands": "echo ok"}}],
        messages=[_bash_msg("bo", "ok", 0)],
    )
    assert l2["streaks"] == {}


def test_third_failure_with_changed_args_executes_and_rewrites_receipt() -> None:
    """Changed args on the 3rd failure execute normally, then rewrite receipt with needs_human."""
    ledger: dict[str, object] | None = None
    for idx in (1, 2):
        tc = {"id": f"c{idx}", "name": "write_file", "args": {"file_path": f"p{idx}.txt"}}
        ledger, _ = retry_ledger.record_batch(
            ledger,
            request_id="req-rw",
            calls=[tc],
            messages=[_err_msg("write_file", "OVERWRITE_REFUSED", "exists", tc_id=tc["id"], field="text")],
        )
    tc3 = {"id": "c3", "name": "write_file", "args": {"file_path": "p3.txt"}}
    assert retry_ledger.should_pre_escalate(ledger, "write_file", tc3["args"]) is False
    ledger, msgs = retry_ledger.record_batch(
        ledger,
        request_id="req-rw",
        calls=[tc3],
        messages=[_err_msg("write_file", "OVERWRITE_REFUSED", "exists", tc_id="c3", field="text")],
    )
    env = json.loads(msgs[0].content)
    assert env["needs_human"] is True
    assert "stop retrying" in env["next_step"].lower()
    assert ledger["escalated"]["field"] == "text"


@pytest.mark.asyncio
async def test_r5_goal_settle_escalated_segment_transitions_without_continuing(tmp_path: Path, monkeypatch) -> None:
    """R5: controller settle on waiting_user/ESCALATED segment transitions via goal_state instead of continuing."""
    state_env(monkeypatch, tmp_path)
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    goal_controller.set_adapter_provider(lambda: adapter)

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, GP_TID)
        await asyncio.to_thread(goal_mode.create, GP_TID, "Fix workflow", origin="u-esc")
        await asyncio.to_thread(goal_mode.update, GP_TID, lambda g: g.update(empty_streak=2))

        client = _make_worker_client(lambda n, _msg, _msgs: {"run_id": f"seg-wrap-{n}", "text": "Stopping."})
        seg_row = {
            "run_id": "seg-esc",
            "request_id": "req-esc",
            "thread_id": GP_TID,
            "segment_kind": "goal_continue",
            "segment_mode": "continue",
            "started_at": "2026-11-24T00:00:00Z",
            "ended_at": "2026-11-24T00:00:01Z",
            "duration_ms": 100,
            "exit": "waiting_user",
            "exit_code": "ESCALATED",
            "waiting_run_ids_json": "[]",
            "tool_calls": 1,
            "app_version": "0.1.0",
        }
        async with store.database.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-esc",
                    "thread_id": GP_TID,
                    "state": "waiting_user",
                    "opened_by": "goal",
                    "last_exit_code": "ESCALATED",
                    "created_at": "2026-11-24T00:00:00Z",
                    "updated_at": "2026-11-24T00:00:00Z",
                },
            )
            await agent_segments.insert(tx, seg_row)
            await goal_controller.apply_segment_end(tx, seg_row, None)

        await wake_delivery.deliver_pending(store.database, client=client, get_store=lambda: store, thread_id=GP_TID)
        final = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert final is not None
        assert final["status"] == "waiting_user"
        assert final["wait_kind"] == "repeat_call"
        assert len(client.runs_list) == 1
        ev = client.runs_list[0]["kwargs"]["input"]["messages"][0]["additional_kwargs"]["system_event"]
        assert ev["kind"] == "goal_closing"
    finally:
        goal_controller.set_adapter_provider(None)
        await goal_mode.shutdown()
        await store.close()


def _escalated_sdk(created_runs: list[dict]) -> SimpleNamespace:
    class _Runs:
        async def list(self, _tid: str, limit: int = 10, offset: int = 0) -> list[dict]:
            return [{"run_id": "run-user-1", "status": "success", "created_at": "2099-01-01T00:00:00+00:00"}]

        async def create(self, *args, **kwargs) -> dict:
            created_runs.append(kwargs)
            return {"run_id": f"run-g-{len(created_runs)}"}

    return SimpleNamespace(
        runs=_Runs(),
        threads=SimpleNamespace(
            get=AsyncMock(return_value={"metadata": {}}),
            get_state=AsyncMock(return_value={"values": {"messages": []}, "tasks": []}),
        ),
    )


@pytest.mark.asyncio
async def test_r5_goal_step_first_user_turn_escalated_halts_without_goal_continue(tmp_path: Path, monkeypatch) -> None:
    """R5: initial user turn ending waiting_user/ESCALATED transitions without opening goal_continue."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, GP_TID)
        await asyncio.to_thread(goal_mode.create, GP_TID, "Fix workflow", origin="m-u1")
        seg_row = {
            "run_id": "seg-user-esc",
            "request_id": "req-user-esc",
            "thread_id": GP_TID,
            "segment_kind": "user",
            "segment_mode": "continue",
            "started_at": "2026-11-24T00:00:00Z",
            "ended_at": "2026-11-24T00:00:01Z",
            "duration_ms": 100,
            "exit": "waiting_user",
            "exit_code": "ESCALATED",
            "waiting_run_ids_json": "[]",
            "tool_calls": 1,
            "app_version": "0.1.0",
        }
        async with store.database.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-user-esc",
                    "thread_id": GP_TID,
                    "state": "waiting_user",
                    "opened_by": "user",
                    "user_message_id": "m-u1",
                    "last_exit": "waiting_user",
                    "last_exit_code": "ESCALATED",
                },
            )
            await agent_segments.insert(tx, seg_row)
            await goal_controller.apply_segment_end(tx, seg_row, None)
        created_runs: list[dict] = []
        await wake_delivery.deliver_pending(
            store.database, client=_escalated_sdk(created_runs), get_store=lambda: store, thread_id=GP_TID,
        )
        after = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert after is not None and after["status"] == "waiting_user"
        assert after["wait_kind"] == "repeat_call"
        assert all(
            r["input"]["messages"][0]["additional_kwargs"]["system_event"]["kind"] != "goal_continue"
            for r in created_runs
        )
    finally:
        await store.close()


async def _goal_api_patch_or_put(method: str, thread_id: str, payload: dict[str, Any]) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, f"/threads/{thread_id}/goal", json=payload)


def _close_finalizing_graph(database: Any, tmp_path: Path, prepare: Any):
    adapter = SimpleNamespace(
        _workspace_root=str(tmp_path),
        get_workspace_for_thread=AsyncMock(return_value=None),
        build_active_sweeps_block=AsyncMock(return_value=""),
        build_recent_user_ops_block=AsyncMock(return_value=""),
        build_unresolved_failures_block=AsyncMock(return_value=""),
    )
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    builder.add_node("compact", lambda _: {})
    builder.add_node("finalize", make_finalize_node(adapter=adapter, bg_model=None, title_model=None))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "finalize")
    builder.add_edge("compact", "finalize")
    return request_scope.compile_agent_graph(builder, database=database)


@pytest.mark.asyncio
async def test_p1_patch_goal_resume_opens_goal_continue_after_escalation(tmp_path: Path, monkeypatch) -> None:
    """Resuming an escalated goal via PATCH /goal opens goal_continue without re-pausing."""
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, GP_TID)
        await asyncio.to_thread(goal_mode.create, GP_TID, "Fix workflow", origin="u-esc-resume")
        seg_row = {
            "run_id": "seg-esc-resume",
            "request_id": "req-esc-resume",
            "thread_id": GP_TID,
            "segment_kind": "goal_continue",
            "segment_mode": "continue",
            "started_at": "2026-11-24T00:00:00Z",
            "ended_at": "2026-11-24T00:00:01Z",
            "duration_ms": 100,
            "exit": "waiting_user",
            "exit_code": "ESCALATED",
            "waiting_run_ids_json": "[]",
            "tool_calls": 1,
            "app_version": "0.1.0",
        }
        async with store.database.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-esc-resume",
                    "thread_id": GP_TID,
                    "state": "waiting_user",
                    "opened_by": "goal",
                    "last_exit": "waiting_user",
                    "last_exit_code": "ESCALATED",
                },
            )
            await agent_segments.insert(tx, seg_row)
            await goal_controller.apply_segment_end(tx, seg_row, None)
        paused = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert paused is not None and paused["status"] == "waiting_user"

        resp = await _goal_api_patch_or_put("PATCH", GP_TID, {"status": "active"})
        assert resp.status_code == 200
        resumed = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert resumed is not None and resumed["status"] == "active"

        created_runs: list[dict] = []
        sdk = _escalated_sdk(created_runs)
        await wake_delivery.deliver_pending(store.database, client=sdk, get_store=lambda: store, thread_id=GP_TID)
        after = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert after is not None and after["status"] == "active"
        assert len(created_runs) == 1
        msg = created_runs[0]["input"]["messages"][0]
        assert str(msg["id"]).startswith(wake.NOTICE_ID_PREFIX)
        assert msg["additional_kwargs"]["system_event"]["kind"] == "goal_continue"
    finally:
        await store.close()
        await state_db.aclose_stores()
        state_db.get_job_store.cache_clear()


@pytest.mark.asyncio
async def test_p1_put_new_goal_not_paused_by_prior_escalated_request(tmp_path: Path, monkeypatch) -> None:
    """A newly created goal via PUT /goal is not paused by an older escalated request."""
    await state_db.aclose_stores()
    state_db.get_job_store.cache_clear()
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, GP_TID)
        async with store.database.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-old-esc",
                    "thread_id": GP_TID,
                    "state": "waiting_user",
                    "opened_by": "user",
                    "user_message_id": "m-old",
                    "last_exit": "waiting_user",
                    "last_exit_code": "ESCALATED",
                    "created_at": "2025-01-01T00:00:00.000000Z",
                    "updated_at": "2025-01-01T00:00:01.000000Z",
                },
            )
        resp = await _goal_api_patch_or_put("PUT", GP_TID, {"objective": "Start fresh analysis"})
        assert resp.status_code == 201
        created = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert created is not None

        created_runs: list[dict] = []
        await wake_delivery.deliver_pending(
            store.database, client=_escalated_sdk(created_runs), get_store=lambda: store, thread_id=GP_TID,
        )
        after = await asyncio.to_thread(goal_mode.load, GP_TID)
        assert after is not None and after["status"] == "active"
        assert len(created_runs) == 1
    finally:
        await store.close()
        await state_db.aclose_stores()
        state_db.get_job_store.cache_clear()


@pytest.mark.asyncio
async def test_p1_finalize_does_not_overwrite_goal_closing_as_escalated(tmp_path: Path, monkeypatch) -> None:
    """Wrapup goal_closing segments must finish with reply_done rather than waiting_user/ESCALATED."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, GP_TID)
        await asyncio.to_thread(goal_mode.create, GP_TID, "Fix workflow")
        await asyncio.to_thread(goal_mode.set_status, GP_TID, "waiting_user", "repeat_call")
        async with store.database.write() as tx:
            await agent_requests.insert(
                tx,
                {
                    "request_id": "req-wrap-esc",
                    "thread_id": GP_TID,
                    "state": "waiting_user",
                    "opened_by": "goal",
                    "last_exit": "waiting_user",
                    "last_exit_code": "ESCALATED",
                },
            )

        async def prepare(_state, config):
            current = request_scope.segments.current(config)
            return {
                "messages": [AIMessage(content="Summary for the user.")],
                "request_id": current.request_id,
                "tool_failures": {
                    "request_id": current.request_id,
                    "streaks": {},
                    "escalated": {"tool": "w_fail", "error_code": "RUNTIME_ERROR", "at": "2026-11-24T00:00:00Z"},
                },
            }

        closing_msg = HumanMessage(
            id=f"{goal_mode.NOTICE_ID_PREFIX}close1",
            content="Wrap up.",
            additional_kwargs={"system_event": {"v": 1, "kind": "goal_closing", "mode": "report"}},
        )
        graph = _close_finalizing_graph(store.database, tmp_path, prepare)
        await graph.ainvoke({"messages": [closing_msg]}, {"configurable": {"thread_id": GP_TID}})
        async with store.database.read() as conn:
            req = await agent_requests.get(conn, "req-wrap-esc")
            row, = await agent_segments.for_request(conn, "req-wrap-esc")
        assert (row["exit"], row["exit_code"]) == ("reply_done", None)
        assert req["state"] == "done"
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_p2_ordinary_finalize_escalation_dispatches_turn_end(tmp_path: Path, monkeypatch) -> None:
    """Ordinary threads exiting via escalation still dispatch final turn-end observers."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    dispatched: list[tuple[str, bool]] = []
    orig_dispatch = hooks.dispatch_turn_end
    monkeypatch.setattr(
        hooks,
        "dispatch_turn_end",
        lambda ctx: dispatched.append((str(ctx.ai_response.content), bool(ctx.is_turn_final))),
    )
    try:
        await seed_thread(store, GP_TID)

        async def prepare(_state, config):
            current = request_scope.segments.current(config)
            return {
                "messages": [AIMessage(content="Could not complete due to escalated tool.")],
                "request_id": current.request_id,
                "tool_failures": {
                    "request_id": current.request_id,
                    "streaks": {},
                    "escalated": {"tool": "w_fail", "error_code": "RUNTIME_ERROR", "at": "2026-11-24T00:00:00Z"},
                },
            }

        graph = _close_finalizing_graph(store.database, tmp_path, prepare)
        await graph.ainvoke(
            {"messages": [HumanMessage(id="u-ord-esc", content="Please inspect sample")]},
            {"configurable": {"thread_id": GP_TID}},
        )
        assert dispatched == [("Could not complete due to escalated tool.", True)]
        async with store.database.read() as conn:
            row, = await agent_segments.for_request(conn, "req-u-ord-esc")
        assert (row["exit"], row["exit_code"]) == ("waiting_user", "ESCALATED")
    finally:
        monkeypatch.setattr(hooks, "dispatch_turn_end", orig_dispatch)
        await store.close()


def test_p2_escalated_envelope_wording_distinguishes_repeated_vs_immediate() -> None:
    """Escalation receipts say 'repeated' for 3-hit streaks and 'due to' for immediate failures."""
    rep_ledger: dict[str, Any] | None = None
    for idx in (1, 2):
        tc = {"id": f"r{idx}", "name": "bash", "args": {"commands": "exit 2"}}
        rep_ledger, _ = retry_ledger.record_batch(
            rep_ledger,
            request_id="req-w1",
            calls=[tc],
            messages=[_bash_msg(tc["id"], "bad option", 2)],
        )
    pre_env = retry_ledger.maybe_pre_escalate_call(rep_ledger, "bash", {"commands": "exit 2"})
    assert pre_env is not None
    assert "after repeated 'EXIT_2' failures" in pre_env["message"]

    imm_ledger, _ = retry_ledger.record_batch(
        None,
        request_id="req-w2",
        calls=[{"id": "s1", "name": "task", "args": {"profile": "sub"}}],
        messages=[_err_msg("task", "SUBAGENT_LIMIT", "depth reached", tc_id="s1")],
    )
    gate_env = retry_ledger.gate_escalation_verdict(imm_ledger, request_id="req-w2", tool_name="task")
    assert gate_env is not None
    assert "due to 'SUBAGENT_LIMIT'" in gate_env["message"]
    assert "repeated" not in gate_env["message"]

    nh_ledger, _ = retry_ledger.record_batch(
        None,
        request_id="req-w3",
        calls=[{"id": "w1", "name": "read_file", "args": {"file_path": "a.txt"}}],
        messages=[_err_msg("read_file", "WORKSPACE_NOT_SELECTED", "no workspace", tc_id="w1", needs_human=True)],
    )
    nh_env = retry_ledger.gate_escalation_verdict(nh_ledger, request_id="req-w3", tool_name="read_file")
    assert nh_env is not None
    assert "due to 'WORKSPACE_NOT_SELECTED'" in nh_env["message"]
    assert "repeated" not in nh_env["message"]


@pytest.mark.asyncio
async def test_anomaly_suppresses_repeated_call_when_escalated(tmp_path: Path, monkeypatch) -> None:
    """L2 §8.5: escalated tool_failures and ESCALATED exit code must not emit duplicate repeated_call."""
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    try:
        await _insert_segment(
            store,
            run_id="seg-old",
            req_id="req-anom",
            exit_name="reply_done",
            max_repeat_call=2,
            repeat_fingerprint="fp-x",
        )
        counters = SegmentCounters()
        for _ in range(3):
            counters.add_tool_receipt(
                "read_file", {"file_path": "a.txt"}, ok=False, error_code="NOT_FOUND", failed=True
            )
        seg = Segment(
            thread_id=GP_TID,
            run_id="seg-now",
            kind="user",
            mode="continue",
            request_id="req-anom",
            database=store.database,
            counters=counters,
            started_at=anomaly.utc_now(),
        )
        monkeypatch.setattr(anomaly, "configured_thresholds", lambda: anomaly.AnomalyThresholds(repeated_call=3))
        hits = await anomaly.evaluate_batch(
            seg,
            tool_failures={"request_id": "req-anom", "streaks": {}, "escalated": {"tool": "read_file"}},
        )
        assert all(a.kind != "repeated_call" for a in hits)

        ctx = anomaly.SegmentContext(
            started_at=anomaly.utc_now(),
            now=anomaly.utc_now(),
            segment_kind="user",
            exit=SegmentExit.WAITING_USER,
            exit_code=ExitCode.ESCALATED,
            prior_segments=(
                anomaly.SegmentRecord(
                    segment_kind="user",
                    exit=SegmentExit.WAITING_USER,
                    exit_code=ExitCode.ESCALATED,
                    max_repeat_call=3,
                    repeat_fingerprint="fp-x",
                ),
            ),
        )
        assert all(
            a.kind != "repeated_call"
            for a in anomaly.detect(counters, ctx, thresholds=anomaly.AnomalyThresholds(repeated_call=3))
        )
    finally:
        await store.close()


async def _vision_unavailable_receipt(tmp_path: Path, monkeypatch, file_workspace) -> ToolMessage:
    from tests.agent import test_vision_tool as tv

    tv._mock_roles(monkeypatch, {"main": tv._rec(vision=False, model="blind")})
    ws = tmp_path / "ws"
    tv._image(ws)
    raw = await (await tv._tool(ws, file_workspace)).ainvoke({"file_path": "plot.png"})
    return ToolMessage(content=raw, tool_call_id="v1", name="view_image", status="error")


@pytest.mark.asyncio
async def test_l1f2_single_vision_unavailable_does_not_escalate_request(
    tmp_path: Path, monkeypatch, file_workspace
) -> None:
    """A model without vision is a correctable limit: the request is not escalated (so no waiting_user)."""
    msg = await _vision_unavailable_receipt(tmp_path, monkeypatch, file_workspace)
    assert "needs_human" not in json.loads(msg.content)
    ledger, out = retry_ledger.record_batch(
        None, request_id="r1",
        calls=[{"id": "v1", "name": "view_image", "args": {"file_path": "plot.png"}}], messages=[msg],
    )
    assert ledger["escalated"] is None
    assert retry_ledger.active_escalation(ledger, "r1") is None
    assert "needs_human" not in json.loads(out[0].content)
    assert retry_ledger.gate_escalation_verdict(ledger, request_id="r1", tool_name="view_image") is None
    # other tools unaffected
    assert retry_ledger.gate_escalation_verdict(ledger, request_id="r1", tool_name="bash") is None


def test_l1f2_repeated_vision_unavailable_still_escalates_after_threshold() -> None:
    ledger = None
    for i in range(retry_ledger.ESCALATION_THRESHOLD):
        ledger, out = retry_ledger.record_batch(
            ledger, request_id="r1",
            calls=[{"id": f"v{i}", "name": "view_image", "args": {"file_path": f"p{i}.png"}}],
            messages=[_err_msg("view_image", "VISION_UNAVAILABLE", "no vision", tc_id=f"v{i}")],
        )
    assert ledger["escalated"] and ledger["escalated"]["tool"] == "view_image"


def test_l1f2_other_needs_human_code_still_escalates_immediately() -> None:
    ledger, out = retry_ledger.record_batch(
        None, request_id="r1",
        calls=[{"id": "w1", "name": "read_file", "args": {}}],
        messages=[_err_msg("read_file", "WORKSPACE_NOT_SELECTED", "no ws", tc_id="w1", needs_human=True)],
    )
    assert ledger["escalated"]["tool"] == "read_file"
    assert json.loads(out[0].content)["needs_human"] is True


@pytest.mark.asyncio
async def test_l2f3_search_unavailable_receipt_does_not_escalate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv(web_tools.ENV_SEARXNG_URL, raising=False)
    raw = await _search_tool(tmp_path / "ws").ainvoke({"query": "x"})
    msg = ToolMessage(content=raw, tool_call_id="s1", name="web_search", status="error")
    ledger, out = retry_ledger.record_batch(
        None, request_id="r1",
        calls=[{"id": "s1", "name": "web_search", "args": {"query": "x"}}], messages=[msg],
    )
    assert ledger["escalated"] is None
    assert "needs_human" not in json.loads(out[0].content)


def test_l2f3_not_allowed_still_escalates_immediately() -> None:
    ledger, out = retry_ledger.record_batch(
        None, request_id="r1",
        calls=[{"id": "w1", "name": "web_fetch", "args": {"url": "https://x.test"}}],
        messages=[_err_msg("web_fetch", "NOT_ALLOWED", "host not allowed", tc_id="w1", needs_human=True)],
    )
    assert ledger["escalated"]["tool"] == "web_fetch"
