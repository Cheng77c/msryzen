"""Failing/acceptance tests for L7-3 goal requirements ledger."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.agent.test_goal import _SDK, _Client
from tests.agent.test_run_workflow import adapter  # noqa: F401 - pytest fixture
from tests.agent.test_run_workflow_multitab import _variants
from tests.helpers.state import state_env
from tests.service.test_transition_streaming import source_table
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_ledger, run_wake
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.agent.tools.library import build_library_tools
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.runtime.experimentalist import agent_bridge

TID = "11111111-1111-1111-1111-111111111111"
CFG = {"configurable": {"thread_id": TID}}


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(run_wake, "available", lambda: False)
    yield
    asyncio.run(goal_mode.shutdown())


def _tools(adp: object = None) -> dict:
    return {t.name: t for t in build_goal_tools(adp)}


async def _call(name: str, cfg: dict | None = None, **args) -> dict:
    tool = _tools()[name]
    return json.loads(await tool.ainvoke(args, cfg or CFG))


@pytest.mark.asyncio
async def test_set_requirements_validation_excerpts_counts_and_freeze() -> None:
    await asyncio.to_thread(
        goal_mode.create, TID,
        "Run   the baseline\nworkflow,  compare\tFDR settings, and write a summary report.",
    )
    bad_empty = await _call("update_goal", action="set_requirements", requirements=[])
    assert bad_empty["ok"] is False and bad_empty["error_code"] == "INVALID_ARGUMENT"

    too_many = [{"excerpt": "Run the baseline", "source": "objective", "check_kind": "run", "acceptance": f"s{i}"}
                for i in range(13)]
    res_many = await _call("update_goal", action="set_requirements", requirements=too_many)
    assert res_many["error_code"] == "INVALID_ARGUMENT"

    bad_excerpt = await _call(
        "update_goal", action="set_requirements",
        requirements=[{"excerpt": "missing", "source": "objective", "check_kind": "artifact", "acceptance": "h"}],
    )
    assert bad_excerpt["error_code"] == "excerpt_not_in_objective"

    bad_implied = await _call(
        "update_goal", action="set_requirements",
        requirements=[{"excerpt": "Verify schema", "source": "implied", "check_kind": "judgment", "acceptance": "ok"}],
    )
    assert bad_implied["error_code"] == "INVALID_ARGUMENT"

    ok = await _call(
        "update_goal", action="set_requirements",
        requirements=[
            {"excerpt": "Run the baseline workflow", "source": "objective", "check_kind": "run", "acceptance": "ok"},
            {"excerpt": "compare FDR settings", "source": "objective", "check_kind": "replay", "acceptance": "ok"},
            {"excerpt": "write a summary report", "source": "implied", "check_kind": "artifact",
             "acceptance": "report.md", "reason": "Deliverable requires a persisted report file"},
        ],
    )
    assert ok["ok"] is True, ok
    loaded = goal_mode.load(TID)
    assert loaded["ledger_state"] == "frozen" and loaded["ledger_confirmed_by_user"] is False
    assert loaded["status"] == "active"

    second = await _call("update_goal", action="set_requirements", requirements=[
        {"excerpt": "Run the baseline workflow", "source": "objective", "check_kind": "run", "acceptance": "x"}])
    assert second["error_code"] == "LEDGER_ALREADY_FROZEN"


@pytest.mark.asyncio
async def test_set_requirements_ambiguous_enters_waiting_user_confirm_ledger() -> None:
    await asyncio.to_thread(goal_mode.create, TID, "Compare groups at strict FDR")

    bad_amb = await _call(
        "update_goal",
        action="set_requirements",
        requirements=[{
            "excerpt": "strict FDR",
            "source": "objective",
            "check_kind": "judgment",
            "acceptance": "FDR defined",
            "ambiguous": True,
            "interpretations": ["Only 1% PSM FDR"],
        }],
    )
    assert bad_amb["ok"] is False and bad_amb["error_code"] == "INVALID_ARGUMENT"

    res = await _call(
        "update_goal",
        action="set_requirements",
        requirements=[{
            "excerpt": "strict FDR",
            "source": "objective",
            "check_kind": "judgment",
            "acceptance": "Compare at chosen FDR",
            "ambiguous": True,
            "interpretations": ["1% PSM-level FDR", "1% proteoform-level FDR"],
        }],
    )
    assert res["ok"] is True, res
    goal = goal_mode.load(TID)
    assert goal["status"] == "waiting_user"
    assert goal["wait_kind"] == "confirm_ledger"
    assert goal["ledger_state"] == "frozen"
    assert goal["wait_params"]["ambiguous"] == ["R1"]
    assert goal["wait_params"]["items"][0]["interpretations"] == [
        "1% PSM-level FDR", "1% proteoform-level FDR",
    ]


async def _prepare_launch_target(
    kind: str, wf_adapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_workspace,
):
    if kind.startswith("workflow"):
        tool = build_run_workflow_tools(wf_adapter)[0]
        if kind == "workflow_start":
            tabs = await _variants(wf_adapter, 1)
            raw = tmp_path / "sample.raw"
            raw.write_text("spectra", encoding="utf-8")
            args = {"action": "start", "tab_id": tabs[0], "scope": "all", "datasets": [str(raw)]}
            monkeypatch.setattr(
                wf_adapter, "submit_dag_oneshot",
                AsyncMock(return_value=({"job_group_id": "g1"}, asyncio.Future())),
            )
            return tool, args, CFG
        store = wf_adapter._jm._store
        monkeypatch.setattr(store, "get_run", AsyncMock(return_value={"run_id": "r1"}))
        monkeypatch.setattr(store, "get_decisions", AsyncMock(return_value=[]))
        monkeypatch.setattr(store, "get_run_metadata", AsyncMock(return_value={}))
        monkeypatch.setattr(wf_adapter, "decide_run", AsyncMock(return_value={"ok": True}))
        action = "retry_failed" if kind == "workflow_retry" else "exclude_and_continue"
        return tool, {"action": action, "id": "g1", "exclude": ["s1"]}, CFG
    if kind == "autosearch":
        (tmp_path / "db.fasta").write_text(">seq\nPEPTIDE\n", encoding="utf-8")
        manager = SimpleNamespace(start_run=AsyncMock(return_value=SimpleNamespace(
            run_id="sw1", pid=1, outputs_dir=tmp_path, config_path=tmp_path / "c", log_path=tmp_path / "l",
        )))
        monkeypatch.setattr(agent_bridge, "SweepManager", lambda **kw: manager)
        tool = next(t for t in build_sweep_tools(wf_adapter) if t.name == "start_autosearch")
        return tool, {"fasta_path": "db.fasta", "goal_value": 1}, CFG
    src = source_table(tmp_path)
    tool_adapter = SimpleNamespace(_workspace_root=tmp_path)
    ws_cfg = await file_workspace(tool_adapter)
    call_cfg = {"configurable": {**ws_cfg["configurable"], "thread_id": TID}}
    tool = build_library_tools(tool_adapter)[0]
    args = {"action": "start" if kind == "convert_start" else "verify",
            "source_path": str(src), "output_path": "lib.tsv", "wait": True}
    return tool, args, call_cfg


@pytest.mark.parametrize(
    "kind",
    ["workflow_start", "workflow_retry", "workflow_exclude", "autosearch", "convert_start", "convert_verify"],
)
@pytest.mark.asyncio
async def test_compute_launch_requires_frozen_ledger_then_allows_after_freeze(
    kind: str,
    adapter,  # noqa: F811 - pytest fixture parameter
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_workspace,
) -> None:
    from topdown_agent.agent.goal_ledger import compute_launch_refusal

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0")
    await asyncio.to_thread(
        goal_mode.create, TID, "Convert library, run workflow and run autosearch on the dataset",
    )
    tool, args, call_cfg = await _prepare_launch_target(kind, adapter, tmp_path, monkeypatch, file_workspace)

    refused = json.loads(await tool.ainvoke(args, call_cfg))
    assert refused["ok"] is False and refused["error_code"] == "GOAL_REQUIREMENTS_FIRST", refused

    claim_refused = await _call(
        "update_goal",
        action="claim",
        requirements=[{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r1"}]}],
        note="done early",
    )
    assert claim_refused["ok"] is False and claim_refused["error_code"] == "GOAL_REQUIREMENTS_FIRST"

    expected_job_kind = (
        "workflow" if kind.startswith("workflow") else ("autosearch" if kind == "autosearch" else "conversion")
    )
    direct = await compute_launch_refusal(call_cfg, expected_job_kind)
    assert direct is not None and direct["error_code"] == "GOAL_REQUIREMENTS_FIRST"

    if kind.startswith("workflow"):
        cancel_res = json.loads(await tool.ainvoke({"action": "cancel", "id": "nonexistent"}, call_cfg))
        assert cancel_res.get("error_code") != "GOAL_REQUIREMENTS_FIRST"
    elif kind.startswith("convert"):
        status_res = json.loads(await tool.ainvoke({"action": "status", "output_path": "lib.tsv"}, call_cfg))
        assert status_res.get("error_code") != "GOAL_REQUIREMENTS_FIRST"

    frozen = await _call(
        "update_goal", action="set_requirements",
        requirements=[{"excerpt": "run workflow", "source": "objective", "check_kind": "run", "acceptance": "ok"}],
    )
    assert frozen["ok"] is True
    assert await compute_launch_refusal(call_cfg, expected_job_kind) is None


@pytest.mark.asyncio
async def test_post_freeze_add_requirement_propose_change_and_pending_claim_guard() -> None:
    created = await asyncio.to_thread(goal_mode.create, TID, "Analyze dataset and quantify isoforms")
    await _call(
        "update_goal",
        action="set_requirements",
        requirements=[{
            "excerpt": "Analyze dataset",
            "source": "objective",
            "check_kind": "run",
            "acceptance": "Workflow completes",
        }],
    )
    bad_add = await _call(
        "update_goal",
        action="add_requirement",
        excerpt="quantify isoforms",
        source="objective",
        check_kind="artifact",
        acceptance="Table saved",
    )
    assert bad_add["ok"] is False and bad_add["error_code"] == "INVALID_ARGUMENT"

    added = await _call(
        "update_goal",
        action="add_requirement",
        excerpt="quantify isoforms",
        source="objective",
        check_kind="artifact",
        acceptance="isoforms.tsv created",
        reason="Second explicit objective item discovered during planning",
    )
    assert added["ok"] is True, added
    assert goal_mode.load(TID)["ledger_version"] == 1

    proposal = await _call(
        "update_goal",
        action="propose_change",
        req_id="R1",
        op="modify",
        acceptance="Also require QC metrics",
        reason="User objective implies QC check",
    )
    assert proposal["ok"] is True, proposal
    after_prop = goal_mode.load(TID)
    assert after_prop["status"] == "active"
    assert len(after_prop["pending_changes"]) == 1
    assert after_prop["pending_changes"][0]["req_id"] == "R1"

    from topdown_agent.agent import goal_store
    from topdown_agent.repos import goals as goals_repo

    async def _seed_pending(db):
        g = goal_mode.load(TID)
        async with db.write() as tx:
            await goals_repo.insert_claim(tx, {
                "claim_id": "claim-1", "goal_id": g["goal_id"], "segment_run_id": "",
                "ledger_version": int(g["ledger_version"]), "evidence_json": "[]", "signatures_json": "{}",
                "note": "done",
            }, expect_rev=int(g["rev"]))

    await asyncio.to_thread(goal_store._run_write, _seed_pending)
    blocked_add = await _call(
        "update_goal",
        action="add_requirement",
        excerpt="Analyze dataset",
        source="objective",
        check_kind="judgment",
        acceptance="summary written",
        reason="extra check",
    )
    assert blocked_add["ok"] is False and blocked_add["error_code"] == "GOAL_CLAIM_PENDING"
    assert created["goal_id"] == after_prop["goal_id"]


@pytest.mark.asyncio
async def test_two_turn_draft_fallback_for_origin_and_api_goals() -> None:
    from topdown_agent.agent import goal_controller
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import agent_segments
    from topdown_agent.runtime import state_db

    store = state_db.get_job_store()
    await ensure_open(store.database)

    async def _settle(tid: str, run_id: str, seg_kind: str) -> None:
        async with store.database.write() as tx:
            await tx.execute(
                "INSERT OR IGNORE INTO threads (thread_id, created_at) VALUES (?, '2026-11-24T00:00:00Z')", (tid,),
            )
            await tx.execute(
                "INSERT OR IGNORE INTO agent_request (request_id, thread_id, state, opened_by, created_at, updated_at) "
                "VALUES (?, ?, 'done', 'goal', '2026-11-24T00:00:00Z', '2026-11-24T00:00:00Z')",
                (f"req-{tid}", tid),
            )
            seg_row = {
                "run_id": run_id, "request_id": f"req-{tid}", "thread_id": tid,
                "segment_kind": seg_kind, "segment_mode": "continue",
                "started_at": "2026-11-24T00:00:00Z", "ended_at": "2026-11-24T00:00:01Z",
                "duration_ms": 10, "exit": "reply_done", "exit_code": None,
                "waiting_run_ids_json": "[]", "tool_calls": 1, "app_version": "0.1.0",
            }
            await agent_segments.insert(tx, seg_row)
            await goal_controller.apply_segment_end(tx, seg_row, None)

    # Case 1: Goal created from user turn (origin set): user turn counts as 1 on segment end,
    # and 1 automatic turn settling reaches draft_turns=2 and auto-freezes R1/judgment.
    await asyncio.to_thread(goal_mode.create, TID, "Summarize findings carefully", origin="u1")
    await _settle(TID, "seg-u1", "user")
    mid_goal = goal_mode.load(TID)
    assert mid_goal["ledger_state"] == "draft" and mid_goal.get("draft_turns") == 1
    await _settle(TID, "seg-g1", "goal_continue")
    frozen_origin = goal_mode.load(TID)
    assert frozen_origin["ledger_state"] == "frozen"
    assert frozen_origin["ledger_confirmed_by_user"] is False

    # Case 2: Goal created via API (origin=None): requires 2 settled automatic turns.
    tid2 = "22222222-2222-2222-2222-222222222222"
    await asyncio.to_thread(goal_mode.create, tid2, "Compare baseline outputs")
    assert goal_mode.load(tid2).get("draft_turns", 0) == 0
    await _settle(tid2, "seg-a1", "goal_continue")
    assert goal_mode.load(tid2)["ledger_state"] == "draft"
    assert goal_mode.load(tid2)["draft_turns"] == 1
    await _settle(tid2, "seg-a2", "goal_continue")
    frozen_api = goal_mode.load(tid2)
    assert frozen_api["ledger_state"] == "frozen"
    view = goal_ledger._tool_goal_view(frozen_api)
    assert view["ledger"]["items"][0]["added_by"] == "platform"
    assert view["ledger"]["items"][0]["check"] == "judgment"
    assert view["ledger"]["items"][0]["excerpt"] == "Compare baseline outputs"
    assert frozen_api["ledger_confirmed_by_user"] is False


@pytest.mark.asyncio
async def test_needs_user_three_turn_streak_and_get_goal_ledger_prompt_view() -> None:
    await asyncio.to_thread(goal_mode.create, TID, "Obtain user API key and validate run")
    await _call(
        "update_goal",
        action="set_requirements",
        requirements=[{
            "excerpt": "Obtain user API key",
            "source": "objective",
            "check_kind": "judgment",
            "acceptance": "Key provided",
        }],
    )
    prompt = goal_mode.prompt_block(goal_mode.load(TID))
    assert "R1" in prompt and "Obtain user API key" in prompt

    from topdown_agent.agent import request_scope
    from topdown_agent.agent.request_state import SegmentKind

    for i in range(1, 4):
        seg = request_scope.Segment(TID, f"turn-{i}", SegmentKind.GOAL_CONTINUE, "continue")
        request_scope.segments.register(seg)
        try:
            res = await _call(
                "update_goal",
                {"configurable": {"thread_id": TID}},
                action="needs_user",
                reason="Need private token from user",
            )
        finally:
            request_scope.segments.remove(seg)
        if i < 3:
            assert res["ok"] is False and res["error_code"] == "NOT_BLOCKED_YET"
        else:
            assert res["ok"] is True
    done = goal_mode.load(TID)
    assert done["status"] == "waiting_user" and done["wait_kind"] == "needs_user"


@pytest.mark.asyncio
async def test_add_requirement_ambiguous_enters_waiting_user_confirm_ledger() -> None:
    await asyncio.to_thread(goal_mode.create, TID, "Analyze dataset and quantify isoforms")
    await _call(
        "update_goal",
        action="set_requirements",
        requirements=[{
            "excerpt": "Analyze dataset",
            "source": "objective",
            "check_kind": "run",
            "acceptance": "Workflow completes",
        }],
    )
    added = await _call(
        "update_goal",
        action="add_requirement",
        excerpt="quantify isoforms",
        source="objective",
        check_kind="artifact",
        acceptance="Quantified table saved",
        reason="Need user choice between gene vs proteoform level",
        ambiguous=True,
        interpretations=["Gene-level TPM", "Proteoform-level intensities"],
    )
    assert added["ok"] is True, added
    assert added["data"]["goal"]["status"] == "waiting_user"
    assert added["data"]["goal"]["wait_kind"] == "confirm_ledger"
    loaded = goal_mode.load(TID)
    assert loaded["status"] == "waiting_user"
    assert loaded["wait_kind"] == "confirm_ledger"
    assert loaded["wait_params"]["ambiguous"] == ["R2"]
    assert loaded["wait_params"]["items"] == [{
        "id": "R2",
        "excerpt": "quantify isoforms",
        "interpretations": ["Gene-level TPM", "Proteoform-level intensities"],
    }]
    assert loaded["ledger_version"] == 1
    assert loaded["ledger_confirmed_by_user"] is False


@pytest.mark.asyncio
async def test_claim_precheck_returns_errors_without_inserting_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.agent import goal_store
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import state_db

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("nope", encoding="utf-8")
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        await seed_thread(store, TID)
        await seed_thread(store, "other-thread")
        await store.create_run(
            run_id="run-other", thread_id="other-thread", panel="top-down",
            tab_id="t1", job_group_id="g-other", plan={},
        )
        await store.finish_run("run-other", aggregate_status="COMPLETED")
        created = await asyncio.to_thread(goal_mode.create, TID, "Run pipeline and save report.tsv")
        adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
        tools = _tools(adp)
        await tools["update_goal"].ainvoke({
            "action": "set_requirements",
            "requirements": [
                {"excerpt": "Run pipeline", "source": "objective", "check_kind": "run", "acceptance": "done"},
                {"excerpt": "save report.tsv", "source": "objective", "check_kind": "artifact", "acceptance": "exists"},
            ],
        }, CFG)

        uncovered = json.loads(await tools["update_goal"].ainvoke({
            "action": "claim",
            "requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "run-other"}]}],
        }, CFG))
        assert not uncovered["ok"] and uncovered["error_code"] == "requirement_uncovered"
        assert {e["code"] for e in uncovered["data"]["errors"]} >= {"run_foreign", "requirement_uncovered"}

        escape = json.loads(await tools["update_goal"].ainvoke({
            "action": "claim",
            "requirements": [
                {"id": "R1", "outcome": "met", "evidence": [{"kind": "judgment", "text": "wrong", "refs": ["x"]}]},
                {"id": "R2", "outcome": "met", "evidence": [{"kind": "file", "path": "../secret.txt"}]},
            ],
        }, CFG))
        assert not escape["ok"]
        codes = {e["code"] for e in escape["data"]["errors"]}
        assert "evidence_kind_mismatch" in codes and "path_outside_workspace" in codes

        async with goal_store._database().read() as conn:
            assert await goals_repo.pending_claim(conn, created["goal_id"]) is None
    finally:
        await store.close()


async def _insert_done_seg(db, tid: str, run_id: str) -> None:
    from topdown_agent.repos import agent_requests, agent_segments

    req = {"request_id": "req-cl", "thread_id": tid, "state": "done", "opened_by": "goal"}
    async with db.write() as tx:
        await agent_requests.insert(tx, req)
        await agent_segments.insert(tx, {
            "run_id": run_id, "request_id": "req-cl", "thread_id": tid, "segment_kind": "goal_continue",
            "segment_mode": "continue", "started_at": "2026-11-24T00:00:00Z", "ended_at": "2026-11-24T00:00:01Z",
            "duration_ms": 10, "exit": "reply_done", "exit_code": None, "waiting_run_ids_json": "[]",
            "tool_calls": 1, "app_version": "0.1.0",
        })


@pytest.mark.asyncio
async def test_claim_freezes_signatures_exposes_last_verification_and_resume_verifies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.agent import goal_store
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import state_db
    from topdown_agent.workspace import ledger as ws_ledger

    ws = tmp_path / "ws"
    ws.mkdir()
    out_file = ws / "report.tsv"
    out_file.write_text("sample\tcount\nA\t10\n", encoding="utf-8")
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        created = await asyncio.to_thread(goal_mode.create, TID, "Run pipeline and save report.tsv")
        await seed_thread(store, TID)
        await store.create_run(
            run_id="run-ok", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g-ok", plan={},
        )
        await store.finish_run("run-ok", aggregate_status="COMPLETED")
        out_file.write_text("sample\tcount\nA\t10\n", encoding="utf-8")
        ws_ledger.record_write(ws, TID, out_file, "write_file")
        from topdown_agent.agent import goal_controller, request_scope, wake_delivery
        from topdown_agent.agent.request_state import SegmentKind

        adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
        monkeypatch.setattr(goal_controller, "_adapter_provider", lambda: adp)
        tools = _tools(adp)
        await tools["update_goal"].ainvoke({
            "action": "set_requirements",
            "requirements": [
                {"excerpt": "Run pipeline", "source": "objective", "check_kind": "run", "acceptance": "done"},
                {"excerpt": "save report.tsv", "source": "objective", "check_kind": "artifact", "acceptance": "exists"},
            ],
        }, CFG)
        seg = request_scope.Segment(TID, "seg-claim-1", SegmentKind.GOAL_CONTINUE, "continue")
        request_scope.segments.register(seg)
        claim_args = {
            "action": "claim",
            "requirements": [
                {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "run-ok"}]},
                {"id": "R2", "outcome": "met", "evidence": [
                    {"kind": "file", "path": "report.tsv", "produced_by": "call:call-1"},
                ]},
            ],
            "note": "Verified artifacts",
        }
        try:
            claimed = json.loads(await tools["update_goal"].ainvoke(claim_args, CFG))
        finally:
            request_scope.segments.remove(seg)
        assert claimed["ok"], claimed
        await _insert_done_seg(store.database, TID, "seg-claim-1")
        async with goal_store._database().read() as conn:
            pending = await goals_repo.pending_claim(conn, created["goal_id"])
            assert pending is not None and pending["note"] == "Verified artifacts"
            assert json.loads(pending["signatures_json"])["R2#0"]["kind"] == "sha256"
        fake = _Client(lambda _m: {})
        assert await goal_mode.resume() == 1
        closed = goal_mode.load(TID)
        assert closed["status"] == "complete" and closed["agent_note"] == "Verified artifacts"
        db = goal_store._database()
        await wake_delivery.deliver_pending(db, client=_SDK(fake), get_store=lambda: store, thread_id=TID)
        assert len(fake.runs) == 1 and "closed as complete" in fake.runs[0]["kwargs"]["input"]["messages"][0]["content"]
        goal_view = goal_ledger._tool_goal_view(closed)
        lv = goal_view["last_verification"]
        assert lv["result"] == "passed" and lv["failures"] == []
        assert [it["status"] for it in goal_view["ledger"]["items"]] == ["proven", "proven"]
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_claim_precheck_opens_closed_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.agent import goal_store
    from topdown_agent.db.connection import Database
    from topdown_agent.runtime import state_db

    ws = tmp_path / "ws"
    ws.mkdir()
    store = await make_job_store(tmp_path)
    fresh_db = Database(store.db_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        await seed_thread(store, TID)
        await store.create_run(
            run_id="run-open", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g-open", plan={},
        )
        await store.finish_run("run-open", aggregate_status="COMPLETED")
        await asyncio.to_thread(goal_mode.create, TID, "Run pipeline")
        adp = SimpleNamespace(_workspace_root=ws, _resolver=None)
        tools = _tools(adp)
        await tools["update_goal"].ainvoke({
            "action": "set_requirements",
            "requirements": [
                {"excerpt": "Run pipeline", "source": "objective", "check_kind": "run", "acceptance": "done"},
            ],
        }, CFG)
        monkeypatch.setattr(goal_store, "_database", lambda: fresh_db)
        assert not fresh_db.is_open
        claimed = json.loads(await tools["update_goal"].ainvoke({
            "action": "claim",
            "requirements": [{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "run-open"}]}],
        }, CFG))
        assert claimed["ok"], claimed
    finally:
        await fresh_db.close()
        await store.close()


@pytest.mark.asyncio
async def test_needs_user_before_threshold_uses_waiting_user_wording() -> None:
    from topdown_agent.agent import request_scope
    from topdown_agent.agent.request_state import SegmentKind

    await asyncio.to_thread(goal_mode.create, TID, "Analyze dataset")
    seg = request_scope.Segment(TID, "turn-1", SegmentKind.GOAL_CONTINUE, "continue")
    request_scope.segments.register(seg)
    try:
        res = await _call(
            "update_goal",
            {"configurable": {"thread_id": TID}},
            action="needs_user",
            reason="Need private token from user",
        )
    finally:
        request_scope.segments.remove(seg)
    assert res["ok"] is False and res["error_code"] == "NOT_BLOCKED_YET"
    assert "blocked" not in res["message"].lower()
    assert "waiting_user" in res["message"]


@pytest.mark.asyncio
async def test_claim_invalid_judgment_refs_fail_synchronously_without_verify_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.helpers.state import make_job_store, seed_thread
    from topdown_agent.agent import goal_store, goal_verify
    from topdown_agent.repos import goals as goals_repo
    from topdown_agent.runtime import state_db

    ws = tmp_path / "ws"
    ws.mkdir()
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        created = await asyncio.to_thread(goal_mode.create, TID, "Run search and interpret findings")
        await seed_thread(store, TID)
        await store.create_run(
            run_id="r-ok", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g-ok", plan={},
        )
        await store.finish_run("r-ok", aggregate_status="COMPLETED")
        tools = _tools(SimpleNamespace(_workspace_root=ws, _resolver=None))
        await tools["update_goal"].ainvoke({
            "action": "set_requirements",
            "requirements": [
                {"excerpt": "Run search", "source": "objective", "check_kind": "run", "acceptance": "done"},
                {"excerpt": "interpret findings", "source": "objective",
                 "check_kind": "judgment", "acceptance": "summary"},
            ],
        }, CFG)
        for bad_ref in ("results/summary.tsv", "r-ok", "artifact:summary"):
            bad = json.loads(await tools["update_goal"].ainvoke({
                "action": "claim",
                "requirements": [
                    {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
                    {"id": "R2", "outcome": "met", "evidence": [
                        {"kind": "judgment", "text": "done", "refs": [bad_ref]},
                    ]},
                ],
            }, CFG))
            assert bad["ok"] is False and bad["error_code"] == "judgment_ref_failed", bad
            assert "<req_id>#<idx>" in bad["message"] and "R1#0" in bad["message"]
            assert "<req_id>#<idx>" in bad["next_step"] and "R1#0" in bad["next_step"]
        async with goal_store._database().read() as conn:
            assert await goals_repo.claims_for_goal(conn, created["goal_id"]) == []
        assert goal_mode.load(TID)["status"] == "active"

        good = json.loads(await tools["update_goal"].ainvoke({
            "action": "claim",
            "requirements": [
                {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ok"}]},
                {"id": "R2", "outcome": "met", "evidence": [
                    {"kind": "judgment", "text": "done", "refs": ["R1#0"]},
                ]},
            ],
        }, CFG))
        assert good["ok"] is True, good
        res = await goal_verify.verify_and_apply_pending_claim(
            goal_store._database(), goal_id=created["goal_id"], workspace=ws,
        )
        assert res is not None and res.claim_state == "needs_user"
        loaded = goal_mode.load(TID)
        assert loaded["status"] == "waiting_user" and loaded["wait_kind"] == "confirm_closure"
    finally:
        await store.close()


def test_update_goal_contract_documents_judgment_slot_refs_and_preference() -> None:
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from topdown_agent.agent.tools.goal import UpdateGoalSchema

    tool = _tools()["update_goal"]
    tool_desc = tool.description
    req_desc = UpdateGoalSchema.model_fields["requirements"].description or ""
    assert len(tool_desc) <= 1146
    assert len(json.dumps(convert_to_openai_tool(tool), ensure_ascii=False)) < 3800
    for text in (tool_desc, req_desc):
        assert "<req_id>#<idx>" in text
        assert "0-based" in text
        assert "artifact" in text and "replay" in text
        assert "needs_user" in text
    assert "R1#0" in req_desc and "R2" in req_desc


def test_update_goal_description_documents_gap_attempt_forms_and_operator_cancel() -> None:
    desc = _tools()["update_goal"].description
    assert "run:<id> (note)" in desc
    assert '{"run_id"' in desc or "{run_id" in desc
    assert "cancel" in desc and "gap" in desc


def test_goal_closure_guidance_keeps_the_short_answer_exception() -> None:
    from topdown_agent.agent import goal as goal_mod

    text = goal_mod.prompt_block({"objective": "Analyze dataset", "budget": {}})
    assert "short confirmations" in text and "need no report" in text
