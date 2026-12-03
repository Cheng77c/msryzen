"""Regression & acceptance tests for L7-F2: run_workflow receipts expose runs.run_id."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from langchain_core.utils.function_calling import convert_to_openai_tool

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_controller, goal_verify, run_wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import dag_runner, run_table, state_db
from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore

TID = "22222222-2222-2222-2222-222222222222"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def l7_f2_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    ws = tmp_path / "ws"
    ws.mkdir()
    state_env(monkeypatch, ws)
    monkeypatch.setattr(run_wake, "available", lambda: False)
    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    await seed_thread(store, TID, ws)
    jm = JobManager(service=_FakeService(), workspace_root=ws, store=store, lineage_store=LineageStore())
    adp = AgentAdapter(jm, _FakeService(), ws)
    monkeypatch.setattr(goal_controller, "_adapter_provider", lambda: adp)
    try:
        yield {"ws": ws, "store": store, "adapter": adp}
    finally:
        await goal_mode.shutdown()
        await run_wake.shutdown()
        await store.close()


def _tools(adp: AgentAdapter) -> dict[str, Any]:
    return {t.name: t for t in build_agent_tools(adp)}


async def _call(tools: dict[str, Any], name: str, **args: Any) -> dict[str, Any]:
    return json.loads(await tools[name].ainvoke(args, CFG))


async def _make_tab(tools: dict[str, Any]) -> str:
    env = await _call(
        tools, "edit_workflow",
        ops=[
            {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
            {"op": "add_step", "step_id": "deconv", "tool": "topfd"},
            {"op": "connect", "from": "convert", "to": "deconv"},
        ],
    )
    assert env["ok"] is True, env
    return str(env["data"]["tab_id"])


async def _clone_tab(tools: dict[str, Any], source_tab_id: str, max_charge: int) -> str:
    env = await _call(
        tools, "edit_workflow",
        ops=[
            {"op": "clone_tab", "source_tab_id": source_tab_id},
            {"op": "set_params", "step_id": "deconv", "params": {"max_charge": max_charge}},
        ],
    )
    assert env["ok"] is True, env
    return str(env["data"]["tab_id"])


@pytest.mark.asyncio
async def test_l7_f2_sync_run_workflow_run_id_passes_goal_claim_and_job_group_id_fails(
    l7_f2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attack 1 & 2: sync receipt run_id passes claim verification; job_group_id still hits run_unknown."""
    ws, store, adp = l7_f2_env["ws"], l7_f2_env["store"], l7_f2_env["adapter"]
    tools = _tools(adp)
    raw = ws / "sample.raw"
    raw.write_bytes(b"raw")
    tab_id = await _make_tab(tools)

    async def _fake_submit(_jm, *, template, job_group_id, output_root, **_kw):
        return WorkflowRef(job_group_id, template.id, str(output_root), None, None)

    monkeypatch.setattr(dag_runner, "submit_workflow", _fake_submit)
    created = await asyncio.to_thread(goal_mode.create, TID, "Run the sample workflow cleanly")
    froze = await _call(
        tools, "update_goal", action="set_requirements",
        requirements=[{"excerpt": "Run the sample workflow cleanly", "source": "objective",
                       "check_kind": "run", "acceptance": "completed"}],
    )
    assert froze["ok"] is True, froze

    rw_env = await _call(tools, "run_workflow", action="start", tab_id=tab_id, datasets=[str(raw)], wait=True)
    assert rw_env["ok"] is True and rw_env["kind"] == "run_result" and rw_env["status"] == "COMPLETED", rw_env
    jg_id = rw_env["data"]["job_group_id"]
    db_row = await store.get_run(job_group_id=jg_id)
    assert db_row is not None and db_row["run_id"] != jg_id
    assert rw_env["job_ref"]["job_id"] == jg_id
    assert rw_env["data"].get("run_id") == db_row["run_id"]

    # Attack 2: passing job_group_id must still fail with run_unknown (no fallback).
    bad_claim = await _call(
        tools, "update_goal", action="claim",
        requirements=[{"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": jg_id}]}],
    )
    assert bad_claim["ok"] is False
    assert "run_unknown" in {e["code"] for e in bad_claim["data"]["errors"]}, bad_claim

    # Attack 1: passing receipt data.run_id succeeds precheck and verification.
    ok_claim = await _call(
        tools, "update_goal", action="claim",
        requirements=[{"id": "R1", "outcome": "met",
                       "evidence": [{"kind": "run", "run_id": rw_env["data"]["run_id"]}]}],
    )
    assert ok_claim["ok"] is True, ok_claim
    verified = await goal_verify.verify_and_apply_pending_claim(
        store.database, goal_id=created["goal_id"], workspace=ws,
    )
    assert verified is not None and verified.claim_state == "passed", verified
    assert verified.proposed_label == "complete" and verified.failures == ()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["failed_step", "task_exception", "cancelled"])
async def test_l7_f2_run_workflow_failure_receipts_carry_run_id(
    l7_f2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    """Attack 3: failed step, task exception, and cancelled run receipts carry runs.run_id."""
    ws, store, adp = l7_f2_env["ws"], l7_f2_env["store"], l7_f2_env["adapter"]
    tools = _tools(adp)
    raw = ws / "bad.raw"
    raw.write_bytes(b"raw")
    tab_id = await _make_tab(tools)

    async def _fake_submit(_jm, *, template, job_group_id, output_root, **_kw):
        if mode == "task_exception":
            raise RuntimeError("boom-before-step")
        if mode == "cancelled":
            raise asyncio.CancelledError()
        steps = [StepRun("convert", "msconvert", "n1", "FAILED", str(output_root), error="boom")]
        return WorkflowRef(job_group_id, template.id, str(output_root), None, None, steps=steps, failed_at="convert")

    monkeypatch.setattr(dag_runner, "submit_workflow", _fake_submit)
    env = await _call(tools, "run_workflow", action="start", tab_id=tab_id, datasets=[str(raw)], wait=True)
    assert env["ok"] is False, env
    jg_id = env["data"]["job_group_id"]
    db_row = await store.get_run(job_group_id=jg_id)
    assert db_row is not None and env["data"].get("run_id") == db_row["run_id"]
    expected_status = "CANCELLED" if mode == "cancelled" else ("FAILED" if mode == "failed_step" else None)
    if expected_status is not None:
        assert env["status"] == expected_status, env


@pytest.mark.asyncio
async def test_l7_f2_run_workflow_decision_receipts_carry_run_id(
    l7_f2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attack 3: NEEDS_DECISION and _decide paths (second pass & task=None RUNNING) include runs.run_id."""
    ws, store, adp = l7_f2_env["ws"], l7_f2_env["store"], l7_f2_env["adapter"]
    tools = _tools(adp)
    jg = "jg-decide-f2"
    run_id = "run-decide-f2"
    await store.create_run(
        run_id=run_id, thread_id=TID, panel="bottom-up", tab_id="tab-1", job_group_id=jg,
        plan={"samples": {"enabled": ["A", "B"]}},
        metadata={"output_dir": str(ws / "out"), "oneshot_id": "oneshot-1"},
    )
    await store.transition_run(run_id=run_id, to=run_table.RUNNING)
    fail_item = {"step_id": "convert", "label": "convert[B]", "shard": "B", "sample_key": "B",
                 "node_id": None, "status": "FAILED", "error_code": "EXIT", "error_message": "boom"}
    fail_ref = WorkflowRef(
        job_group_id=jg, template_id="t", output_dir=str(ws / "out"), head_node_id=None, tail_node_id=None,
        steps=[StepRun("convert[A]", "msconvert", "na", "COMPLETED", str(ws / "out")),
               StepRun("convert[B]", "msconvert", "nb", "FAILED", str(ws / "out"), error="boom")],
        failed_at="convert[B]", shard_failures=[fail_item], sharded_ok={"convert": 1},
    )
    assert await adp._stop_for_decision(run_id, fail_ref, True) is True

    async def _fake_graph(self, run, plan, meta):
        return SimpleNamespace(template=SimpleNamespace(), abs_raws=[], abs_fasta=None,
                               view=SimpleNamespace(tools={}), ws_root=ws, reused={}, samples=None)

    async def _fake_second_pass(_jm, **_kw):
        return fail_ref

    monkeypatch.setattr(AgentAdapter, "_graph_from_snapshot", _fake_graph)
    monkeypatch.setattr(dag_runner, "submit_workflow", _fake_second_pass)

    waiting = await _call(tools, "run_workflow", action="retry_failed", id=jg)
    assert waiting["ok"] is False and waiting["status"] == "NEEDS_DECISION", waiting
    assert waiting["data"].get("run_id") == run_id

    async def _fake_exclude_ok(_jm, **_kw):
        return WorkflowRef(
            job_group_id=jg, template_id="t", output_dir=str(ws / "out"), head_node_id=None, tail_node_id=None,
            steps=[StepRun("convert[A]", "msconvert", "na", "COMPLETED", str(ws / "out"))],
        )

    monkeypatch.setattr(dag_runner, "submit_workflow", _fake_exclude_ok)
    done = await _call(tools, "run_workflow", action="exclude_and_continue", id=jg, exclude=["B"])
    assert done["ok"] is True and done["status"] == "COMPLETED", done
    assert done["data"].get("run_id") == run_id

    async def _fake_repeat(*_args: Any, **_kw: Any) -> dict[str, Any]:
        return {"pass": 2, "repeat": True}

    monkeypatch.setattr(adp, "decide_run", _fake_repeat)
    repeated = await _call(tools, "run_workflow", action="retry_failed", id=jg)
    assert repeated["kind"] == "submission" and repeated["status"] == "RUNNING", repeated
    assert repeated["data"].get("run_id") == run_id


@pytest.mark.asyncio
async def test_l7_f2_run_workflow_batch_sync_and_background_receipts_carry_run_id(
    l7_f2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attack 3: batch sync data.runs[].run_id and batch background message surface each tab's run_id."""
    ws, store, adp = l7_f2_env["ws"], l7_f2_env["store"], l7_f2_env["adapter"]
    tools = _tools(adp)
    raw = ws / "batch.raw"
    raw.write_bytes(b"raw")
    tab_a = await _make_tab(tools)
    tab_b = await _clone_tab(tools, tab_a, 28)

    async def _sync_submit(_jm, *, template, job_group_id, output_root, **_kw):
        return WorkflowRef(job_group_id, template.id, str(output_root), None, None)

    monkeypatch.setattr(dag_runner, "submit_workflow", _sync_submit)
    sync_env = await _call(
        tools, "run_workflow", action="start", tab_ids=[tab_a, tab_b], datasets=[str(raw)], wait=True,
    )
    assert sync_env["ok"] is True and sync_env["kind"] == "run_result", sync_env
    runs_list = sync_env["data"]["runs"]
    assert len(runs_list) == 2
    for entry in runs_list:
        row = await store.get_run(job_group_id=entry["job_group_id"])
        assert row is not None and row["run_id"] != entry["job_group_id"]
        assert entry.get("run_id") == row["run_id"]

    gate = asyncio.Event()

    async def _slow_submit(_jm, *, template, job_group_id, output_root, **_kw):
        await gate.wait()
        return WorkflowRef(job_group_id, template.id, str(output_root), None, None)

    monkeypatch.setattr(dag_runner, "submit_workflow", _slow_submit)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")
    try:
        bg_env = await _call(
            tools, "run_workflow", action="start", tab_ids=[tab_a, tab_b], datasets=[str(raw)], wait=False,
        )
        assert bg_env["ok"] is True and bg_env["status"] == "background", bg_env
        assert bg_env["job_ref"]["id"].startswith("batch_")
        async with store.database.read() as conn, conn.execute(
            "SELECT tab_id, run_id, job_group_id FROM runs WHERE thread_id = ? AND state IN (?, ?)",
            (TID, run_table.QUEUED, run_table.RUNNING),
        ) as cur:
            active_rows = [dict(r) for r in await cur.fetchall()]
        assert len(active_rows) == 2
        bg_data = bg_env.get("data") or {}
        assert bg_data.get("batch_id") == bg_env["job_ref"]["id"].removeprefix("batch_"), bg_env
        by_tab = {item["tab_id"]: item for item in bg_data.get("runs") or ()}
        assert set(by_tab) == {tab_a, tab_b}, bg_env
        for r in active_rows:
            assert by_tab[r["tab_id"]].get("job_group_id") == r["job_group_id"]
            assert by_tab[r["tab_id"]].get("run_id") == r["run_id"]
            assert f"run_id={r['run_id']}" in bg_env["message"], bg_env["message"]
    finally:
        gate.set()


@pytest.mark.asyncio
async def test_l7_f2_background_receipt_and_update_goal_description_align(
    l7_f2_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Attack 4: single-tab background receipt keeps job_ref.id = run_id and update_goal documents both."""
    ws, store, adp = l7_f2_env["ws"], l7_f2_env["store"], l7_f2_env["adapter"]
    tools = _tools(adp)
    raw = ws / "bg.raw"
    raw.write_bytes(b"raw")
    tab_id = await _make_tab(tools)
    gate = asyncio.Event()

    async def _slow_submit(_jm, *, template, job_group_id, output_root, **_kw):
        await gate.wait()
        return WorkflowRef(job_group_id, template.id, str(output_root), None, None)

    monkeypatch.setattr(dag_runner, "submit_workflow", _slow_submit)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.01")
    try:
        rec = await _call(tools, "run_workflow", action="start", tab_id=tab_id, datasets=[str(raw)], wait=False)
        assert rec["ok"] is True and rec["status"] == "background", rec
        assert "kind" not in rec and "data" not in rec
        async with store.database.read() as conn, conn.execute(
            "SELECT run_id, job_group_id FROM runs WHERE thread_id = ?", (TID,),
        ) as cur:
            row = await cur.fetchone()
        assert row is not None and row["run_id"] != row["job_group_id"]
        assert rec["job_ref"] == {"id": row["run_id"], "kind": "workflow"}
    finally:
        gate.set()

    from topdown_agent.agent.tools.goal import _RUN_EVIDENCE_HINT

    tool_dict = convert_to_openai_tool(tools["update_goal"])
    schema_json = json.dumps(tool_dict, ensure_ascii=False)
    assert len(schema_json) < 3800
    tool_desc = tool_dict["function"]["description"]
    req_desc = tool_dict["function"]["parameters"]["properties"]["requirements"]["description"]
    assert "waiting_user" in schema_json and "blocked" not in tool_desc.lower()
    for text in (tool_desc, req_desc):
        for token in ("run_workflow", "data.run_id", "data.runs[].run_id", "job_ref.id", "job_group_id", "batch_"):
            assert token in text, (token, text)
        assert "message run_id=" not in text, text
    assert _RUN_EVIDENCE_HINT in tool_desc and _RUN_EVIDENCE_HINT in req_desc
