"""Verify Auto-Sweep agent tools are registered + callable from build_agent_tools."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.workspace.paths import path_context

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def fake_adapter(tmp_path: Path):
    """Lightweight adapter stub — we only need _jm._store + _workspace_root."""

    # Build a real JobStore so ExperimentalistStore migration runs
    jm = MagicMock()
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    jm._store = js

    adapter = MagicMock(spec=AgentAdapter)
    adapter._jm = jm
    adapter._workspace_root = tmp_path / "ws"
    adapter._workspace_root.mkdir(exist_ok=True)
    await seed_thread(js, "t-1", adapter._workspace_root)
    for name in ("x_ms2.msalign", "db.fasta"):
        (adapter._workspace_root / name).touch()

    async def context(thread_id):
        return await path_context(thread_id, js.database)

    adapter.path_context = context
    adapter._workspace_root_for = AsyncMock(return_value=adapter._workspace_root)
    yield adapter
    await js.close()


def _tool(adapter, name: str):
    return next(t for t in build_agent_tools(adapter) if t.name == name)


def test_sweep_tools_registered(fake_adapter):
    names = {t.name for t in build_agent_tools(fake_adapter)}
    assert {n for n in names if "autosearch" in n} == {
        "start_autosearch", "inspect_autosearch", "control_autosearch", "manage_autosearch",
    }


def test_sweep_tools_have_descriptions(fake_adapter):
    tools = build_agent_tools(fake_adapter)
    by_name = {t.name: t for t in tools}
    for name in ("start_autosearch", "inspect_autosearch", "control_autosearch"):
        t = by_name[name]
        assert t.description and len(t.description) > 50, f"{name} description too short"


@pytest.mark.asyncio
async def test_inspect_status_unknown_run(fake_adapter):
    out = await _tool(fake_adapter, "inspect_autosearch").coroutine(view="status", run_id="never-existed")
    data = json.loads(out)
    assert data["ok"] is False
    assert "NOT_FOUND" in data.get("error_code", "")


@pytest.mark.asyncio
async def test_inspect_list_empty(fake_adapter):
    out = await _tool(fake_adapter, "inspect_autosearch").coroutine(view="list")
    data = json.loads(out)
    assert data["ok"] is True
    assert data["kind"] == "autosearch_run_list"
    assert data["data"]["count"] == 0


@pytest.mark.asyncio
async def test_control_pause_nonexistent_returns_error(fake_adapter):
    out = await _tool(fake_adapter, "control_autosearch").coroutine(run_id="nope", action="pause")
    data = json.loads(out)
    assert data["ok"] is False
    # ValueError -> _classify_error returns some code
    assert "not found" in data.get("error", "").lower() or \
           "not found" in data.get("message", "").lower()


@pytest.mark.asyncio
async def test_inspect_scratch_unknown_returns_empty_list(fake_adapter):
    out = await _tool(fake_adapter, "inspect_autosearch").coroutine(view="scratch", run_id="never-existed")
    data = json.loads(out)
    assert data["ok"] is True
    assert data["data"]["entries"] == []


@pytest.mark.asyncio
async def test_start_sweep_passes_thread_id_and_outputs_root(fake_adapter, monkeypatch):
    """agent 启动的 sweep 必须把 thread_id + per-thread outputs_root 传给 start_run。"""
    captured = {}

    class _Res:
        run_id = "autosearch-x"; pid = 1
        outputs_dir = "/tmp/x"; config_path = "/tmp/x/c.yaml"; log_path = "/tmp/x/r.log"

    async def fake_start_run(self, **kwargs):
        captured.update(kwargs)
        return _Res()

    start_tool = _tool(fake_adapter, "start_autosearch")
    import topdown_agent.runtime.experimentalist.agent_bridge as ab
    monkeypatch.setattr(ab.SweepManager, "start_run", fake_start_run, raising=True)

    out = await start_tool.coroutine(
        dataset_path="x_ms2.msalign", fasta_path="db.fasta", goal_value=1800.0,
        config={"configurable": {"thread_id": "t-1"}},
    )
    data = json.loads(out)
    assert data["ok"] is True and data["status"] == "background"
    assert data["job_ref"] == {"id": "autosearch-x", "kind": "autosearch"}
    assert "kind" not in data and "data" not in data
    assert captured["thread_id"] == "t-1"
    assert captured["outputs_root"] is not None
    registered = {t.name for t in build_agent_tools(fake_adapter)}
    assert "inspect_autosearch" in registered


@pytest.fixture
def seeded_run(fake_adapter, tmp_path):
    """插入一个 COMPLETED run 行 + 写 results.json 到其 outputs_dir。"""
    import asyncio
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    store = ExperimentalistStore(fake_adapter._jm._store)
    run_dir = tmp_path / "ws" / "autosearch_runs" / "autosearch-seed"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.json").write_text(json.dumps({
        "run_id": "autosearch-seed",
        "stop_reason": "GOAL_MET",
        "cycles": 3,
        "best_metric_values": {"proteoform_pass_count": 1850},
        "best_params": {"mass_error_tolerance": 15},
        "diagnostic_metrics_last": {"effective_fdr": 0.0098},
    }), encoding="utf-8")
    asyncio.run(seed_thread(fake_adapter._jm._store, "t-1"))
    asyncio.run(store.insert_run(
        "autosearch-seed", config_json="{}", state="COMPLETED",
        thread_id="t-1", outputs_dir=str(run_dir),
    ))
    return "autosearch-seed"


@pytest.mark.asyncio
async def test_inspect_report_unknown_run(fake_adapter):
    rep = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await rep.coroutine(view="report", run_id="never-existed"))
    assert data["ok"] is False
    assert "NOT_FOUND" in data.get("error_code", "")


@pytest.mark.asyncio
async def test_inspect_report_finalized(fake_adapter, seeded_run):
    rep = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await rep.coroutine(view="report", run_id=seeded_run))
    assert data["ok"] is True
    assert data["kind"] == "autosearch_report"
    d = data["data"]
    assert d["finalized"] is True
    assert d["best_params"]["mass_error_tolerance"] == 15
    assert d["best_metric_values"]["proteoform_pass_count"] == 1850
    assert d["stop_reason"] == "GOAL_MET"
    assert "verification_summary" in d
    assert "results" in d and "finished_at" in d
    assert "hypotheses_summary" not in d and "stage_diagnostics" not in d
    registered = {t.name for t in build_agent_tools(fake_adapter)}
    assert set(data["allowed_actions"]) <= registered


@pytest.mark.asyncio
async def test_inspect_trace_bad_kind(fake_adapter):
    insp = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await insp.coroutine(view="trace", run_id="r", kind="bogus"))
    assert data["ok"] is False
    assert "kind" in data.get("message", "")


@pytest.mark.asyncio
async def test_inspect_trace_cycle_requires_ref(fake_adapter):
    insp = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await insp.coroutine(view="trace", run_id="r", kind="cycle"))
    assert data["ok"] is False
    assert "ref" in data.get("message", "")


@pytest.mark.asyncio
async def test_inspect_trace_cycles_empty_ok(fake_adapter, seeded_run):
    insp = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await insp.coroutine(view="trace", run_id=seeded_run, kind="cycles"))
    assert data["ok"] is True
    assert data["data"]["view"] == "cycles"
    assert data["data"]["cycles"] == []


@pytest.mark.asyncio
async def test_inspect_rejects_an_unknown_view_and_a_missing_run_id(fake_adapter):
    insp = _tool(fake_adapter, "inspect_autosearch")
    data = json.loads(await insp.coroutine(view="bogus", run_id="r"))
    assert data["ok"] is False and "view" in data["message"]
    data = json.loads(await insp.coroutine(view="status"))
    assert data["ok"] is False and "run_id" in data["message"]


@pytest.mark.asyncio
async def test_control_steer_queues(fake_adapter, seeded_run):
    steer = _tool(fake_adapter, "control_autosearch")
    data = json.loads(await steer.coroutine(
        run_id=seeded_run, action="steer",
        directive="别再调 num_shift，试试 proteoform_error_tolerance",
    ))
    assert data["ok"] is True
    assert data["kind"] == "autosearch_steered"
    assert data["data"]["status"] == "queued"


@pytest.mark.asyncio
async def test_control_rejects_an_unknown_action_and_a_steer_without_directive(fake_adapter, seeded_run):
    ctl = _tool(fake_adapter, "control_autosearch")
    data = json.loads(await ctl.coroutine(run_id=seeded_run, action="bogus"))
    assert data["ok"] is False and "action" in data["message"]
    data = json.loads(await ctl.coroutine(run_id=seeded_run, action="steer"))
    assert data["ok"] is False and "directive" in data["message"]


@pytest.mark.asyncio
async def test_manage_autosearch_bad_action(fake_adapter):
    mng = _tool(fake_adapter, "manage_autosearch")
    data = json.loads(await mng.coroutine(run_id="r", action="bogus"))
    assert data["ok"] is False
    assert "action" in data.get("message", "")


@pytest.mark.asyncio
async def test_manage_autosearch_delete_ok(fake_adapter, seeded_run):
    mng = _tool(fake_adapter, "manage_autosearch")
    data = json.loads(await mng.coroutine(run_id=seeded_run, action="delete"))
    assert data["ok"] is True
    assert data["data"]["action"] == "delete"


def test_prompt_references_only_registered_sweep_tools(fake_adapter):
    """漂移哨兵：SYSTEM_PROMPT 里出现的 *_autosearch* 工具名必须都已注册。
    防止 prompt 再次指向不存在的工具（历史 bug：get_sweep_report 等 7 个）。"""
    import re
    from topdown_agent.agent.prompts import SYSTEM_PROMPT

    registered = {t.name for t in build_agent_tools(fake_adapter)}
    referenced = {
        t for t in re.findall(r"[a-z_]*autosearch[a-z_]*", SYSTEM_PROMPT)
        if "_" in t  # 排除裸 "autosearch"
    }
    missing = referenced - registered
    assert not missing, f"prompt 引用了未注册的 sweep 工具：{missing}"


async def _seed(fake_adapter, tmp_path, state):
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    run_dir = tmp_path / "ws" / "autosearch_runs" / f"autosearch-{state.lower()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    await seed_thread(fake_adapter._jm._store, "t-1")
    await ExperimentalistStore(fake_adapter._jm._store).insert_run(
        f"autosearch-{state.lower()}", config_json="{}", state=state,
        thread_id="t-1", outputs_dir=str(run_dir),
    )
    return f"autosearch-{state.lower()}", run_dir


@pytest.mark.asyncio
async def test_control_finish_queues_a_finish_for_a_running_run(fake_adapter, tmp_path):
    from topdown_agent.runtime.experimentalist.steering import finish_requested

    run_id, run_dir = await _seed(fake_adapter, tmp_path, "RUNNING")
    data = json.loads(await _tool(fake_adapter, "control_autosearch").coroutine(
        run_id=run_id, action="finish"))
    assert data["ok"] is True
    assert finish_requested(run_dir)
    assert data["data"]["new_state"] == "RUNNING"            # the run keeps going until its cycle ends


@pytest.mark.asyncio
async def test_control_finish_on_a_paused_run_says_it_needs_a_resume(fake_adapter, tmp_path):
    from topdown_agent.runtime.experimentalist.steering import finish_requested

    run_id, run_dir = await _seed(fake_adapter, tmp_path, "PAUSED")
    data = json.loads(await _tool(fake_adapter, "control_autosearch").coroutine(
        run_id=run_id, action="finish"))
    assert data["ok"] is True and finish_requested(run_dir)
    assert data["data"]["runner_alive"] is False


@pytest.mark.asyncio
async def test_control_finish_on_a_finished_run_is_refused(fake_adapter, tmp_path):
    from topdown_agent.runtime.experimentalist.steering import finish_requested

    run_id, run_dir = await _seed(fake_adapter, tmp_path, "COMPLETED")
    data = json.loads(await _tool(fake_adapter, "control_autosearch").coroutine(
        run_id=run_id, action="finish"))
    assert data["ok"] is False and not finish_requested(run_dir)


def test_start_autosearch_no_longer_invites_unbounded_runs(fake_adapter):
    from topdown_agent.agent.tools.sweep import StartSweepRunSchema

    fields = StartSweepRunSchema.model_fields
    text = " ".join((f.description or "") for f in fields.values())
    text += _tool(fake_adapter, "start_autosearch").description
    assert "99999" not in text
    assert "100-500" not in text and "100–500" not in text
    assert "墙钟" in fields["max_wall_clock_hours"].description
    assert "finish" in _tool(fake_adapter, "control_autosearch").description


@pytest.mark.asyncio
async def test_status_reports_wall_clock(fake_adapter, tmp_path):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState

    run_id, run_dir = await _seed(fake_adapter, tmp_path, "RUNNING")
    (run_dir / "config.yaml").write_text(
        "budget: {max_cpu_hours: 24, max_wall_clock_hours: 10, max_disk_gb: 1}\n")
    CheckpointManager(run_dir).save(RunState(
        run_id=run_id, cycle_id=3, wall_clock_hours_used=4.0, cycle_wall_hours=[1.0, 1.0, 2.0]))
    data = json.loads(await _tool(fake_adapter, "inspect_autosearch").coroutine(
        view="status", run_id=run_id))["data"]
    wc = data["wall_clock"]
    assert wc["used_hours"] == 4.0 and wc["remaining_hours"] == 6.0
    assert wc["avg_recent_cycle_hours"] == pytest.approx(4 / 3, abs=1e-3)
