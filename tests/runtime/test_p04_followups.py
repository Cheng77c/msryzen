"""P0-4 §1.11: the three leftovers of the P0-3b review (phase1/p0-3b/REVIEW.md).

- a run that started but could not be recorded leaves a terminal `.run/status.json`;
- a damaged run.json (or a failing step) cannot keep startup from finishing;
- a cancel found pending by the monitor is not said to have waited for a restart.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from tests.runtime._real_backend import RealService, real_input
from tests.runtime.test_closeout import TH, _node, manager, process_layer, store, svc  # noqa: F401 -- fixtures by name
from tests.runtime.test_closeout_fix1 import _gone, _pid, _wait
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from tests.helpers.state import record_tab_run


@pytest.mark.asyncio
async def test_an_aborted_start_writes_the_end_state_to_status_json(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    out = tmp_path / "node"
    manager = JobManager(RealService("outputs_then_sleep"), tmp_path, store, LineageStore())

    async def locked(*a, **k):
        await _wait(lambda: _pid(out / "step1.pid") is not None, "the tool to have started")
        # the runner's heartbeat has said RUNNING by now
        await _wait(lambda: (out / ".run" / "status.json").exists(), "the heartbeat file")
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(store, "upsert_active_run", locked)
    with pytest.raises(sqlite3.OperationalError):
        await manager.submit_step(tool="toppic", input_specs=[real_input(tmp_path / "in")], output_dir=str(out), params={}, thread_id=TH)
    pid = _pid(out / "step1.pid")
    assert pid is not None
    await _wait(lambda: _gone(pid), "the tool to be stopped")
    status = json.loads((out / ".run" / "status.json").read_text())
    assert status["status"] == "FAILED", status
    assert status.get("error_code")


def _manifest(base: Path, group: str, body) -> None:
    (base / ".run").mkdir(parents=True, exist_ok=True)
    (base / ".run" / "run.json").write_text(json.dumps(body))


async def _tab_run(store: JobStore, group: str) -> str:
    run_id = f"tab-{group}"
    # a tab of its own: a tab holds one run in flight at a time
    await record_tab_run(store, run_id=run_id, thread_id="th", panel="top-down", tab_id=f"tab-{group}",
        job_group_id=group, dag_snapshot={"steps": [], "edges": []})
    return run_id


async def _finish_node(store: JobStore, node_id: str, out: Path) -> None:
    from topdown_agent.service.models import ToolResult
    await store.finalize_node(node_id, ToolResult(
        tool="toppic", run_id=f"run-{node_id}", status="completed", output_dir=str(out),
        output_files=(), params_used={}, exit_code=0, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=1.0))


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", [[1, 2, 3], {"job_group_id": "g-bad", "steps": 5},
                                    {"job_group_id": "g-bad", "steps": [7, "x", None]}])
async def test_a_damaged_run_json_does_not_stop_startup_or_the_other_runs(
    manager: JobManager, store: JobStore, tmp_path: Path, damage,
) -> None:
    bad, good = tmp_path / "wf-bad", tmp_path / "wf-good"
    await _node(store, "a", bad / "s1", group="g-bad", step="s1")
    await _finish_node(store, "a", bad / "s1")
    await _node(store, "b", good / "s1", group="g-good", step="s1")
    await _finish_node(store, "b", good / "s1")
    _manifest(bad, "g-bad", damage)
    _manifest(good, "g-good", {"job_group_id": "g-good", "template_id": "t", "steps": [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "b"}]})
    bad_run, good_run = await _tab_run(store, "g-bad"), await _tab_run(store, "g-good")

    await manager.recover_jobs()                     # must return, not raise

    row = await store.get_tab_run(good_run)
    assert row is not None and row["finished_at"] is not None, "the good run was not summed up"
    # Fix round 1: the damaged one is closed too — FAILED, and the reason says why.
    bad = await store.get_tab_run(bad_run)
    assert bad is not None and bad["finished_at"] is not None
    assert bad["aggregate_status"] == "FAILED"
    assert "运行记录损坏" in (bad["end_reason"] or "")


@pytest.mark.asyncio
async def test_a_failing_bookkeeping_replay_or_tab_recovery_does_not_stop_startup(
    manager: JobManager, store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    async def boom(*a, **k):
        raise RuntimeError("damaged")

    monkeypatch.setattr(manager, "_replay_bookkeeping", boom)
    await manager.recover_jobs()
    monkeypatch.undo()
    monkeypatch.setattr(manager, "recover_tab_runs", boom)
    await manager.recover_jobs()


@pytest.mark.asyncio
async def test_the_monitor_does_not_blame_a_restart_for_a_pending_cancel(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    await _node(store, "n", tmp_path / "n", status="CANCEL_REQUESTED")
    await manager.reconcile_orphans()
    n = await store.get_node("n")
    assert n is not None and n.status == "CANCELLED"
    assert "后端重启" not in (n.error_message or "")
    assert "巡检" in (n.error_message or "")


# ── P0-3b's result record carries the P0-4 verdict fields, and recovery uses them ──

@pytest.mark.asyncio
async def test_recovery_from_the_result_record_keeps_the_tools_words_and_the_verdict(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    import sys

    from tests.runtime.test_runner_judgement_p04 import _plan, _runner_spec
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process

    out = tmp_path / "n"
    run_id = await _node(store, "n", out)
    code = "import sys; print('ERROR: cannot open the spectrum file'); sys.exit(2)"
    spec = _runner_spec(lambda p, i, o: _plan(code))
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    result = await run_tool_process(spec, (), out, {"binary_path": sys.executable, "run_id": run_id}, cfg)
    assert result.status == "failed" and "cannot open the spectrum file" in result.error_message

    await manager.recover_jobs()                      # the backend "restarted": only the record is left

    n = await store.get_node("n")
    assert n is not None and n.status == "FAILED" and n.error_code == "NON_ZERO_EXIT"
    assert "cannot open the spectrum file" in (n.error_message or "")
    assert n.metadata["judgement"]["outputs_record"] == f".run/outputs-{run_id}.json"
