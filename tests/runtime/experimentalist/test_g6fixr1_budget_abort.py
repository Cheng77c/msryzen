"""g6fixR1 (DEC-357 R1): budget estimate from earlier runs, baseline-stage exhaustion note, abort reason.

Each case states the run the way a record would leave it; no real search is started.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread, state_db_file
from tests.runtime.experimentalist.test_controller import _config, _stages
from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController, StubStage
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.experimentalist.trials import Trial

SWEEP_THREAD = "t-sweep"


@pytest.fixture
async def setup(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    outputs = tmp_path / "out"
    outputs.mkdir()
    sm = SweepManager(store=store, db_path=state_db_file(tmp_path), outputs_root=outputs)
    yield sm, store, outputs
    await js.close()


# ── abort keeps its reason ───────────────────────────────────────────────────

async def test_abort_records_the_given_reason_for_status_and_results(setup):
    sm, store, outputs = setup
    await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    res = await sm.abort("r", reason="用户在界面点了取消")
    assert res["ok"]
    assert (await sm.get_status("r"))["stop_reason"] == "用户在界面点了取消"
    results = await sm.get_results("r")
    assert results is not None and results["stop_reason"] == "用户在界面点了取消"


async def test_abort_without_a_reason_says_external_cancel(setup):
    sm, store, _ = setup
    await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    await sm.abort("r")
    assert (await sm.get_status("r"))["stop_reason"] == "外部取消"


async def test_a_running_run_has_no_stop_reason(setup):
    sm, store, _ = setup
    await store.insert_run("r", "{}", state="RUNNING", thread_id=SWEEP_THREAD)
    assert (await sm.get_status("r"))["stop_reason"] is None
    assert await sm.get_results("r") is None


async def test_a_terminal_run_cannot_be_given_a_reason_afterwards(setup):
    sm, store, outputs = setup
    await store.insert_run("r", "{}", state="COMPLETED", thread_id=SWEEP_THREAD)
    res = await sm.abort("r", reason="late")
    assert not res["ok"]
    assert (await sm.get_status("r"))["stop_reason"] is None


# ── budget gone before the first search round ────────────────────────────────

class _BaselineThenOverBudget(StubStage):
    """An execute stage whose baseline takes longer than the whole wall budget."""

    def __init__(self, clock: list[float], seconds: float) -> None:
        super().__init__(name="execute")
        self._clock, self._seconds = clock, seconds

    async def bootstrap(self, state):
        self._clock[0] += self._seconds
        trial = Trial(trial_id="t0", cycle_id=0, config={}, split="A", pfm=10.0, role="baseline",
                      cost_seconds={"topfd": 600.0, "toppic": 300.0})
        state.trials.append(trial.to_dict())
        state.baseline_id = "t0"
        return {}


async def _run(tmp_path: Path, baseline_seconds: float):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cfg = dataclasses.replace(_config(tmp_path), budget_max_wall_clock_hours=1.0)
    clock = [0.0]
    stages = _stages()
    stages[4] = _BaselineThenOverBudget(clock, baseline_seconds)
    out = tmp_path / "run-out"
    out.mkdir()
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=lambda: clock[0])
    await ctl.create()
    reason = await ctl.start(max_cycles=5)
    await js.close()
    return reason, json.loads((out / "results.json").read_text(encoding="utf-8")), ctl


async def test_budget_spent_during_the_baseline_is_said_in_the_results(tmp_path):
    reason, results, ctl = await _run(tmp_path, baseline_seconds=2 * 3600)
    assert ctl.cycle_id == 0 and reason == CycleStop.BUDGET_EXHAUSTED
    note = results["outcome_note"]
    # The baseline here finished; the remaining budget is what fell short (rvR1 P2-7, g6merge7).
    assert "基线已完成" in note and "不够做验证" in note
    assert "2.00 h" in note and "1.00 h" in note          # used / budget
    assert results["stop_reason"] == CycleStop.BUDGET_EXHAUSTED   # existing reading unchanged


async def test_a_run_with_cycles_has_no_baseline_note(tmp_path):
    reason, results, ctl = await _run(tmp_path, baseline_seconds=60)
    assert ctl.cycle_id > 0
    assert not results.get("outcome_note")
