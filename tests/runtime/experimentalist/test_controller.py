"""Tests for runtime.experimentalist.controller."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    CycleStop,
    RunController,
    StageOutput,
    StubStage,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


MINIMAL_YAML = """
dataset_path: /d.msalign
fasta_path: /f.fa
goal:
  threshold: { metric: pfm, op: ">=", value: 1800 }
budget:
  max_cpu_hours: 1000
  max_wall_clock_hours: 1000
  max_disk_gb: 1000
"""


def _config(tmp_path: Path) -> RunConfig:
    p = tmp_path / "run.yaml"
    p.write_text(MINIMAL_YAML)
    return dataclasses.replace(RunConfig.from_yaml(p), thread_id=SWEEP_THREAD)


def _stages() -> list[StubStage]:
    return [StubStage(name=n) for n in
            ("gap", "hypothesize", "design", "acquire", "execute", "reflect")]


@pytest.fixture
async def setup(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    store = ExperimentalistStore(js)
    cp = CheckpointManager(tmp_path / "outputs")
    yield store, cp, tmp_path
    await js.close()


class TestStageInvocation:
    async def test_all_six_stages_run_each_cycle(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()
        ctl = RunController(cfg, store, cp, stages)
        await ctl.create()
        await ctl.start(max_cycles=3)
        for s in stages:
            assert s.invocations == [1, 2, 3]

    async def test_wrong_stage_count_rejected(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        with pytest.raises(ValueError, match="6 stages"):
            RunController(cfg, store, cp, _stages()[:5])


class TestGoalTermination:
    async def test_stops_when_goal_met(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()

        # Stage 'execute' sets metric to 1900 on cycle 2 — should stop after cycle 2.
        class MetricSetter:
            name = "execute"
            def __init__(self):
                self.invocations: list[int] = []
            async def run(self, state, prior):
                self.invocations.append(state.cycle_id)
                if state.cycle_id == 2:
                    state.best_metric_values["pfm"] = 1900.0
                    state.metric_history.setdefault("pfm", []).append(1900.0)
                return StageOutput()
        stages[4] = MetricSetter()  # 'execute' position

        ctl = RunController(cfg, store, cp, stages)
        await ctl.create()
        reason = await ctl.start(max_cycles=10)
        assert reason == CycleStop.GOAL_MET
        assert ctl.cycle_id == 2

    async def test_runs_to_cap_when_goal_not_met(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        reason = await ctl.start(max_cycles=2)
        assert ctl.cycle_id == 2
        # No metric ever set → goal never met → loop hits cycle_cap
        # Reaching --max-cycles is its own reason; the wall was never touched.
        assert reason == CycleStop.CYCLE_CAP_HIT


class TestPauseAbort:
    async def test_abort_during_loop(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        await ctl.request_abort()
        reason = await ctl.start(max_cycles=5)
        assert reason == CycleStop.USER_REQUESTED
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "ABORTED"
        assert ctl.cycle_id == 0   # never entered first cycle

    async def test_pause_during_loop(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        await ctl.request_pause()
        reason = await ctl.start(max_cycles=5)
        assert reason == CycleStop.USER_REQUESTED
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "PAUSED"

    async def test_external_pause_before_start_is_not_overwritten(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        await store.update_run_state(cfg.run_id, "PAUSED", expected_state="CREATED")
        reason = await ctl.start(max_cycles=5)
        assert reason == CycleStop.USER_REQUESTED
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "PAUSED"
        assert ctl.cycle_id == 0


class TestDegradedHandling:
    async def test_three_degraded_cycles_aborts_run(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()

        class Boom:
            name = "execute"
            async def run(self, state, prior):
                raise RuntimeError("boom")
        stages[4] = Boom()

        ctl = RunController(cfg, store, cp, stages)
        await ctl.create()
        reason = await ctl.start(max_cycles=10)
        assert reason == CycleStop.DEGRADED_LIMIT
        assert ctl.cycle_id == 3
        r = await store.get_run(cfg.run_id)
        # LLM-only + notify-only: degraded streak aborts (no PAUSE-and-wait).
        assert r["state"] == "ABORTED"

    async def test_degraded_streak_resets_on_clean_cycle(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()

        class FailOnce:
            name = "execute"
            def __init__(self):
                self.calls = 0
            async def run(self, state, prior):
                self.calls += 1
                if self.calls in (1, 3):
                    raise RuntimeError("boom")
                return StageOutput()
        stages[4] = FailOnce()

        ctl = RunController(cfg, store, cp, stages)
        await ctl.create()
        await ctl.start(max_cycles=5)
        # Pattern: fail, ok, fail, ok, ok → streak never reaches 3 → loop completes 5
        assert ctl.cycle_id == 5
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "COMPLETED"

    async def test_baseline_failure_records_aborted_state_and_results(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()

        class FailingBaseline:
            name = "gap"

            async def bootstrap(self, state):
                raise RuntimeError("baseline boom")

            async def run(self, state, prior):
                return StageOutput()

        stages[0] = FailingBaseline()
        ctl = RunController(cfg, store, cp, stages, output_dir=tmp_path)
        await ctl.create()
        reason = await ctl.start(max_cycles=3)
        assert reason == CycleStop.BASELINE_FAILED
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "ABORTED" and r["finished_at"] is not None
        assert json.loads((tmp_path / "results.json").read_text())["stop_reason"] == "baseline_failed"

    async def test_baseline_failure_preserves_external_abort(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        stages = _stages()

        class ExternalAbortBaseline:
            name = "gap"

            async def bootstrap(self, state):
                await store.update_run_state(cfg.run_id, "ABORTED", finished_at=True, expected_state="RUNNING")
                raise RuntimeError("baseline interrupted")

            async def run(self, state, prior):
                return StageOutput()

        stages[0] = ExternalAbortBaseline()
        ctl = RunController(cfg, store, cp, stages, output_dir=tmp_path)
        await ctl.create()
        reason = await ctl.start(max_cycles=3)
        assert reason == CycleStop.BASELINE_FAILED
        assert (await store.get_run(cfg.run_id))["state"] == "ABORTED"


class TestCheckpointing:
    async def test_checkpoint_written_each_cycle(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        await ctl.start(max_cycles=3)
        assert cp.list_cycles() == [1, 2, 3]

    async def test_resume_from_checkpoint(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        # First run: 2 cycles
        ctl1 = RunController(cfg, store, cp, _stages())
        await ctl1.create()
        await ctl1.start(max_cycles=2)

        # Simulate restart: new controller, resume state
        await store.update_run_state(
            cfg.run_id, "CREATED", clear_finished_at=True, expected_state="COMPLETED",
        )
        ctl2 = RunController(cfg, store, cp, _stages())
        await ctl2.resume_from_checkpoint()
        assert ctl2.cycle_id == 2
        # Continuing — go up to 4 total (2 more cycles)
        await ctl2.start(max_cycles=4)
        assert ctl2.cycle_id == 4


class TestSQLitePersistence:
    async def test_cycles_recorded(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        await ctl.start(max_cycles=3)
        cycles = await store.get_cycles(cfg.run_id)
        assert [c["cycle_id"] for c in cycles] == [1, 2, 3]
        assert all(c["status"] == "ok" for c in cycles)
        assert all(c["finished_at"] is not None for c in cycles)

    async def test_run_completes_in_sqlite(self, setup):
        store, cp, tmp_path = setup
        cfg = _config(tmp_path)
        ctl = RunController(cfg, store, cp, _stages())
        await ctl.create()
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "CREATED"
        await ctl.start(max_cycles=1)
        r = await store.get_run(cfg.run_id)
        assert r["state"] == "COMPLETED"
        assert r["finished_at"] is not None

    async def test_create_persists_outputs_dir_and_thread_id(self, setup):
        """Logs/results readers (agent + API) resolve via the row's outputs_dir;
        if it's not persisted they fall back to their own (disagreeing)
        outputs_root and the API serves an empty log. thread_id scopes the run
        to its owning chat thread."""
        store, cp, tmp_path = setup
        await seed_thread(store.job_store, "thr-xyz")
        cfg = dataclasses.replace(_config(tmp_path), thread_id="thr-xyz")
        out = tmp_path / "outputs" / cfg.run_id
        ctl = RunController(cfg, store, cp, _stages(), output_dir=out)
        await ctl.create()
        r = await store.get_run(cfg.run_id)
        assert r["outputs_dir"] == str(out)
        assert r["thread_id"] == "thr-xyz"
