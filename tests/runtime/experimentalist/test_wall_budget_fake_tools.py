"""Several cycles of a real execute stage over fake tools whose duration we control.

The fake TopFD and TopPIC advance a shared clock, so a run's wall budget, its
early stop for verification, a user's finish request and a pause/resume can be
checked end to end without running either program.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    CycleStop, RunController, StageOutput, StubStage,
)
from topdown_agent.runtime.experimentalist.steering import request_finish
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

from .test_joint_pipeline import (
    _BASE, FakeTopfd, ScoringToppic, _flag, _joint_stage, _prop,
)
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def hours(self, h: float) -> None:
        self.t += h * 3600.0


class TimedTopfd(FakeTopfd):
    def __init__(self, clock: Clock, hours: float):
        super().__init__(n=60)
        self.clock, self.hours = clock, hours

    def run(self, cmd, cwd, timeout):
        self.clock.hours(self.hours)
        return super().run(cmd, cwd, timeout)


class TimedToppic(ScoringToppic):
    def __init__(self, clock: Clock, hours: float, score):
        super().__init__(score)
        self.clock, self.hours = clock, hours

    def run(self, cmd, cwd, timeout):
        self.clock.hours(self.hours)
        return super().run(cmd, cwd, timeout)


class Costed:
    """The execute stage, with the baseline's recorded cost expressed in the fake clock's hours
    (the real stage records real seconds, which are nil here)."""

    def __init__(self, inner, hours: float):
        self._inner, self._hours = inner, hours

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def bootstrap(self, state):
        info = await self._inner.bootstrap(state)
        for t in state.trials:
            t["cost_seconds"] = {"toppic": self._hours * 3600.0}
        return info

    async def run(self, state, prior):
        # The candidates' searches cost what the clock says too: the verification
        # estimate reads the incumbent's own search cost.
        out = await self._inner.run(state, prior)
        for t in state.trials:
            t["cost_seconds"] = {**t.get("cost_seconds", {}), "toppic": self._hours * 3600.0}
        return out


def _score(cmd, n, cwd):
    # tolerance 5 wins on every split; the rest tie with the defaults
    return n // 2 + (6 if _flag(cmd, "--mass-error-tolerance", "10") == "5" else 0)


class Proposer:
    """Acquire-position stage: cycle 1 proposes the winning tolerance, later cycles other values."""
    name = "acquire"

    def __init__(self, on_cycle=None):
        self.on_cycle = on_cycle

    async def run(self, state, prior):
        if self.on_cycle is not None:
            await self.on_cycle(state.cycle_id)
        tol = 5 if state.cycle_id == 1 else 11 + state.cycle_id
        return StageOutput(proposals=[
            _prop(f"p{state.cycle_id}", {"toppic": {"mass_error_tolerance": tol}})])


def _setup(tmp_path, clock, *, toppic_h, max_wall, on_cycle=None):
    stage = _joint_stage(tmp_path, TimedToppic(clock, toppic_h, _score), TimedTopfd(clock, 0.0),
                         validation="holdout", split_salt="s", depth_gate=3)
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
        **_BASE, "run_id": "ft-1",
        "goal": {"threshold": {"metric": "proteoform_pass_count", "op": ">=", "value": 10**9}}, "mode": "joint", "mzml_path": str(tmp_path / "sample.mzML"),
        "budget": {"max_cpu_hours": 1000, "max_wall_clock_hours": max_wall, "max_disk_gb": 1},
    })
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    stages = [StubStage(name="gap"), StubStage(name="hypothesize"), StubStage(name="design"),
              Proposer(on_cycle), Costed(stage, toppic_h), StubStage(name="reflect")]
    return cfg, stages, out


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


def _results(out: Path) -> dict:
    return json.loads((out / "results.json").read_text())


async def test_budget_wall_ends_the_run_with_a_verified_conclusion(tmp_path, store):
    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=1.0, max_wall=40.0)
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    reason = await ctl.start(max_cycles=200)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    res = _results(out)
    assert res["verification"]["decision"] == "tuned"
    assert res["final"]["pfm"] is not None
    # the verification (two held-out searches and the full-data run) fits inside the wall
    assert res["wall_clock_hours_used"] <= 40.0 + 1e-6


async def test_finish_gives_the_same_conclusion_as_a_normal_end(tmp_path, store):
    clock = Clock()
    out = tmp_path / "out"

    async def finish_at_3(cycle_id):
        if cycle_id == 3:
            request_finish(out)

    cfg, stages, out = _setup(tmp_path, clock, toppic_h=1.0, max_wall=1000.0, on_cycle=finish_at_3)
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    assert await ctl.start(max_cycles=200) == CycleStop.FINISH_REQUESTED
    res = _results(out)
    assert res["cycles"] == 3
    assert res["verification"]["decision"] == "tuned"
    assert res["final"]["pfm"] is not None
    assert set(res) >= {"adopted_config", "verification", "final", "stop_reason"}


async def test_budget_too_small_for_verification_says_so(tmp_path, store):
    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=4.0, max_wall=10.0)
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    assert await ctl.start(max_cycles=200) == CycleStop.BUDGET_EXHAUSTED
    res = _results(out)
    ver = res["verification"]
    assert ver["decision"] == "unverified"
    assert "not verified" in ver["reason"]
    assert res["final"] is None
    # nothing unverified is adopted: the defaults stay
    assert res["adopted_config"] == ver["baseline_config"]
    assert not any(t["role"] == "verify" for t in CheckpointManager(out).load_latest().trials)


async def test_wall_clock_carries_over_a_pause_in_a_multi_cycle_run(tmp_path, store):
    clock = Clock()
    holder: dict = {}

    async def pause_at_2(cycle_id):
        if cycle_id == 2:
            await holder["ctl"].request_pause()

    cfg, stages, out = _setup(tmp_path, clock, toppic_h=1.0, max_wall=1000.0, on_cycle=pause_at_2)
    first = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    holder["ctl"] = first
    await first.create()
    assert await first.start(max_cycles=200) == CycleStop.USER_REQUESTED
    used = CheckpointManager(out).load_latest().wall_clock_hours_used
    assert used == pytest.approx(3.0)               # baseline + two cycles, one hour each

    clock.hours(500)
    await store.update_run_state("ft-1", "RUNNING", expected_state="PAUSED")
    cfg2, stages2, _ = _setup(tmp_path, clock, toppic_h=1.0, max_wall=1000.0)
    second = RunController(cfg2, store, CheckpointManager(out), stages2, output_dir=out, clock=clock)
    await second.resume_from_checkpoint()
    await second.start(max_cycles=3)                # one more cycle, then the cap
    final = CheckpointManager(out).load_latest().wall_clock_hours_used
    assert 4.0 <= final < 12.0                      # the 500 paused hours are not in it


@pytest.mark.parametrize("max_wall, decision", [(6.0, "tuned"), (7.0, "tuned"), (8.0, "tuned"),
                                                (4.0, "unverified")])
async def test_short_budget_verifies_when_the_verification_fits(tmp_path, store, max_wall, decision):
    """The time held back for verification and the test of whether it fits are one measure:
    a budget that holds the verification verifies and adopts; one that cannot says so."""
    clock = Clock()
    cfg, stages, out = _setup(tmp_path, clock, toppic_h=1.0, max_wall=max_wall)
    ctl = RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    await ctl.start(max_cycles=200)
    res = _results(out)
    assert res["verification"]["decision"] == decision
    if decision == "tuned":
        assert res["final"]["pfm"] is not None
