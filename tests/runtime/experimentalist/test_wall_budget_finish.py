"""Wall-clock budget, finishing with verification, and the time report.

A run's wall budget used to be a number nobody added to: the counter stayed at
zero, only CPU hours were compared, and the only ways to stop a run early (pause,
abort) skipped the held-out verification — so a run that was cut short ended
without a conclusion. These tests drive the controller with a clock they control.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import ResourceBudget, RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    CycleStop, RunController, StageOutput, StubStage,
)
from topdown_agent.runtime.experimentalist.steering import finish_requested, request_finish
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"

_NAMES = ("gap", "hypothesize", "design", "acquire", "execute", "reflect")


def _cfg(max_wall: float, **extra) -> RunConfig:
    return RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
        "run_id": "wall-1", "dataset_path": "/d.msalign", "fasta_path": "/f.fa",
        "goal": {"threshold": {"metric": "pfm", "op": ">=", "value": 10**9}},
        "budget": {"max_cpu_hours": 1000, "max_wall_clock_hours": max_wall, "max_disk_gb": 1},
        **extra,
    })


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def hours(self, h: float) -> None:
        self.t += h * 3600.0


class Burn:
    """Execute-position stage that spends `per_cycle` hours; optional hooks."""
    name = "execute"

    def __init__(self, clock: Clock, per_cycle: float, *, on_cycle=None,
                 baseline_cost_s: float | None = None):
        self.clock, self.per_cycle, self.on_cycle = clock, per_cycle, on_cycle
        self.baseline_cost_s = baseline_cost_s
        self.finalized_with: list[bool] = []

    async def bootstrap(self, state: RunState):
        if self.baseline_cost_s is not None:
            base = T.Trial(trial_id="t-base", cycle_id=0, config={}, split="A", pfm=5.0,
                           cost_seconds={"toppic": self.baseline_cost_s}, role="baseline")
            state.trials.append(base.to_dict())
            state.baseline_id = "t-base"
        return {}

    async def run(self, state: RunState, prior):
        h = self.per_cycle[min(state.cycle_id, len(self.per_cycle)) - 1] \
            if isinstance(self.per_cycle, list) else self.per_cycle
        self.clock.hours(h)
        if self.on_cycle is not None:
            await self.on_cycle(state.cycle_id)
        return StageOutput()

    async def finalize(self, state: RunState):
        self.finalized_with.append(state.verify_allowed)
        return {}


@pytest.fixture
async def env(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js), tmp_path
    await js.close()


def _controller(cfg, store, tmp_path, burn, clock):
    stages = [StubStage(name=n) for n in _NAMES[:4]] + [burn, StubStage(name="reflect")]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return RunController(cfg, store, CheckpointManager(out), stages, output_dir=out, clock=clock)


# ── the counter counts, and the wall is a wall ──────────────────────────────
def test_budget_wall_is_a_hard_wall():
    b = ResourceBudget(max_cpu_hours=10, max_wall_clock_hours=2, max_disk_gb=1)
    assert not b.any_hard_wall_hit
    b.used_wall_clock_hours = 2.0
    assert b.any_hard_wall_hit


async def test_wall_clock_accumulates_and_ends_the_run(env):
    store, tmp_path = env
    clock = Clock()
    burn = Burn(clock, 0.5)
    ctl = _controller(_cfg(2.0), store, tmp_path, burn, clock)
    await ctl.create()
    reason = await ctl.start(max_cycles=50)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    assert ctl.cycle_id == 4
    saved = CheckpointManager(tmp_path / "out").load_latest()
    assert saved.wall_clock_hours_used == pytest.approx(2.0)
    assert (await store.get_run("wall-1"))["state"] == "COMPLETED"
    assert burn.finalized_with == [True]          # no estimate to compare: verify as before


async def test_wall_clock_survives_pause_and_resume_without_counting_the_pause(env):
    store, tmp_path = env
    clock = Clock()
    holder: dict = {}

    async def pause_at_2(cycle_id):
        if cycle_id == 2:
            await holder["ctl"].request_pause()

    first = _controller(_cfg(3.0), store, tmp_path, Burn(clock, 0.5, on_cycle=pause_at_2), clock)
    holder["ctl"] = first
    await first.create()
    assert await first.start(max_cycles=50) == CycleStop.USER_REQUESTED
    assert CheckpointManager(tmp_path / "out").load_latest().wall_clock_hours_used == pytest.approx(1.0)

    clock.hours(100)                               # paused for four days
    await store.update_run_state("wall-1", "RUNNING", expected_state="PAUSED")
    second = _controller(_cfg(3.0), store, tmp_path, Burn(clock, 0.5), clock)
    await second.resume_from_checkpoint()
    reason = await second.start(max_cycles=50)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    assert second.cycle_id == 6                     # 3.0 h in all, not 103
    assert CheckpointManager(tmp_path / "out").load_latest().wall_clock_hours_used == pytest.approx(3.0)


async def test_time_spent_in_finalize_is_counted(env):
    store, tmp_path = env
    clock = Clock()
    burn = Burn(clock, 1.0)

    async def slow_finalize(state):
        clock.hours(0.75)
        return {}
    burn.finalize = slow_finalize
    ctl = _controller(_cfg(2.0), store, tmp_path, burn, clock)
    await ctl.create()
    await ctl.start(max_cycles=50)
    assert CheckpointManager(tmp_path / "out").load_latest().wall_clock_hours_used == pytest.approx(2.75)


# ── the budget keeps room for the verification ──────────────────────────────
async def test_exploration_stops_early_enough_to_leave_room_for_verification(env):
    store, tmp_path = env
    clock = Clock()
    burn = Burn(clock, 1.0, baseline_cost_s=3600)   # verification ≈ 4 baseline-search units
    ctl = _controller(_cfg(10.0), store, tmp_path, burn, clock)
    await ctl.create()
    assert await ctl.start(max_cycles=50) == CycleStop.BUDGET_EXHAUSTED
    assert ctl.cycle_id == 5                        # the sixth would not leave the 4 h kept back
    assert burn.finalized_with == [True]


async def test_overshoot_that_eats_the_reserve_is_marked_unverifiable(env):
    store, tmp_path = env
    clock = Clock()
    burn = Burn(clock, [0.5, 7.0], baseline_cost_s=3600)   # a cycle far longer than the recent ones
    ctl = _controller(_cfg(10.0), store, tmp_path, burn, clock)
    await ctl.create()
    assert await ctl.start(max_cycles=50) == CycleStop.BUDGET_EXHAUSTED
    assert burn.finalized_with == [False]           # 7.5 h used, 2.5 h left, 4.0 h needed


# ── finishing with verification ─────────────────────────────────────────────
async def test_finish_stops_exploring_and_finalizes(env):
    store, tmp_path = env
    clock = Clock()
    out = tmp_path / "out"

    async def finish_at_2(cycle_id):
        if cycle_id == 2:
            request_finish(out)

    burn = Burn(clock, 0.1, on_cycle=finish_at_2)
    ctl = _controller(_cfg(1000.0), store, tmp_path, burn, clock)
    await ctl.create()
    reason = await ctl.start(max_cycles=50)
    assert reason == CycleStop.FINISH_REQUESTED == "finish_requested"
    assert ctl.cycle_id == 2                        # the cycle in flight completes, no new one starts
    assert burn.finalized_with == [True]
    assert (await store.get_run("wall-1"))["state"] == "COMPLETED"
    results = json.loads((out / "results.json").read_text())
    assert results["stop_reason"] == "finish_requested"
    assert results["wall_clock_hours_used"] == pytest.approx(0.2)


async def test_finish_verifies_even_when_the_budget_is_nearly_spent(env):
    store, tmp_path = env
    clock = Clock()
    burn = Burn(clock, 1.0, baseline_cost_s=3600)

    async def finish_now(cycle_id):
        request_finish(tmp_path / "out")
    burn.on_cycle = finish_now
    ctl = _controller(_cfg(2.0), store, tmp_path, burn, clock)
    await ctl.create()
    assert await ctl.start(max_cycles=50) == CycleStop.FINISH_REQUESTED
    assert burn.finalized_with == [True]            # the user asked for it


async def test_pause_still_does_not_finalize(env):
    store, tmp_path = env
    clock = Clock()
    holder: dict = {}

    async def pause_at_1(cycle_id):
        await holder["ctl"].request_pause()
    burn = Burn(clock, 0.1, on_cycle=pause_at_1)
    ctl = _controller(_cfg(1000.0), store, tmp_path, burn, clock)
    holder["ctl"] = ctl
    await ctl.create()
    assert await ctl.start(max_cycles=50) == CycleStop.USER_REQUESTED
    assert burn.finalized_with == []
    assert (await store.get_run("wall-1"))["state"] == "PAUSED"


def test_finish_flag_round_trip(tmp_path):
    assert not finish_requested(tmp_path)
    request_finish(tmp_path)
    assert finish_requested(tmp_path)


# ── what the status reports ─────────────────────────────────────────────────
def test_wall_clock_view_extrapolates_from_recent_cycles():
    from topdown_agent.runtime.experimentalist.controller import wall_clock_view
    st = RunState(run_id="r", cycle_id=5, wall_clock_hours_used=6.0,
                  cycle_wall_hours=[9.0, 1.0, 1.0, 2.0, 3.0])
    v = wall_clock_view(st, max_wall_hours=24.0, verify_hours=2.0)
    assert v["used_hours"] == pytest.approx(6.0)
    assert v["max_hours"] == 24.0
    assert v["remaining_hours"] == pytest.approx(18.0)
    assert v["avg_recent_cycle_hours"] == pytest.approx(2.0)      # last three cycles
    assert v["est_cycles_left"] == 8                               # (18 - 2) / 2
    assert v["verify_estimate_hours"] == pytest.approx(2.0)


def test_wall_clock_view_without_history_does_not_divide_by_zero():
    from topdown_agent.runtime.experimentalist.controller import wall_clock_view
    v = wall_clock_view(RunState(run_id="r", cycle_id=0), max_wall_hours=24.0, verify_hours=0.0)
    assert v["avg_recent_cycle_hours"] is None and v["est_cycles_left"] is None
    assert v["remaining_hours"] == pytest.approx(24.0)
