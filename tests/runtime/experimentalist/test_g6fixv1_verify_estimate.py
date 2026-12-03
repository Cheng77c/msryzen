"""The end-of-run verification estimate and the next-round estimate (DEC-369 V1).

Replays the shape of a joint run that ended unverified: the baseline cost 2710 s of
TopFD and 281 s of TopPIC, four rounds of about 0.2 h only changed TopPIC, and the
schedule then moved to the TopFD block, whose round took 1.5 h, under a 6 h budget.
The verification reruns TopPIC only (each configuration's TopFD output is already on
disk), so it must not be estimated as four whole baseline runs; and the round after a
block change costs what that block's stages cost, not what the recent TopPIC rounds did.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager, RunState
from topdown_agent.runtime.experimentalist.config import RunConfig
from topdown_agent.runtime.experimentalist.controller import (
    CycleStop, RunController, StageOutput, StubStage, verification_estimate_hours,
)
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from tests.helpers.state import make_job_store, seed_thread

SWEEP_THREAD = "t-sweep"

_NAMES = ("gap", "hypothesize", "design", "acquire", "execute", "reflect")
BASE_COST = {"topfd": 2710.0, "toppic": 281.0}
INC_TOPPIC = 660.0          # a candidate search with a wider shift range costs more than the default


def _cfg(max_wall: float) -> RunConfig:
    return RunConfig.from_dict({"thread_id": SWEEP_THREAD, 
        "run_id": "v1", "dataset_path": "/d.msalign", "fasta_path": "/f.fa",
        "goal": {"threshold": {"metric": "pfm", "op": ">=", "value": 10**9}},
        "budget": {"max_cpu_hours": 1000, "max_wall_clock_hours": max_wall, "max_disk_gb": 1},
    })


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class JointReplay:
    """Execute-position stage: baseline, four 0.2 h TopPIC rounds, then 1.5 h TopFD rounds."""
    name = "execute"

    def __init__(self, clock: Clock):
        self.clock = clock
        self.finalized_with: list[bool] = []

    async def bootstrap(self, state: RunState):
        base = T.Trial(trial_id="t-base", cycle_id=0, config={"topfd": {}, "toppic": {}}, split="A",
                       pfm=82.0, cost_seconds=dict(BASE_COST), role="baseline")
        state.trials.append(base.to_dict())
        state.baseline_id = state.incumbent_id = "t-base"
        state.scheduler = {"order": ["toppic", "topfd"], "block": "toppic", "exhausted": []}
        self.clock.t += sum(BASE_COST.values())
        return {}

    async def run(self, state: RunState, prior):
        block = state.scheduler["block"]
        self.clock.t += (1.5 if block == "topfd" else 0.2) * 3600.0
        if state.cycle_id == 1:
            inc = T.Trial(trial_id="t-inc", cycle_id=1, split="A", pfm=109.0,
                          config={"topfd": {}, "toppic": {"mass_error_tolerance": 3, "num_shift": 2}},
                          cost_seconds={"topfd": 0.0, "toppic": INC_TOPPIC}, cached={"topfd": True},
                          artifact={"topfd_key": "k-default"})
            state.trials.append(inc.to_dict())
            state.incumbent_id = "t-inc"
        if state.cycle_id == 4:
            state.scheduler["block"] = "topfd"      # the TopPIC visit ended; the schedule moves upstream
        return StageOutput()

    async def finalize(self, state: RunState):
        self.finalized_with.append(state.verify_allowed)
        return {}


@pytest.fixture
async def store(tmp_path: Path):
    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    yield ExperimentalistStore(js)
    await js.close()


async def _run(store, tmp_path, max_wall: float):
    clock = Clock()
    stage = JointReplay(clock)
    stages = [StubStage(name=n) for n in _NAMES[:4]] + [stage, StubStage(name="reflect")]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    ctl = RunController(_cfg(max_wall), store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    reason = await ctl.start(max_cycles=50)
    return ctl, stage, reason


async def test_a_joint_run_that_moves_to_topfd_verifies_within_six_hours(store, tmp_path):
    ctl, stage, reason = await _run(store, tmp_path, 6.0)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    used = ctl.run_state.wall_clock_hours_used
    assert used <= 6.0
    # Either no fifth round was started, or the verification still fits in what is left.
    assert ctl.cycle_id == 4 or stage.finalized_with == [True]
    assert stage.finalized_with == [True], f"verification skipped after {ctl.cycle_id} rounds, {used:.2f} h used"


async def test_a_block_change_is_not_started_when_its_round_would_eat_the_reserve(store, tmp_path):
    # 2.5 h: four TopPIC rounds leave 0.87 h. The recent mean (0.2 h) would start the 1.5 h
    # TopFD round and overrun the budget; the block's own baseline cost (0.83 h) does not fit.
    ctl, stage, reason = await _run(store, tmp_path, 2.5)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    assert ctl.cycle_id == 4
    assert ctl.run_state.wall_clock_hours_used <= 2.5
    assert stage.finalized_with == [True]


def _state(inc_config, inc_cost, artifact=None) -> RunState:
    st = RunState(run_id="r", cycle_id=4)
    st.trials = [
        T.Trial(trial_id="b", cycle_id=0, config={"topfd": {}, "toppic": {}}, split="A",
                cost_seconds=dict(BASE_COST), role="baseline").to_dict(),
        T.Trial(trial_id="i", cycle_id=2, config=inc_config, split="A",
                cost_seconds=inc_cost, artifact=artifact or {}).to_dict(),
    ]
    st.baseline_id, st.incumbent_id = "b", "i"
    return st


def test_verification_counts_the_searches_and_reuses_topfd():
    st = _state({"topfd": {}, "toppic": {"num_shift": 2}}, {"topfd": 0.0, "toppic": INC_TOPPIC})
    hours = verification_estimate_hours(st, validation="holdout", final_full_run=True)
    # baseline on B + incumbent on B + the adopted one on all spectra (two half searches)
    assert hours == pytest.approx((281 + 660 + 2 * 660) / 3600)
    assert verification_estimate_hours(st, validation="holdout", final_full_run=False) == \
        pytest.approx((281 + 660) / 3600)
    assert verification_estimate_hours(st, validation="none", final_full_run=True) == 0.0


def test_a_changed_topfd_counts_once_unless_its_output_was_kept():
    changed = {"topfd": {"mz_error": 0.05}, "toppic": {}}
    st = _state(changed, {"topfd": 2800.0, "toppic": 281.0})
    assert verification_estimate_hours(st, validation="holdout", final_full_run=True) == \
        pytest.approx((4 * 281 + 2710) / 3600)
    kept = _state(changed, {"topfd": 2800.0, "toppic": 281.0}, artifact={"topfd_key": "k2"})
    assert verification_estimate_hours(kept, validation="holdout", final_full_run=True) == \
        pytest.approx(4 * 281 / 3600)


# ── candidates share the cores (rvV1 P1-1) ──────────────────────────────────
# The candidates of a round run at once with the cores dealt out among them
# (ExecuteStage._thread_args), so each one's recorded seconds are about twice a solo
# run's; the verification runs alone on every core. Real costs of a joint run: two
# candidates per round, TopFD rounds of about 1.8 h.
REAL_BASE = {"topfd": 2709.8, "toppic": 280.5}
REAL_TOPPIC_ROUNDS = [0.168, 0.200, 0.229, 0.211]


class ParallelReplay:
    name = "execute"

    def __init__(self, clock: Clock, round6_hours: float, improve6: bool):
        self.clock, self.round6_hours, self.improve6 = clock, round6_hours, improve6
        self.finalized_with: list[bool] = []

    async def bootstrap(self, state: RunState):
        state.trials.append(T.Trial(trial_id="b", cycle_id=0, config={"topfd": {}, "toppic": {}},
                                    split="A", pfm=82.0, cost_seconds=dict(REAL_BASE), role="baseline",
                                    artifact={"topfd_key": "k0"}).to_dict())
        state.baseline_id = state.incumbent_id = "b"
        state.scheduler = {"order": ["toppic", "topfd"], "block": "toppic", "exhausted": []}
        self.clock.t += 0.831 * 3600
        return {}

    async def run(self, state: RunState, prior):
        cyc, block = state.cycle_id, state.scheduler["block"]
        if block == "toppic":
            hours = REAL_TOPPIC_ROUNDS[cyc - 1] if cyc <= 4 else 0.2
        else:
            hours = 1.803 if cyc == 5 else self.round6_hours
        self.clock.t += hours * 3600
        for k in range(2):                                    # two candidates sharing the cores
            topfd = {} if block == "toppic" else {"mz_error": 0.01 * (cyc + k)}
            cost = {"topfd": 0.0, "toppic": 665.2} if block == "toppic" else {"topfd": 5322.6, "toppic": 1004.0}
            state.trials.append(T.Trial(
                trial_id=f"c{cyc}-{k}", cycle_id=cyc, split="A", pfm=90.0,
                config={"topfd": topfd, "toppic": {"mass_error_tolerance": 3 + k, "num_shift": 2}},
                cost_seconds=cost, artifact={"topfd_key": f"k{cyc}{k}"}).to_dict())
        if cyc == 2 or (cyc == 6 and self.improve6):
            state.incumbent_id = f"c{cyc}-0"
        if cyc == 4:
            state.scheduler["block"] = "topfd"
        if cyc >= 6:
            state.scheduler["block"] = "toppic"
        return StageOutput()

    async def finalize(self, state: RunState):
        self.finalized_with.append(state.verify_allowed)
        return {}


@pytest.mark.parametrize("max_wall, round6_hours, improve6", [
    (6.0, 1.803, True), (6.0, 1.803, False), (6.0, 2.0, False), (6.0, 2.0, True), (5.0, 1.803, False),
    (5.55, 1.803, True)])
async def test_a_round_is_started_only_if_the_verification_still_fits_after_it(
        store, tmp_path, max_wall, round6_hours, improve6):
    clock = Clock()
    stage = ParallelReplay(clock, round6_hours, improve6)
    stages = [StubStage(name=n) for n in _NAMES[:4]] + [stage, StubStage(name="reflect")]
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    ctl = RunController(_cfg(max_wall), store, CheckpointManager(out), stages, output_dir=out, clock=clock)
    await ctl.create()
    assert await ctl.start(max_cycles=50) == CycleStop.BUDGET_EXHAUSTED
    # Either no sixth round was started, or the verification still fits once it ended.
    assert ctl.cycle_id <= 5 or stage.finalized_with == [True], (
        f"{ctl.cycle_id} rounds, {ctl.run_state.wall_clock_hours_used:.3f} h used, unverified")
    assert stage.finalized_with == [True]
    assert ctl.run_state.wall_clock_hours_used <= max_wall


def test_a_shared_core_search_is_counted_at_its_solo_cost():
    st = RunState(run_id="r", cycle_id=3)
    st.trials = [T.Trial(trial_id="b", cycle_id=0, config={"topfd": {}, "toppic": {}}, split="A",
                         cost_seconds=dict(REAL_BASE), role="baseline").to_dict()]
    for k in range(2):
        st.trials.append(T.Trial(trial_id=f"c{k}", cycle_id=2, split="A",
                                 config={"topfd": {}, "toppic": {"num_shift": 2, "mass_error_tolerance": 3 + k}},
                                 cost_seconds={"topfd": 0.0, "toppic": 665.2}).to_dict())
    st.baseline_id, st.incumbent_id = "b", "c0"
    solo = 665.2 / 2
    assert verification_estimate_hours(st, validation="holdout", final_full_run=True) == \
        pytest.approx((280.5 + solo + 2 * solo) / 3600)
