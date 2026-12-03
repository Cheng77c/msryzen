"""Acquire is statistical: a pooled, screened, deterministic choice — no model call.

The requirements carried over from the stage it replaces: an axis the reasoning
keeps naming must actually be measured (583 of 588 benchmark searches never
moved `ptm_strategy` while Gap named it for five cycles); a probe holds the
incumbent fixed and moves one knob; a ladder that offers only the default is not
probed; the baseline is the tool default (now measured by bootstrap).
"""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import scheduler, trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.acquire import AcquireStage, classic_candidates
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext


def _state(inc_cfg=None, cycle=3) -> RunState:
    st = RunState(run_id="r", cycle_id=cycle)
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-base", cycle_id=0, config={"toppic": {}}, split="full", pfm=40))
    st.baseline_id = st.incumbent_id = "t-base"
    if inc_cfg is not None:
        led.add(T.Trial(trial_id="t-inc", cycle_id=1, config=inc_cfg, split="full", pfm=45,
                        parent_id="t-base", paired={"gained": 6, "lost": 1, "delta": 5, "z": 1.89}))
        st.incumbent_id = "t-inc"
    return st


def _plans(*changes, kind="exploit"):
    return StageOutput(metadata={"plans": [
        {"changes": c, "plan_kind": kind, "justification": "because", "knob": next(iter(c))}
        for c in changes
    ]})


async def test_proposals_hold_the_incumbent_and_move_one_knob():
    st = _state({"toppic": {"mass_error_tolerance": 5}})
    out = await AcquireStage(top_n=2).run(st, _plans({"toppic.num_shift": 2}))
    p = out.proposals[0]
    assert p["op_type"] == "submit_trial" and p["source"] == "llm"
    assert p["config"]["toppic"] == {"mass_error_tolerance": 5, "num_shift": 2}
    assert p["parent_id"] == "t-inc"


async def test_the_model_plan_and_an_untried_axis_share_a_cycle():
    st = _state()
    out = await AcquireStage(top_n=2).run(st, _plans({"toppic.mass_error_tolerance": 15}))
    sources = sorted(p["source"] for p in out.proposals)
    assert sources == ["classic", "llm"]


async def test_gap_named_axis_is_measured_at_the_prior_gap_gave():
    st = _state()
    st.metric_history["_gap_knobs"] = [{"name": "toppic.ptm_strategy", "values": ["histone_var_only"]}]
    st.metric_history["_gap_cycle"] = st.cycle_id
    out = await AcquireStage(top_n=1).run(st, StageOutput(metadata={"plans": []}))
    assert out.proposals[0]["config"]["toppic"]["ptm_strategy"] == "histone_var_only"


async def test_stale_gap_ranking_is_ignored():
    st = _state()
    st.metric_history["_gap_knobs"] = [{"name": "toppic.ptm_strategy", "values": ["histone_var_only"]}]
    st.metric_history["_gap_cycle"] = st.cycle_id - 1        # Gap fell back this cycle
    out = await AcquireStage(top_n=3).run(st, StageOutput(metadata={"plans": []}))
    assert all("ptm_strategy" not in p["config"]["toppic"] for p in out.proposals)


async def test_measured_tolerance_prior_goes_first():
    st = _state()
    st.evidence["mass_error"] = {"n": 20, "median_ppm": 4.9, "sigma_ppm": 0.3,
                                 "p95_abs_ppm": 5.3, "tolerance_ppm": 10, "suggested_tolerance_ppm": 6}
    out = await AcquireStage(top_n=1).run(st, _plans({"toppic.num_shift": 2}))
    assert out.proposals[0]["config"]["toppic"] == {"mass_error_tolerance": 6}
    assert out.proposals[0]["rationale"].startswith("[classic/measured_prior]")


async def test_duplicates_noops_inactive_and_out_of_block_are_screened_out():
    st = _state({"toppic": {"num_shift": 0}})
    out = await AcquireStage(top_n=5).run(st, _plans(
        {"toppic.num_shift": 0},                     # identical to the incumbent
        {"toppic.max_shift": 2000},                  # inert: num_shift is 0
        {"topfd.ms_one_sn_ratio": 1.5},              # not a knob of a toppic sweep
        {"toppic.num_shift": 1},                     # = the baseline, already measured
    ))
    pool = {tuple(c["changes"].items())[0]: c for c in out.metadata["pool"] if c["source"] == "llm"}
    assert pool[("toppic.num_shift", 0)]["status"] == "noop"
    assert pool[("toppic.max_shift", 2000)]["status"] == "inactive"
    assert pool[("topfd.ms_one_sn_ratio", 1.5)]["status"] == "invalid"
    assert pool[("toppic.num_shift", 1)]["status"] == "duplicate"
    assert all(p["source"] == "classic" for p in out.proposals)


async def test_joint_sweep_keeps_topfd_out_of_the_toppic_block():
    ctx = SweepContext(mode="joint", validation="holdout")
    st = _state()
    st.trials[0]["split"] = "A"
    out = await AcquireStage(top_n=3, ctx=ctx).run(st, _plans({"topfd.ms_one_sn_ratio": 1.5}))
    assert out.metadata["block"] == "toppic"
    assert all(set(p["config"].get("topfd", {})) == set() for p in out.proposals)


async def test_unselected_model_plans_carry_to_the_next_cycle():
    st = _state()
    stage = AcquireStage(top_n=1)
    await stage.run(st, _plans({"toppic.num_shift": 2}, {"toppic.approximate_spectra": True}))
    carried = st.metric_history["_backlog"]["toppic"]
    assert any(c["changes"] == {"toppic.approximate_spectra": True} for c in carried)


async def test_an_empty_pool_exhausts_the_block():
    st = _state(cycle=9)
    ctx = SweepContext()
    # every tunable knob already varied at two values
    led = T.Ledger(st.trials)
    for i, k in enumerate(ctx.space.tunable_knobs()):
        led.add(T.Trial(trial_id=f"v{i}", cycle_id=1, config={"toppic": {k.param: "x"}},
                        split="full", pfm=1, parent_id="t-base"))
    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(st, StageOutput(metadata={"plans": []}))
    assert out.proposals == [] and "exhausted" in out.summary
    assert scheduler.converged(st)


def test_a_default_only_ladder_is_never_probed():
    """Narrowing proteoform_type measured as harmful, so its ladder has one rung."""
    st = _state()
    names = {next(iter(c.changes)) for c in classic_candidates(st, SweepContext(), "toppic",
                                                                 T.Ledger(st.trials).get("t-base"))}
    assert "toppic.proteoform_type" not in names


def test_a_knob_that_helped_on_an_older_background_is_retested():
    st = _state({"toppic": {"mass_error_tolerance": 5}})
    led = T.Ledger(st.trials)
    led.add(T.Trial(trial_id="t-ns", cycle_id=1, config={"toppic": {"num_shift": 2}}, split="full",
                    pfm=42, parent_id="t-base",
                    paired={"gained": 3, "lost": 0, "delta": 3, "z": 1.73, "p_gain": 0.125}))
    inc = led.get("t-inc")
    retests = [c for c in classic_candidates(st, SweepContext(), "toppic", inc) if c.kind == "interaction"]
    assert retests and retests[0].changes == {"toppic.num_shift": 2}
