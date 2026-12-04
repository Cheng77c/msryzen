"""TDD tests for Cycle-1 promotion of UniProt PTM prior in AcquireStage."""
from __future__ import annotations

import pytest

from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.stages.acquire import AcquireStage
from topdown_agent.runtime.experimentalist.stages.llm._ctx import SweepContext


def _make_state_with_baseline(
    *,
    ptm_prior: list[str] | None = None,
    shift_recs: list[str] | None = None,
    mode: str = "toppic",
) -> tuple[RunState, SweepContext]:
    base_cfg = T.normalize({"toppic": {}, "topfd": {}})
    base = T.Trial(
        trial_id="t-base",
        cycle_id=0,
        config=base_cfg,
        split="A",
        status="ok",
        pfm=25.0,
        role="baseline",
    )
    state = RunState(
        run_id="r-ptm-prior",
        cycle_id=1,
        baseline_id=base.trial_id,
        incumbent_id=base.trial_id,
        evidence={
            "mass_error": {"suggested_tolerance_ppm": 5, "median_ppm": 1.2, "sigma_ppm": 0.8, "n": 10},
            **({"ptm_prior": list(ptm_prior)} if ptm_prior else {}),
        },
        metric_history={
            **({"_shift_ptm_candidates": list(shift_recs)} if shift_recs else {}),
        },
    )
    T.Ledger(state.trials).add(base)
    ctx = SweepContext(mode=mode, validation="holdout")
    return state, ctx


@pytest.mark.asyncio
async def test_cycle1_promotes_ptm_prior_when_shift_evidence_empty() -> None:
    state, ctx = _make_state_with_baseline(ptm_prior=["acetyl", "dimethyl", "methyl"])
    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    var_props = [p for p in out.proposals if (p["config"].get("toppic") or {}).get("variable_ptms")]
    assert len(var_props) == 1
    toppic_cfg = var_props[0]["config"]["toppic"]
    assert toppic_cfg["variable_ptms"] == "acetyl+dimethyl+methyl"
    # Prior-seeded variable_ptms must keep num_shift=1 to avoid combinatorial blow-up.
    assert toppic_cfg.get("num_shift", 1) == 1
    assert "UniProt PTM prior" in var_props[0]["rationale"]


@pytest.mark.asyncio
async def test_cycle1_shift_evidence_takes_precedence_over_ptm_prior() -> None:
    state, ctx = _make_state_with_baseline(
        ptm_prior=["acetyl", "dimethyl", "methyl"],
        shift_recs=["oxidation"],
    )
    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    var_props = [p for p in out.proposals if (p["config"].get("toppic") or {}).get("variable_ptms")]
    assert len(var_props) == 1
    assert var_props[0]["config"]["toppic"]["variable_ptms"] == "oxidation"
    assert "baseline shift evidence" in var_props[0]["rationale"]


@pytest.mark.asyncio
async def test_cycle2_moves_on_after_ptm_prior_trial_shows_no_gain() -> None:
    state, ctx = _make_state_with_baseline(ptm_prior=["acetyl", "dimethyl", "methyl"])
    prior_cfg = T.normalize({"toppic": {"variable_ptms": "acetyl+dimethyl+methyl"}, "topfd": {}})
    tol_cfg = T.normalize({"toppic": {"mass_error_tolerance": 5}, "topfd": {}})
    led = T.Ledger(state.trials)
    led.add(T.Trial(
        trial_id="t-prior", cycle_id=1, config=prior_cfg, split="A", status="ok", pfm=25.0,
        parent_id="t-base", role="explore", named_ptm_count=0,
    ))
    led.add(T.Trial(
        trial_id="t-tol", cycle_id=1, config=tol_cfg, split="A", status="ok", pfm=25.0,
        parent_id="t-base", role="explore",
    ))
    state.cycle_id = 2
    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    assert len(out.proposals) == 2
    assert all(not (p["config"].get("toppic") or {}).get("variable_ptms") for p in out.proposals)


@pytest.mark.asyncio
async def test_healthy_topfd_diagnostics_exhausts_topfd_block_immediately() -> None:
    state, ctx = _make_state_with_baseline(mode="joint")
    state.evidence["topfd_diagnostics"] = {
        "deconv_coverage": 0.99,
        "median_peaks_per_spectrum": 125.0,
    }
    state.evidence["fasta_stats"] = {
        "n_proteins": 185, "cys_protein_fraction": 0.05, "max_seq_len": 250, "max_mass_da": 27800.0,
    }
    state.scheduler = {
        "order": ["toppic", "topfd"],
        "block": "topfd",
        "cycles": 0,
        "stall": 0,
        "improved_in_visit": False,
        "fruitless": {"toppic": 1, "topfd": 0},
        "exhausted": [],
        "log": [],
    }
    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    assert out.proposals == []
    assert "topfd" in state.scheduler["exhausted"]


@pytest.mark.asyncio
async def test_degraded_topfd_diagnostics_proposes_only_targeted_knobs() -> None:
    state, ctx = _make_state_with_baseline(mode="joint")
    state.evidence["topfd_diagnostics"] = {
        "deconv_coverage": 0.70,
        "median_peaks_per_spectrum": 120.0,
    }
    state.evidence["fasta_stats"] = {
        "n_proteins": 50, "cys_protein_fraction": 0.5, "max_seq_len": 200, "max_mass_da": 22243.0,
    }
    state.scheduler = {
        "order": ["toppic", "topfd"],
        "block": "topfd",
        "cycles": 0,
        "stall": 0,
        "improved_in_visit": False,
        "fruitless": {"toppic": 1, "topfd": 0},
        "exhausted": [],
        "log": [],
    }
    stage = AcquireStage(top_n=6, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    proposed_knobs = {k for p in out.proposals for k in (p["config"].get("topfd") or {})}
    assert proposed_knobs <= {"ms_one_sn_ratio", "ecscore_cutoff", "single_scan_noise"}
    assert "ms_one_sn_ratio" in proposed_knobs
    assert "ms_two_sn_ratio" not in proposed_knobs
    assert "env_cnn_cutoff" not in proposed_knobs


@pytest.mark.asyncio
async def test_fixed_mod_skipped_for_low_cys_fasta_and_allowed_for_high_cys() -> None:
    for cys_frac, expect_fixed_mod in ((0.05, False), (0.60, True)):
        state, ctx = _make_state_with_baseline()
        state.evidence["fasta_stats"] = {
            "n_proteins": 100, "cys_protein_fraction": cys_frac, "max_seq_len": 200, "max_mass_da": 22243.0,
        }
        stage = AcquireStage(top_n=20, ctx=ctx)
        out = await stage.run(state, prior_output=None)
        pool_knobs = {k for item in out.metadata["pool"] for k in item["changes"]}
        assert ("toppic.fixed_mod" in pool_knobs) is expect_fixed_mod


@pytest.mark.asyncio
async def test_combinatorial_guard_blocks_num_shift_2_with_3plus_variable_ptms() -> None:
    state, ctx = _make_state_with_baseline(ptm_prior=["phospho", "acetyl", "methyl"])
    var3_cfg = T.normalize({"toppic": {"variable_ptms": "phospho+acetyl+methyl"}, "topfd": {}})
    led = T.Ledger(state.trials)
    t_var3 = T.Trial(
        trial_id="t-var3", cycle_id=1, config=var3_cfg, split="A", status="ok",
        pfm=25.0, parent_id="t-base", role="explore", named_ptm_count=4,
    )
    led.add(t_var3)
    state.incumbent_id = t_var3.trial_id
    state.cycle_id = 2

    stage = AcquireStage(top_n=6, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    for p in out.proposals:
        t_cfg = p["config"].get("toppic") or {}
        if t_cfg.get("variable_ptms"):
            assert t_cfg.get("num_shift", 1) == 1
    inactive_ns2 = [
        item for item in out.metadata["pool"]
        if item["changes"].get("toppic.num_shift") == 2 and item["status"] == "inactive"
    ]
    assert inactive_ns2


@pytest.mark.asyncio
async def test_cycle2_prunes_zero_hit_ptm_from_prior_and_adds_next_candidate() -> None:
    state, ctx = _make_state_with_baseline(ptm_prior=["phospho", "acetyl", "methyl"])
    state.evidence["ptm_prior_pool"] = ["phospho", "acetyl", "methyl", "dimethyl", "succinyl"]
    var3_cfg = T.normalize({"toppic": {"variable_ptms": "phospho+acetyl+methyl"}, "topfd": {}})
    led = T.Ledger(state.trials)
    t_c1 = T.Trial(
        trial_id="t-c1", cycle_id=1, config=var3_cfg, split="A", status="ok",
        pfm=25.0, parent_id="t-base", role="explore", named_ptm_count=5,
        paired={"gained": 0, "lost": 0, "delta": 0, "p_gain": 1.0, "p_loss": 1.0},
    )
    led.add(t_c1)
    state.incumbent_id = t_c1.trial_id
    state.evidence["ptm_observed_counts"] = {"t-c1": {"acetyl": 2, "methyl": 3}}
    state.cycle_id = 2

    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    var_props = [
        p for p in out.proposals
        if (p["config"].get("toppic") or {}).get("variable_ptms") == "acetyl+methyl+dimethyl"
    ]
    assert len(var_props) == 1
    assert var_props[0]["config"]["toppic"].get("num_shift", 1) == 1


@pytest.mark.asyncio
async def test_cycle2_does_not_prune_when_all_prior_ptms_had_zero_hits() -> None:
    state, ctx = _make_state_with_baseline(ptm_prior=["phospho", "acetyl", "methyl"])
    state.evidence["ptm_prior_pool"] = ["phospho", "acetyl", "methyl", "dimethyl", "succinyl"]
    var3_cfg = T.normalize({"toppic": {"variable_ptms": "phospho+acetyl+methyl"}, "topfd": {}})
    led = T.Ledger(state.trials)
    t_c1 = T.Trial(
        trial_id="t-c1", cycle_id=1, config=var3_cfg, split="A", status="ok",
        pfm=25.0, parent_id="t-base", role="explore", named_ptm_count=0,
        paired={"gained": 0, "lost": 0, "delta": 0, "p_gain": 1.0, "p_loss": 1.0},
    )
    led.add(t_c1)
    state.evidence["ptm_observed_counts"] = {"t-c1": {}}
    state.cycle_id = 2

    stage = AcquireStage(top_n=2, ctx=ctx)
    out = await stage.run(state, prior_output=None)

    assert all(not (p["config"].get("toppic") or {}).get("variable_ptms") for p in out.proposals)
