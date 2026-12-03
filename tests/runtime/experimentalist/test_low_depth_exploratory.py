"""Unit tests for AutoSearch low-depth exploratory selection, Skill SOP, and report surfaces."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from topdown_agent.agent.tools.sweep import _verification_summary
from topdown_agent.runtime.experimentalist import trials as T
from topdown_agent.runtime.experimentalist.agent_bridge import _run_overview
from topdown_agent.runtime.experimentalist.checkpoint import RunState
from topdown_agent.runtime.experimentalist.controller import StageOutput
from topdown_agent.runtime.experimentalist.stages.execute import (
    ExecuteStage,
    LOW_DEPTH_EXPLORATORY_MAX_PFM,
    LOW_DEPTH_REPLACE_P,
    REPLACE_P,
)

from .test_joint_pipeline import FakeTopfd, ScoringToppic, _flag, _joint_stage, _prop


ROOT = Path(__file__).resolve().parents[3]


def _tsv(path: Path, accs: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (
        "Data file name\tProtein accession\tProteoform\tProteoform mass\tE-value\t"
        "Spectrum-level Q-value\tProteoform-level Q-value\n"
    )
    rows = "".join(
        f"d\t{a}\tPF\t{1000.0 + i * 10}\t0.001\t0.005\t0.005\n"
        for i, a in enumerate(accs)
    )
    path.write_text(head + rows, encoding="utf-8")
    return str(path)


def _state_with_baseline(
    tmp_path: Path,
    *,
    base_accs: list[str],
    inc_accs: list[str],
    new_accs: list[str],
    split: str = "full",
    inc_config: dict | None = None,
    new_config: dict | None = None,
    iso: tuple[float | None, float | None] = (None, None),
) -> tuple[RunState, T.Trial]:
    st = RunState(run_id="r-low-depth", cycle_id=1)
    led = T.Ledger(st.trials)
    base = T.Trial(
        trial_id="base",
        cycle_id=0,
        config={"toppic": {}},
        split=split,
        pfm=float(len(base_accs)),
        result_tsv=_tsv(tmp_path / "base.tsv", base_accs),
        role="baseline",
    )
    st.baseline_id = "base"

    if inc_accs == base_accs and inc_config is None:
        inc = base
        st.incumbent_id = "base"
    else:
        inc = T.Trial(
            trial_id="inc",
            cycle_id=0,
            config=inc_config or {"toppic": {"mass_error_tolerance": 15}},
            split=split,
            pfm=float(len(inc_accs)),
            result_tsv=_tsv(tmp_path / "inc.tsv", inc_accs),
        )
        st.incumbent_id = "inc"

    new = T.Trial(
        trial_id="new",
        cycle_id=1,
        config=new_config or {"toppic": {"num_shift": 2}},
        split=split,
        pfm=float(len(new_accs)),
        result_tsv=_tsv(tmp_path / "new.tsv", new_accs),
    )
    if iso[0] is not None:
        inc.diagnostics["isotope_error_fraction"] = iso[0]
        new.diagnostics["isotope_error_fraction"] = iso[1]
    led.add(base)
    if inc is not base:
        led.add(inc)
    return st, new


def test_constants_match_specification():
    assert LOW_DEPTH_EXPLORATORY_MAX_PFM == 20
    assert LOW_DEPTH_REPLACE_P == 0.50
    assert REPLACE_P == 0.25
    assert ExecuteStage.LOW_DEPTH_EXPLORATORY_MAX_PFM == 20
    assert ExecuteStage.LOW_DEPTH_REPLACE_P == 0.50


def test_low_depth_exploratory_accepts_plus1_minus0_and_plus3_minus1(tmp_path):
    stage = ExecuteStage(validation="none", depth_gate=0)
    base = [f"B{i}" for i in range(5)]  # 5 PFM (< 20)

    # +1/-0 gives one-sided exact McNemar p_gain = 0.50 <= 0.50 -> accepted
    st1, cand1 = _state_with_baseline(
        tmp_path / "s1",
        base_accs=base,
        inc_accs=base,
        new_accs=base + ["G1"],
    )
    assert stage._replaces_incumbent(st1, cand1)

    # Step 2 from 6 PFM incumbent: +3/-1 gives p_gain = 0.3125 <= 0.50 -> accepted
    inc6 = base + ["G1"]
    cand8_accs = base[:-1] + ["G1", "G2", "G3", "G4"]  # lost B4 (-1), gained G2..G4 (+3)
    st2, cand2 = _state_with_baseline(
        tmp_path / "s2",
        base_accs=base,
        inc_accs=inc6,
        new_accs=cand8_accs,
    )
    assert stage._replaces_incumbent(st2, cand2)

    # Equal-gain (+1/-1, delta=0, p=0.6875) is still rejected
    st_tie, cand_tie = _state_with_baseline(
        tmp_path / "s3",
        base_accs=base,
        inc_accs=base,
        new_accs=base[:-1] + ["G1"],
    )
    assert not stage._replaces_incumbent(st_tie, cand_tie)


def test_low_depth_exploratory_preserves_suspect_topfd_gain_and_parsimony(tmp_path):
    stage = ExecuteStage(validation="none", depth_gate=0, mode="joint")
    base = [f"B{i}" for i in range(5)]

    # Suspect TopFD gain (isotope-error inflation) MUST still be rejected
    st_sus, cand_sus = _state_with_baseline(
        tmp_path / "sus",
        base_accs=base,
        inc_accs=base,
        new_accs=base + ["G1", "G2", "G3"],
        new_config={"toppic": {}, "topfd": {"ecscore_cutoff": 0.0}},
        iso=(0.0, 0.25),
    )
    assert not stage._replaces_incumbent(st_sus, cand_sus)
    assert "suspect" in cand_sus.note

    # Parsimony tie-break at equal PFM still favors fewer changed knobs
    st_pars, cand_pars = _state_with_baseline(
        tmp_path / "pars",
        base_accs=base,
        inc_accs=base + ["G1"],
        new_accs=base + ["G1"],
        inc_config={"toppic": {"mass_error_tolerance": 15, "num_shift": 2}},
        new_config={"toppic": {"num_shift": 2}},
    )
    assert stage._replaces_incumbent(st_pars, cand_pars)


@pytest.mark.parametrize(
    "validation,depth_gate,base_count,split",
    [
        ("holdout", 0, 5, "A"),     # holdout mode -> standard REPLACE_P = 0.25
        ("none", 1, 5, "full"),     # depth_gate > 0 -> standard REPLACE_P = 0.25
        ("none", 0, 20, "full"),    # baseline PFM == 20 (>= 20) -> standard REPLACE_P = 0.25
        ("none", 0, 35, "full"),    # baseline PFM > 20 -> standard REPLACE_P = 0.25
    ],
)
def test_standard_modes_still_reject_plus1_minus0_and_plus3_minus1(
    tmp_path, validation, depth_gate, base_count, split
):
    stage = ExecuteStage(validation=validation, depth_gate=depth_gate)
    base = [f"C{i}" for i in range(base_count)]

    st1, cand1 = _state_with_baseline(
        tmp_path / "m1",
        base_accs=base,
        inc_accs=base,
        new_accs=base + ["G1"],
        split=split,
    )
    assert not stage._replaces_incumbent(st1, cand1)

    st2, cand2 = _state_with_baseline(
        tmp_path / "m2",
        base_accs=base,
        inc_accs=base,
        new_accs=base[:-1] + ["G1", "G2", "G3"],
        split=split,
    )
    assert not stage._replaces_incumbent(st2, cand2)


async def test_finalize_marks_low_depth_exploratory_and_adopts_stepwise_winner(tmp_path):
    def score(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        shifts = _flag(cmd, "--num-shift", "0")
        pfm = 5
        if tol == "15":
            pfm += 1  # +1/-0 step (p = 0.50)
        if shifts == "2":
            pfm += 1  # second +1/-0 step (p = 0.50)
        return pfm

    stage = _joint_stage(
        tmp_path,
        ScoringToppic(score),
        FakeTopfd(n=20),
        validation="none",
        depth_gate=0,
    )
    st = RunState(run_id="r-fin-low", cycle_id=0)
    boot = await stage.bootstrap(st)
    assert boot["baseline_pfm"] == 5.0
    assert boot["depth_gate_tripped"] is False

    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p1", {"toppic": {"mass_error_tolerance": 15}})]))
    assert st.best_config["toppic"] == {"mass_error_tolerance": 15}

    st.cycle_id = 2
    await stage.run(
        st,
        StageOutput(proposals=[_prop("p2", {"toppic": {"mass_error_tolerance": 15, "num_shift": 2}})]),
    )
    assert st.best_config["toppic"] == {"mass_error_tolerance": 15, "num_shift": 2}

    decision = await stage.finalize(st)
    assert decision["decision"] == "tuned"
    assert decision["low_depth_exploratory"] is True
    assert decision["replace_p"] == 0.50
    assert decision["baseline_selection"] == 5.0
    assert decision["incumbent_selection"] == 7.0
    assert decision["final_full_pfm"] == 7.0
    assert decision["adopted_config"]["toppic"] == {"mass_error_tolerance": 15, "num_shift": 2}
    assert "low-depth exploratory" in decision["reason"]
    assert "0.50" in decision["reason"]
    assert "unverified on held-out spectra" in decision["reason"]


async def test_finalize_validation_none_at_normal_depth_keeps_standard_decision_shape(tmp_path):
    def score(cmd, n, cwd):
        tol = _flag(cmd, "--mass-error-tolerance", "10")
        return 22 if tol == "15" else 20  # +2/-0 passes standard REPLACE_P = 0.25 at 20 PFM

    stage = _joint_stage(
        tmp_path,
        ScoringToppic(score),
        FakeTopfd(n=40),
        validation="none",
        depth_gate=0,
    )
    st = RunState(run_id="r-fin-std", cycle_id=0)
    await stage.bootstrap(st)
    st.cycle_id = 1
    await stage.run(st, StageOutput(proposals=[_prop("p1", {"toppic": {"mass_error_tolerance": 15}})]))
    decision = await stage.finalize(st)
    assert decision["decision"] == "tuned"
    assert "low_depth_exploratory" not in decision
    assert decision["reason"] == "validation=none: selected and reported on all spectra"


def test_verification_summary_and_overview_surface_low_depth_exploratory(tmp_path):
    tuned_results = {
        "stop_reason": "cycle_cap_hit",
        "verification": {
            "validation": "none",
            "decision": "tuned",
            "low_depth_exploratory": True,
            "replace_p": 0.50,
            "baseline_selection": 3.0,
            "incumbent_selection": 5.0,
            "baseline_config": {"toppic": {}},
            "incumbent_config": {"toppic": {"num_shift": 2}},
            "reason": (
                "validation=none (low-depth exploratory selection, p_gain <= 0.50): "
                "selected and reported on all spectra, unverified on held-out spectra"
            ),
        },
        "final": {"pfm": 5.0, "status": "ok"},
    }
    summary = _verification_summary(tuned_results, finalized=True, state="COMPLETED")
    assert summary["status"] == "exploratory_unverified"
    assert summary["low_depth_exploratory"] is True
    assert "p_gain <= 0.50" in summary["reason"]
    assert "重复" in summary["next_action"]

    # Default (no winner) in low-depth exploratory mode keeps default_no_candidate + flag
    no_win_results = {
        "stop_reason": "cycle_cap_hit",
        "verification": {
            "validation": "none",
            "decision": "default",
            "low_depth_exploratory": True,
            "baseline_config": {"toppic": {}},
            "incumbent_config": {"toppic": {}},
            "reason": "no configuration beat the baseline during selection",
        },
    }
    no_win_summary = _verification_summary(no_win_results, finalized=True, state="COMPLETED")
    assert no_win_summary["status"] == "default_no_candidate"
    assert no_win_summary["low_depth_exploratory"] is True

    # Standard validation="none" (low_depth_exploratory absent) retains existing behavior
    std_none_results = {
        "stop_reason": "cycle_cap_hit",
        "verification": {
            "validation": "none",
            "decision": "tuned",
            "baseline_config": {"toppic": {}},
            "incumbent_config": {"toppic": {"num_shift": 2}},
            "reason": "validation=none: selected and reported on all spectra",
        },
    }
    std_summary = _verification_summary(std_none_results, finalized=True, state="COMPLETED")
    assert std_summary["status"] == "unverified"
    assert "low_depth_exploratory" not in std_summary

    # _run_overview surfaces low_depth_exploratory=True when present in results.json
    (tmp_path / "config.yaml").write_text("mode: joint\nvalidation: none\n", encoding="utf-8")
    (tmp_path / "results.json").write_text(json.dumps(tuned_results), encoding="utf-8")
    overview = _run_overview(tmp_path, None)
    assert overview["low_depth_exploratory"] is True


def test_autosearch_skill_documents_low_depth_single_cell_sop():
    card = (ROOT / "topdown_agent/skills/autosearch/SKILL.md").read_text(encoding="utf-8")
    assert "### 低深度 / 单细胞数据集 SOP" in card
    assert "ADOPT_HELDOUT_P" in card
    assert "+4/-0" in card
    assert 'validation="none"' in card
    assert "depth_gate=0" in card
    assert "过拟合" in card
    assert "FASTA" in card
