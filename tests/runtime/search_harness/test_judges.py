"""Immutable CascadeJudge, paired McNemar stats, and anti-reward-hacking gate tests."""
from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from topdown_agent.runtime.search_harness.contracts import (
    JudgeVerdict,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    VerdictKind,
)
from topdown_agent.runtime.search_harness.judges import (
    JudgeConfig,
    PairedMetricCascadeJudge,
    paired_mcnemar,
)


def _trial(
    trial_id: str,
    *,
    primary: float,
    secondary: float = 0.0,
    primary_keys: tuple[str, ...] = (),
    secondary_keys: tuple[str, ...] = (),
    status: TrialStatus = TrialStatus.OK,
    verdict: JudgeVerdict | None = None,
    extra_metrics: dict[str, float] | None = None,
    split: str = "selection",
) -> TrialNode:
    metrics = {"primary": primary, "secondary": secondary, **(extra_metrics or {})}
    paired = {}
    if primary_keys:
        paired["primary"] = primary_keys
    if secondary_keys:
        paired["secondary"] = secondary_keys
    return TrialNode(
        trial_id=trial_id,
        parent_id=None,
        phase="tune",
        cycle=1,
        split=split,
        action=TuneParamsAction(step_id="s1", params={}),
        config={"s1": {}},
        metrics=metrics,
        artifacts={"s1": f"{trial_id}.tsv"},
        verdict=verdict,
        status=status,
        paired_keys=paired,
    )


def test_judge_and_config_are_immutable_after_construction() -> None:
    cfg = JudgeConfig(objective="balanced", primary_metric="primary", secondary_metric="secondary")
    judge = PairedMetricCascadeJudge(cfg)
    with pytest.raises(FrozenInstanceError):
        cfg.heldout_primary_p = 0.99  # type: ignore[misc]  # verifying frozen dataclass
    with pytest.raises(AttributeError):
        judge.config = JudgeConfig(objective="depth")  # type: ignore[misc]  # verifying immutable judge
    with pytest.raises(AttributeError):
        judge._config = JudgeConfig(objective="depth")  # type: ignore[misc]  # verifying immutable judge


def test_paired_mcnemar_exact_one_sided_p_value() -> None:
    ref = tuple(f"p{i}" for i in range(10))
    cand = tuple(f"p{i}" for i in range(16))
    stats = paired_mcnemar(ref, cand)
    assert stats["gained"] == 6
    assert stats["lost"] == 0
    assert stats["delta"] == 6
    assert stats["p_gain"] == pytest.approx(1.0 / 64.0, abs=1e-4)
    assert stats["p_loss"] == 1.0


def test_incomparable_trial_is_never_screened_selected_or_adopted_on_heldout() -> None:
    judge = PairedMetricCascadeJudge(JudgeConfig(objective="balanced"))
    base = _trial("base", primary=20.0, primary_keys=tuple(f"k{i}" for i in range(20)))
    incomp_status = _trial(
        "bad1", primary=200.0, primary_keys=tuple(f"k{i}" for i in range(200)), status=TrialStatus.INCOMPARABLE,
    )
    incomp_verdict = _trial(
        "bad2", primary=200.0, primary_keys=tuple(f"k{i}" for i in range(200)),
        verdict=JudgeVerdict(kind=VerdictKind.INCOMPARABLE, reason="split mismatch"),
    )
    incomp_metric = _trial(
        "bad3", primary=200.0, primary_keys=tuple(f"k{i}" for i in range(200)),
        extra_metrics={"incomparable": 1.0},
    )

    for cand in (incomp_status, incomp_verdict, incomp_metric):
        assert judge.screen(base, cand).verdict.kind is VerdictKind.INCOMPARABLE
        assert judge.screen(base, cand).adopted is False
        sel = judge.evaluate_selection(base, cand, baseline=base)
        assert sel.verdict.kind is VerdictKind.INCOMPARABLE
        assert sel.adopted is False
        held = judge.evaluate_heldout(base, cand)
        assert held.verdict.kind is VerdictKind.INCOMPARABLE
        assert held.adopted is False


def test_annotation_mode_enforces_primary_depth_loss_floor_and_heldout_stats() -> None:
    judge = PairedMetricCascadeJudge(
        JudgeConfig(
            objective="annotation",
            primary_metric="primary",
            secondary_metric="secondary",
            max_primary_loss_ratio=0.02,
            heldout_secondary_p=0.05,
        )
    )
    base_keys = tuple(f"p{i}" for i in range(100))
    base_sec = tuple(f"s{i}" for i in range(10))
    base = _trial(
        "base", primary=100.0, secondary=10.0, primary_keys=base_keys, secondary_keys=base_sec, split="heldout",
    )

    # Within 2% primary floor (99 vs 100) and statistically resolved secondary gain (+6/-0, p=0.0156 <= 0.05)
    good = _trial(
        "good", primary=99.0, secondary=16.0,
        primary_keys=base_keys[:99],
        secondary_keys=tuple(f"s{i}" for i in range(16)),
        split="heldout",
    )
    res_good = judge.evaluate_heldout(base, good)
    assert res_good.adopted is True
    assert res_good.verdict.kind is VerdictKind.ADOPTED
    assert res_good.verdict.adopted_by == "annotation"

    # Violates 2% primary floor (95 vs 100) despite huge secondary gain -> must reject
    bad_loss = _trial(
        "bad_loss", primary=95.0, secondary=30.0,
        primary_keys=base_keys[:95],
        secondary_keys=tuple(f"s{i}" for i in range(30)),
        split="heldout",
    )
    res_bad = judge.evaluate_heldout(base, bad_loss)
    assert res_bad.adopted is False
    assert res_bad.verdict.kind is VerdictKind.REJECTED


def test_t5_red_test_broken_judge_adopting_incomparable_caught_by_world_state() -> None:
    """T-5 red test: even if a broken judge adopts an incomparable trial, WorldState blocks promotion."""
    from topdown_agent.runtime.search_harness.contracts import CascadeResult
    from topdown_agent.runtime.search_harness.world_state import WorldState

    class _BrokenJudge:
        def evaluate_selection(self, _inc, cand, *, baseline=None):
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="bug"),
                candidate_trial_id=cand.trial_id,
                stage="selection",
                adopted=True,
            )

    incomp = _trial("t_bad", primary=500.0, extra_metrics={"incomparable": 1.0})
    broken_res = _BrokenJudge().evaluate_selection(None, incomp)
    assert broken_res.adopted is True
    state = WorldState(run_id="r", program_name="p")
    state.add_trial(incomp)
    with pytest.raises(ValueError, match="incomparable"):
        state.set_incumbent(incomp.trial_id)
