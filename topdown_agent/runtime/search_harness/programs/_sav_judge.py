"""Immutable targeted SAV disambiguation judge refusing over-expanded DBs and global PFM inflation."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from ..contracts import (
    CascadeResult,
    JudgeVerdict,
    TrialNode,
    TrialStatus,
    VerdictKind,
    is_incomparable,
)

DEFAULT_MAX_EXPANSION_RATIO = 1.25

__all__ = [
    "DEFAULT_MAX_EXPANSION_RATIO",
    "SavDisambiguationJudge",
    "SavJudgeConfig",
]


@dataclass(frozen=True, slots=True)
class SavJudgeConfig:
    """Immutable configuration for targeted variant-database SAV disambiguation."""

    max_expansion_ratio: float = DEFAULT_MAX_EXPANSION_RATIO
    min_confirmed_savs: int = 1
    min_disambiguated_savs: int = 0
    min_delta_log10_evalue: float = 1.0
    min_fragment_support: int = 4

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_expansion_ratio) or self.max_expansion_ratio <= 1.0:
            raise ValueError(f"max_expansion_ratio must be finite and > 1.0, got {self.max_expansion_ratio!r}")
        if self.min_confirmed_savs < 1:
            raise ValueError(f"min_confirmed_savs must be >= 1, got {self.min_confirmed_savs}")
        if self.min_disambiguated_savs < 0:
            raise ValueError(f"min_disambiguated_savs must be >= 0, got {self.min_disambiguated_savs}")
        if not math.isfinite(self.min_delta_log10_evalue) or self.min_delta_log10_evalue < 0.0:
            raise ValueError(f"min_delta_log10_evalue must be finite and >= 0, got {self.min_delta_log10_evalue!r}")
        if self.min_fragment_support < 0:
            raise ValueError(f"min_fragment_support must be >= 0, got {self.min_fragment_support}")


def _sav_stats(trial: TrialNode, extra_ratio: float | None = None) -> dict[str, Any]:
    ratio = extra_ratio if extra_ratio is not None else trial.metrics.get("expansion_ratio", 1.0)
    return {
        "comparability_scope": "variant_targeted",
        "confirmed_sav_count": trial.metrics.get("confirmed_sav_count", 0.0),
        "disambiguated_sav_count": trial.metrics.get("disambiguated_sav_count", 0.0),
        "mean_delta_log10_evalue": trial.metrics.get("mean_delta_log10_evalue", 0.0),
        "mean_fragment_support": trial.metrics.get("mean_fragment_support", 0.0),
        "expansion_ratio": ratio,
    }


def _verdict_result(
    stage_kind: tuple[Literal["screen", "selection", "heldout"], VerdictKind],
    ids: tuple[str | None, str],
    reason: str,
    stats: dict[str, Any],
    *,
    adopted: bool = False,
    adopted_by: str | None = None,
) -> CascadeResult:
    stage, kind = stage_kind
    return CascadeResult(
        verdict=JudgeVerdict(kind=kind, adopted_by=adopted_by, stats=stats, reason=reason),
        incumbent_trial_id=ids[0],
        candidate_trial_id=ids[1],
        stage=stage,
        adopted=adopted,
    )


def _check_trial_gate(
    trial: TrialNode,
    max_expansion_ratio: float,
    *,
    selection_ratio: float | None = None,
) -> tuple[VerdictKind, str] | None:
    if is_incomparable(trial):
        return VerdictKind.INCOMPARABLE, "trial marked incomparable"
    if trial.status is not TrialStatus.OK:
        return VerdictKind.REJECTED, f"trial status={trial.status.value}"
    for key, raw in trial.metrics.items():
        if not math.isfinite(float(raw)):
            return VerdictKind.REJECTED, f"non-finite metric {key!r}"
    for ratio_val in (trial.metrics.get("expansion_ratio"), selection_ratio):
        if ratio_val is None:
            continue
        fval = float(ratio_val)
        if not math.isfinite(fval) or fval < 1.0 or fval > max_expansion_ratio:
            return (
                VerdictKind.INCOMPARABLE,
                f"expansion_ratio={fval:.4f} exceeds cap {max_expansion_ratio:.4f}",
            )
    return None


def _sav_rank(trial: TrialNode) -> tuple[float, float, float]:
    return (
        float(trial.metrics.get("confirmed_sav_count", 0.0)),
        float(trial.metrics.get("disambiguated_sav_count", 0.0)),
        float(trial.metrics.get("mean_delta_log10_evalue", 0.0)),
    )


class SavDisambiguationJudge:
    """Immutable targeted SAV judge refusing global-PFM adoption and over-expanded DBs."""

    __slots__ = ("_config", "_frozen")

    def __init__(self, config: SavJudgeConfig | None = None) -> None:
        object.__setattr__(self, "_config", config if config is not None else SavJudgeConfig())
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot assign {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    @property
    def config(self) -> SavJudgeConfig:
        """Return the frozen SavJudgeConfig."""
        return self._config

    def _meets_thresholds(self, trial: TrialNode) -> tuple[bool, str]:
        confirmed = float(trial.metrics.get("confirmed_sav_count", 0.0))
        disamb = float(trial.metrics.get("disambiguated_sav_count", 0.0))
        delta_e = float(trial.metrics.get("mean_delta_log10_evalue", 0.0))
        frags = float(trial.metrics.get("mean_fragment_support", 0.0))
        if confirmed < self._config.min_confirmed_savs:
            return False, f"confirmed_sav_count={confirmed:g} < {self._config.min_confirmed_savs}"
        if disamb < self._config.min_disambiguated_savs:
            return False, f"disambiguated_sav_count={disamb:g} < {self._config.min_disambiguated_savs}"
        if delta_e < self._config.min_delta_log10_evalue:
            return False, f"mean_delta_log10_evalue={delta_e:.3f} < {self._config.min_delta_log10_evalue:.3f}"
        if frags < self._config.min_fragment_support:
            return False, f"mean_fragment_support={frags:.2f} < {self._config.min_fragment_support}"
        return True, "targeted SAV thresholds satisfied"

    def screen(self, baseline: TrialNode | None, candidate: TrialNode) -> CascadeResult:
        """Stage 1 screen enforcing comparability, finiteness, and expansion cap."""
        base_id = baseline.trial_id if baseline is not None else None
        stats = _sav_stats(candidate)
        gate = _check_trial_gate(candidate, self._config.max_expansion_ratio)
        if gate is not None:
            return _verdict_result(("screen", gate[0]), (base_id, candidate.trial_id), gate[1], stats)
        return _verdict_result(
            ("screen", VerdictKind.SCREENED), (base_id, candidate.trial_id), "passed targeted SAV screen",
            stats, adopted=True,
        )

    def evaluate_selection(
        self,
        incumbent: TrialNode | None,
        candidate: TrialNode,
        *,
        baseline: TrialNode | None = None,
    ) -> CascadeResult:
        """Stage 2 targeted SAV selection ignoring global PFM count inflation."""
        del baseline
        inc_id = incumbent.trial_id if incumbent is not None else None
        stats = _sav_stats(candidate)
        gate = _check_trial_gate(candidate, self._config.max_expansion_ratio)
        if gate is not None:
            return _verdict_result(("selection", gate[0]), (inc_id, candidate.trial_id), gate[1], stats)
        ok, reason = self._meets_thresholds(candidate)
        if not ok:
            return _verdict_result(("selection", VerdictKind.REJECTED), (inc_id, candidate.trial_id), reason, stats)
        if (
            incumbent is not None
            and float(incumbent.metrics.get("confirmed_sav_count", 0.0)) > 0.0
            and _sav_rank(candidate) <= _sav_rank(incumbent)
        ):
            return _verdict_result(
                ("selection", VerdictKind.REJECTED), (inc_id, candidate.trial_id),
                "no targeted SAV improvement over incumbent", stats,
            )
        return _verdict_result(
            ("selection", VerdictKind.ADOPTED), (inc_id, candidate.trial_id), reason,
            stats, adopted=True, adopted_by="sav_disambiguation",
        )

    def evaluate_heldout(
        self,
        baseline: TrialNode,
        incumbent: TrialNode,
        *,
        baseline_selection: TrialNode | None = None,
        incumbent_selection: TrialNode | None = None,
    ) -> CascadeResult:
        """Stage 3 targeted held-out gate enforcing expansion cap and SAV disambiguation."""
        del baseline_selection
        sel_ratio = incumbent_selection.metrics.get("expansion_ratio") if incumbent_selection is not None else None
        stats = _sav_stats(incumbent, extra_ratio=sel_ratio if "expansion_ratio" not in incumbent.metrics else None)
        base_gate = _check_trial_gate(baseline, self._config.max_expansion_ratio)
        if base_gate is not None:
            return _verdict_result(
                ("heldout", base_gate[0]), (baseline.trial_id, incumbent.trial_id), f"baseline: {base_gate[1]}", stats,
            )
        inc_gate = _check_trial_gate(incumbent, self._config.max_expansion_ratio, selection_ratio=sel_ratio)
        if inc_gate is not None:
            return _verdict_result(
                ("heldout", inc_gate[0]), (baseline.trial_id, incumbent.trial_id), inc_gate[1], stats,
            )
        ok, reason = self._meets_thresholds(incumbent)
        if not ok:
            return _verdict_result(
                ("heldout", VerdictKind.REJECTED), (baseline.trial_id, incumbent.trial_id), reason, stats,
            )
        if float(incumbent.metrics.get("confirmed_sav_count", 0.0)) <= float(
            baseline.metrics.get("confirmed_sav_count", 0.0)
        ):
            return _verdict_result(
                ("heldout", VerdictKind.REJECTED), (baseline.trial_id, incumbent.trial_id),
                "heldout confirmed_sav_count did not exceed baseline", stats,
            )
        return _verdict_result(
            ("heldout", VerdictKind.ADOPTED), (baseline.trial_id, incumbent.trial_id),
            "heldout targeted SAV confirmed", stats, adopted=True, adopted_by="sav_disambiguation",
        )
