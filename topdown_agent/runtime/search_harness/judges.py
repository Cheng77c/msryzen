"""Immutable statistical cascade judges with exact one-sided McNemar tests."""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

from .contracts import CascadeResult, JudgeVerdict, TrialNode, TrialStatus, VerdictKind, is_incomparable


def binom_tail(k: int, n: int) -> float:
    """Return exact P(X >= k) for X ~ Binomial(n, 0.5) in O(n) log-space."""
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_half_n = -n * math.log(2.0)
    log_term = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + log_half_n
    total = math.exp(log_term)
    for i in range(k, n):
        log_term += math.log(n - i) - math.log(i + 1)
        total += math.exp(log_term)
    return min(1.0, total)


def paired_mcnemar(reference_keys: Iterable[str], challenger_keys: Iterable[str]) -> dict[str, Any]:
    """Compare two multiset identification key collections on paired spectra."""
    ref_counts = Counter(reference_keys)
    cand_counts = Counter(challenger_keys)
    shared = sum(min(ref_counts[k], cand_counts[k]) for k in ref_counts.keys() & cand_counts.keys())
    gained = sum(cand_counts.values()) - shared
    lost = sum(ref_counts.values()) - shared
    discordant = gained + lost
    z_val = (gained - lost) / math.sqrt(discordant) if discordant else 0.0
    p_gain = binom_tail(gained, discordant)
    p_loss = binom_tail(lost, discordant)
    p_two_sided = min(1.0, 2.0 * binom_tail(max(gained, lost), discordant))
    return {
        "gained": gained,
        "lost": lost,
        "delta": gained - lost,
        "z": round(z_val, 3),
        "p_gain": round(p_gain, 6),
        "p_loss": round(p_loss, 6),
        "p_two_sided": round(p_two_sided, 6),
    }


@dataclass(frozen=True, slots=True)
class JudgeConfig:
    """Immutable configuration governing PairedMetricCascadeJudge decisions."""

    objective: Literal["balanced", "depth", "annotation"] = "balanced"
    primary_metric: str = "primary"
    secondary_metric: str | None = "secondary"
    screen_min_ratio: float = 0.8
    selection_p_threshold: float = 0.10
    heldout_primary_p: float = 0.10
    heldout_secondary_p: float = 0.05
    max_primary_loss_ratio: float = 0.02
    max_primary_loss_p: float = 0.05
    require_paired_stats: bool = True

    def __post_init__(self) -> None:
        if self.objective not in ("balanced", "depth", "annotation"):
            raise ValueError(f"unsupported objective: {self.objective!r}")
        if not (0.0 <= self.screen_min_ratio <= 1.0):
            raise ValueError(f"screen_min_ratio must be in [0, 1], got {self.screen_min_ratio}")
        if not (0.0 <= self.max_primary_loss_ratio <= 0.5):
            raise ValueError(f"max_primary_loss_ratio must be in [0, 0.5], got {self.max_primary_loss_ratio}")
        for pname in ("selection_p_threshold", "heldout_primary_p", "heldout_secondary_p", "max_primary_loss_p"):
            pval = getattr(self, pname)
            if not math.isfinite(pval) or not (0.0 < pval <= 1.0):
                raise ValueError(f"{pname} must be finite within (0.0, 1.0], got {pval!r}")


def _finite_metric(trial: TrialNode, key: str) -> float | None:
    if key not in trial.metrics:
        return None
    val = float(trial.metrics[key])
    return val if math.isfinite(val) else None


def _primary_floor(base_val: float, max_loss_ratio: float) -> float:
    if base_val <= 0.0:
        return base_val
    allowed_drop = max(1.0, float(math.ceil(round(max_loss_ratio * base_val, 12))))
    return base_val - allowed_drop


def _within_primary_floor(cand_val: float, base_val: float, max_loss_ratio: float) -> bool:
    if base_val > 0.0 and cand_val <= 0.0:
        return False
    return cand_val >= _primary_floor(base_val, max_loss_ratio)


def _metric_paired(ref: TrialNode, cand: TrialNode, metric_key: str) -> dict[str, Any] | None:
    if metric_key not in ref.paired_keys or metric_key not in cand.paired_keys:
        return None
    return paired_mcnemar(ref.paired_keys[metric_key], cand.paired_keys[metric_key])


def _gain_resolved(
    ref: TrialNode,
    cand: TrialNode,
    metric_key: str,
    p_threshold: float,
    require_paired: bool,
) -> tuple[bool, dict[str, Any]]:
    paired = _metric_paired(ref, cand, metric_key)
    if paired is None:
        if require_paired:
            return False, {"missing_paired_keys": metric_key}
        delta = cand.metrics.get(metric_key, 0.0) - ref.metrics.get(metric_key, 0.0)
        return delta > 0.0, {"delta": delta, "paired": False}
    return bool(paired["delta"] > 0 and paired["p_gain"] <= p_threshold), paired


def _incomparable_result(
    stage: Literal["screen", "selection", "heldout"],
    inc_id: str | None,
    cand_id: str,
    reason: str,
) -> CascadeResult:
    return CascadeResult(
        verdict=JudgeVerdict(kind=VerdictKind.INCOMPARABLE, reason=reason),
        incumbent_trial_id=inc_id,
        candidate_trial_id=cand_id,
        stage=stage,
        adopted=False,
    )


def _rejected_result(
    stage: Literal["screen", "selection", "heldout"],
    inc_id: str | None,
    cand_id: str,
    reason: str,
    stats: dict[str, Any] | None = None,
) -> CascadeResult:
    return CascadeResult(
        verdict=JudgeVerdict(kind=VerdictKind.REJECTED, stats=stats or {}, reason=reason),
        incumbent_trial_id=inc_id,
        candidate_trial_id=cand_id,
        stage=stage,
        adopted=False,
    )


class PairedMetricCascadeJudge:
    """Frozen three-stage judge: fast screen -> paired selection -> held-out adoption."""

    __slots__ = ("_config", "_frozen")

    def __init__(self, config: JudgeConfig | None = None) -> None:
        object.__setattr__(self, "_config", config if config is not None else JudgeConfig())
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot assign {name!r}")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable; cannot delete {name!r}")

    @property
    def config(self) -> JudgeConfig:
        """Return the frozen JudgeConfig."""
        return self._config

    def screen(self, baseline: TrialNode | None, candidate: TrialNode) -> CascadeResult:
        """Stage 1 fast screen rejecting incomparable, failed, or severely regressed trials."""
        base_id = baseline.trial_id if baseline is not None else None
        if is_incomparable(candidate):
            return _incomparable_result("screen", base_id, candidate.trial_id, "candidate marked incomparable")
        if candidate.status is not TrialStatus.OK:
            return _rejected_result("screen", base_id, candidate.trial_id, f"candidate status={candidate.status.value}")
        p_key = self._config.primary_metric
        cand_p = _finite_metric(candidate, p_key)
        if cand_p is None:
            return _rejected_result("screen", base_id, candidate.trial_id, f"missing or non-finite metric {p_key!r}")
        if baseline is not None:
            base_p = _finite_metric(baseline, p_key)
            if base_p is not None and base_p > 0.0 and cand_p < base_p * self._config.screen_min_ratio:
                return _rejected_result(
                    "screen", base_id, candidate.trial_id,
                    f"screen rejected: {p_key}={cand_p:g} < {self._config.screen_min_ratio:g} * {base_p:g}",
                )
        return CascadeResult(
            verdict=JudgeVerdict(kind=VerdictKind.SCREENED, reason="passed fast screen"),
            incumbent_trial_id=base_id,
            candidate_trial_id=candidate.trial_id,
            stage="screen",
            adopted=True,
        )

    def evaluate_selection(
        self,
        incumbent: TrialNode | None,
        candidate: TrialNode,
        *,
        baseline: TrialNode | None = None,
    ) -> CascadeResult:
        """Stage 2 paired selection evaluation deciding whether *candidate* replaces *incumbent*."""
        inc_id = incumbent.trial_id if incumbent is not None else None
        if is_incomparable(candidate):
            return _incomparable_result("selection", inc_id, candidate.trial_id, "candidate marked incomparable")
        if candidate.status is not TrialStatus.OK:
            return _rejected_result("selection", inc_id, candidate.trial_id, f"status={candidate.status.value}")
        if _finite_metric(candidate, self._config.primary_metric) is None:
            return _rejected_result("selection", inc_id, candidate.trial_id, "missing or non-finite primary metric")
        s_key = self._config.secondary_metric
        if s_key and s_key in candidate.metrics and _finite_metric(candidate, s_key) is None:
            return _rejected_result("selection", inc_id, candidate.trial_id, "non-finite secondary metric")
        if incumbent is None or is_incomparable(incumbent) or incumbent.status is not TrialStatus.OK:
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="baseline", reason="initial incumbent"),
                incumbent_trial_id=inc_id,
                candidate_trial_id=candidate.trial_id,
                stage="selection",
                adopted=True,
            )
        if self._config.objective == "depth":
            return self._select_depth(incumbent, candidate)
        if self._config.objective == "annotation":
            return self._select_annotation(incumbent, candidate, baseline or incumbent)
        return self._select_balanced(incumbent, candidate)

    def _select_depth(self, inc: TrialNode, cand: TrialNode) -> CascadeResult:
        p_key = self._config.primary_metric
        if cand.metrics[p_key] <= inc.metrics.get(p_key, -math.inf):
            return _rejected_result("selection", inc.trial_id, cand.trial_id, "no primary improvement")
        ok, stats = _gain_resolved(
            inc, cand, p_key, self._config.selection_p_threshold, self._config.require_paired_stats,
        )
        if ok:
            return CascadeResult(
                verdict=JudgeVerdict(kind=VerdictKind.ADOPTED, adopted_by="depth", stats=stats, reason="primary gain"),
                incumbent_trial_id=inc.trial_id,
                candidate_trial_id=cand.trial_id,
                stage="selection",
                adopted=True,
            )
        return _rejected_result("selection", inc.trial_id, cand.trial_id, "primary gain not resolved", stats)

    def _select_balanced(self, inc: TrialNode, cand: TrialNode) -> CascadeResult:
        p_key = self._config.primary_metric
        s_key = self._config.secondary_metric
        cand_p = cand.metrics[p_key]
        inc_p = inc.metrics.get(p_key, -math.inf)
        if cand_p < inc_p:
            return _rejected_result("selection", inc.trial_id, cand.trial_id, "primary regressed")
        if cand_p > inc_p:
            ok, stats = _gain_resolved(
                inc, cand, p_key, self._config.selection_p_threshold, self._config.require_paired_stats,
            )
            if ok:
                return CascadeResult(
                    verdict=JudgeVerdict(
                        kind=VerdictKind.ADOPTED, adopted_by="depth", stats=stats, reason="primary gain",
                    ),
                    incumbent_trial_id=inc.trial_id,
                    candidate_trial_id=cand.trial_id,
                    stage="selection",
                    adopted=True,
                )
        if s_key and cand.metrics.get(s_key, 0.0) > inc.metrics.get(s_key, 0.0):
            ok_s, stats_s = _gain_resolved(
                inc, cand, s_key, self._config.selection_p_threshold, self._config.require_paired_stats,
            )
            if ok_s:
                return CascadeResult(
                    verdict=JudgeVerdict(
                        kind=VerdictKind.ADOPTED, adopted_by="annotation", stats=stats_s, reason="secondary gain",
                    ),
                    incumbent_trial_id=inc.trial_id,
                    candidate_trial_id=cand.trial_id,
                    stage="selection",
                    adopted=True,
                )
        return _rejected_result("selection", inc.trial_id, cand.trial_id, "no resolved balanced gain")

    def _select_annotation(self, inc: TrialNode, cand: TrialNode, base: TrialNode) -> CascadeResult:
        p_key = self._config.primary_metric
        s_key = self._config.secondary_metric or p_key
        base_p = base.metrics.get(p_key, inc.metrics.get(p_key, 0.0))
        if not _within_primary_floor(cand.metrics[p_key], base_p, self._config.max_primary_loss_ratio):
            return _rejected_result("selection", inc.trial_id, cand.trial_id, "primary fell below loss floor")
        if cand.metrics.get(s_key, 0.0) > inc.metrics.get(s_key, 0.0):
            ok_s, stats_s = _gain_resolved(
                inc, cand, s_key, self._config.selection_p_threshold, self._config.require_paired_stats,
            )
            if ok_s:
                return CascadeResult(
                    verdict=JudgeVerdict(
                        kind=VerdictKind.ADOPTED, adopted_by="annotation", stats=stats_s, reason="secondary gain",
                    ),
                    incumbent_trial_id=inc.trial_id,
                    candidate_trial_id=cand.trial_id,
                    stage="selection",
                    adopted=True,
                )
        if cand.metrics.get(s_key, 0.0) == inc.metrics.get(s_key, 0.0):
            return self._select_depth(inc, cand)
        return _rejected_result("selection", inc.trial_id, cand.trial_id, "secondary regressed or unresolved")

    def evaluate_heldout(
        self,
        baseline: TrialNode,
        incumbent: TrialNode,
        *,
        baseline_selection: TrialNode | None = None,
        incumbent_selection: TrialNode | None = None,
    ) -> CascadeResult:
        """Stage 3 held-out adoption gate enforcing comparability and paired statistical significance."""
        if is_incomparable(baseline) or is_incomparable(incumbent):
            return _incomparable_result("heldout", baseline.trial_id, incumbent.trial_id, "incomparable heldout trial")
        if baseline.status is not TrialStatus.OK or incumbent.status is not TrialStatus.OK:
            return _rejected_result("heldout", baseline.trial_id, incumbent.trial_id, "non-ok heldout trial")
        p_key = self._config.primary_metric
        if _finite_metric(baseline, p_key) is None or _finite_metric(incumbent, p_key) is None:
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "missing or non-finite heldout primary metric",
            )
        s_key = self._config.secondary_metric
        if s_key and (
            (s_key in baseline.metrics and _finite_metric(baseline, s_key) is None)
            or (s_key in incumbent.metrics and _finite_metric(incumbent, s_key) is None)
        ):
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "non-finite heldout secondary metric",
            )

        p_ok, p_stats = _gain_resolved(
            baseline, incumbent, p_key, self._config.heldout_primary_p, self._config.require_paired_stats,
        )
        if self._config.objective in ("depth", "balanced") and p_ok:
            return CascadeResult(
                verdict=JudgeVerdict(
                    kind=VerdictKind.ADOPTED, adopted_by="depth", stats=p_stats, reason="heldout primary gain",
                ),
                incumbent_trial_id=baseline.trial_id,
                candidate_trial_id=incumbent.trial_id,
                stage="heldout",
                adopted=True,
            )
        return self._evaluate_heldout_secondary(
            baseline, incumbent, p_stats, baseline_selection, incumbent_selection,
        )

    def _evaluate_heldout_secondary(
        self,
        baseline: TrialNode,
        incumbent: TrialNode,
        p_stats: dict[str, Any],
        baseline_sel: TrialNode | None,
        incumbent_sel: TrialNode | None,
    ) -> CascadeResult:
        s_key = self._config.secondary_metric
        if self._config.objective == "depth" or not s_key:
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "heldout primary not resolved", p_stats,
            )
        if _finite_metric(baseline, s_key) is None or _finite_metric(incumbent, s_key) is None:
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "missing or non-finite heldout secondary metric",
            )
        s_ok, s_stats = _gain_resolved(
            baseline, incumbent, s_key, self._config.heldout_secondary_p, self._config.require_paired_stats,
        )
        combined = {"primary": p_stats, "secondary": s_stats}
        if not s_ok:
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "heldout secondary gain not resolved", combined,
            )
        if not self._heldout_depth_safe(baseline, incumbent, p_stats, baseline_sel, incumbent_sel):
            return _rejected_result(
                "heldout", baseline.trial_id, incumbent.trial_id, "heldout primary loss exceeded tolerance", combined,
            )
        return CascadeResult(
            verdict=JudgeVerdict(
                kind=VerdictKind.ADOPTED, adopted_by="annotation", stats=combined, reason="heldout secondary gain",
            ),
            incumbent_trial_id=baseline.trial_id,
            candidate_trial_id=incumbent.trial_id,
            stage="heldout",
            adopted=True,
        )

    def _heldout_depth_safe(
        self,
        baseline: TrialNode,
        incumbent: TrialNode,
        p_stats: dict[str, Any],
        baseline_sel: TrialNode | None,
        incumbent_sel: TrialNode | None,
    ) -> bool:
        if self._config.require_paired_stats and "missing_paired_keys" in p_stats:
            return False
        p_key = self._config.primary_metric
        base_p = float(baseline.metrics[p_key])
        inc_p = float(incumbent.metrics[p_key])
        if self._config.objective == "balanced":
            sel_ok = (
                baseline_sel is None
                or incumbent_sel is None
                or incumbent_sel.metrics.get(p_key, 0.0) >= baseline_sel.metrics.get(p_key, 0.0)
            )
            return sel_ok and inc_p >= base_p and float(p_stats.get("delta", 0.0)) >= 0.0
        held_ok = _within_primary_floor(inc_p, base_p, self._config.max_primary_loss_ratio)
        loss_ok = float(p_stats.get("p_loss", 1.0)) > self._config.max_primary_loss_p
        sel_ok = (
            baseline_sel is None
            or incumbent_sel is None
            or _within_primary_floor(
                incumbent_sel.metrics.get(p_key, 0.0),
                baseline_sel.metrics.get(p_key, 0.0),
                self._config.max_primary_loss_ratio,
            )
        )
        return held_ok and loss_ok and sel_ok
