"""Per-run AutoSearch objective rules for selection and held-out adoption."""
from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from . import evidence as E
from . import ptm_evidence as ptm_ev
from . import trials as T

logger = logging.getLogger(__name__)

Objective = Literal["balanced", "depth", "annotation"]
AdoptedBy = Literal["depth", "annotation"] | None

OBJECTIVES: tuple[str, ...] = ("balanced", "depth", "annotation")
DEFAULT_OBJECTIVE: Objective = "balanced"

#: One-sided exact McNemar p on held-out spectra for the depth adoption path.
ADOPT_DEPTH_P: float = 0.10
#: Tighter one-sided exact p for the named-PTM annotation adoption path.
ADOPT_ANNOTATION_P: float = 0.05
#: Held-out paired PFM loss must remain non-significant (p_loss > 0.05) in annotation mode.
ANNOTATION_DEPTH_LOSS_P: float = 0.05
#: Relative PFM drop tolerance in annotation mode: max(1, ceil(0.02 * PFM_base)).
ANNOTATION_DEPTH_DROP_FRAC: float = 0.02

_TARGET_BANNERS: dict[Objective, str] = {
    "balanced": (
        "OPTIMIZATION TARGET (balanced): maximize PFM (count of proteoforms passing 1% FDR), "
        "with dictionary named-PTM proteoforms breaking ties without depth regression. "
        "All scores below are measured on the selection split.\n\n"
    ),
    "depth": (
        "OPTIMIZATION TARGET (depth): maximize PFM (count of proteoforms passing 1% FDR) only. "
        "All scores below are measured on the selection split.\n\n"
    ),
    "annotation": (
        "OPTIMIZATION TARGET (annotation): maximize dictionary named-PTM proteoforms at 1% FDR "
        "while keeping PFM within the baseline depth tolerance. "
        "All scores below are measured on the selection split.\n\n"
    ),
}


def parse_objective(raw: object) -> Objective:
    """Validate and normalize an AutoSearch objective, defaulting None to ``balanced``."""
    if raw is None:
        return DEFAULT_OBJECTIVE
    if isinstance(raw, str):
        norm = raw.strip().casefold()
        if norm in OBJECTIVES:
            return norm  # type: ignore[return-value]  # validated against OBJECTIVES literal tuple
    raise ValueError(f"objective must be one of {OBJECTIVES}, got {raw!r}")


def target_banner(objective: Objective = DEFAULT_OBJECTIVE) -> str:
    """Return the optimization-target header injected into reasoning stage prompts."""
    return _TARGET_BANNERS[parse_objective(objective)]


def annotation_pfm_floor(base_pfm: float) -> float:
    """Minimum PFM tolerated in annotation mode relative to the baseline."""
    drop = max(1, math.ceil(round(ANNOTATION_DEPTH_DROP_FRAC * base_pfm, 12)))
    return base_pfm - drop


def within_annotation_pfm_tolerance(pfm: float | None, base_pfm: float | None) -> bool:
    """Return True when *pfm* stays within the annotation-mode depth floor of *base_pfm*."""
    if pfm is None or base_pfm is None:
        return False
    if base_pfm > 0 and pfm <= 0:
        return False
    return pfm >= annotation_pfm_floor(base_pfm)


def selection_rank_key(
    trial: Any,
    *,
    objective: Objective = DEFAULT_OBJECTIVE,
    named_ptm: int | None = None,
) -> tuple[Any, ...]:
    """Deterministic ranking key for selection-split trials under *objective*."""
    pfm = float(trial.pfm) if trial.pfm is not None else -math.inf
    named = (T.resolved_named_ptm_count(trial) or 0) if named_ptm is None else named_ptm
    changes = -T.n_changes(trial.config)
    cycle = -int(getattr(trial, "cycle_id", 0))
    if objective == "depth":
        return (pfm, changes, cycle)
    if objective == "annotation":
        return (named, pfm, changes, cycle)
    return (pfm, named, changes, cycle)


@dataclass(frozen=True, slots=True)
class SelectionInput:
    """Inputs for deciding whether a selection-split trial replaces the incumbent."""

    objective: Objective
    trial: Any
    incumbent: Any
    baseline_pfm: float | None
    replace_p: float
    roots: tuple[Path, ...] = ()


def _paired_pfm_gain(inc: Any, trial: Any, replace_p: float, roots: tuple[Path, ...]) -> bool:
    if not inc.result_tsv or not trial.result_tsv:
        logger.warning("    no result table to pair %s with %s: incumbent kept", trial.trial_id, inc.trial_id)
        return False
    paired = E.mcnemar(
        E.passing_keys(inc.result_tsv, roots=roots),
        E.passing_keys(trial.result_tsv, roots=roots),
    )
    return bool(paired["delta"] > 0 and paired["p_gain"] <= replace_p)


def _replaces_depth(inp: SelectionInput, check_suspect: Callable[[Any, Any], bool]) -> bool:
    inc, trial = inp.incumbent, inp.trial
    if trial.pfm < inc.pfm or check_suspect(inc, trial):
        return False
    if trial.pfm == inc.pfm:
        return T.n_changes(trial.config) < T.n_changes(inc.config)
    return _paired_pfm_gain(inc, trial, inp.replace_p, inp.roots)


def _replaces_balanced(inp: SelectionInput, check_suspect: Callable[[Any, Any], bool]) -> bool:
    inc, trial = inp.incumbent, inp.trial
    if trial.pfm < inc.pfm or check_suspect(inc, trial):
        return False
    if trial.pfm == inc.pfm:
        return ptm_ev.replaces_on_tie(inc, trial, roots=inp.roots)
    if not inc.result_tsv or not trial.result_tsv:
        logger.warning("    no result table to pair %s with %s: incumbent kept", trial.trial_id, inc.trial_id)
        return False
    return _paired_pfm_gain(inc, trial, inp.replace_p, inp.roots) or ptm_ev.gains_named_ptms(
        inc, trial, roots=inp.roots,
    )


def _replaces_annotation(inp: SelectionInput, check_suspect: Callable[[Any, Any], bool]) -> bool:
    inc, trial = inp.incumbent, inp.trial
    base_pfm = inp.baseline_pfm if inp.baseline_pfm is not None else inc.pfm
    if not within_annotation_pfm_tolerance(trial.pfm, base_pfm):
        return False
    inc_named = ptm_ev._resolved_trial_counts(inc, roots=inp.roots)[0] or 0
    trial_named = ptm_ev._resolved_trial_counts(trial, roots=inp.roots)[0] or 0
    if trial_named < inc_named:
        return False
    if trial_named > inc_named:
        return not check_suspect(inc, trial)
    if trial.pfm < inc.pfm or check_suspect(inc, trial):
        return False
    if trial.pfm == inc.pfm:
        return T.n_changes(trial.config) < T.n_changes(inc.config)
    return _paired_pfm_gain(inc, trial, inp.replace_p, inp.roots)


def replaces_incumbent(inp: SelectionInput, *, check_suspect: Callable[[Any, Any], bool]) -> bool:
    """Return True when ``inp.trial`` replaces ``inp.incumbent`` under ``inp.objective``."""
    trial, inc = inp.trial, inp.incumbent
    if trial.status != "ok" or trial.pfm is None:
        return False
    if inc is None or inc.split != trial.split or inc.pfm is None:
        return True
    if inp.objective == "depth":
        return _replaces_depth(inp, check_suspect)
    if inp.objective == "annotation":
        return _replaces_annotation(inp, check_suspect)
    return _replaces_balanced(inp, check_suspect)


@dataclass(frozen=True, slots=True)
class HoldoutInput:
    """Inputs for the held-out adoption decision."""

    objective: Objective
    base_sel_pfm: float | None
    inc_sel_pfm: float | None
    base_held_pfm: float
    inc_held_pfm: float
    pfm_paired: Mapping[str, Any]
    ann_paired: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class HoldoutDecision:
    """Outcome of held-out adoption under a run objective."""

    adopt_incumbent: bool
    adopted_by: AdoptedBy
    decision: Literal["tuned", "default"]
    reason: str
    adopt_p: float
    adopt_annotation_p: float | None


def _annotation_depth_ok(inp: HoldoutInput) -> bool:
    if inp.inc_held_pfm <= 0:
        return False
    if inp.objective == "balanced":
        sel_ok = inp.base_sel_pfm is None or inp.inc_sel_pfm is None or inp.inc_sel_pfm >= inp.base_sel_pfm
        return sel_ok and inp.inc_held_pfm >= inp.base_held_pfm and inp.pfm_paired["delta"] >= 0
    if inp.objective == "annotation":
        sel_ok = (
            inp.base_sel_pfm is None
            or inp.inc_sel_pfm is None
            or within_annotation_pfm_tolerance(inp.inc_sel_pfm, inp.base_sel_pfm)
        )
        held_ok = within_annotation_pfm_tolerance(inp.inc_held_pfm, inp.base_held_pfm)
        loss_ok = float(inp.pfm_paired.get("p_loss", 1.0)) > ANNOTATION_DEPTH_LOSS_P
        return sel_ok and held_ok and loss_ok
    return False


def _annotation_reason(inp: HoldoutInput, ann_sig: bool) -> str | None:
    ann_hp = inp.ann_paired
    if inp.objective == "annotation" and ann_sig and not _annotation_depth_ok(inp):
        return (
            f"held-out depth loss exceeded annotation tolerance "
            f"(PFM {inp.base_held_pfm:g} → {inp.inc_held_pfm:g}, "
            f"p_loss={float(inp.pfm_paired.get('p_loss', 1.0)):.3g}): defaults kept"
        )
    if ann_hp is not None and ann_hp["delta"] > 0 and ann_hp["p_gain"] > ADOPT_ANNOTATION_P:
        return (
            f"held-out annotation gain not resolved (+{ann_hp['gained']}/−{ann_hp['lost']} "
            f"dictionary named PTMs, p={ann_hp['p_gain']:.3g} > {ADOPT_ANNOTATION_P}): defaults kept"
        )
    return None


def _default_reason(inp: HoldoutInput, ann_sig: bool) -> str:
    hp = inp.pfm_paired
    depth_msg = (
        f"held-out gain not resolved (+{hp['gained']}/−{hp['lost']}, "
        f"p={hp['p_gain']:.3g} > {ADOPT_DEPTH_P}): defaults kept"
        if inp.inc_held_pfm > inp.base_held_pfm
        else None
    )
    ann_msg = None if inp.objective == "depth" else _annotation_reason(inp, ann_sig)
    # The objective's primary metric explains the outcome first.
    ordered = (ann_msg, depth_msg) if inp.objective == "annotation" else (depth_msg, ann_msg)
    return next(
        (m for m in ordered if m),
        "incumbent won on the selection half but not on the held-out half (selection bias)",
    )


def _depth_adopted(hp: Mapping[str, Any], ann_p: float | None) -> HoldoutDecision:
    msg = (
        f"incumbent beat the baseline on the held-out half "
        f"(+{hp['gained']}/−{hp['lost']}, one-sided exact p={hp['p_gain']:.3g})"
    )
    return HoldoutDecision(True, "depth", "tuned", msg, ADOPT_DEPTH_P, ann_p)


def _annotation_adopted(ann_hp: Mapping[str, Any]) -> HoldoutDecision:
    msg = (
        f"incumbent showed held-out annotation gain (+{ann_hp['gained']}/−{ann_hp['lost']} "
        f"dictionary named PTMs, one-sided exact p={ann_hp['p_gain']:.3g})"
    )
    return HoldoutDecision(True, "annotation", "tuned", msg, ADOPT_DEPTH_P, ADOPT_ANNOTATION_P)


def evaluate_heldout_adoption(inp: HoldoutInput) -> HoldoutDecision:
    """Evaluate held-out adoption for ``depth``, ``balanced``, or ``annotation``."""
    hp, ann_hp = inp.pfm_paired, inp.ann_paired
    ann_p = None if inp.objective == "depth" else ADOPT_ANNOTATION_P
    depth_ok = inp.inc_held_pfm > inp.base_held_pfm and hp["delta"] > 0 and hp["p_gain"] <= ADOPT_DEPTH_P
    ann_no_loss = ann_hp is None or ann_hp["delta"] >= 0
    ann_sig = ann_hp is not None and ann_hp["delta"] > 0 and ann_hp["p_gain"] <= ADOPT_ANNOTATION_P
    ann_ok = ann_sig and _annotation_depth_ok(inp)

    if inp.objective == "depth":
        return _depth_adopted(hp, ann_p) if depth_ok else HoldoutDecision(
            False, None, "default", _default_reason(inp, ann_sig), ADOPT_DEPTH_P, ann_p,
        )
    if inp.objective == "annotation":
        if ann_ok and ann_hp is not None:
            return _annotation_adopted(ann_hp)
        if depth_ok and ann_no_loss:
            return _depth_adopted(hp, ann_p)
        return HoldoutDecision(False, None, "default", _default_reason(inp, ann_sig), ADOPT_DEPTH_P, ann_p)
    if depth_ok:
        return _depth_adopted(hp, ann_p)
    if ann_ok and ann_hp is not None:
        return _annotation_adopted(ann_hp)
    return HoldoutDecision(False, None, "default", _default_reason(inp, ann_sig), ADOPT_DEPTH_P, ann_p)


def top_scoring_trials(
    trials: list[Any],
    *,
    objective: Objective = DEFAULT_OBJECTIVE,
) -> list[Any]:
    """Return trials tied for best selection-split score under *objective*."""
    obj = parse_objective(objective)

    def _pfm(t: Any) -> float | None:
        v = t.score("proteoform_pass_count")
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None

    pool = [t for t in trials if _pfm(t) is not None]
    if obj == "annotation":
        base = next((t for t in pool if t.role == "baseline"), None)
        if base is not None and _pfm(base) is not None:
            eligible = [t for t in pool if within_annotation_pfm_tolerance(_pfm(t), _pfm(base))]
            if eligible:
                pool = eligible
    if not pool:
        return []

    def _key(t: Any) -> tuple[float, ...]:
        pfm = _pfm(t)
        assert pfm is not None
        named = float(T.resolved_named_ptm_count(t) or 0)
        if obj == "depth":
            return (pfm,)
        return (named, pfm) if obj == "annotation" else (pfm, named)

    top = max(_key(t) for t in pool)
    return [t for t in pool if _key(t) == top]


__all__ = [
    "ADOPT_ANNOTATION_P",
    "ADOPT_DEPTH_P",
    "ANNOTATION_DEPTH_DROP_FRAC",
    "ANNOTATION_DEPTH_LOSS_P",
    "AdoptedBy",
    "DEFAULT_OBJECTIVE",
    "HoldoutDecision",
    "HoldoutInput",
    "OBJECTIVES",
    "Objective",
    "SelectionInput",
    "annotation_pfm_floor",
    "evaluate_heldout_adoption",
    "parse_objective",
    "replaces_incumbent",
    "selection_rank_key",
    "target_banner",
    "top_scoring_trials",
    "within_annotation_pfm_tolerance",
]
