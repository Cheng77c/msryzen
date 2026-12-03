"""RiskAssessor — 2D matrix + rule table + context modifiers.

See design §6 + requirements §F2.

Scope of this implementation:
- 2D matrix (recoverability x blast_radius) -> base_risk (per requirements §F2.2)
- Hard-coded rule table for known op_types (per §F2.3)
- 5 context modifiers (per §F2.4, only-upgrade semantics)
- Early-run asymmetry (first 20% budget: out-of-range modifier no-op)
- LLM self-assess: DEFERRED — unknown op_type defaults to medium with audit note
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Literal

RiskTag = Literal["safe", "medium", "high"]
Recoverability = Literal["cheap", "expensive", "irreversible"]
BlastRadius = Literal["this-run", "cross-run", "system-wide"]

_RISK_RANK = {"safe": 0, "medium": 1, "high": 2}
_RANK_TO_TAG: dict[int, RiskTag] = {0: "safe", 1: "medium", 2: "high"}


def max_risk(*tags: RiskTag) -> RiskTag:
    return _RANK_TO_TAG[max(_RISK_RANK[t] for t in tags)]


def upgrade(tag: RiskTag, by: int = 1) -> RiskTag:
    return _RANK_TO_TAG[min(2, _RISK_RANK[tag] + by)]


# ---- 2D base matrix (§F2.2) ----
_BASE_MATRIX: dict[tuple[Recoverability, BlastRadius], RiskTag] = {
    ("cheap", "this-run"):      "safe",
    ("cheap", "cross-run"):     "safe",
    ("cheap", "system-wide"):   "medium",
    ("expensive", "this-run"):  "safe",
    ("expensive", "cross-run"): "medium",
    ("expensive", "system-wide"):"high",
    ("irreversible", "this-run"):"medium",
    ("irreversible", "cross-run"):"high",
    ("irreversible", "system-wide"):"high",
}


def base_risk_for(rec: Recoverability, blast: BlastRadius) -> RiskTag:
    return _BASE_MATRIX[(rec, blast)]


# ---- Op type rule table (§F2.3) ----
@dataclass(frozen=True, slots=True)
class OpRiskSpec:
    recoverability: Recoverability
    blast_radius: BlastRadius
    override: RiskTag | None = None   # forces final tag (e.g. known traps -> high)
    note: str = ""


# Default rule table — extend in caller via risk_overrides on RunConfig
_DEFAULT_RULES: dict[str, OpRiskSpec] = {
    # Read ops
    "lookup_tool_knowledge": OpRiskSpec("cheap", "this-run"),
    "query_lineage":         OpRiskSpec("cheap", "this-run"),
    "read_audit":            OpRiskSpec("cheap", "this-run"),
    # Standard sweep
    "submit_toppic":         OpRiskSpec("expensive", "this-run"),
    "submit_topfd":          OpRiskSpec("expensive", "this-run"),
    "submit_flashdeconv":    OpRiskSpec("expensive", "this-run"),
    "submit_mspathfindert":  OpRiskSpec("expensive", "this-run"),
    "submit_msconvert":      OpRiskSpec("expensive", "this-run"),
    # Knowledge layer
    "propose_knowledge_entry":   OpRiskSpec("cheap", "cross-run", override="high",
                                            note="v2 HITL parity"),
    "revert_knowledge_entry":    OpRiskSpec("cheap", "cross-run"),
    "propose_scratch_entry":     OpRiskSpec("cheap", "this-run"),
    # Reference-data mutation (irreversible during comparison)
    "swap_fasta":            OpRiskSpec("irreversible", "cross-run", override="high"),
    "change_decoy_strategy": OpRiskSpec("irreversible", "cross-run", override="high"),
    "change_cutoff_mode":    OpRiskSpec("irreversible", "cross-run", override="high"),
    # System-level
    "propose_spec_default":  OpRiskSpec("expensive", "system-wide", override="high"),
    "cancel_other_run":      OpRiskSpec("expensive", "system-wide", override="high"),
    "cancel_self_job":       OpRiskSpec("cheap", "this-run"),
    # Known traps (per knowledge cards)
    "submit_toppic_with_known_trap": OpRiskSpec(
        "expensive", "this-run", override="high",
        note="known crash combo: num_shift>=1 + no_topfd_feature",
    ),
}


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    proposal_id: str
    op_type: str
    recoverability: Recoverability
    blast_radius: BlastRadius
    base_risk: RiskTag
    modifiers_triggered: tuple[str, ...]
    final_risk: RiskTag
    source: Literal["rule_table", "default_unknown", "rule_table+override"]
    rationale: str

    def to_json(self) -> str:
        return json.dumps({
            "proposal_id": self.proposal_id,
            "op_type": self.op_type,
            "recoverability": self.recoverability,
            "blast_radius": self.blast_radius,
            "base_risk": self.base_risk,
            "modifiers_triggered": list(self.modifiers_triggered),
            "final_risk": self.final_risk,
            "source": self.source,
            "rationale": self.rationale,
        }, sort_keys=True)


# ---- Modifier context ----
@dataclass(slots=True)
class ModifierContext:
    budget_used_pct: float = 0.0          # 0..1 — CPU-h used / max
    goal_progress_pct: float = 0.0        # 0..1
    run_progress_pct: float = 0.0         # 0..1 — cycle_id / expected_total
    op_recent_history: list[str] = field(default_factory=list)
    cycle_count: int = 0
    out_of_range: bool = False


# ---- Modifier functions (only-upgrade semantics) ----
def _budget_critical(base: RiskTag, ctx: ModifierContext) -> tuple[RiskTag, bool]:
    if ctx.budget_used_pct >= 0.80:
        return upgrade(base, 1), True
    return base, False


def _death_loop(base: RiskTag, ctx: ModifierContext, op_type: str) -> tuple[RiskTag, bool]:
    # last 5 invocations of same op_type
    recent = ctx.op_recent_history[-5:]
    if recent.count(op_type) >= 3:
        return upgrade(base, 1), True
    return base, False


def _goal_close(base: RiskTag, ctx: ModifierContext) -> tuple[RiskTag, bool]:
    # Only escalates medium->high (per design §F2.4)
    if ctx.goal_progress_pct >= 0.90 and base == "medium":
        return "high", True
    return base, False


def _out_of_range(base: RiskTag, ctx: ModifierContext) -> tuple[RiskTag, bool]:
    if not ctx.out_of_range:
        return base, False
    # Early-run asymmetry: skip in first 20% of run (per design §F2.4)
    if ctx.run_progress_pct < 0.20:
        return base, False
    if base == "safe":
        return "medium", True
    return base, False


def _multi_modifier(base: RiskTag, triggered_count: int) -> tuple[RiskTag, bool]:
    # >=2 modifiers triggered -> force high; always record for audit even if
    # base already reached high via sequential upgrades.
    if triggered_count >= 2:
        return "high", True
    return base, False


class RiskAssessor:
    """Assess proposals against rule table + context modifiers.

    Caller seeds with optional override map (e.g. from RunConfig.risk_overrides).
    Unknown op_types default to medium with `source='default_unknown'` — the
    LLM self-assess fallback (design §6.2) is deferred to a follow-up phase.
    """

    def __init__(
        self,
        rules: dict[str, OpRiskSpec] | None = None,
        overrides: dict[str, RiskTag] | None = None,
    ) -> None:
        self._rules = dict(_DEFAULT_RULES)
        if rules:
            self._rules.update(rules)
        self._overrides = dict(overrides or {})

    def register_rule(self, op_type: str, spec: OpRiskSpec) -> None:
        self._rules[op_type] = spec

    def assess(
        self,
        proposal_id: str,
        op_type: str,
        ctx: ModifierContext,
    ) -> RiskAssessment:
        # 1. Rule lookup (or default)
        if op_type in self._rules:
            spec = self._rules[op_type]
            base = base_risk_for(spec.recoverability, spec.blast_radius)
            source: Literal["rule_table", "default_unknown", "rule_table+override"] = "rule_table"
            if spec.override is not None:
                base = spec.override
                source = "rule_table+override"
            rec, blast = spec.recoverability, spec.blast_radius
            note = spec.note
        else:
            # Default unknown -> medium, treated as ("expensive", "cross-run")
            rec, blast = "expensive", "cross-run"
            base = "medium"
            source = "default_unknown"
            note = "no rule registered; defaulting to medium"

        # 2. Apply user overrides last (after rule lookup but before modifiers)
        if op_type in self._overrides:
            base = self._overrides[op_type]

        # 3. Modifiers (only upgrade; cumulative)
        current = base
        triggered: list[str] = []
        for name, fn in [
            ("budget_critical",  lambda b: _budget_critical(b, ctx)),
            ("death_loop",       lambda b: _death_loop(b, ctx, op_type)),
            ("goal_close",       lambda b: _goal_close(b, ctx)),
            ("out_of_range",     lambda b: _out_of_range(b, ctx)),
        ]:
            new, fired = fn(current)
            if fired:
                triggered.append(name)
            current = new

        # multi-modifier post-check
        new, fired = _multi_modifier(current, len(triggered))
        if fired:
            triggered.append("multi_modifier")
        current = new

        rationale = note or "rule table match"
        if triggered:
            rationale = f"{rationale}; modifiers={','.join(triggered)}"

        return RiskAssessment(
            proposal_id=proposal_id,
            op_type=op_type,
            recoverability=rec,
            blast_radius=blast,
            base_risk=base,
            modifiers_triggered=tuple(triggered),
            final_risk=current,
            source=source,
            rationale=rationale,
        )
