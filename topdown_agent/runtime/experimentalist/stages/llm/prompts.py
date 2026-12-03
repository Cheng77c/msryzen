"""System + user prompt templates for the reasoning stages.

Division of labour (engine 3). The model reads diagnostics and proposes: it
ranks knobs and gives priors (Gap), states falsifiable hypotheses
(Hypothesize) and writes candidate changes (Design). It does not choose which
candidates run (Acquire is statistical) and it does not judge them (the
verdict is a paired comparison computed from the ledger; Reflect only adds
notes). Studies of LLM optimisers keep finding the same split: the model's
value is in priors and reading logs, and its feedback-driven selection is no
better than chance once the feedback is permuted.

Every number shown to the model comes from `context` — the ledger, not memory.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ._metric import METRIC_LABEL, OPTIMIZE_METRIC


def _target_banner() -> str:
    """One-line optimization-target header injected into the reasoning stages."""
    base = (
        f"OPTIMIZATION TARGET: maximize {METRIC_LABEL}. "
        "All scores below are THIS metric, measured on the selection split.\n"
    )
    if OPTIMIZE_METRIC == "ptm_masses_recovered":
        base += (
            "This is a DISCOVERY-BREADTH objective: you score by how many "
            "DISTINCT modification masses the unexpected-shift search uncovers. "
            "Co-modified proteoforms (e.g. acetyl+methyl) need num_shift >= 2 to "
            "resolve multiple shifts at once. Prefer unknown_only to keep the search blind.\n"
        )
    return base + "\n"


_EVIDENCE_RULES = """\
How to read the evidence:
- A score difference is evidence only through its paired comparison: +gained/−lost
  identifications against the configuration it came from, with an exact McNemar
  p (binomial on the discordant pairs; counts are too small for z). Two-sided
  p ≤ 0.05 is resolved; one-sided p ≤ 0.25 is suggestive; anything else is
  noise. +3/−0 is p = 0.25 two-sided: suggestive, not a finding.
- Only the knobs listed as changed in a trial's configuration can have caused its
  result. The configuration shown is what the binaries actually ran.
- A TopFD change that raises the count while raising the isotope-shift share is
  suspect: precursors assigned one isotope off pass the target-decoy FDR unseen.
- TopFD local metrics (feature counts, coverage) are screening signals only when
  their rank correlation with the score is shown to be high on this run; more
  features is never the goal.
"""


def _space(space: Any = None):
    from ...search_space import SearchSpace
    return space if space is not None else SearchSpace()


def _empty_state():
    from ...checkpoint import RunState
    return RunState(run_id="-", cycle_id=0)


# ---------- Gap ----------
GAP_SYSTEM = """\
You are a parameter-tuning expert for top-down proteomics ({tools}). Your job in
the Gap stage: read the run's evidence and rank the knobs of the ACTIVE BLOCK most
worth measuring next. For each, give a mechanism-based rationale and, where the
evidence supports it, the values worth testing first (a prior — e.g. a tolerance
centred on the measured precursor error).

Output 1-5 knobs, names as '<tool>.<param>'. Set should_stop=true only when every
knob of the block has been measured at ≥2 values without a resolvable effect.

{evidence_rules}
Tunable knobs of the active block (pick from these only):
{knobs}

Knowledge:
{knowledge}
"""

GAP_USER = """\
{steering_block}## Cycle {cycle_id}
- Mode: {mode}. {schedule}
- Incumbent: {incumbent}

## Trials (selection split {split})
{ledger}

## Single-knob effects measured so far
{effects}

## Measured evidence
{evidence}

## Scratch notes from prior cycles
{scratch_block}

Emit ranked knobs to probe."""


def render_gap_system(space: Any = None, tools: tuple[str, ...] | None = None,
                      state: Any = None, split: str = "A") -> str:
    from ...context import knob_block
    from ...knowledge_router import KnowledgeRouter
    sp = _space(space)
    tools = tools or sp.tools
    return _target_banner() + GAP_SYSTEM.format(
        tools=" + ".join(sp.tools), evidence_rules=_EVIDENCE_RULES,
        knobs=knob_block(sp, tools, state or _empty_state(), split),
        knowledge=KnowledgeRouter().for_stage("gap") or "(none)",
    )


def _append_sav_guidance(
    ev: str,
    *,
    observations: Iterable[tuple[float, frozenset[str]]] | None = None,
    min_occurrences: int | None = None,
) -> str:
    """Attach offline SAV candidates and ambiguity warning for explicit shift text."""
    if not ev or "候选 SAV" in ev:
        return ev
    from ... import sav_table

    clusters = sav_table.extract_recurring_shifts_from_text(ev, min_occurrences=min_occurrences)
    if not clusters:
        return ev
    sav_line = sav_table.format_sav_annotations(clusters, observations=observations or ())
    return f"{ev}\n{sav_line}" if sav_line else ev


def render_gap_user(*, cycle_id, best_pfm=None, recent_history=None, tried_summary="",
                    scratch_lines=(), steering=None, shift_evidence=None, mode="toppic",
                    schedule="", incumbent="", split="A", ledger="", effects="",
                    evidence="", min_occurrences=None):
    sb = "\n".join(f"- {l}" for l in list(scratch_lines)[-10:]) if scratch_lines else "(none)"
    steering_block = ""
    if steering:
        directives = "\n".join(f"- {d}" for d in steering)
        steering_block = (
            "## ⚠️ HUMAN STEERING (directives you MUST address this cycle):\n"
            f"{directives}\n\n"
        )
    if not ledger and recent_history:
        ledger = f"Best PFM {best_pfm}; history {list(recent_history)[-10:]}; tried {tried_summary or '(none)'}"
    ev = evidence or ""
    if shift_evidence and shift_evidence not in ev:
        shift_line = _append_sav_guidance(f"- 未知质量偏移：{shift_evidence}", min_occurrences=min_occurrences)
        ev = (ev + "\n" if ev else "") + shift_line
    return GAP_USER.format(
        steering_block=steering_block, cycle_id=cycle_id, mode=mode,
        schedule=schedule or "", incumbent=incumbent or (f"PFM {best_pfm}" if best_pfm else "(none)"),
        split=split, ledger=ledger or "(no scored trial yet)",
        effects=effects or "(no single-knob comparison measured yet)",
        evidence=ev or "(none yet)", scratch_block=sb,
    )


# ---------- Hypothesize ----------
HYPOTHESIZE_SYSTEM = """\
You are a parameter-tuning expert. Your job in the Hypothesize stage: turn
each Gap-stage knob into a FALSIFIABLE causal hypothesis.

HARD constraints (your output is auto-rejected otherwise):
- `knob`: '<tool>.<param>' exactly as Gap named it
- `mechanism`: ≥10 chars; concrete reason why this knob affects the score
- `expected_direction`: "up" OR "down" (not "sideways", not "depends")
- `expected_pct`: integer ≥1, ≤100 — your expected magnitude of change
- `falsifier`: ≥10 chars; the observation that proves you wrong, stated in the
  terms the run measures — e.g. "lost ≥ gained against the incumbent" or
  "gained ≤ lost on the selection split" — not "if it doesn't work"
- `confidence`: 0.0–1.0

Example GOOD: knob=toppic.num_shift; claim="num_shift=2 recovers doubly
  modified histone forms"; mechanism="one shift slot cannot explain two
  co-occurring modifications"; expected_direction=up; expected_pct=5;
  falsifier="one-sided p for a gain > 0.25 against the incumbent"; confidence=0.6
"""

HYPOTHESIZE_USER = """\
## Cycle {cycle_id}
## Ranked knobs from Gap
{gap_knobs_block}

## Trials (selection split)
{history_block}

## Single-knob effects measured so far
{effects}

Emit 1-3 falsifiable hypotheses, one per knob if possible."""


def render_hypothesize_system() -> str:
    from ...knowledge_router import KnowledgeRouter
    k = KnowledgeRouter().for_stage("hypothesize")
    extra = f"\n\nKnowledge:\n{k}" if k else ""
    return _target_banner() + HYPOTHESIZE_SYSTEM + extra


def render_hypothesize_user(*, cycle_id, gap_knobs, history_pairs=None, history_block="",
                            effects=""):
    gb = "\n".join(
        f"- {k.get('name')}: {k.get('rationale')}"
        + (f" (prior values: {k.get('values')})" if k.get("values") else "")
        for k in gap_knobs
    ) or "(none)"
    hb = history_block or ("\n".join(f"  {p}" for p in (history_pairs or [])[-10:]) or "  (none)")
    return HYPOTHESIZE_USER.format(cycle_id=cycle_id, gap_knobs_block=gb, history_block=hb,
                                   effects=effects or "(none yet)")


# ---------- Design ----------
DESIGN_SYSTEM = """\
You are a parameter-tuning expert for top-down proteomics ({tools}).
Your job in the Design stage: propose 1-3 candidate PLANS for this cycle. Each
plan is a set of CHANGES to the current incumbent configuration; everything you
do not name stays as the incumbent has it. Your plans join a pool with candidates
from a classical proposer; a statistical acquisition step decides what runs, so
propose what the evidence makes worth measuring, not what you expect to win.

Hard rules:
- `changes` keys are '<tool>.<param>' exactly as listed below, and only knobs of
  this cycle's ACTIVE BLOCK ({block}). Other keys are dropped and logged.
- One knob per plan wherever possible: a plan that moves two knobs cannot be
  attributed to either. The exception is a plan that tests a named interaction
  (say which in `justification`).
- Each plan is tagged `plan_kind` = "explore" (a knob or region not yet measured)
  or "exploit" (a refinement near the incumbent).
- `justification` cites a trial id or an evidence line.
- NEVER set cutoff/decoy/FDR params — they are fixed infrastructure.
- The PTM axis: 'toppic.ptm_strategy' is one of unknown_only | <scenario>_var_only
  | <scenario>_hybrid (scenarios: bacteria_archaea_standard, eukaryote_standard,
  histone, phospho, antibody_biopharma, disease_state); 'toppic.variable_ptms' is
  a '+'-joined set of dictionary ids. Do not write PTM masses or residues.

How to move through this space:
- Follow a knob's `优先尝试` ladder before inventing values off it; a knob with a
  measured prior (e.g. the precursor-error tolerance) starts from that prior.
- Respect `生效条件`: a knob that only acts under another knob's setting is inert
  otherwise, and a plan that moves it then measures nothing.
- A knob already measured at two values without a resolvable effect is spent —
  move to an axis that has never been varied rather than adding a third value.
- 若某个改动实测**更差**，它不会进入现任配置——你的改动总是相对现任（即当前最优）而言，
  所以**退回**已经发生；不要在更差的配置上继续叠加。
- 当两个配置**并列**为最优时，现任取**参数更接近默认值**的那个：改动越少，越不易受未察觉的交互干扰。

{evidence_rules}
Knobs of the active block:
{knobs}

Knowledge:
{ptm_card}
"""

DESIGN_USER = """\
## Cycle {cycle_id} · active block: {block}
- Incumbent (Best PFM so far: {best_pfm}): {best_params_block}
- 取得该最优值的配置就是现任，你的 changes 相对它而言。

## Trials (selection split)
{ledger}

## Single-knob effects measured so far
{effects}

## Measured evidence
{evidence}

## Active hypotheses
{hypotheses_block}

## Budget
- Cycles remaining: {budget_remaining}

Emit 1-3 plans now."""


def render_design_system(space: Any = None, tools: tuple[str, ...] | None = None,
                         state: Any = None, split: str = "A") -> str:
    from ...context import knob_block
    from ...knowledge_router import KnowledgeRouter
    sp = _space(space)
    tools = tools or sp.tools
    return _target_banner() + DESIGN_SYSTEM.format(
        tools=" + ".join(sp.tools), block="/".join(tools), evidence_rules=_EVIDENCE_RULES,
        knobs=knob_block(sp, tools, state or _empty_state(), split),
        ptm_card=KnowledgeRouter().for_stage("design") or "(none)",
    )


def render_design_user(
    *,
    cycle_id: int,
    best_pfm: float | None,
    hypotheses: list[dict[str, Any]],
    budget_remaining: int,
    best_params: dict[str, Any] | None = None,
    block: str = "toppic",
    ledger: str = "",
    effects: str = "",
    evidence: str = "",
    recent_history: list[float] | None = None,
    tried_summary: str = "",
) -> str:
    """Render the design user turn.

    `best_params` is the incumbent — what the best score was achieved with, in
    the flat view (`topfd.<knob>` for TopFD). Without it the prompt carried the
    number alone, and the model inferred the configuration from a fingerprint
    list — wrongly, then built two cycles on a worse shift window.
    """
    hyp_block = (
        "\n".join(
            f"- knob={h.get('knob')}: claim={h.get('claim')}; "
            f"mechanism={h.get('mechanism', 'n/a')}; "
            f"falsifier={h.get('falsifier', 'n/a')}; "
            f"expected={h.get('expected_direction', 'n/a')} {h.get('expected_pct', '')}%"
            for h in hypotheses
        )
        if hypotheses
        else "(none — first cycle)"
    )
    shown = {k: v for k, v in (best_params or {}).items()
             if not k.startswith("_") and v is not None}
    best_params_block = ", ".join(f"{k}={v}" for k, v in sorted(shown.items())) or "(tool defaults)"
    if not ledger and recent_history:
        ledger = f"recent scores {list(recent_history)[-5:]}; tried {tried_summary or '(none)'}"
    ev = evidence or ""
    return DESIGN_USER.format(
        cycle_id=cycle_id, block=block,
        best_params_block=best_params_block,
        best_pfm=best_pfm if best_pfm is not None else "n/a",
        ledger=ledger or "(no scored trial yet)",
        effects=effects or "(none yet)", evidence=ev or "(none yet)",
        hypotheses_block=hyp_block, budget_remaining=budget_remaining,
    )


# ---------- Reflect ----------
REFLECT_SYSTEM = """\
You are a parameter-tuning expert. The cycle's verdicts are already computed from
paired comparisons on the ledger; you cannot change them. Your job: write 0-3
short notes a later cycle (or a person) can use — what the measurements say
about a knob's mechanism, a pitfall, or a knob that is not a lever here.

Rules:
- Attribute an effect only to the knob a verdict row names; a row marked
  CONFOUNDED or NOISE attributes nothing.
- Quote only numbers that appear in the verdict rows or the evidence below. A
  note containing any other number is discarded.
- Sections: high_leverage (a resolvable effect), pitfalls (a resolvable loss or
  a suspect gain), not_a_lever (measured at ≥2 values with no resolvable effect).
"""

REFLECT_USER = """\
## Cycle {cycle_id}
- Active hypothesis: {hypothesis_summary}

## Verdicts (computed; paired against the configuration each trial came from)
{verdicts}

## Measured evidence
{evidence}

Emit 0-3 note_lines."""


def _tunable_only(params):
    """Drop the forced FDR/decoy policy before describing a configuration.

    Those flags are applied identically to every run, but they showed up in the
    diff against an empty starting point and the model read them as a protocol
    change that explained the cycle's gain.
    """
    if not isinstance(params, dict):
        return params
    from ...fdr import FORCED_TOPPIC_FLAGS, LOCKED_PARAMS
    locked = set(FORCED_TOPPIC_FLAGS) | set(LOCKED_PARAMS)
    return {k: v for k, v in params.items() if k not in locked}


def verdict_row(row: dict[str, Any]) -> str:
    """One computed verdict, rendered with the configuration that actually ran."""
    changed = "; ".join(f"{c['knob']}: {c['from']} → {c['to']}" for c in row.get("changed", [])) \
        or "nothing"
    p = row.get("paired") or {}
    paired = (f"+{p.get('gained', 0)}/−{p.get('lost', 0)}, p={p.get('p_two_sided', 1.0):.3g}"
              if p else "no paired reference")
    return (f"- {row['trial_id']}: {row['verdict'].upper()} — changed {changed}; "
            f"PFM {row.get('parent_pfm')} → {row.get('pfm')} ({paired})"
            + (f"; {row['why']}" if row.get("why") else ""))


def render_reflect_user(*, cycle_id, hypothesis, rows: list[dict[str, Any]], evidence: str = ""):
    hs = (
        f"knob={hypothesis.get('knob')} direction={hypothesis.get('expected_direction')} "
        f"pct={hypothesis.get('expected_pct')} falsifier={hypothesis.get('falsifier')}"
        if hypothesis else "(none)"
    )
    ev = evidence or ""
    return REFLECT_USER.format(
        cycle_id=cycle_id, hypothesis_summary=hs,
        verdicts="\n".join(verdict_row(r) for r in rows) or "(no trial scored this cycle)",
        evidence=ev or "(none)",
    )


def render_reflect_system() -> str:
    from ...knowledge_router import KnowledgeRouter
    k = KnowledgeRouter().for_stage("reflect")
    extra = f"\n\nKnowledge:\n{k}" if k else ""
    return _target_banner() + REFLECT_SYSTEM + extra
