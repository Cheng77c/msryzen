"""(4) Acquire — statistical candidate selection. No model call.

The pool holds the model's plans (Design) and a classical proposer's candidates;
this stage validates them against the search space, drops what cannot be
informative, and picks what runs. It used to be a model prompted to act as "a
Bayesian-optimisation acquisition function, in prose form". Two observations
retired that: optimisation agents whose feedback is randomly permuted choose the
same way, so the model's selection is its prior, not the evidence; and every
selection rule the prose asked for (no repeats, an explore floor) had to be
enforced in code afterwards anyway.

The classical proposer is what an experimenter would do without a model:

1. **Measured prior** — the tolerance the baseline's precursor error implies
   (calibrate, then search near it; Param-Medic / MSFragger).
2. **Untried axes** — the first informative rung of every knob of the block
   that has never been varied, in registry (leverage) order. A knob Gap ranked
   comes first, at the prior value Gap gave for it: naming a gap used to have
   no effect on what ran, and one benchmark run named `ptm_strategy` its
   largest unknown for five cycles without ever moving it.
3. **Interaction re-tests** — a single-knob change that helped against an older
   background, re-measured against the current incumbent. The optimum of one
   knob moves when another knob changes (num_shift is the measured case), so a
   knob's effect is not settled by one background.
4. **Refinement** — neighbours of a numeric value the incumbent moved to.

Selection order: measured prior, then the model's plans interleaved with untried
axes, then re-tests, then refinement; within a class a cached upstream artifact
goes first (a deconvolution change costs a deconvolution, a search change does
not). A cycle first takes one candidate per knob — screening many axes before
one — and fills remaining slots from the rest. Valid candidates that were not
selected stay in a backlog and compete again next cycle: a plan proposed once
and not run used to be lost for good.
Candidates that repeat a measured configuration, change nothing, or move a knob
its condition leaves inert are dropped with the reason recorded. A knob measured
at two values with no resolvable effect is spent and runs only if nothing else
is left. When nothing is left the block is exhausted.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from .. import scheduler, trials as T
from ..checkpoint import RunState
from ..controller import StageOutput
from ..domain_priors import diagnostic_topfd_knobs, prioritizes_heavy_topfd, should_try_fixed_mod
from ..search_space import effective_config
from ..tool_roles import DECONV_TOOL, SEARCH_TOOL, deconv_key, search_key
from .llm._ctx import SweepContext

logger = logging.getLogger(__name__)

_PRIORITY = {"measured_prior": 0, "llm": 1, "untried_axis": 1, "interaction": 2, "refine": 3}
_BACKLOG_LIMIT = 6
_BACKLOG_KEY = "_backlog"
_RETEST_LIMIT = 2
#: One-sided exact p under which an earlier single-knob gain is worth re-testing
#: (and over which, in both directions, a knob measured twice is spent).
_RETEST_P = 0.25
#: Neighbours tried around a tolerance the incumbent moved to (ppm).
_TOLERANCE_REFINE = {1: [2], 2: [1, 3], 3: [2, 5], 5: [3, 7], 7: [5, 10], 10: [7, 15],
                     15: [10, 20], 20: [15, 25], 25: [20, 35]}


@dataclass(slots=True)
class Candidate:
    changes: dict[str, Any]
    source: str                 # llm | classic
    kind: str                   # measured_prior | llm | untried_axis | interaction | refine
    reason: str
    plan_kind: str = "explore"
    knob: str = ""
    order: int = 0
    age: int = 0                # cycles spent in the backlog
    config: T.Config = field(default_factory=dict)
    status: str = "pending"     # selected | pending | duplicate | noop | invalid | inactive | spent
    detail: str = ""
    uncached_topfd: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"changes": self.changes, "source": self.source, "kind": self.kind,
                "reason": self.reason, "status": self.status, "detail": self.detail}

    def to_backlog(self) -> dict[str, Any]:
        return {"changes": self.changes, "source": self.source, "kind": self.kind,
                "reason": self.reason, "plan_kind": self.plan_kind, "knob": self.knob,
                "order": self.order, "age": self.age + 1}


@dataclass(slots=True)
class AcquireStage:
    name: str = "acquire"
    budget_total_cycles: int = 30
    top_n: int = 2
    ctx: SweepContext = field(default_factory=SweepContext)

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        ctx = self.ctx
        block = ctx.block(state)
        if block is None:
            return StageOutput(summary="acquire: search converged — nothing left to measure",
                               metadata={"block": None, "pool": []})
        ledger = T.Ledger(state.trials)
        incumbent = ledger.get(state.incumbent_id) or ledger.get(state.baseline_id)
        if incumbent is None:
            return StageOutput(summary="acquire: no baseline measured", metadata={"block": block})

        plans = (prior_output.metadata or {}).get("plans", []) if prior_output else []
        backlog = [Candidate(**b) for b in (state.metric_history.get(_BACKLOG_KEY) or {}).get(block, [])]
        pool = (self._llm_candidates(plans) + backlog
                + classic_candidates(state, ctx, block, incumbent))
        stepdown = _record_ptm_stepdown(state, ctx, block, ledger)
        hyps = state.metric_history.get("_active_hypotheses") or []
        self._screen(state, ctx, block, incumbent, pool)
        chosen = self._select(pool, state)

        proposals = []
        for c in chosen:
            c.status = "selected"
            proposals.append({
                "proposal_id": "p-" + uuid.uuid4().hex[:8],
                "op_type": "submit_trial",
                "config": c.config,
                "block": block,
                "parent_id": incumbent.trial_id,
                "source": c.source,
                "role": c.plan_kind,
                "hypothesis_id": _hypothesis_for(hyps, c),
                "rationale": f"[{c.source}/{c.kind}] {c.reason}",
            })
        # Classical candidates are regenerated each cycle; only the model's
        # proposals need carrying.
        keep = [c.to_backlog() for c in pool
                if c.status in ("pending", "spent") and c.source == "llm"][:_BACKLOG_LIMIT]
        backlogs = dict(state.metric_history.get(_BACKLOG_KEY) or {})
        backlogs[block] = keep
        state.metric_history[_BACKLOG_KEY] = backlogs  # type: ignore[assignment]
        if not proposals:
            scheduler.exhaust(state, ctx.tuned_tools, block)
        summary = (f"acquire: {len(proposals)} of {len(pool)} candidate(s) in block {block}"
                   + ("" if proposals else " — block exhausted"))
        metadata: dict[str, Any] = {"block": block, "pool": [c.to_dict() for c in pool],
                                    "incumbent": incumbent.trial_id}
        if stepdown is not None:
            metadata["ptm_stepdown"] = stepdown
        return StageOutput(proposals=proposals, summary=summary, metadata=metadata)

    @staticmethod
    def _llm_candidates(plans: list[dict[str, Any]]) -> list[Candidate]:
        out = []
        for i, p in enumerate(plans):
            changes = p.get("changes")
            if changes is None:                       # historical flat form
                changes = dict(p.get("params") or {})
                if p.get("ptm_strategy"):
                    changes[search_key("ptm_strategy")] = p["ptm_strategy"]
                for k, v in (p.get("topfd_params") or {}).items():
                    changes[deconv_key(k)] = v
            out.append(Candidate(
                changes=dict(changes), source="llm", kind="llm",
                reason=str(p.get("justification") or ""), plan_kind=str(p.get("plan_kind") or "explore"),
                knob=str(p.get("knob") or ""), order=i,
            ))
        return out

    @staticmethod
    def _screen(state: RunState, ctx: SweepContext, block: str, incumbent: T.Trial,
                pool: list[Candidate]) -> None:
        space = ctx.space
        ledger = T.Ledger(state.trials)
        has_shift_evidence = bool(state.metric_history.get("_shift_ptm_candidates"))
        seen: set[str] = set()
        for c in pool:
            by_tool, dropped = space.validate_changes(c.changes, tools=(block,))
            if dropped:
                c.detail = "dropped: " + "; ".join(dropped)
            if not by_tool:
                c.status = "invalid"
                continue
            try:
                # Screen what would actually run: a PTM strategy that rewrites
                # num_shift is a two-knob change, and one that fights a pinned
                # knob cannot run at all.
                c.config = effective_config(T.merge(incumbent.config, by_tool), ctx.fixed_params)
            except ValueError as exc:
                c.status, c.detail = "invalid", str(exc)
                continue
            changed = T.diff(c.config, incumbent.config)
            if not changed:
                c.status, c.detail = "noop", "identical to the incumbent"
                continue
            if rejected := _inactive_or_unpaired(
                changed, c.config, space, has_shift_evidence=has_shift_evidence,
            ):
                c.status, c.detail = rejected
                continue
            fp = T.config_fingerprint(T.normalize(c.config))
            done = ledger.find(c.config, ctx.split, include_failed=True)
            if done is not None or fp in seen:
                c.status = "duplicate"
                c.detail = f"already measured as {done.trial_id}" if done else "repeated in this pool"
                continue
            seen.add(fp)
            if len(changed) == 1 and _spent(ledger, ctx.split, changed[0][0], changed[0][1]):
                c.status, c.detail = "spent", f"{changed[0][0]}.{changed[0][1]} measured at ≥2 values without effect"
            if DECONV_TOOL in by_tool:
                key_cfg = T.normalize(c.config, (DECONV_TOOL,))[DECONV_TOOL]
                c.uncached_topfd = not any(
                    T.normalize(t.config, (DECONV_TOOL,))[DECONV_TOOL] == key_cfg for t in ledger.all()
                )

    def _select(self, pool: list[Candidate], state: RunState) -> list[Candidate]:
        live = [c for c in pool if c.status == "pending"]
        spent = [c for c in pool if c.status == "spent"]

        def key(c: Candidate) -> tuple:
            # the model's plans and untried axes interleave: plan i and axis i share
            # a rank; among the model's, a fresh plan goes before a carried one
            return (_PRIORITY[c.kind], c.order, 0 if c.source == "llm" else 1, c.age,
                    c.uncached_topfd)

        ranked = sorted(live, key=key) + sorted(spent, key=key)
        chosen: list[Candidate] = []
        knobs_taken: set[str] = set()
        for c in ranked:                     # first pass: one candidate per knob
            k = ",".join(sorted(c.changes))
            if k not in knobs_taken and len(chosen) < self.top_n:
                chosen.append(c)
                knobs_taken.add(k)
        for c in ranked:                     # then fill what is left
            if len(chosen) >= self.top_n:
                break
            if c not in chosen:
                chosen.append(c)
        return chosen


_SHIFT_BOUND_PARAMS = ("min_shift", "max_shift")


def _inactive_or_unpaired(
    changed: list[tuple], config: T.Config, space: Any, *, has_shift_evidence: bool = False,
) -> tuple[str, str] | None:
    reasons = [r for tool, param, _a, _b in changed
               if (r := space.inactive_reason(tool, param, config))]
    if reasons:
        return "inactive", "; ".join(reasons)
    changed_search = {param for tool, param, _a, _b in changed if tool == SEARCH_TOOL}
    if ("min_shift" in changed_search) != ("max_shift" in changed_search):
        return "invalid", "min_shift and max_shift must change together as a pair"
    search_cfg = config.get(SEARCH_TOOL) or {}
    try:
        num_shift = int(search_cfg.get("num_shift", 1))
    except (TypeError, ValueError, OverflowError):
        num_shift = 1
    max_ptms_for_ns2 = 3 if has_shift_evidence else 2
    if num_shift >= 2 and len(_config_ptm_tokens(config)) > max_ptms_for_ns2:
        return "inactive", "num_shift >= 2 with many variable PTMs risks combinatorial explosion"
    return None


def _shift_pair_candidate(specs: list, ledger: T.Ledger, split: str,
                          order: int) -> tuple[Candidate | None, set[str]]:
    by_param = {k.param: k for k in specs}
    if not all(p in by_param for p in _SHIFT_BOUND_PARAMS):
        return None, set()
    min_k, max_k = search_key("min_shift"), search_key("max_shift")
    keys = {min_k, max_k}
    if (len(ledger.varied_values(SEARCH_TOOL, "min_shift", split)) > 1
            and len(ledger.varied_values(SEARCH_TOOL, "max_shift", split)) > 1):
        return None, keys
    return Candidate(
        changes={min_k: -2000.0, max_k: 2000.0},
        source="classic", kind="untried_axis", plan_kind="explore",
        reason="widen unexpected-shift bounds together (±2000 Da)",
        knob=T.COMPOSITE_SHIFT_KNOB, order=order,
    ), keys


def _tolerance_prior_candidate(me: dict[str, Any], tol: Any, order: int) -> Candidate:
    tol_k = search_key("mass_error_tolerance")
    return Candidate(
        changes={tol_k: tol}, source="classic",
        kind="measured_prior", plan_kind="explore",
        reason=(f"baseline precursor error median {me.get('median_ppm')} ppm, "
                f"σ {me.get('sigma_ppm')} ppm over {me.get('n')} unmodified IDs"),
        knob=tol_k, order=order,
    )


def _c1_ptm_candidates(ledger: T.Ledger, split: str, by_param: dict,
                       ptm_val: str) -> tuple[list[Candidate], set[str]]:
    out: list[Candidate] = []
    handled: set[str] = set()
    var_k, ns_k = search_key("variable_ptms"), search_key("num_shift")
    if "variable_ptms" in by_param and len(ledger.varied_values(SEARCH_TOOL, "variable_ptms", split)) <= 1:
        out.append(Candidate(
            changes={var_k: ptm_val}, source="classic", kind="measured_prior",
            plan_kind="explore", reason=f"baseline shift evidence recommends {ptm_val}",
            knob=var_k, order=len(out),
        ))
        handled.add(var_k)
    if "num_shift" in by_param and len(ledger.varied_values(SEARCH_TOOL, "num_shift", split)) <= 1:
        out.append(Candidate(
            changes={ns_k: 2}, source="classic", kind="measured_prior",
            plan_kind="explore", reason="allow two shifts in cycle 1 PTM exploration",
            knob=ns_k, order=len(out),
        ))
        handled.add(ns_k)
    return out, handled


def _config_ptm_tokens(config: T.Config | dict[str, Any]) -> list[str]:
    raw = (config.get(SEARCH_TOOL) or {}).get("variable_ptms")
    if not raw:
        return []
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split("+")
    return [str(x).strip() for x in items if str(x).strip()]


def _trial_ptm_tokens(trial: T.Trial) -> list[str]:
    return _config_ptm_tokens(trial.config)


def _ref_pfm_for(trial: T.Trial, ledger: T.Ledger, base: T.Trial | None) -> float | None:
    parent = ledger.get(trial.parent_id)
    if parent is not None and parent.pfm is not None:
        return parent.pfm
    return base.pfm if base is not None else None


def _trial_degraded_reason(
    trial: T.Trial, ledger: T.Ledger, base: T.Trial | None, label: str,
) -> str | None:
    if trial.status != "ok" or trial.pfm is None:
        return f"c1 variable_ptms={label} ({trial.trial_id}) failed ({trial.status})"
    if trial.effective_fdr is not None and trial.effective_fdr > 0.015:
        return f"c1 variable_ptms={label} ({trial.trial_id}) had FDR anomaly"
    ref_pfm = _ref_pfm_for(trial, ledger, base)
    delta = (trial.paired or {}).get("delta")
    if (delta is not None and delta < 0) or (ref_pfm is not None and trial.pfm < ref_pfm):
        return f"c1 variable_ptms={label} ({trial.trial_id}) dropped PFM ({ref_pfm}->{trial.pfm})"
    return None


def _is_stepdown_source(tokens: list[str], target: set[str]) -> bool:
    token_set = set(tokens)
    return bool(token_set) and (token_set <= target or len(token_set) >= 2)


def _toppic_cycle_index(state: RunState, ledger: T.Ledger, split: str) -> int:
    """1-based search-stage cycle counter; keeps raw cycle_id unless deconvolution ran first."""
    if not (state.evidence or {}).get("topfd_upstream_first"):
        return state.cycle_id
    prior_search_cycles = {
        t.cycle_id for t in ledger.all()
        if t.split == split and 0 < t.cycle_id < state.cycle_id and t.block == SEARCH_TOOL
    }
    return len(prior_search_cycles) + 1


def _c1_ptm_stepdown_reason(
    state: RunState, ledger: T.Ledger, split: str, recs: list[str],
    *, toppic_cycle: int | None = None,
) -> str | None:
    eff_cycle = state.cycle_id if toppic_cycle is None else toppic_cycle
    if not recs or eff_cycle < 2:
        return None
    target = set(recs)
    base = ledger.get(state.baseline_id)
    for t in ledger.all():
        if t.split != split or t.cycle_id >= state.cycle_id:
            continue
        tokens = _trial_ptm_tokens(t)
        if not _is_stepdown_source(tokens, target):
            continue
        parent = ledger.get(t.parent_id)
        if parent is not None and _trial_ptm_tokens(parent) == tokens:
            continue  # inherited the parent's variable_ptms: a drop here is not the PTM set's fault
        if reason := _trial_degraded_reason(t, ledger, base, "+".join(tokens)):
            return reason
    return None


def _has_tried_var_ptm(ledger: T.Ledger, split: str, ptm_id: str) -> bool:
    return any(t.split == split and _trial_ptm_tokens(t) == [ptm_id] for t in ledger.all())


def _has_tried_num_shift(ledger: T.Ledger, split: str, value: int) -> bool:
    return any(t.split == split and (t.config.get(SEARCH_TOOL) or {}).get("num_shift") == value
               for t in ledger.all())


def _c2_combo_candidate(ptm_val: str, cycle_id: int) -> Candidate:
    ns_k, var_k = search_key("num_shift"), search_key("variable_ptms")
    return Candidate(
        changes={ns_k: 2, var_k: ptm_val}, source="classic",
        kind="measured_prior" if cycle_id == 2 else "interaction", plan_kind="exploit",
        reason="combine num_shift=2 with baseline-derived variable_ptms",
        knob=f"{ns_k}+{var_k}", order=1,
    )


def _c2_ptm_followup(
    state: RunState, ledger: T.Ledger, split: str, by_param: dict, recs: list[str],
    *, toppic_cycle: int | None = None,
) -> tuple[list[Candidate], set[str], dict[str, Any] | None]:
    eff_cycle = state.cycle_id if toppic_cycle is None else toppic_cycle
    if not recs or eff_cycle < 2:
        return [], set(), None
    reason = _c1_ptm_stepdown_reason(state, ledger, split, recs, toppic_cycle=eff_cycle)
    ptm_val = "+".join(recs)
    if reason is None:
        if "num_shift" in by_param and "variable_ptms" in by_param:
            return [_c2_combo_candidate(ptm_val, eff_cycle)], set(), None
        return [], set(), None
    var_k, ns_k = search_key("variable_ptms"), search_key("num_shift")
    handled = {var_k}
    if len(recs) > 1 and "variable_ptms" in by_param and not _has_tried_var_ptm(ledger, split, recs[0]):
        cand = Candidate(
            changes={var_k: recs[0]}, source="classic",
            kind="measured_prior" if eff_cycle == 2 else "interaction", plan_kind="explore",
            reason=f"step-down to Top-1 ({recs[0]}): {reason}", knob=var_k, order=1,
        )
        return [cand], handled, {"from": ptm_val, "to": recs[0], "reason": reason, "cycle_id": state.cycle_id}
    if "num_shift" in by_param and not _has_tried_num_shift(ledger, split, 2):
        handled.add(ns_k)
        cand = Candidate(
            changes={ns_k: 2}, source="classic",
            kind="measured_prior" if eff_cycle == 2 else "untried_axis", plan_kind="explore",
            reason=f"step-down to num_shift=2 only: {reason}", knob=ns_k, order=1,
        )
        return [cand], handled, {"from": ptm_val, "to": "num_shift=2", "reason": reason, "cycle_id": state.cycle_id}
    return [], handled, {"from": ptm_val, "to": "none", "reason": reason, "cycle_id": state.cycle_id}


def _record_ptm_stepdown(
    state: RunState, ctx: SweepContext, block: str, ledger: T.Ledger,
) -> dict[str, Any] | None:
    if block != SEARCH_TOOL:
        return None
    recs = list(state.metric_history.get("_shift_ptm_candidates") or [])
    by_param = {k.param: k for k in ctx.space.tunable_knobs((block,))}
    toppic_cycle = _toppic_cycle_index(state, ledger, ctx.split)
    _, _, info = _c2_ptm_followup(state, ledger, ctx.split, by_param, recs, toppic_cycle=toppic_cycle)
    if info is not None:
        prev = (state.evidence or {}).get("ptm_stepdown")
        if not (isinstance(prev, dict) and prev.get("from") == info["from"]
                and prev.get("to") != "none" and info.get("to") == "none"):
            state.evidence["ptm_stepdown"] = info
    return info


def _c2_tol_candidate(
    ledger: T.Ledger, split: str, by_param: dict, inc: dict[str, Any], cycle_id: int,
) -> Candidate | None:
    if (
        "mass_error_tolerance" not in by_param
        or len(ledger.varied_values(SEARCH_TOOL, "mass_error_tolerance", split)) > 1
    ):
        return None
    val = _first_informative_rung(by_param["mass_error_tolerance"], inc.get("mass_error_tolerance", 10))
    if val is None:
        return None
    tol_k = search_key("mass_error_tolerance")
    return Candidate(
        changes={tol_k: val}, source="classic",
        kind="measured_prior" if cycle_id == 2 else "untried_axis",
        plan_kind="explore", reason="mass_error_tolerance follow-up after c1 PTM scan",
        knob=tol_k, order=0,
    )


def _c1_ptm_prior_candidate(
    ledger: T.Ledger, split: str, by_param: dict, prior: list[str],
) -> tuple[list[Candidate], set[str]]:
    if not prior or "variable_ptms" not in by_param:
        return [], set()
    if len(ledger.varied_values(SEARCH_TOOL, "variable_ptms", split)) > 1:
        return [], set()
    ptm_val = "+".join(prior[:3])
    var_k = search_key("variable_ptms")
    cand = Candidate(
        changes={var_k: ptm_val}, source="classic", kind="measured_prior",
        plan_kind="explore", reason=f"UniProt PTM prior recommends {ptm_val}",
        knob=var_k, order=0,
    )
    return [cand], {var_k}


def _c2_ptm_prior_prune_candidate(
    state: RunState, ledger: T.Ledger, split: str, by_param: dict,
    *, toppic_cycle: int | None = None,
) -> tuple[list[Candidate], set[str]]:
    eff_cycle = state.cycle_id if toppic_cycle is None else toppic_cycle
    if eff_cycle != 2 or "variable_ptms" not in by_param:
        return [], set()
    pool = list((state.evidence or {}).get("ptm_prior_pool") or [])
    if not pool:
        return [], set()
    obs_map = (state.evidence or {}).get("ptm_observed_counts") or {}
    c1_trial = min(
        (t for t in ledger.ok(split) if 0 < t.cycle_id < state.cycle_id and _trial_ptm_tokens(t)),
        key=lambda t: t.cycle_id,
        default=None,
    )
    if c1_trial is None:
        return [], set()
    tried_tokens = _trial_ptm_tokens(c1_trial)
    counts = obs_map.get(c1_trial.trial_id) or {}
    kept = [tok for tok in tried_tokens if int(counts.get(tok, 0)) > 0]
    dropped = [tok for tok in tried_tokens if int(counts.get(tok, 0)) == 0]
    if not kept or not dropped:
        return [], set()
    seen = {tok for tr in ledger.all() if tr.split == split for tok in _trial_ptm_tokens(tr)}
    extras = [tok for tok in pool if tok not in seen]
    if not extras:
        return [], set()
    new_tokens = (kept + extras)[:3]
    if new_tokens == tried_tokens:
        return [], set()
    added = [tok for tok in new_tokens if tok not in kept]
    var_k = search_key("variable_ptms")
    cand = Candidate(
        changes={var_k: "+".join(new_tokens)},
        source="classic", kind="measured_prior", plan_kind="explore",
        reason=f"prune 0-hit prior PTMs ({'+'.join(dropped)}) and add {'+'.join(added)}",
        knob=var_k, order=0,
    )
    return [cand], {var_k}


def _priority_candidates(state: RunState, ledger: T.Ledger, split: str, block: str,
                         specs: list, inc: dict[str, Any]) -> tuple[list[Candidate], set[str]]:
    if block != SEARCH_TOOL:
        return [], set()
    by_param = {k.param: k for k in specs}
    recs = list(state.metric_history.get("_shift_ptm_candidates") or [])
    ptm_val = "+".join(recs) if recs else None
    prior = list((state.evidence or {}).get("ptm_prior") or [])
    me = (state.evidence or {}).get("mass_error") or {}
    tol = me.get("suggested_tolerance_ppm")
    tol_diff = bool(tol and "mass_error_tolerance" in by_param
                    and float(inc.get("mass_error_tolerance", 10)) != float(tol))
    eff_cycle = _toppic_cycle_index(state, ledger, split)
    if ptm_val and eff_cycle == 1:
        out, handled = _c1_ptm_candidates(ledger, split, by_param, ptm_val)
        if tol_diff:
            out.append(_tolerance_prior_candidate(me, tol, len(out)))
        return out, handled
    if not ptm_val and prior and eff_cycle == 1:
        out, handled = _c1_ptm_prior_candidate(ledger, split, by_param, prior)
        if tol_diff:
            out.append(_tolerance_prior_candidate(me, tol, len(out)))
        return out, handled
    out, handled = ([_tolerance_prior_candidate(me, tol, 0)], set()) if tol_diff else ([], set())
    if not ptm_val and eff_cycle == 2:
        prune_cands, prune_handled = _c2_ptm_prior_prune_candidate(
            state, ledger, split, by_param, toppic_cycle=eff_cycle,
        )
        out.extend(prune_cands)
        handled |= prune_handled
    if not tol_diff and ptm_val and (tol_cand := _c2_tol_candidate(ledger, split, by_param, inc, eff_cycle)):
        out.append(tol_cand)
        handled.add(search_key("mass_error_tolerance"))
    c2_cands, c2_handled, _info = _c2_ptm_followup(
        state, ledger, split, by_param, recs, toppic_cycle=eff_cycle,
    )
    out.extend(c2_cands)
    return out, handled | c2_handled


def _gap_untried_candidates(state: RunState, ledger: T.Ledger, split: str, specs: list,
                            inc: dict[str, Any]) -> tuple[list[Candidate], set[str], int]:
    out: list[Candidate] = []
    by_key = {k.key: k for k in specs}
    fresh = state.metric_history.get("_gap_cycle") == state.cycle_id
    gap = (state.metric_history.get("_gap_knobs") or []) if fresh else []
    named: set[str] = set()
    n = 0
    for g in gap:
        name = str(g.get("name") or "")
        k = by_key.get(name) or next((s for s in specs if s.param == name), None)
        if k is None or k.key in named or len(ledger.varied_values(k.tool, k.param, split)) > 1:
            continue
        if k.param in _SHIFT_BOUND_PARAMS:
            pair, pair_keys = _shift_pair_candidate(specs, ledger, split, n)
            named.update(pair_keys)
            if pair is not None:
                out.append(pair)
                n += 1
            continue
        priors = [v for v in (g.get("values") or []) if not _same(v, inc.get(k.param, k.default))]
        value = priors[0] if priors else _first_informative_rung(k, inc.get(k.param, k.default))
        if value is None:
            continue
        named.add(k.key)
        out.append(Candidate(
            changes={k.key: value}, source="llm" if priors else "classic", kind="untried_axis",
            plan_kind="explore", knob=k.key, order=n,
            reason=f"Gap ranked {k.key}; never varied" + (" — Gap's prior value" if priors else ""),
        ))
        n += 1
    return out, named, n


def _untried_axis_value(state: RunState, k: Any, current: Any) -> tuple[Any, str]:
    value = _first_informative_rung(k, current)
    if value is not None:
        return value, f"{k.key} has never been varied; first rung of its ladder"
    if k.param == "variable_ptms":
        recs = state.metric_history.get("_shift_ptm_candidates") or []
        prior = (state.evidence or {}).get("ptm_prior") or []
        chosen = list(recs) or list(prior)[:3]
        if chosen:
            src = "baseline shift evidence" if recs else "UniProt PTM prior"
            return "+".join(chosen), f"{k.key} has never been varied; seeded from {src}"
    return None, ""


def _remaining_untried_candidates(state: RunState, ctx: SweepContext, block: str,
                                  incumbent: T.Trial, skip: set[str], start_n: int) -> list[Candidate]:
    ledger = T.Ledger(state.trials)
    split = ctx.split
    specs = [k for k in ctx.space.tunable_knobs((block,))]
    if block == DECONV_TOOL:
        allowed = diagnostic_topfd_knobs(
            (state.evidence or {}).get("topfd_diagnostics"),
            (state.evidence or {}).get("fasta_stats"),
        )
        if allowed is not None:
            specs = [k for k in specs if k.param in allowed]
        if prioritizes_heavy_topfd((state.evidence or {}).get("fasta_stats")):
            specs = sorted(specs, key=lambda k: (0 if k.param in ("max_mass", "max_charge") else 1))
    elif block == SEARCH_TOOL and not should_try_fixed_mod((state.evidence or {}).get("fasta_stats")):
        skip = skip | {search_key("fixed_mod")}
    inc = incumbent.config.get(block, {})
    out: list[Candidate] = []
    n = start_n
    if block == SEARCH_TOOL and not ({search_key("min_shift"), search_key("max_shift")} & skip):
        pair, pair_keys = _shift_pair_candidate(specs, ledger, split, n)
        skip = skip | pair_keys
        if pair is not None:
            out.append(pair)
            n += 1
    for k in specs:
        if k.key in skip or k.param in _SHIFT_BOUND_PARAMS:
            continue
        if len(ledger.varied_values(k.tool, k.param, split)) > 1:
            continue
        value, reason = _untried_axis_value(state, k, inc.get(k.param, k.default))
        if value is None:
            continue
        out.append(Candidate(
            changes={k.key: value}, source="classic", kind="untried_axis", plan_kind="explore",
            reason=reason, knob=k.key, order=n,
        ))
        n += 1
    return out


def _interaction_candidates(ledger: T.Ledger, split: str, block: str, incumbent: T.Trial) -> list[Candidate]:
    retests = []
    for t in ledger.ok(split):
        parent = ledger.get(t.parent_id)
        if (parent is None or t.parent_id == incumbent.trial_id
                or (t.paired.get("delta") or 0) <= 0 or t.paired.get("p_gain", 1.0) > _RETEST_P):
            continue
        d = T.diff(t.config, parent.config)
        if len(d) != 1 or d[0][0] != block:
            continue
        tool, param, _old, new = d[0]
        if T.normalize(incumbent.config).get(tool, {}).get(param, "(default)") == new:
            continue
        retests.append((-t.paired.get("p_gain", 1.0), tool, param, t.config.get(tool, {}).get(param), t.trial_id))
    return [
        Candidate(
            changes={f"{tool}.{param}": value}, source="classic", kind="interaction",
            plan_kind="exploit", knob=f"{tool}.{param}", order=i,
            reason=(f"{tool}.{param}={value} helped in {tid} (one-sided p={-neg_p:.3g}) "
                    "on an older background; re-test on the incumbent"),
        )
        for i, (neg_p, tool, param, value, tid) in enumerate(sorted(retests, reverse=True)[:_RETEST_LIMIT])
    ]


def _refine_candidates(specs: list, inc: dict[str, Any]) -> list[Candidate]:
    out: list[Candidate] = []
    for k in specs:
        if k.param in _SHIFT_BOUND_PARAMS:
            continue
        v = inc.get(k.param)
        if v is None or k.type not in ("int", "float") or isinstance(v, bool):
            continue
        if float(v) == float(k.default if k.default is not None else v):
            continue
        if k.param == "mass_error_tolerance":
            neighbours = _TOLERANCE_REFINE.get(int(round(float(v))), [])
        else:
            step = (k.max - k.min) / 10 if k.min is not None and k.max is not None else abs(float(v)) * 0.3
            neighbours = [float(v) - step, float(v) + step]
        for i, nb in enumerate(neighbours[:2]):
            out.append(Candidate(
                changes={k.key: nb}, source="classic", kind="refine", plan_kind="exploit",
                knob=k.key, order=i, reason=f"neighbour of the incumbent's {k.key}={v}",
            ))
    return out


def classic_candidates(state: RunState, ctx: SweepContext, block: str,
                       incumbent: T.Trial) -> list[Candidate]:
    """What an experimenter would try next without a model (see module doc)."""
    ledger = T.Ledger(state.trials)
    split = ctx.split
    specs = [k for k in ctx.space.tunable_knobs((block,))]
    inc = incumbent.config.get(block, {})
    out, handled = _priority_candidates(state, ledger, split, block, specs, inc)
    gap_cands, named, next_n = _gap_untried_candidates(state, ledger, split, specs, inc)
    out.extend(gap_cands)
    out.extend(_remaining_untried_candidates(state, ctx, block, incumbent, named | handled, next_n))
    out.extend(_interaction_candidates(ledger, split, block, incumbent))
    out.extend(_refine_candidates(specs, inc))
    return out


def _first_informative_rung(k, current: Any) -> Any:
    for v in k.ladder:
        if _same(v, current) or _same(v, k.default):
            continue
        return v
    return None


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _spent(ledger: T.Ledger, split: str, tool: str, param: str) -> bool:
    """Measured at ≥2 values by single-knob changes, none of them even
    suggestive (one-sided exact p > _RETEST_P in both directions)."""
    from ..ptm_evidence import MIN_NAMED_PTM_GAIN

    ps: list[float] = []
    for t in ledger.ok(split):
        parent = ledger.get(t.parent_id)
        if parent is None or not t.paired:
            continue
        d = T.diff(t.config, parent.config)
        if len(d) != 1 or d[0][:2] != (tool, param):
            continue
        if (tool, param) == (SEARCH_TOOL, "variable_ptms") and (
            ((t.named_ptm_count or 0) - (parent.named_ptm_count or 0)) >= MIN_NAMED_PTM_GAIN
            and (t.pfm or 0.0) >= (parent.pfm or 0.0)
        ):
            return False
        ps.append(min(t.paired.get("p_gain", 1.0), t.paired.get("p_loss", 1.0)))
    return len(ledger.varied_values(tool, param, split)) >= 2 and bool(ps) and min(ps) > _RETEST_P


def _hypothesis_for(hyps: list[dict[str, Any]], c: Candidate) -> str | None:
    target = c.knob or (next(iter(c.changes)) if c.changes else "")
    target_parts = {p.split(".")[-1] for p in target.split("+") if p}
    for h in hyps:
        k = str(h.get("knob") or "")
        if not k:
            continue
        k_parts = {p.split(".")[-1] for p in k.split("+") if p}
        if k == target or bool(target_parts & k_parts):
            return h.get("_id")
    return None


__all__ = ["AcquireStage", "Candidate", "classic_candidates"]
