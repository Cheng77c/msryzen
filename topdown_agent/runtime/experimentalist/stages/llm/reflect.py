"""Reflect stage — verdicts computed from the ledger; the model only annotates.

A verdict is a paired comparison of a trial against the configuration it was
derived from, on the same spectra (`evidence.mcnemar`). The rules:

- more than one knob changed → CONFOUNDED: nothing is attributed;
- deconvolution produced byte-identical spectra → INERT: the knob did nothing here;
- exact two-sided McNemar p ≤ 0.05 → RESOLVED gain/loss; one-sided p ≤ 0.25 →
  SUGGESTIVE; otherwise NOISE. Exact, because the discordant counts are small:
  +4/−0 has z = 2 but two-sided p = 0.125, and was once called "confirmed".
  "Resolved" is the strongest word used — one comparison on one half of the
  spectra, chosen among several, is not a confirmation;
- a deconvolution gain that raises the isotope-shift share by more than 0.05 → SUSPECT:
  precursors assigned one isotope off pass the target-decoy FDR unseen.

The model used to produce the verdict itself, from a score and the hypothesis it
was testing, and credited gains to knobs the cycle never ran. It now receives
the computed verdicts and may add notes; a note quoting a number that appears in
none of the evidence it was shown is discarded before it reaches the scratch pad.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ... import context as C, evidence as E, trials as T
from ...checkpoint import RunState
from ...controller import StageOutput
from ...scratch import ScratchPad
from ...tool_roles import DECONV_TOOL, SEARCH_TOOL
from ._client import LLMCallFailed, call_structured
from ._ctx import SweepContext, fallback_meta
from ._hypothesis_id import hypothesis_id as _hypothesis_id
from .prompts import render_reflect_system, render_reflect_user, verdict_row
from .schemas import ReflectOutput, Verdict
from .verdict_tracker import VerdictTracker

logger = logging.getLogger(__name__)

SUSPECT_ISOTOPE_RISE = E.SUSPECT_ISOTOPE_RISE
#: One-sided exact p for a SUGGESTIVE verdict (the selection replace threshold).
SUGGESTIVE_P = 0.25


def compute_verdicts(state: RunState, trial_ids: list[str]) -> list[dict[str, Any]]:
    led = T.Ledger(state.trials)
    rows: list[dict[str, Any]] = []
    for tid in trial_ids:
        t = led.get(tid)
        if t is None:
            continue
        parent = led.get(t.parent_id)
        row: dict[str, Any] = {"trial_id": t.trial_id, "pfm": t.pfm, "block": t.block,
                               "parent_pfm": parent.pfm if parent else None,
                               "paired": dict(t.paired), "changed": [], "knob": None, "why": ""}
        if t.status != "ok":
            row.update(verdict="failed", why=t.note[:160])
            rows.append(row)
            continue
        if parent is None:
            row.update(verdict="no_reference")
            rows.append(row)
            continue
        changed = T.attributed_diff(t.config, parent.config)
        row["changed"] = [{"knob": T.knob_name(tool, p), "from": a, "to": b} for tool, p, a, b in changed]
        z = float(t.paired.get("z") or 0.0)
        p_gain = float(t.paired.get("p_gain", 1.0))
        p_loss = float(t.paired.get("p_loss", 1.0))
        up = int(t.paired.get("delta") or 0) > 0
        if not changed:
            verdict = "no_change"
        elif len(changed) > 1:
            verdict = "confounded"
        elif "inert" in t.note:
            verdict, row["why"] = "inert", t.note
        elif not t.paired:
            verdict, row["why"] = "noise", "no paired comparison (a result table was missing)"
        elif E.resolvable(t.paired):
            verdict = "resolved_gain" if up else "resolved_loss"
        elif min(p_gain, p_loss) <= SUGGESTIVE_P:
            verdict = "suggestive_gain" if p_gain <= p_loss else "suggestive_loss"
        else:
            verdict = "noise"
        if len(changed) == 1:
            row["knob"] = T.knob_name(changed[0][0], changed[0][1])
            iso_t = t.diagnostics.get("isotope_error_fraction")
            iso_p = parent.diagnostics.get("isotope_error_fraction")
            if (changed[0][0] == DECONV_TOOL and z > 0 and iso_t is not None and iso_p is not None
                    and iso_t - iso_p > SUSPECT_ISOTOPE_RISE):
                verdict = "suspect_gain"
                row["why"] = f"isotope-shift share {iso_p:.2f} → {iso_t:.2f}"
        row["verdict"] = verdict
        rows.append(row)
    return rows


def _matches_hypothesis_knob(row_knob: str, hyp_knob: str) -> bool:
    if not hyp_knob:
        return False
    if row_knob == hyp_knob:
        return True
    if "+" in row_knob:
        hyp_parts = {part.split(".")[-1] for part in hyp_knob.split("+") if part}
        row_parts = {part.split(".")[-1] for part in row_knob.split("+") if part}
        return bool(hyp_parts & row_parts)
    return row_knob.split(".")[-1] == hyp_knob.split(".")[-1]


def hypothesis_verdict(hyp: dict[str, Any], rows: list[dict[str, Any]]) -> Verdict:
    """The fresh (single-cycle) verdict on a hypothesis, from the row testing its knob."""
    knob = str(hyp.get("knob") or "")
    row = next((r for r in rows if r.get("knob") and _matches_hypothesis_knob(r["knob"], knob)), None)
    if row is None or row["verdict"] in ("confounded", "failed", "no_reference", "no_change"):
        return Verdict.inconclusive
    v = row["verdict"]
    if v in ("noise", "inert", "suspect_gain"):
        return Verdict.noisy
    went_up = v.endswith("gain")
    expected_up = hyp.get("expected_direction") == "up"
    return Verdict.provisional_confirmed if went_up == expected_up else Verdict.provisional_refuted


def factual_notes(rows: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """(tool, section, content) notes that follow from the verdicts alone."""
    out = []
    for r in rows:
        if not r.get("knob"):
            continue
        tool = r["knob"].split(".")[0]
        c = r["changed"][0]
        p = r.get("paired") or {}
        fact = (f"{r['knob']} {c['from']}→{c['to']}: +{p.get('gained', 0)}/−{p.get('lost', 0)}, "
                f"p={p.get('p_two_sided', 1.0):.3g}")
        if r["verdict"] == "resolved_gain":
            out.append((tool, "high_leverage", f"{fact}（配对可分辨的增益）"))
        elif r["verdict"] in ("resolved_loss", "suspect_gain"):
            out.append((tool, "pitfalls", f"{fact}（{'可疑增益：' + r['why'] if r['verdict'] == 'suspect_gain' else '配对可分辨的损失'}）"))
        elif r["verdict"] == "inert":
            out.append((tool, "not_a_lever", f"{fact}（反卷积输出未变，本数据上无效）"))
    return out


@dataclass(slots=True)
class LLMReflectStage:
    name: str = "reflect"
    scratch: ScratchPad | None = None
    ctx: SweepContext = field(default_factory=SweepContext)

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        meta = prior_output.metadata or {} if prior_output else {}
        results = meta.get("results") or []
        trial_ids = [r.get("trial_id") for r in results if r.get("trial_id")]
        if not trial_ids:
            return StageOutput(summary="reflect: no trial scored this cycle")
        rows = compute_verdicts(state, trial_ids)

        hyps = meta.get("hypotheses") or []
        if not hyps and state.metric_history.get("_active_hyp_cycle") == state.cycle_id:
            hyps = state.metric_history.get("_active_hypotheses") or []
        active = hyps[0] if hyps else None
        effective = None
        hyp_id = None
        if active is not None:
            hyp_id = active.get("_id") or _hypothesis_id(active)
            log = state.metric_history.get("_verdict_log", [])
            tracker = VerdictTracker(log=log)  # type: ignore[arg-type]
            effective = tracker.upgrade(hyp_id, hypothesis_verdict(active, rows), state.cycle_id)
            state.metric_history["_verdict_log"] = tracker.log  # type: ignore[assignment]
            hyps_with_id = [dict(h) for h in hyps]
            hyps_with_id[0]["_id"] = hyp_id
            state.metric_history["_last_hypotheses"] = hyps_with_id  # type: ignore[assignment]

        notes = factual_notes(rows)
        extra: dict[str, Any] = {}
        if self.ctx.proposer != "classic" and any(r.get("knob") for r in rows):
            evidence = C.evidence_block(state, self.ctx.split)
            user = render_reflect_user(cycle_id=state.cycle_id, hypothesis=active, rows=rows,
                                       evidence=evidence)
            allowed = C.allowed_numbers(user)
            try:
                out = await call_structured(tool_name="emit_reflect", schema=ReflectOutput,
                                            system=render_reflect_system(objective=self.ctx.objective), user=user)
                rejected = []
                for n in out.note_lines:
                    bad = C.unverifiable_numbers(n.content, allowed)
                    if bad:
                        rejected.append({"note": n.content, "unverifiable": bad})
                        continue
                    tool = next((r["knob"].split(".")[0] for r in rows if r.get("knob")), SEARCH_TOOL)
                    notes.append((tool, n.section, n.content))
                if rejected:
                    extra["rejected_notes"] = rejected
                    logger.warning("reflect: dropped %d note(s) citing numbers not in the evidence",
                                   len(rejected))
            except LLMCallFailed as exc:
                extra.update(fallback_meta(exc))

        verdict_text = "; ".join(f"{r['trial_id']}={r['verdict']}" for r in rows)
        if self.scratch is not None:
            for tool, section, content in notes:
                self.scratch.append(
                    cycle_id=state.cycle_id, tool=tool, section=section, content=content,
                    evidence=verdict_text, promotable=True,
                )
            scratch_lines = state.metric_history.get("_scratch_lines", [])
            scratch_lines.extend(c for _t, _s, c in notes)  # type: ignore[arg-type]
            state.metric_history["_scratch_lines"] = scratch_lines  # type: ignore[assignment]

        best = max((r for r in rows if r.get("pfm") is not None and r.get("parent_pfm")),
                   key=lambda r: r["pfm"], default=None)
        effect = ((best["pfm"] - best["parent_pfm"]) / best["parent_pfm"] * 100.0) if best else None
        return StageOutput(
            summary=f"reflect: {verdict_text}"
                    + (f"; hypothesis {effective.value}" if effective is not None else ""),
            metadata={
                "verdict": effective.value if effective is not None else None,
                "effect_size_pct": round(effect, 2) if effect is not None else None,
                "hypothesis_id": hyp_id,
                "verdicts": rows,
                "notes": [{"tool": t, "section": s, "content": c} for t, s, c in notes],
                "rendered": [verdict_row(r) for r in rows],
                **extra,
            },
        )


__all__ = ["LLMReflectStage", "compute_verdicts", "hypothesis_verdict", "factual_notes"]
