"""LLM Gap stage — reads the evidence, ranks the active block's knobs, gives priors."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ... import context as C, trials as T
from ...checkpoint import RunState
from ...controller import StageOutput
from ._client import LLMCallFailed, call_structured
from ._ctx import SweepContext, fallback_meta
from .prompts import render_gap_system, render_gap_user
from .schemas import GapOutput


@dataclass(slots=True)
class LLMGapStage:
    name: str = "gap"
    ctx: SweepContext = field(default_factory=SweepContext)
    ptm_min_occurrences: int | None = None

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        ctx = self.ctx
        block = ctx.block(state)
        if block is None:
            return StageOutput(summary="gap: search converged",
                               metadata={"gaps": [], "should_stop": True, "block": None})
        if ctx.proposer == "classic":
            return StageOutput(summary="gap: skipped (proposer=classic)",
                               metadata={"gaps": [], "block": block, "skipped": True})

        split = ctx.split
        led = T.Ledger(state.trials)
        inc = led.get(state.incumbent_id)
        min_occ = self.ptm_min_occurrences
        if min_occ is None:
            min_occ = state.metric_history.get("_ptm_min_occurrences")
        system = render_gap_system(ctx.space, (block,), state, split, objective=ctx.objective)
        user = render_gap_user(
            cycle_id=state.cycle_id, mode=ctx.mode,
            schedule=C.schedule_block(state, ctx.tuned_tools),
            incumbent=C.trial_line(inc) if inc else "(none)", split=split,
            ledger=C.ledger_table(state, split), effects=C.effects_block(state, split),
            evidence=C.evidence_block(state, split, min_occurrences=min_occ),
            min_occurrences=min_occ,
            scratch_lines=[str(s) for s in state.metric_history.get("_scratch_lines", [])],
            steering=[str(s) for s in state.metric_history.get("_steering", [])],
        )
        try:
            out = await call_structured(tool_name="emit_gap", schema=GapOutput, system=system, user=user)
        except LLMCallFailed as exc:
            return StageOutput(summary="gap: model unreachable — classical proposer only",
                               metadata={"gaps": [], "block": block, **fallback_meta(exc)})
        # Acquire receives Design's output, not this one, so the ranking travels
        # through state — otherwise naming a gap cannot influence what gets run.
        state.metric_history["_gap_knobs"] = [
            {"name": str(k.get("name", "")), "values": k.get("values")} if isinstance(k, dict)
            else {"name": str(getattr(k, "name", ""))}
            for k in out.knobs
        ]
        state.metric_history["_gap_cycle"] = state.cycle_id  # type: ignore[assignment]
        return StageOutput(
            summary=f"gap(LLM): {len(out.knobs)} knob(s) in block {block}"
                    f"{' [should_stop]' if out.should_stop else ''}",
            metadata={"gaps": out.knobs, "should_stop": out.should_stop, "block": block},
        )


__all__ = ["LLMGapStage"]
