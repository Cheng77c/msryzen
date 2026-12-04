"""LLM Design stage — proposes 1-3 changes to the incumbent for the candidate pool."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ... import context as C
from ...checkpoint import RunState
from ...controller import StageOutput
from ._client import LLMCallFailed, call_structured
from ._ctx import SweepContext, fallback_meta
from .prompts import render_design_system, render_design_user
from .schemas import DesignOutput

_METRIC = "proteoform_pass_count"


@dataclass(slots=True)
class LLMDesignStage:
    name: str = "design"
    budget_total_cycles: int = 30   # for budget_remaining estimate
    ctx: SweepContext = field(default_factory=SweepContext)

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        ctx = self.ctx
        block = ctx.block(state)
        if block is None:
            return StageOutput(summary="design: search converged", metadata={"plans": []})
        if ctx.proposer == "classic":
            return StageOutput(summary="design: skipped (proposer=classic)",
                               metadata={"plans": [], "skipped": True})
        hypotheses = (prior_output.metadata or {}).get("hypotheses", []) if prior_output else []
        split = ctx.split
        system = render_design_system(ctx.space, (block,), state, split, objective=ctx.objective)
        user = render_design_user(
            # What the best score was actually achieved with — the basis every
            # change is relative to.
            best_params=state.best_params if isinstance(state.best_params, dict) else None,
            cycle_id=state.cycle_id,
            best_pfm=state.best_metric_values.get(_METRIC),
            hypotheses=hypotheses,
            budget_remaining=max(0, self.budget_total_cycles - state.cycle_id),
            block=block,
            ledger=C.ledger_table(state, split),
            effects=C.effects_block(state, split),
            evidence=C.evidence_block(state, split),
        )
        try:
            out = await call_structured(
                tool_name="emit_design", schema=DesignOutput, system=system, user=user,
            )
        except LLMCallFailed as exc:
            return StageOutput(summary="design: model unreachable — classical proposer only",
                               metadata={"plans": [], **fallback_meta(exc)})
        plans = [p.model_dump() for p in out.plans]
        return StageOutput(
            proposals=[], summary=f"design(LLM): {len(plans)} plan(s) for block {block}",
            metadata={"plans": plans},
        )


__all__ = ["LLMDesignStage"]
