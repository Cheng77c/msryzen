"""LLM Hypothesize stage — gap knobs → falsifiable causal hypotheses."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ... import context as C
from ...checkpoint import RunState
from ...controller import StageOutput
from ._client import LLMCallFailed, call_structured
from ._ctx import SweepContext, fallback_meta
from ._hypothesis_id import hypothesis_id
from .prompts import render_hypothesize_system, render_hypothesize_user
from .schemas import HypothesisOutput


@dataclass(slots=True)
class LLMHypothesizeStage:
    name: str = "hypothesize"
    ctx: SweepContext = field(default_factory=SweepContext)

    async def run(self, state: RunState, prior_output: Any) -> StageOutput:
        gaps = (prior_output.metadata or {}).get("gaps", []) if prior_output else []
        if not gaps:
            return StageOutput(
                summary="hypothesize(LLM): no gaps from upstream",
                metadata={"hypotheses": []},
            )
        split = self.ctx.split
        user = render_hypothesize_user(
            cycle_id=state.cycle_id, gap_knobs=gaps,
            history_block=C.ledger_table(state, split), effects=C.effects_block(state, split),
        )
        try:
            out = await call_structured(
                tool_name="emit_hypotheses", schema=HypothesisOutput,
                system=render_hypothesize_system(objective=self.ctx.objective), user=user,
            )
        except LLMCallFailed as exc:
            return StageOutput(summary="hypothesize: model unreachable",
                               metadata={"hypotheses": [], **fallback_meta(exc)})
        hyps = [h.model_dump() for h in out.hypotheses]
        # Stamp stable id on each emitted hypothesis so Reflect / Reasoning UI
        # / cross-cycle attribution all key on the same identifier.
        for h in hyps:
            h["_id"] = hypothesis_id(h)
        # Stash for Acquire and Reflect: the controller only threads each stage's
        # output to the *next* stage. Tagged with the cycle so a stale stash from a
        # prior cycle is never read as this cycle's.
        state.metric_history["_active_hypotheses"] = hyps  # type: ignore[assignment]
        state.metric_history["_active_hyp_cycle"] = state.cycle_id  # type: ignore[assignment]
        return StageOutput(
            summary=f"hypothesize(LLM): {len(hyps)} hypothesis/es",
            metadata={"hypotheses": hyps},
        )


__all__ = ["LLMHypothesizeStage"]
