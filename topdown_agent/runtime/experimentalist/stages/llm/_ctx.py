"""What every reasoning stage needs to know about the sweep it serves."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ... import scheduler
from ...config import TUNED_TOOLS
from ...objective import DEFAULT_OBJECTIVE, Objective
from ...search_space import SearchSpace
from ...tool_roles import SEARCH_TOOL


@dataclass(frozen=True, slots=True)
class SweepContext:
    mode: str = SEARCH_TOOL
    fixed_params: dict[str, dict[str, Any]] = field(default_factory=dict)
    validation: str = "none"
    #: `hybrid`: the model proposes alongside the classical proposer.
    #: `classic`: no model call at all — the control arm that measures what the
    #: model adds, and what a run falls back to while the model is unreachable.
    proposer: str = "hybrid"
    objective: Objective = DEFAULT_OBJECTIVE

    @property
    def tuned_tools(self) -> tuple[str, ...]:
        return TUNED_TOOLS.get(self.mode, (SEARCH_TOOL,))

    @property
    def split(self) -> str:
        return "A" if self.validation == "holdout" else "full"

    @property
    def space(self) -> SearchSpace:
        return SearchSpace(self.tuned_tools, fixed=self.fixed_params)

    def block(self, state: Any) -> str | None:
        """The tool whose knobs this cycle may change; None once converged."""
        return scheduler.current_block(state, self.tuned_tools)


def fallback_meta(exc: BaseException) -> dict[str, Any]:
    """Stage metadata recording that the model was unreachable this cycle."""
    return {"fallback_used": True, "fallback_from": "llm", "fallback_reason": repr(exc)[:300]}


__all__ = ["SweepContext", "fallback_meta"]
