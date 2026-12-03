"""``update_goal`` — the agent's side of goal mode
(docs/design/goal-mode.md §3.1, §3.6; L7 §2, §3).

The agent freezes/updates the requirements ledger and submits evidence-backed
claims via ``action="claim"`` or user blockers via ``action="needs_user"``.
It cannot create, pause or resume a goal: a goal is the user's request.
"""
from __future__ import annotations

from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import model_validator

from topdown_agent.agent import goal_ledger
from topdown_agent.agent.tools._shared import (
    Field,
    SkipJsonSchema,
    StableStructuredTool,
    ToolArgsSchema,
    ToolOptionalBool,
    ToolOptionalStr,
)

_RUN_EVIDENCE_HINT = (
    "For run evidence {'kind':'run','run_id':...}, pass runs.run_id from run_workflow receipts: "
    "data.run_id (single run), data.runs[].run_id (batch, sync or background), "
    "or job_ref.id (single-tab background) — never job_group_id or batch_... ids."
)


class UpdateGoalSchema(ToolArgsSchema):
    action: Literal["set_requirements", "add_requirement", "propose_change", "claim", "needs_user"] = Field(
        description="set_requirements|add_requirement|propose_change|claim|needs_user",
    )
    requirements: list[dict[str, Any]] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "For set_requirements: 1..12 {excerpt, source, check_kind, acceptance, reason?, ambiguous?, "
            "interpretations?} (prefer artifact/replay; judgment yields needs_user). "
            "For claim: every active req [{id, outcome:'met'|'gap', evidence:[...]}]. "
            + _RUN_EVIDENCE_HINT
            + " Evidence kind must match check_kind: run->'run'; artifact->{'kind':'file','path':...} "
            "(never 'artifact'); replay->{'kind':'replay','script':...,'inputs':[...],'expect':{...},"
            "'args'?,'appears_in'?} (script, not path). "
            "Replay script: self-contained workspace file (only it and its inputs are mounted: no skill "
            "scripts or platform packages); cwd is a scratch dir with the inputs at their "
            "workspace-relative paths; print KEY=VALUE lines (JSON is not parsed), expect keys are those KEYs. "
            "For judgment {'kind':'judgment','text':...,'refs':['R1#0']}, refs must cite non-judgment "
            "slots '<req_id>#<idx>' (0-based index in that req's evidence list) from this claim; "
            "e.g. R2 judgment refs ['R1#0'] (R1: run evidence)."
        ),
    )
    excerpt: ToolOptionalStr = Field(default=None, description="Excerpt for add_requirement/propose_change.")
    source: Literal["objective", "implied"] | SkipJsonSchema[None] = Field(
        default=None, description="objective|implied for add_requirement.",
    )
    check_kind: Literal["run", "artifact", "replay", "judgment"] | SkipJsonSchema[None] = Field(
        default=None, description="run|artifact|replay|judgment for add/propose.",
    )
    acceptance: ToolOptionalStr = Field(default=None, description="Acceptance criterion for add/propose.")
    ambiguous: ToolOptionalBool = Field(default=None, description="Ambiguity flag.")
    interpretations: list[str] | SkipJsonSchema[None] = Field(default=None, description="Options when ambiguous=true.")
    req_id: ToolOptionalStr = Field(default=None, description="Target ID (e.g. R1) for propose_change.")
    op: Literal["modify", "retire"] | SkipJsonSchema[None] = Field(
        default=None, description="modify|retire for propose_change.",
    )
    reason: ToolOptionalStr = Field(
        default=None,
        description="Rationale (add_requirement/propose_change) or user-only blocker (needs_user).",
    )
    note: ToolOptionalStr = Field(
        default=None,
        description="Short note for the user when action='claim'.",
    )

    @model_validator(mode="after")
    def _clean_interpretations(self) -> UpdateGoalSchema:
        if self.interpretations is not None:
            self.interpretations = [s.strip() for s in self.interpretations if s.strip()]
        return self


def build_goal_tools(adapter: Any) -> list[BaseTool]:
    """Build ``update_goal``. ``adapter`` resolves the workspace."""

    async def update_goal(
        action: str,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        if isinstance(kwargs.get("requirements"), list):
            kwargs["requirements"] = [
                r.model_dump() if hasattr(r, "model_dump") else dict(r)
                for r in kwargs["requirements"]
            ]
        return await goal_ledger.execute_update_goal(adapter, config, {"action": action, **kwargs})

    return [
        StableStructuredTool.from_function(
            coroutine=update_goal, name="update_goal", args_schema=UpdateGoalSchema,
            description=(
                "Manage goal ledger & closure. "
                "Freeze 1..12 requirements via set_requirements (prefer artifact/replay; judgment yields "
                "needs_user). "
                "add_requirement appends, propose_change edits, needs_user for user-only "
                "conditions three turns in a row (waiting_user). "
                "When all active items hold (or failed >=2 distinct routes) and runs ended, call action='claim' "
                "(requirements=[{id, outcome:'met'|'gap', evidence:[...]}], note). "
                f"{_RUN_EVIDENCE_HINT} "
                "Evidence kind follows check_kind (artifact->'file'); judgment refs are '<req_id>#<idx>' "
                "slots (0-based). "
                "Gap attempts: 'run:<id> (note)' or {run_id,note}; user/operator-cancelled runs count. "
                "Platform verification checks every evidence item next; no audit turn. "
                "State unresolved contradictions openly; keep findings/recommendations "
                "no stronger than the evidence supports. "
                "You cannot create, pause or resume a goal; GOAL_NOT_ACTIVE if inactive."
            ),
        ),
    ]
