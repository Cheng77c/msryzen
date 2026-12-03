"""Pydantic IO schemas for the param-suggester subagent.

The ``Suggestion`` schema is enforced on the LLM's response via
``ChatAnthropic.with_structured_output``. ``NodeBrief`` and
``PromptContext`` are internal types used to assemble the user prompt.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FieldSuggestion(BaseModel):
    """One suggested value for a single tool parameter."""

    name: str = Field(
        description=(
            "Parameter field name. Must exactly match a property in the "
            "tool's JSON schema — never invent fields."
        ),
    )
    value: Any = Field(
        description="Suggested value for this field. Must satisfy the field's type.",
    )
    reason: str = Field(
        description=(
            "One sentence explaining why this value, citing concrete "
            "context — e.g. 'sibling node X used this value successfully' "
            "or 'parent output is .raw, so vendor mode is required'. "
            "Avoid generic statements like 'reasonable default'."
        ),
    )


class Suggestion(BaseModel):
    """Top-level subagent response."""

    fields: list[FieldSuggestion] = Field(
        default_factory=list,
        description=(
            "Per-field suggestions. For scope='all', include only fields "
            "where you have a reasoned recommendation; omit fields you "
            "cannot improve over the schema default. For scope='field', "
            "include exactly one entry for the requested field."
        ),
    )
    overall_note: str | None = Field(
        default=None,
        description=(
            "Optional cross-field rationale shown as a banner above the "
            "form. Use only when there is a non-obvious global caveat; "
            "leave None when no useful overall note."
        ),
    )


class NodeBrief(BaseModel):
    """Compact view of a tree node sent to the LLM.

    Strips noisy fields (logs, agent_note, error_message, timestamps
    beyond ``finished_at``) so the prompt stays focused on what's useful
    for parameter inference.
    """

    node_id_short: str
    tool: str | None
    status: str
    params: dict
    output_files: list[str]
    finished_at: str | None


class PreviousRun(BaseModel):
    """The target node's most recent finished run, surfaced when the user
    is iterating on an existing node (rerun / failed-fix). Includes
    diagnostics so the LLM can react to *what actually happened* rather
    than just the surrounding tree."""

    status: str
    params_used: dict
    output_files: list[str]
    error_code: str | None = None
    error_message: str | None = None
    cancel_reason: str | None = None
    exit_code: int | None = None
    warnings: list[str] = []
    log_tail: str | None = None


class PresetBrief(BaseModel):
    """Compact summary of one active verified parameter preset."""

    id: str
    scope: str
    run_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    metrics: list[str] = Field(default_factory=list)
    unconstrained: bool = False


class PromptContext(BaseModel):
    """Everything the prompt builder needs to render a user message."""

    target_node_id_short: str
    target_tool: str
    target_schema: dict
    parent_outputs: list[str]
    ancestors: list[NodeBrief]
    siblings: list[NodeBrief]
    prior_runs_same_tool: list[NodeBrief]
    current_params: dict | None = None
    target_field: str | None = None
    # Set when the target itself has a finished run we're iterating on
    # (COMPLETED / FAILED / CANCELLED). The LLM should treat this as the
    # specific attempt the user wants to tweak, not just one of N siblings.
    previous_run: PreviousRun | None = None
    # Project-internal prior knowledge for the target tool, loaded from
    # ``topdown_agent/knowledge/<tool>.md`` via ``runtime.knowledge_loader``.
    # None when no card exists for this tool — the renderer omits the
    # ``<tool_knowledge>`` block in that case.
    tool_knowledge: str | None = None
    verified_presets: list[PresetBrief] = Field(default_factory=list)
