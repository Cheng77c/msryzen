"""show_result — put a result in front of the user as a rendered component.

The frontend keeps a pre-approved component catalogue and renders any tool
result whose envelope is ``kind="ui_block"`` (design §5.2). Until now nothing
on this side produced one, so the whole channel was inert: nine components, a
renderer, a validator, and no caller.

This tool is that caller, and it is one tool rather than a display argument on
every scientific tool for the reason cx gave (09-20): which shape fits —
numbers, a table, a curve — follows from **the user's question**, not from
which tool produced the data, and a cross-tool summary has no single producing
tool to carry the argument.

Two ops, and the split is deliberate: the component list is already in the tool
description, ``describe`` carries the full schema so nothing has to be guessed,
and ``show`` validates **here** and answers the agent when it is wrong.
That last part is the point of validating on this side at all — the frontend's
AJV check ends in a fallback card in the browser
(``blocks/renderBlock.tsx``), and the agent never learns it happened.
"""
from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import BaseTool
from pydantic import field_validator

from topdown_agent.agent import ui_blocks as catalogue
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.compaction_config import TOOL_RESULT_SPILL_CHARS
from topdown_agent.agent.tools._shared import *  # noqa: F401, F403

_NEXT_COMPONENT = "Use one of the component ids listed in the message (and in data.components)."
_NEXT_PROPS = ("Fix the props named in the message to fit the schema in data (the example field is "
               "a valid call), then call show again.")


class ShowResultSchema(ToolArgsSchema):
    op: Literal["describe", "show"] = Field(
        description=(
            "describe / show (see the tool description)"
        ),
    )
    component: ToolOptionalStr = Field(
        default=None,
        description="describe / show: which component, by its id",
    )
    props: dict[str, Any] | SkipJsonSchema[None] = Field(
        default=None,
        description=(
            "show: the component's data, shaped exactly as its schema says "
            "(a rejected show comes back with the schema and an example)"
        ),
    )
    message: ToolOptionalStr = Field(
        default=None,
        description=(
            "show: one sentence of plain text saying what this shows. It is the "
            "chat summary, what screen readers read, and what the "
            "user still sees if the component cannot be rendered"
        ),
    )

    @field_validator("props", mode="before")
    @classmethod
    def _object_or_json_text(cls, value: Any) -> Any:
        # Same class of fix as visualize's `_number_as_text`: models write a
        # nested object as a JSON string about as often as they nest it.
        # Rejecting the string form would send a correctable call down the
        # error path for a reason that has nothing to do with the component.
        if isinstance(value, str):
            try:
                return json.loads(value)
            except ValueError:
                return value
        return value


def _unknown_component(component: str | None) -> str:
    return tool_error(
        "UI_BLOCK_UNKNOWN_COMPONENT",
        f"there is no component {component!r}. The catalog is: "
        f"{', '.join(catalogue.component_ids())}. The agent cannot add one — "
        "a component only exists if the frontend already ships it.",
        _NEXT_COMPONENT, field="component",
        data={"components": catalogue.component_ids()},
    )


def _describe(component: str | None) -> str:
    entry = catalogue.entry_for(component) if component else None
    if entry is None:
        return _unknown_component(component)
    return _json(_make_envelope(
        ok=True, kind="query",
        message=f"{entry['id']}: {entry['purpose']}",
        data={"block_version": catalogue.block_version(), **entry},
    ))


def _show(component: str | None, props: dict | None, message: str | None) -> str:
    entry = catalogue.entry_for(component) if component else None
    if entry is None:
        return _unknown_component(component)
    if not (message or "").strip():
        return tool_error(
            "INVALID_ARGUMENT",
            "show needs a message: one sentence of plain text saying what this "
            "shows. It is the only thing left if the component cannot render.",
            "Add message (one plain sentence) and call show again.", field="message",
        )
    failures = catalogue.validate_props(entry["id"], props if props is not None else {})
    if failures:
        detail = "; ".join(f"{f['path']} {f['reason']}" for f in failures[:5])
        return tool_error(
            "UI_BLOCK_INVALID_PROPS", f"props do not fit {entry['id']}: {detail}.", _NEXT_PROPS,
            field="props",
            example={"op": "show", "component": entry["id"], "props": entry["example"], "message": message},
            data={"component": entry["id"], "errors": failures,
                  "schema": entry["schema"], "example": entry["example"],
                  "fields": entry["fields"]},
        )
    envelope = _make_envelope(
        ok=True, kind="ui_block", message=message,
        data={"block_version": catalogue.block_version(),
              "component": entry["id"], "props": props or {}},
    )
    # A tool result longer than the spill threshold is replaced wholesale by a
    # `<persisted-tool-result …>` handle before it reaches the frontend
    # (graph.py `_apply_l0_to_tool_messages` → tool_result_storage.py), so an
    # oversized block would silently render nothing at all. Refusing it here at
    # least tells the agent to summarise.
    if len(_json(envelope)) > TOOL_RESULT_SPILL_CHARS:
        return tool_error(
            "UI_BLOCK_TOO_LARGE",
            f"this block is over {TOOL_RESULT_SPILL_CHARS} characters, which is "
            "past the point where a tool result is spilled to disk and never "
            "reaches the display.",
            "Show the rows that answer the question (or use max_rows) and put the full file in a file_list.",
            data={"component": entry["id"], "limit": TOOL_RESULT_SPILL_CHARS},
        )
    return _json(envelope)


def build_ui_block_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the `show_result` tool."""

    async def show_result(
        op: str,
        component: ToolOptionalStr = None,
        props: dict | None = None,
        message: ToolOptionalStr = None,
        **kwargs: Any,
    ) -> str:
        try:
            if op == "describe":
                out = _describe(component)
            elif op == "show":
                out = _show(component, props, message)
            else:
                out = tool_error(
                    "INVALID_ARGUMENT",
                    f"unknown op {op!r} (expected describe/show)",
                    "Use op='show' (or 'describe' for one component's schema).", field="op",
                )
        except Exception as exc:  # noqa: BLE001 - any failure is answered as a receipt
            out = exception_to_error(exc, "show_result", {"op": op, "component": component})
        return out

    return [
        StableStructuredTool.from_function(
            coroutine=show_result,
            name="show_result",
            description=(
                "Render a result as an interactive UI component (cards, table, chart) in chat instead of prose, "
                "for counts, sweeps, outputs, or conclusions. Not for: delivering saved workspace files "
                "(use create_artifact) or MS spectra/proteoform views (use visualize)."
                "\n- op='show': pass component, props, message (message is plain text and always required "
                "as summary/fallback). Rejected calls return field errors, schema, and example; "
                "Go straight to show."
                "\n- op='describe': full JSON Schema + example; use only after a rejected show lacks detail."
                "\n\nThe components:\n" + catalogue.catalogue_lines() +
                "\n\nFormatting only (reads no files, computes nothing): Every number in props must come "
                "from a real query or calculation."
            ),
            args_schema=ShowResultSchema,
        )
    ]
