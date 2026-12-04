"""Render an active workflow canvas tab (top-down or bottom-up) into a compact LLM block.

Injected per turn into the volatile prompt tail so the agent sees the active
DAG, non-default parameters, edges, latest per-step execution status, and core
output_files paths without an extra tool call.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage

from topdown_agent.runtime import param_record, resource_gate

MAX_PARAMS_SHOWN = 12
MAX_OUTPUT_FILES_SHOWN = 4
MAX_OUTPUT_FILES_CHARS = 480


@dataclass(frozen=True)
class StepRunState:
    """Latest real execution state for one workflow step."""

    status: str
    output_files: tuple[str, ...] = ()
    error_code: str | None = None


def _short(value: Any) -> str:
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _format_output_files(paths: Sequence[str]) -> str:
    """Keep intact absolute paths within the per-step budget; never truncate inside a path."""
    clean = [str(p) for p in paths if p]
    if not clean:
        return ""
    shown = [clean[0]]
    used = len(clean[0])
    for path in clean[1:]:
        if len(shown) >= MAX_OUTPUT_FILES_SHOWN or used + len(path) + 2 > MAX_OUTPUT_FILES_CHARS:
            break
        shown.append(path)
        used += len(path) + 2
    rendered = ", ".join(shown)
    remaining = len(clean) - len(shown)
    if remaining > 0:
        rendered += f" (+{remaining} more; use run_history or .run/ for full list)"
    return rendered


def _status_flag(run: StepRunState) -> str:
    if run.error_code == "LOST" and run.status == "FAILED":
        return "status=FAILED (LOST)"
    return f"status={run.status}"


def _render_node_lines(
    steps: Sequence[dict[str, Any]],
    selection: set[str],
    step_runs: Mapping[str, StepRunState],
    tool_specs: Mapping[str, Any],
) -> list[str]:
    lines: list[str] = []
    for step in steps:
        sid = step.get("step_id", "?")
        tool = step.get("tool", "?")
        params = step.get("params") or {}
        spec = tool_specs.get(tool)
        run = step_runs.get(sid)
        flags: list[str] = []
        if run is not None:
            flags.append(_status_flag(run))
        if spec is not None:
            missing = [name for name, pd in spec.param_defs.items() if pd.required and not params.get(name)]
            if missing:
                flags.append("missing=" + ",".join(missing))
        if sid in selection:
            flags.append("selected")
        suffix = (", " + ", ".join(flags)) if flags else ""
        lines.append(f"- {sid}: tool={tool}, params={len(params)}{suffix}")
        if run is not None and run.output_files:
            lines.append(f"  output_files: {_format_output_files(run.output_files)}")
    return lines


def _render_param_lines(steps: Sequence[dict[str, Any]], tool_specs: Mapping[str, Any]) -> list[str]:
    shown_params: list[str] = []
    for step in steps:
        spec = tool_specs.get(step.get("tool"))
        view = param_record.effective_view(spec, step, resource_gate.GATE.total)
        mine = [(k, v) for k, v in view.items() if v["by"] != "default"]
        if not mine:
            continue
        cells = [
            f"{k}={_short(v['value'])} ({v['by']}{', asked ' + _short(v['asked']) if 'asked' in v else ''})"
            for k, v in mine[:MAX_PARAMS_SHOWN]
        ]
        if len(mine) > MAX_PARAMS_SHOWN:
            cells.append(f"… +{len(mine) - MAX_PARAMS_SHOWN} more")
        shown_params.append(f"- {step.get('step_id', '?')}: " + ", ".join(cells))
    return shown_params


def _render_valid_next(
    steps: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    step_runs: Mapping[str, StepRunState],
    panel: str,
) -> list[str]:
    if panel != "bottom-up":
        return []
    from topdown_agent.service.connection_rules import BU_CONNECTION_RULES, BU_TOOLS

    has_out = {e.get("from") for e in edges}
    nexts: list[str] = []
    for step in steps:
        sid = step.get("step_id")
        tool = step.get("tool")
        run = step_runs.get(sid) if isinstance(sid, str) else None
        if sid in has_out or tool not in BU_TOOLS or (run is not None and run.status == "COMPLETED"):
            continue
        allowed = sorted(BU_CONNECTION_RULES.get(tool, frozenset()))
        if allowed:
            nexts.append(f"- {sid} ({tool}): → {', '.join(allowed)}")
    return nexts


def render_canvas_summary(
    tab: dict[str, Any],
    *,
    panel: str = "bottom-up",
    selection: list[str] | None = None,
    note: str | None = None,
    step_runs: Mapping[str, StepRunState] | None = None,
) -> str:
    """Render one workflow tab (top-down or bottom-up) into a Markdown block. Empty -> ''."""
    from topdown_agent.service.specs import TOOL_SPECS

    steps = tab.get("steps") or []
    if not steps:
        return ""
    edges = tab.get("edges") or []
    sel_set = set(tab.get("selection") or [] if selection is None else selection)
    runs = step_runs or {}
    title = tab.get("title") or "untitled"
    origin = tab.get("origin") or "user"
    tab_id = tab.get("tab_id") or ""
    sel_str = ", ".join(sorted(sel_set)) if sel_set else "none"

    lines = [
        f'## Canvas: {panel} · tab "{title}" [tab_id={tab_id}] (origin={origin}, active)',
        f"{len(steps)} steps · {len(edges)} edges · selected: {sel_str}",
        *([f"Note: {note}"] if note else []),
        "",
        "### Nodes",
        *_render_node_lines(steps, sel_set, runs, TOOL_SPECS),
    ]
    if shown_params := _render_param_lines(steps, TOOL_SPECS):
        lines += ["", "### Parameters (not the tool default; value and source)"] + shown_params
    lines += ["", "### Edges"]
    lines += [f"- {e.get('from')} → {e.get('to')}" for e in edges] if edges else ["- (none)"]
    if nexts := _render_valid_next(steps, edges, runs, panel):
        lines += ["", "### Valid next (per connection rules)"] + nexts
    return "\n".join(lines)


def clean_window_hint(raw: Any) -> dict[str, Any] | None:
    """The window hint a user message carries (``{panel, tab_id, selection}``), or None for
    anything that is not one: the hint is a suggestion from the client, never trusted as shaped."""
    if not isinstance(raw, dict):
        return None
    tab_id = raw.get("tab_id")
    if not isinstance(tab_id, str) or not tab_id:
        return None
    panel = raw.get("panel")
    selection = raw.get("selection")
    return {
        "panel": panel if isinstance(panel, str) and panel else None,
        "tab_id": tab_id,
        "selection": [s for s in selection if isinstance(s, str)] if isinstance(selection, list) else None,
    }


def window_hint_from_messages(messages: list[Any]) -> dict[str, Any] | None:
    """The hint on the latest user message that carries one (``additional_kwargs["window_hint"]``).
    Turns the system injects (a run-finished notice, a goal continuation) carry none and are
    skipped, so they stay with the window that started the work; None for a client that never
    sends one (an old client, a script) or when there is no user message."""
    for msg in reversed(messages or []):
        if isinstance(msg, HumanMessage):
            hint = clean_window_hint((msg.additional_kwargs or {}).get("window_hint"))
            if hint is not None:
                return hint
    return None


def resolve_active_tab(
    snapshot: dict[str, Any] | None, hint: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """The tab the agent should act on and, when the window's own tab cannot be used, a note.

    The window that sent the message wins; with no hint, or one naming a tab that is closed or
    does not exist, it is the snapshot's shared active tab (the note says so in the second case)."""
    if not snapshot:
        return None, None
    tabs = snapshot.get("tabs") or []
    if not tabs:
        return None, None
    note = None
    hint = clean_window_hint(hint)
    if hint is not None:
        hit = next((t for t in tabs if t.get("tab_id") == hint["tab_id"]), None)
        if hit is not None:
            return hit, None
        note = (f"the tab your window named ({hint['tab_id']}) is not open (closed or gone); "
                "showing the workflow's shared active tab instead")
    active_id = snapshot.get("active_tab_id")
    return next((t for t in tabs if t.get("tab_id") == active_id), tabs[0]), note


def pick_active_tab(
    snapshot: dict[str, Any] | None, hint: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the tab to act on from a normalised v2 snapshot (or None): the window hint's tab,
    else the snapshot's active one."""
    return resolve_active_tab(snapshot, hint)[0]
