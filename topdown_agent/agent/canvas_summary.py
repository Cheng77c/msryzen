"""C1' — render a bottom-up canvas tab into a compact LLM context block.

Injected每轮 into the agent prompt (volatile tail) so the agent always "sees"
the DAG the user is editing — without having to call a tool to read it. Format
is the §2.5 finalised one (AGENT-WORKBENCH-COPILOT.plan.md): Markdown skeleton +
node `key=value` + explicit edge list. Each node's parameters are listed only where they are
not the tool's default (value and source: user / agent / template / system); the full effective
view of a step is one ``edit_workflow`` ``set_params`` with ``{}`` away (keeps the per-turn
block small).
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage

from topdown_agent.runtime import param_record, resource_gate

MAX_PARAMS_SHOWN = 12


def _short(value: Any) -> str:
    text = str(value)
    return text if len(text) <= 40 else text[:37] + "..."


def render_canvas_summary(
    tab: dict[str, Any], *, panel: str = "bottom-up",
    selection: list[str] | None = None, note: str | None = None,
) -> str:
    """Render one canvas tab into the injected Markdown block. Empty → "".

    ``selection`` (the sending window's, from the message hint) replaces the shared
    ``tab.selection``; ``note`` is one line saying why another tab than the window's is shown."""
    from topdown_agent.service.connection_rules import BU_CONNECTION_RULES, BU_TOOLS
    from topdown_agent.service.specs import TOOL_SPECS

    steps = tab.get("steps") or []
    if not steps:
        return ""
    edges = tab.get("edges") or []
    selection = set(tab.get("selection") or [] if selection is None else selection)
    title = tab.get("title") or "untitled"
    origin = tab.get("origin") or "user"
    tab_id = tab.get("tab_id") or ""

    sel_str = ", ".join(sorted(selection)) if selection else "none"
    lines = [
        f'## Canvas: {panel} · tab "{title}" [tab_id={tab_id}] (origin={origin}, active)',
        f"{len(steps)} steps · {len(edges)} edges · selected: {sel_str}",
        *([f"Note: {note}"] if note else []),
        "",
        "### Nodes",
    ]
    for s in steps:
        sid = s.get("step_id", "?")
        tool = s.get("tool", "?")
        params = s.get("params") or {}
        spec = TOOL_SPECS.get(tool)
        flags: list[str] = []
        if spec is not None:
            missing = [
                name for name, pd in spec.param_defs.items()
                if pd.required and not params.get(name)
            ]
            if missing:
                flags.append("missing=" + ",".join(missing))
        if sid in selection:
            flags.append("selected")
        suffix = (", " + ", ".join(flags)) if flags else ""
        lines.append(f"- {sid}: tool={tool}, params={len(params)}{suffix}")

    shown_params = []
    for s in steps:
        spec = TOOL_SPECS.get(s.get("tool"))
        view = param_record.effective_view(spec, s, resource_gate.GATE.total)
        mine = [(k, v) for k, v in view.items() if v["by"] != "default"]
        if not mine:
            continue
        cells = [f"{k}={_short(v['value'])} ({v['by']}{', asked ' + _short(v['asked']) if 'asked' in v else ''})"
                 for k, v in mine[:MAX_PARAMS_SHOWN]]
        if len(mine) > MAX_PARAMS_SHOWN:
            cells.append(f"… +{len(mine) - MAX_PARAMS_SHOWN} more")
        shown_params.append(f"- {s.get('step_id', '?')}: " + ", ".join(cells))
    if shown_params:
        lines += ["", "### Parameters (not the tool default; value and source)"] + shown_params

    lines += ["", "### Edges"]
    if edges:
        lines += [f"- {e.get('from')} → {e.get('to')}" for e in edges]
    else:
        lines.append("- (none)")

    # Valid next: for nodes with no out-edge, list the downstream tools the
    # connection rules allow — gives the agent a planning hint without dumping
    # the whole rule table.
    has_out = {e.get("from") for e in edges}
    nexts: list[str] = []
    for s in steps:
        sid = s.get("step_id")
        tool = s.get("tool")
        if sid in has_out or tool not in BU_TOOLS:
            continue
        allowed = sorted(BU_CONNECTION_RULES.get(tool, frozenset()))
        if allowed:
            nexts.append(f"- {sid} ({tool}): → {', '.join(allowed)}")
    if nexts:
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
