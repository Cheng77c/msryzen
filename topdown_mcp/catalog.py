"""Tools 1-4: what this deployment can do, read from the same places the API reads.

Each function here is the read half of an existing endpoint, called directly
instead of over HTTP:

===================================  ==========================================
`list_tools`                         ``GET /api/tools`` (`api/tools_meta.py:150`)
`describe_tool`                      ``GET /api/tools/{name}`` (`:160`)
`list_artifact_types`                ``GET /api/artifact-types`` (`:188`)
`list_workflow_templates`            ``find_tools(op="templates")``
===================================  ==========================================

**The locator is the default one.** ``/api/tools`` asks the running job
service where each binary actually is and falls back to
``registry.default_locator`` when there is no JobManager wired
(`api/tools_meta.py:64-69`) — a standalone MCP process is exactly that case,
so a deployment that relocates its binaries through ``tool_service.toml`` will
report ``available: false`` here for tools the API reports as available.
Recorded rather than papered over: guessing a location would make
"unavailable" mean two different things.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.runtime import templates_user
from topdown_agent.service import artifact_types, registry, tool_catalog
from topdown_agent.templates import load_all
from topdown_agent.templates.policy import TEMPLATE_DATA_REQUIREMENTS, unsupported_reason

from .workspace import Workspace


def _extensions(spec: Any) -> set[str]:
    exts = {e.lower() for e in spec.supported_input_extensions}
    for role in spec.input_roles:
        exts.update(e.lower() for e in role.extensions)
    for slot in getattr(spec, "inputs", ()):
        exts.update(e.lower() for e in getattr(slot, "extensions", ()))
    return exts


def list_tools(ws: Workspace, *, family: str = "", input_extension: str = "") -> dict[str, Any]:
    view = registry.view(ws.root)
    rows = tool_catalog.describe_view(view, registry.default_locator)
    fam = family.strip().lower()
    ext = input_extension.strip().lower()
    if ext and not ext.startswith("."):
        ext = "." + ext
    if fam:
        rows = [r for r in rows if fam in (f.lower() for f in r["family"])]
    if ext:
        specs = {**view.disabled, **view.tools}
        rows = [r for r in rows if ext in _extensions(specs[r["name"]])]
    return {
        "rev": registry.revision(view),
        "count": len(rows),
        "tools": rows,
        # A pack that failed to load is reported, never dropped: "malformed"
        # must not read as "absent" (`service/registry.py:60-61`).
        "invalid": [{"name": n, "reason": r} for n, r in sorted(view.invalid.items())],
    }


def describe_tool(ws: Workspace, name: str) -> dict[str, Any]:
    view = registry.view(ws.root)
    spec = view.tools.get(name) or view.disabled.get(name)
    if spec is None:
        raise LookupError(f"unknown tool {name!r}")
    detail = tool_catalog.detail(spec, registry.default_locator)
    return {**detail, "enabled": name in view.tools}


def list_artifact_types() -> dict[str, Any]:
    table = artifact_types.load()
    return {"types": [
        {"id": t.id, "parent": t.parent, "extensions": list(t.extensions),
         "description": t.description}
        for t in table.values()
    ]}


def list_workflow_templates(ws: Workspace, *, raw_type: str = "",
                            name_contains: str = "") -> dict[str, Any]:
    """The same index ``list_workflows`` reads, with the same unsupported filter.

    Loaded from ``templates_user.resolve_root`` so this process and the agent
    agree on which directory the templates live in.
    """
    root: Path = templates_user.resolve_root(ws.root)
    index, warnings = load_all(root)
    rt = raw_type.strip().lower()
    nc = name_contains.strip().lower()
    out: list[dict[str, Any]] = []
    for tpl in index.values():
        if unsupported_reason(tpl.id):
            continue
        if rt and not any(rt in r.lower() for r in (tpl.metadata.raw_types or ())):
            continue
        if nc and nc not in f"{tpl.id} {tpl.label} {tpl.description}".lower():
            continue
        out.append({
            "id": tpl.id,
            "label": tpl.label,
            "description": tpl.description,
            "origin": tpl.origin,
            "raw_types": list(tpl.metadata.raw_types or ()),
            **({"data_requirements": TEMPLATE_DATA_REQUIREMENTS[tpl.id]}
               if tpl.id in TEMPLATE_DATA_REQUIREMENTS else {}),
            "steps": [{"step_id": s.step_id, "tool": s.tool} for s in tpl.steps],
            "edges": [{"src": e.src, "dst": e.dst} for e in tpl.edges],
        })
    out.sort(key=lambda d: d["id"])
    return {"root": str(root), "count": len(out), "templates": out,
            "warnings": [str(w) for w in warnings]}
