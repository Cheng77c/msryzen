"""/api/templates — official pipeline templates plus the user's active workflow-template presets.

Official templates are read from ``<repo>/templates/official/``; user templates are presets
(``runtime/presets``, workspace and global roots). Every route that can reach a
user template takes ``thread_id`` (to find the workspace) and ``scope``; ``DELETE`` requires a scope.
Failures to load an official file surface as warnings so the rest of the index is still served — see
N4 in the templates spec.

Spec: docs/design/template-system-design.md §3, L11 §12.2.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from topdown_agent.api import presets as presets_api
from topdown_agent.api.deps import get_draft_manager, get_user_ops_log
from topdown_agent.runtime import templates_user
from topdown_agent.runtime.models import NodeLineageError
from topdown_agent.runtime.presets import evidence as pe
from topdown_agent.runtime.presets import store as ps
from topdown_agent.service import registry, tool_status
from topdown_agent.templates import MultiParentNotSupported, instantiate, load_all
from topdown_agent.templates.loader import template_from_preset
from topdown_agent.templates.models import Template, TemplateValidationError
from topdown_agent.templates.policy import (
    TEMPLATE_DATA_REQUIREMENTS,
    TEMPLATE_RUNTIME_HINTS,
    UNSUPPORTED_TEMPLATE_REASONS,
    unsupported_reason,
)

router = APIRouter(prefix="/api/templates", tags=["templates"])


def _resolve_root() -> Path:
    """The templates root — one resolution order, shared with the agent's side."""
    return templates_user.resolve_root(os.environ.get("STUDIO_WORKSPACE"))


async def _load_index() -> tuple[dict, tuple]:
    """Load the official template index fresh from disk, off the event loop (blocking file I/O)."""
    return await asyncio.to_thread(load_all, _resolve_root())


def _statuses() -> dict[str, tool_status.ToolStatus] | None:
    """Every tool once (not once per template step), asked of ToolService.locate.

    None when no ToolService is wired (a bare API process): the list is then
    served without availability fields, which claims nothing, rather than with
    a guess from `registry.default_locator`.
    """
    from topdown_agent.api.deps import get_job_manager
    try:
        service = get_job_manager()._service  # type: ignore[attr-defined]
    except RuntimeError:
        return None
    return tool_status.status_for_view(registry.view(None), service)


def _unavailable(t: Template, statuses: dict[str, tool_status.ToolStatus] | None) -> list[dict] | None:
    if statuses is None:
        return None
    tools = (s.tool for s in t.steps if getattr(s, "kind", "tool") != "verify")
    return tool_status.unavailable_among(tools, statuses)


def _provenance(rec: ps.PresetRecord) -> dict:
    ev = rec.evidence
    return {"thread_id": ev.thread_id, "run_id": ev.run_id, "source": ev.source, "verified_at": ev.verified_at}


def _lite(t: Template, provenance: dict | None = None,
          unavailable: list[dict] | None = None, scope: str | None = None) -> dict:
    return {
        "id": t.id,
        "label": t.label,
        "description": t.description,
        "origin": t.origin,
        "step_count": len(t.steps),
        "source": t.metadata.source,
        "raw_types": list(t.metadata.raw_types),
        # A user template is addressed by its scope and carries the run it was issued from.
        **({"scope": scope} if scope else {}),
        **({"provenance": provenance} if provenance else {}),
        # Viewable, not runnable (D20): a grey template still opens. `runnable` is what
        # submission will accept; an `unverified` tool only stops it when its program was never located.
        **({"unavailable_tools": unavailable, "runnable": tool_status.runnable(unavailable)}
           if unavailable is not None else {}),
        **TEMPLATE_RUNTIME_HINTS.get(t.id, {}),
        **({"data_requirements": TEMPLATE_DATA_REQUIREMENTS[t.id]}
           if t.id in TEMPLATE_DATA_REQUIREMENTS else {}),
    }


async def _active_user_templates(scope: str | None, root: str | None) -> list[tuple[ps.PresetRecord, Template]]:
    """The enabled, non-stale workflow-template presets with their Template views (workspace first)."""
    try:
        records = await asyncio.to_thread(
            ps.list_presets, scope=scope, kind="workflow_template", workspace_root=root, active_only=True)
    except pe.PresetError as exc:
        raise presets_api.http_error(exc) from exc
    out: list[tuple[ps.PresetRecord, Template]] = []
    for rec in records:
        try:
            out.append((rec, template_from_preset(rec.to_yaml_dict())))
        except TemplateValidationError:
            continue
    return out


@router.get("")
async def list_templates(thread_id: str | None = Query(None), scope: str | None = Query(None)) -> dict:
    """Every official template plus the active user templates of ``scope`` (both when omitted)."""
    root = await presets_api.workspace_for(scope, thread_id)
    index, warnings = await _load_index()
    user = await _active_user_templates(scope, root)
    statuses = await asyncio.to_thread(_statuses)
    rows = [_lite(t, None, _unavailable(t, statuses)) for t in index.values()
            if t.id not in UNSUPPORTED_TEMPLATE_REASONS]
    rows += [_lite(t, _provenance(rec), _unavailable(t, statuses), rec.scope) for rec, t in user]
    return {
        "templates": rows,
        "warnings": [{"file": w.file, "message": w.message} for w in warnings],
    }


async def _resolve(
    template_id: str, scope: str | None, thread_id: str | None,
) -> tuple[Template, ps.PresetRecord | None] | None:
    """An official template (scope omitted), else the active user template of ``scope`` or workspace then global."""
    root = await presets_api.workspace_for(scope, thread_id)
    if scope is None:
        index, _ = await _load_index()
        if template_id in index:
            return index[template_id], None
    for sc in ((scope,) if scope else ("workspace", "global")):
        rec = await asyncio.to_thread(ps.read_active_template, template_id, sc, root, None)
        if rec is not None:
            try:
                return template_from_preset(rec.to_yaml_dict()), rec
            except TemplateValidationError:
                return None
    return None


class InstantiateBody(BaseModel):
    parent_node_id: str
    thread_id: str = ""
    scope: str | None = None


@router.post("/{template_id}/instantiate")
async def instantiate_template(template_id: str, body: InstantiateBody) -> dict:
    """Create a DRAFT NodeFact chain from a template.

    Returns ``{nodes: [{step_id, node_id, tool}, ...]}`` in topological
    order — the frontend then runs deriveInputs over each pair to wire
    input_specs before letting the user submit.
    """
    if body.scope is None and (reason := unsupported_reason(template_id)):
        raise HTTPException(
            status_code=409,
            detail=f"template '{template_id}' is unavailable: {reason}",
        )
    found = await _resolve(template_id, body.scope, body.thread_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"template '{template_id}' not found")
    t = found[0]
    unavailable = _unavailable(t, await asyncio.to_thread(_statuses))
    if unavailable is not None and not tool_status.runnable(unavailable):
        stopped = [u for u in unavailable if u["blocks_submit"]]
        raise HTTPException(
            status_code=409,
            detail=(f"template '{template_id}' cannot run here: "
                    + "; ".join(f"{u['tool']} ({u['state']}): {u['reason']}" for u in stopped)),
        )
    try:
        created = await instantiate(
            t,
            parent_node_id=body.parent_node_id,
            draft_manager=get_draft_manager(),
            thread_id=body.thread_id,
        )
    except MultiParentNotSupported as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    except NodeLineageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await get_user_ops_log().record(
        body.thread_id or None,
        "template_instantiate",
        body.parent_node_id,
        {"template_id": template_id, "node_count": len(created)},
    )
    return {
        "template_id": template_id,
        "nodes": [
            {"step_id": s.step_id, "node_id": s.node.node_id, "tool": s.node.tool}
            for s in created
        ],
    }


@router.get("/{template_id}")
async def get_template(template_id: str, thread_id: str | None = Query(None),
                       scope: str | None = Query(None)) -> dict:
    """Return the full template (steps + edges) for a single id."""
    found = await _resolve(template_id, scope, thread_id)
    if found is None:
        raise HTTPException(status_code=404, detail=f"template '{template_id}' not found")
    t, rec = found
    return {
        "id": t.id,
        "label": t.label,
        "description": t.description,
        "origin": t.origin,
        **({"scope": rec.scope, "provenance": _provenance(rec)} if rec else {}),
        "schema_version": t.schema_version,
        "metadata": {
            "author": t.metadata.author,
            "source": t.metadata.source,
            "created_at": t.metadata.created_at,
            "raw_types": list(t.metadata.raw_types),
        },
        **({"data_requirements": TEMPLATE_DATA_REQUIREMENTS[t.id]}
           if t.id in TEMPLATE_DATA_REQUIREMENTS else {}),
        "steps": [
            {
                "step_id": s.step_id, "tool": s.tool, "params": dict(s.params),
                # Surface the execution semantics the canvas can't infer from
                # edges alone: which artifact fills which input role, and
                # whether the step fans out over an upstream step's outputs.
                **({"inputs": {b.name: b.as_dict() for b in s.inputs}}
                   if s.inputs else {}),
                **({"map_over": s.map_over} if s.map_over else {}),
                **__import__("topdown_agent.runtime.verify_step", fromlist=["step_yaml_extras"]).step_yaml_extras(s),
            }
            for s in t.steps
        ],
        "edges": [{"from": e.src, "to": e.dst} for e in t.edges],
    }


class SaveFromTabBody(BaseModel):
    """Issue one canvas tab as a user workflow template (the workbench's save-as-template)."""

    thread_id: str
    scope: str = "workspace"
    tab_id: str | None = None
    panel: str = "bottom-up"
    label: str | None = None
    description: str | None = None
    overwrite: bool = False


@router.post("/{template_id}")
async def save_template_from_tab(template_id: str, body: SaveFromTabBody) -> dict:
    """Issue one canvas tab as ``<scope>/<template_id>``: data inputs become slots, and the run behind
    the tab becomes its evidence. A tab whose steps did not all COMPLETE is refused with 422."""
    record, tab_id = await presets_api.issue_workflow_template(body.thread_id, template_id, presets_api.TabIssue(
        body.scope, body.tab_id, body.panel, body.label, body.description, body.overwrite))
    await get_user_ops_log().record(
        body.thread_id or None, "template_save", tab_id,
        {"template_id": record.id, "scope": record.scope, "run_id": record.evidence.run_id},
    )
    return {"ok": True, **record.to_dict()}


@router.delete("/{template_id}")
async def delete_user_template(template_id: str, thread_id: str | None = Query(None),
                               scope: str | None = Query(None)) -> dict:
    """Remove a user template of one explicit scope; the shipped ones are not deletable."""
    if not scope:
        raise presets_api.http_error(pe.PresetError(
            "SCOPE_REQUIRED", "A scope ('workspace' or 'global') is required to delete a template.",
            "Pass scope=workspace or scope=global."))
    root = await presets_api.workspace_for(scope, thread_id)
    try:
        rec = await asyncio.to_thread(ps.read_preset, template_id, scope=scope, workspace_root=root)
        if rec.kind == "workflow_template":
            await asyncio.to_thread(ps.delete_preset, scope, template_id, workspace_root=root)
            return {"ok": True, "id": template_id, "scope": scope}
    except pe.PresetError as exc:
        if exc.code != "PRESET_NOT_FOUND":
            raise presets_api.http_error(exc) from exc
    index, _ = await _load_index()
    if template_id in index:
        raise HTTPException(
            status_code=409,
            detail=f"template '{template_id}' ships with the product and cannot be deleted",
        )
    raise HTTPException(status_code=404, detail=f"template '{template_id}' not found")
