"""``/api/presets``: issue, list, enable and delete verified parameter presets and workflow templates.

Storage and the evidence gate live in ``runtime/presets``; this module only addresses them (thread
-> workspace, scope, id) and maps their errors to HTTP. A preset is issued by the user, and only
from run evidence the code can check: an AutoSearch run that passed the six joint conditions, or a
canvas tab whose steps all ran to COMPLETED. ``/api/templates`` shares :func:`issue_workflow_template`.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from topdown_agent.api.deps import get_job_store, get_sweep_manager, get_thread_store
from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.runtime.graph_doc import open_tabs
from topdown_agent.runtime.presets import evidence as pe
from topdown_agent.runtime.presets import store as ps

router = APIRouter(prefix="/api/presets", tags=["presets"])

_STATUS: dict[str, int] = {
    "PRESET_BAD_ID": 400, "PRESET_BAD_SCOPE": 400, "SCOPE_REQUIRED": 400, "NO_WORKSPACE": 400,
    "WORKSPACE_NOT_SELECTED": 400, "PRESET_NOT_FOUND": 404, "PRESET_EXISTS": 409,
    "EVIDENCE_NOT_ELIGIBLE": 422, "PRESET_INVALID": 422, "PRESET_SENSITIVE": 422, "PRESET_UNSAFE": 422,
}


def http_error(exc: pe.PresetError) -> HTTPException:
    """The structured HTTP form of a preset error."""
    return HTTPException(
        status_code=_STATUS.get(exc.code, 400),
        detail={"code": exc.code, "message": exc.message, "next_step": exc.next_step},
    )


def _not_selected() -> HTTPException:
    return http_error(pe.PresetError(
        "WORKSPACE_NOT_SELECTED", "The conversation does not exist or has no bound workspace.",
        "Pass a thread_id bound to a workspace, or use scope='global'.",
    ))


async def workspace_of(thread_id: str | None) -> str | None:
    """The workspace bound to ``thread_id``, None when there is none."""
    if not thread_id or not thread_id.strip():
        return None
    threads = get_thread_store()
    await threads.initialize()
    record = await threads.get_thread(thread_id)
    return getattr(record, "workspace_root", None) or None


async def workspace_for(scope: str | None, thread_id: str | None, *, required: bool = False) -> str | None:
    """The workspace root a request needs: workspace scope (or ``required``) fails closed without one."""
    if scope is not None and scope not in ps.VALID_SCOPES:
        raise http_error(pe.PresetError("PRESET_BAD_SCOPE", f"Invalid preset scope {scope!r}.",
                                        "Use 'workspace' or 'global'."))
    root = await workspace_of(thread_id)
    if root is None and (required or scope == "workspace"):
        raise _not_selected()
    return root


def pick_tab(doc: dict | None, tab_id: str | None, panel: str) -> dict | None:
    """The requested open tab of a graph document, else the panel's active (or first) one."""
    tabs = [t for t in open_tabs(doc) if t.get("panel") == panel]
    if tab_id:
        return next((t for t in tabs if t.get("tab_id") == tab_id), None)
    active = ((doc or {}).get("panel_active") or {}).get(panel)
    return next((t for t in tabs if t.get("tab_id") == active), None) or (tabs[0] if tabs else None)


@dataclass(frozen=True)
class TabIssue:
    """Which tab to issue as a workflow template, where, and under what text."""

    scope: str
    tab_id: str | None = None
    panel: str = "bottom-up"
    label: str | None = None
    description: str | None = None
    overwrite: bool = False


async def issue_workflow_template(thread_id: str, template_id: str, req: TabIssue) -> tuple[ps.PresetRecord, str]:
    """Issue one canvas tab as a ``workflow_template`` (with the tab id); refuses unless every step COMPLETED."""
    scope, panel = req.scope, req.panel
    try:
        clean_id = ps.check_id(template_id)
        root = await workspace_for(scope, thread_id, required=True)
        store = get_job_store()
        tab = pick_tab(await store.get_graph_doc(thread_id), req.tab_id, panel)
        if tab is None:
            raise HTTPException(404, f"thread '{thread_id}' has no {panel} tab {req.tab_id or '(active)'} to save")
        if not (tab.get("steps") or []):
            raise HTTPException(400, "the tab has no steps to save")
        nodes = await store.list_latest_nodes_by_tab(thread_id=thread_id, tab_id=tab["tab_id"], panel=panel)
        evidence = pe.extract_workflow_evidence(tab, nodes, thread_id=thread_id)
        title = (req.label or tab.get("title") or clean_id).strip()[:ps.LABEL_MAX_CHARS]
        text = (req.description or f"Workflow template {title}").strip()[:ps.DESCRIPTION_MAX_CHARS]
        spec = ps.PresetIssueInput(kind="workflow_template", preset_id=clean_id, scope=scope, label=title,
                                   description=text, evidence=evidence, tab=copy.deepcopy(tab),
                                   overwrite=req.overwrite)
        record = await asyncio.to_thread(ps.issue_preset, spec, workspace_root=root)
        return record, str(tab["tab_id"])
    except pe.PresetError as exc:
        raise http_error(exc) from exc


async def _issue_autosearch_preset(body: IssueBody, clean_id: str) -> ps.PresetRecord:
    root = await workspace_for(body.scope, body.thread_id, required=True)
    try:
        run_id = check_ident(body.run_id or "", "run_id")
    except PathBoundsError as exc:
        raise HTTPException(400, str(exc)) from exc
    sweeps = await get_sweep_manager()
    row = await sweeps._store.get_run(run_id)
    if row is None:
        raise HTTPException(404, f"AutoSearch run not found: {run_id}")
    results = await sweeps.get_results(run_id, workspace_root=root)
    evidence = pe.extract_autosearch_evidence(row, results, workspace_root=root)
    spec = ps.PresetIssueInput(kind="param_preset", preset_id=clean_id, scope=body.scope, label=body.label,
                               description=body.description, evidence=evidence,
                               tool_configs=copy.deepcopy((results or {}).get("adopted_config")),
                               overwrite=body.overwrite)
    return await asyncio.to_thread(ps.issue_preset, spec, workspace_root=root)


class IssueBody(BaseModel):
    """Issue a preset from run evidence the backend re-checks; the client claims nothing."""

    thread_id: str
    scope: str
    source: Literal["autosearch", "workflow_run"]
    id: str
    label: str
    description: str = ""
    run_id: str | None = None
    tab_id: str | None = None
    panel: str = "bottom-up"
    overwrite: bool = False


class EnabledBody(BaseModel):
    enabled: bool


@router.get("")
async def list_presets(
    thread_id: str | None = Query(None), scope: str | None = Query(None),
    kind: str | None = Query(None), tool: str | None = Query(None),
) -> dict[str, Any]:
    """Presets of both roots (workspace first), each with its dynamic ``stale`` verdict."""
    root = await workspace_for(scope, thread_id)
    try:
        records = await asyncio.to_thread(
            ps.list_presets, scope=scope, kind=kind, tool=tool, workspace_root=root)
    except pe.PresetError as exc:
        raise http_error(exc) from exc
    return {"presets": [r.to_dict() for r in records]}


@router.post("")
async def issue_preset(body: IssueBody) -> dict[str, Any]:
    """Issue a ``param_preset`` (AutoSearch run) or a ``workflow_template`` (canvas tab)."""
    try:
        clean_id = ps.check_id(body.id)
        if body.source == "autosearch":
            record = await _issue_autosearch_preset(body, clean_id)
        else:
            record, _ = await issue_workflow_template(body.thread_id, clean_id, TabIssue(
                body.scope, body.tab_id, body.panel, body.label, body.description, body.overwrite))
    except pe.PresetError as exc:
        raise http_error(exc) from exc
    return record.to_dict()


@router.patch("/{scope}/{preset_id}")
async def set_enabled(scope: str, preset_id: str, body: EnabledBody,
                             thread_id: str | None = Query(None)) -> dict[str, Any]:
    root = await workspace_for(scope, thread_id)
    try:
        record = await asyncio.to_thread(ps.set_enabled, scope, preset_id, body.enabled, workspace_root=root)
    except pe.PresetError as exc:
        raise http_error(exc) from exc
    return record.to_dict()


@router.delete("/{scope}/{preset_id}")
async def delete_preset(scope: str, preset_id: str, thread_id: str | None = Query(None)) -> dict[str, Any]:
    """Delete one preset of one scope; the same id in the other scope is untouched."""
    root = await workspace_for(scope, thread_id)
    try:
        await asyncio.to_thread(ps.delete_preset, scope, preset_id, workspace_root=root)
    except pe.PresetError as exc:
        raise http_error(exc) from exc
    return {"ok": True, "id": preset_id, "scope": scope}
