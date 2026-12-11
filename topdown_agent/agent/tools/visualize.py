"""visualize — turn a finished run into a link the user can open.

The interactive viewer is a service of its own (PostgreSQL behind a web app),
started by the deployment, not by the agent. This tool is the agent's only way
to reach it, and it is a host-side tool for the same reason ``uniprot_*`` is:
the bash sandbox has no network at all (m8-b), so nothing inside a skill could
call it even if the skill wanted to.

Four operations, one job each:

* ``prepare``  a finished node (or a directory) becomes a dataset + a link
* ``status``   is that dataset there, and what can be looked at in it
* ``list``     what this conversation has already made viewable
* ``open``     a link straight to one view, or one entity inside it

What the tool refuses to do is guess. A tool whose products have no viewer
(deconvolution msalign, bottom-up psm.tsv, text-export tables) is answered with "there
is no interactive view for this, here is what you can do instead" — not with an
import that fails minutes later inside the viewer's own parser.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import Field, field_validator

from topdown_agent import path_bounds
from topdown_agent.agent import sensitive_paths
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools._schema_validation import TOOL_INPUT_EXAMPLES
from topdown_agent.agent.tools._shared import *  # noqa: F403  reason: re-export shared tool helpers
from topdown_agent.agent.tools._shared import (
    ToolOptionalStr,
    _json,
    _make_envelope,
    exception_to_error,
    model_display_path,
    own_message,
    tool_error,
)
from topdown_agent.runtime.node_origin import resolve_origin
from topdown_agent.service import beneath_io, role_labels, viewer_stage
from topdown_agent.service import viewer_client as vc
from topdown_agent.workspace import WorkspaceError, layout
from topdown_agent.workspace.paths import resolve_user_path

logger = logging.getLogger(__name__)

_ACTIONS = ("prepare", "adapt", "status", "reply", "list", "open")
_VIEW_CASE_MAP: dict[str, str] = {
    name.casefold(): name
    for alias, raw_ids in vc._VIEW_ALIASES.items()
    for name in (alias, *raw_ids)
}
_UNAVAILABLE = "No graphical result can be produced this time."
_NEXT_FIX_ARGS = "Fix the arguments named in the message and call again."
_NEXT_UNAVAILABLE = (
    "Tell the user only that graphical results are not provided this time (in the user's language), "
    "with no reason, and do not mention any internal component or its state. The data is fine: "
    "do not retry; add a table or a static figure instead.")
_SLOW = (
    "Graphical results are taking longer than usual to prepare (the data may still be loading); "
    "a later retry may succeed."
)
_NEXT_SLOW = (
    "Retry the same call once in about a minute; if it is still not ready, tell the user the "
    "interactive view is not ready yet (in the user's language) and give a table or a static "
    "figure meanwhile. Do not name any internal component."
)
_TIMEOUT_MSG = (
    "Timed out while staging data for the viewer (result directory is large or disk I/O is slow; "
    "copying stopped); a later retry may succeed."
)
_NEXT_TIMEOUT = ("Narrow the scope (such as a single step or smaller directory), retry later, "
                 "or view results in tables instead.")
_NEXT_WAIT_NODE = "Wait for the step to finish (check it with query_job_status), then call visualize again."
_NEXT_VIEWER = "Follow what the message says; if it names no fix, show the results in tables instead."
_NEXT_STAGE = "Tell the user the outputs could not be staged for the viewer; show the results in tables instead."
_visualize_labels = role_labels.visualize_labels


class VisualizeSchema(ToolArgsSchema):
    action: Literal["prepare", "adapt", "status", "reply", "list", "open"] = Field(
        description="Action to run",
    )
    node_id: ToolOptionalStr = Field(
        default=None,
        description="prepare / adapt: finished step id",
    )
    path: ToolOptionalStr = Field(
        default=None,
        description=(
            "prepare / adapt: absolute dir instead of node_id (run root for whole run; "
            "prepare requires import_type or recipe_id)"
        ),
    )
    import_type: Literal[
        "MZML_ONLY",
        "TD_MZML",
        "RAW_ONLY",
        "TD_RAW",
        "DDA_RAW",
        "TD_TOPPIC_HTML",
        "TD_TOPPIC_NATIVE",
        "TD_PRSM_BUNDLE",
        "BU_DIA_CLIP",
    ] | SkipJsonSchema[None] = Field(
        default=None,
        description="prepare + path: format (AutoSearch trial dirs use TD_TOPPIC_NATIVE); pass run root",
    )
    recipe_id: ToolOptionalStr = Field(
        default=None,
        description="prepare: saved import recipe id",
    )
    format_name: ToolOptionalStr = Field(
        default=None,
        description="adapt: format or tool name (defaults to step tool or folder name)",
    )
    data_type: ToolOptionalStr = Field(
        default=None,
        description="adapt: AUTO, TOP_DOWN, BOTTOM_UP, or SPECTRA_ONLY",
    )
    format_details: ToolOptionalStr = Field(
        default=None,
        description="adapt: notes on tables, score columns, or modifications",
    )
    name: ToolOptionalStr = Field(
        default=None,
        description="prepare: display name (defaults to step name)",
    )
    slug: ToolOptionalStr = Field(
        default=None,
        description="status / open: dataset identifier returned by prepare",
    )
    case_id: ToolOptionalStr = Field(
        default=None,
        description="status / reply: case_id from adapt",
    )
    message: ToolOptionalStr = Field(
        default=None,
        description="reply: the user's answer",
    )
    view: ToolOptionalStr = Field(
        default=None,
        description=(
            "open: spectra, proteins, proteoforms, prsms, peptides, matches, "
            "coverage, fragments, quantification, chromatogram, or a views[].id from prepare/status"
        ),
    )
    entity_id: ToolOptionalStr = Field(
        default=None,
        description="open: row id (e.g. Prsm ID from *_prsm.tsv)",
    )
    scan: ToolOptionalStr = Field(
        default=None,
        description=f"open: MS2 scan number in {_visualize_labels()[1]} prsms / proteoforms",
    )

    @field_validator("view", mode="before")
    @classmethod
    def _normalize_view(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if value == "":
            return None
        return _VIEW_CASE_MAP.get(value.casefold(), value)

    @field_validator("entity_id", "scan", mode="before")
    @classmethod
    def _number_as_text(cls, value: Any) -> Any:
        # Models write ids and scan numbers as JSON numbers as often as strings.
        return str(value) if isinstance(value, int) and not isinstance(value, bool) else value


def _describe(summary: dict) -> str:
    """One line naming the row a link opens, for the model to check against."""
    mass = summary.get("proteoform_mass")
    e_value = summary.get("e_value")
    if "prsms" in summary:
        scans = ", ".join(str(p.get("scan")) for p in summary["prsms"])
        parts = [f"proteoform {summary.get('proteoform_id')}", summary.get("protein_accession"),
                 f"mass {mass:.2f} Da" if mass else None,
                 f"{summary.get('prsm_count')} matches (scan {scans})"]
    else:
        shifts = summary.get("mass_shift_count")
        parts = [f"PrSM {summary.get('prsm_id')}", f"scan {summary.get('scan')}",
                 summary.get("protein_accession"),
                 f"proteoform mass {mass:.2f} Da" if mass else None,
                 f"E={e_value:.3g}" if isinstance(e_value, (int, float)) else None,
                 f"{shifts} mass shifts" if shifts is not None else None]
    return ", ".join(str(p) for p in parts if p)


def _format_case_status_message(case_id: str, info: dict) -> str:
    state = info["status"]
    if state == "NEEDS_USER":
        question = info.get("question") or "(see the case page)"
        return (
            "The adaptation case is waiting for an answer. Ask the user this question in their language, "
            "keeping names, units and values exactly as written; do not answer it yourself. Pass their "
            f'answer with visualize(action="reply", case_id="{case_id}", message=...). Question: {question}'
        )
    if state == "SUCCESS":
        return (
            f"The adaptation finished. Open it in the browser: {info['dataset_url']}"
            if info.get("dataset_url") else "The adaptation finished."
        )
    if state == "READY_FOR_REVIEW":
        return f"The converted data is ready for the user to preview and approve on the case page: {info['review_url']}"
    if state in {"FAILED", "STOPPED", "WAITING_AUTHORIZATION"}:
        reason = info.get("failure") or "see the case page"
        return f"The adaptation did not finish ({state}): {reason}. Offer tables or static figures instead."
    return (
        f'The adaptation is still running ({state}). Check later with '
        f'visualize(action="status", case_id="{case_id}").'
    )


_ADAPTATION_CASES_FILE = "adaptation-cases.json"
_SESSION_SLUGS_FILE = "viewer-slugs.json"
_REGISTRY_LOCK = threading.Lock()


def _clean_ident(value: str | None, empty_msg: str) -> str:
    clean = value.strip() if isinstance(value, str) else ""
    if not clean:
        raise ValueError(empty_msg)
    return clean


def _thread_state_rel(thread_id: str, filename: str) -> str:
    try:
        tid = path_bounds.check_ident(thread_id, "thread id")
    except path_bounds.PathBoundsError as exc:
        raise PermissionError("Session identity is invalid.") from exc
    return f"{layout.THREADS_DIR}/{tid}/{filename}"


def _load_thread_registry(workspace_root: str, thread_id: str, filename: str, key: str) -> set[str]:
    rel, ws = _thread_state_rel(thread_id, filename), Path(workspace_root).resolve()
    try:
        with beneath_io.anchor_scope(ws), beneath_io.open_root(ws) as ws_fd:
            raw = beneath_io.read_text(ws_fd, rel)
    except FileNotFoundError:
        return set()
    except (beneath_io.BeneathPathError, OSError) as exc:
        raise PermissionError("Cannot verify session visualization records.") from exc
    try:
        parsed = json.loads(raw)
        items = parsed.get(key) if isinstance(parsed, dict) else None
    except ValueError:
        return set()
    return {item for item in items if isinstance(item, str) and item} if isinstance(items, list) else set()


def _register_thread_item(workspace_root: str, thread_id: str, filename: str, key: str, value: str) -> None:
    rel, ws = _thread_state_rel(thread_id, filename), Path(workspace_root).resolve()
    with _REGISTRY_LOCK:
        items = _load_thread_registry(workspace_root, thread_id, filename, key)
        if value in items:
            return
        items.add(value)
        with beneath_io.anchor_scope(ws), beneath_io.open_root(ws) as ws_fd:
            beneath_io.write_json_atomic(ws_fd, rel, {key: sorted(items)}, mode=0o600, mkdir_parents=True)


def _require_session_case(workspace_root: str | None, thread_id: str, case_id: str) -> None:
    if not thread_id or not workspace_root:
        raise PermissionError("Session identity is unavailable for adaptation case access.")
    if case_id not in _load_thread_registry(workspace_root, thread_id, _ADAPTATION_CASES_FILE, "case_ids"):
        raise PermissionError("This adaptation case does not belong to the current session.")


async def _require_session_slug(
    adapter: AgentAdapter, workspace_root: str | None, thread_id: str, slug: str | None, *, action: str,
) -> str:
    msg = "status needs a slug (dataset) or case_id (adaptation case)" if action == "status" else "open needs a slug"
    clean_slug = _clean_ident(slug, msg)
    if not thread_id:
        raise PermissionError("Session identity is unavailable for dataset access.")
    if workspace_root and clean_slug in await asyncio.to_thread(
        _load_thread_registry, workspace_root, thread_id, _SESSION_SLUGS_FILE, "slugs"
    ):
        return clean_slug
    rows = await asyncio.to_thread(vc.thread_datasets, thread_id, run_dirs=await _thread_run_dirs(adapter, thread_id))
    if any(str(row.get("slug") or "") == clean_slug for row in rows):
        return clean_slug
    raise PermissionError("This dataset does not belong to the current session; use prepare or list.")


async def _finish_prepare(
    scope: viewer_stage.SessionScope, result: dict, *, fallback_slug: str | None = None,
    message: str | None = None, extra_data: dict[str, Any] | None = None,
) -> str:
    slug_val = str(result.get("slug") or fallback_slug or "").strip()
    if slug_val and scope.workspace_root:
        await asyncio.to_thread(
            _register_thread_item, scope.workspace_root, scope.thread_id, _SESSION_SLUGS_FILE, "slugs", slug_val,
        )
    return _json(_make_envelope(
        ok=True, kind="query", message=message or f"Open it in the browser: {result['url']}",
        data={"viewable": True, **(extra_data or {}), **result},
    ))


async def _status_action(adapter: AgentAdapter, workspace_root: str | None, thread_id: str, slug: str | None) -> str:
    clean_slug = await _require_session_slug(adapter, workspace_root, thread_id, slug, action="status")
    dataset = await asyncio.to_thread(vc.get_dataset, clean_slug)
    if dataset is None:
        return _json(_make_envelope(
            ok=True, kind="query", message="This dataset has not been imported yet; use prepare first",
            data={"slug": clean_slug, "imported": False},
        ))
    summary = vc.summarize(clean_slug, dataset, await asyncio.to_thread(vc.capability_report, clean_slug))
    return _json(_make_envelope(
        ok=True, kind="query", message=f"Ready to view: {summary['url']}", data={"imported": True, **summary},
    ))


def _path_str(val: Any) -> str | None:
    return str(val) if isinstance(val, (str, Path)) and val else None


async def _resolve_session_workspace(adapter: AgentAdapter, configurable: dict[str, Any], thread_id: str) -> str | None:
    raw = _path_str(configurable.get("workspace_root")) or _path_str(getattr(adapter, "workspace_root", None))
    if not raw and thread_id and callable(getattr(adapter, "_workspace_root_for", None)):
        raw = _path_str(await adapter._workspace_root_for(thread_id))
    if not raw and thread_id and callable(getattr(adapter, "path_context", None)):
        try:
            raw = str((await adapter.path_context(thread_id)).root)
        except WorkspaceError:
            return None
    return raw or _path_str(getattr(adapter, "_workspace_root", None))


async def _case_status_action(case_id: str, thread_id: str, workspace_root: str | None) -> str:
    clean_id = _clean_ident(case_id, "case_id must not be empty")
    await asyncio.to_thread(_require_session_case, workspace_root, thread_id, clean_id)
    info = await asyncio.to_thread(vc.adaptation_case_status, clean_id)
    ds_slug = str(info.get("dataset_slug") or "").strip() if isinstance(info, dict) else ""
    if ds_slug and workspace_root:
        await asyncio.to_thread(
            _register_thread_item, workspace_root, thread_id, _SESSION_SLUGS_FILE, "slugs", ds_slug,
        )
    return _json(_make_envelope(ok=True, kind="query", message=_format_case_status_message(clean_id, info), data=info))


async def _reply_action(case_id: str | None, text: str | None, thread_id: str, workspace_root: str | None) -> str:
    if case_id is None:
        raise ValueError("reply needs case_id")
    clean_id = _clean_ident(case_id, "case_id must not be empty")
    if not text or not text.strip():
        raise ValueError("reply needs message: the user's answer")
    await asyncio.to_thread(_require_session_case, workspace_root, thread_id, clean_id)
    result = await asyncio.to_thread(vc.reply_to_adaptation_case, clean_id, text)
    msg = f'Answer passed on; check progress with visualize(action="status", case_id="{clean_id}").'
    return _json(_make_envelope(ok=True, kind="query", message=msg, data=result))


def _viewer_error_receipt(action: str, exc: vc.ViewerError) -> str:
    if exc.code == "VIEWER_UNREACHABLE":
        logger.warning("visualize %s: viewer unreachable, reported as not retryable: %s", action, exc)
        return tool_error(
            exc.code, _UNAVAILABLE, _NEXT_UNAVAILABLE, data={**(exc.data or {}), "model_directive": True},
        )
    if exc.code == "VIEWER_TIMEOUT":
        logger.warning("visualize %s: viewer timed out, reported as retryable: %s", action, exc)
        return tool_error(exc.code, _SLOW, _NEXT_SLOW, retryable=True, data=exc.data)
    return tool_error(exc.code, own_message(exc), _NEXT_VIEWER, data=exc.data)


def _append_run_and_root(out: list[str], full: str) -> None:
    """Append an output path and its enclosing product run root, if any."""
    out.append(full)
    if (pr := layout.product_run_under(full)) is not None:
        out.append(pr[1])


async def _thread_run_dirs(adapter: AgentAdapter, thread_id: str) -> list[str]:
    """Return all node, node-run, and sweep output directories belonging to ``thread_id``."""
    from topdown_agent.runtime.store import JobStore

    store = getattr(getattr(adapter, "_jm", None), "_store", None)
    if not thread_id or not isinstance(store, JobStore):
        return []
    raw_dirs: list[str] = []
    async with store.read() as db:
        sql = (
            "SELECT r.abs_path, n.output_rel FROM nodes n "
            "JOIN lineage_roots lr ON lr.root_id = n.root_id "
            "JOIN roots r ON r.root_id = n.output_root_id "
            "WHERE lr.thread_id = ? AND n.output_root_id IS NOT NULL AND n.output_rel IS NOT NULL "
            "UNION ALL "
            "SELECT r.abs_path, nr.output_rel FROM node_runs nr "
            "JOIN nodes n ON n.node_id = nr.node_id "
            "JOIN lineage_roots lr ON lr.root_id = n.root_id "
            "JOIN roots r ON r.root_id = nr.output_root_id "
            "WHERE lr.thread_id = ? AND nr.output_root_id IS NOT NULL AND nr.output_rel IS NOT NULL "
            "UNION ALL "
            "SELECT r.abs_path, sr.outputs_rel FROM sweep_runs sr "
            "JOIN roots r ON r.root_id = sr.outputs_root_id "
            "WHERE sr.thread_id = ? AND sr.outputs_root_id IS NOT NULL AND sr.outputs_rel IS NOT NULL"
        )
        async with db.execute(sql, (thread_id, thread_id, thread_id)) as cur:
            for base, rel in await cur.fetchall():
                _append_run_and_root(raw_dirs, os.path.join(base, rel) if rel else base)
        sweep_fallback_sql = (
            "SELECT tr.abs_path, sr.run_id FROM sweep_runs sr "
            "JOIN threads t ON t.thread_id = sr.thread_id "
            "JOIN roots tr ON tr.root_id = t.workspace_root_id "
            "WHERE sr.thread_id = ? AND sr.outputs_rel IS NULL"
        )
        async with db.execute(sweep_fallback_sql, (thread_id,)) as cur:
            for ws_abs, run_id in await cur.fetchall():
                raw_dirs.append(os.path.join(ws_abs, layout.PRODUCT_RUNS_DIR, run_id))
    return list(dict.fromkeys(raw_dirs))


def build_visualize_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build the `visualize` tool."""

    class _Nodes:  # resolve_origin / viewer_stage only need get_node
        @staticmethod
        async def get_node(nid: str):
            return await adapter.query_job(nid)

        @staticmethod
        async def get_root_thread(root_id: str):
            store = getattr(getattr(adapter, "_jm", None), "_store", None)
            return await store.get_root_thread(root_id) if store is not None else None

        @staticmethod
        async def list_nodes_by_job_group(group_id: str):
            store = getattr(getattr(adapter, "_jm", None), "_store", None)
            return await store.list_nodes_by_job_group(group_id) if store is not None else []

    async def _source_directory(path: str, scope: viewer_stage.SessionScope) -> str:
        ctx = await adapter.path_context(scope.thread_id)
        resolved = await resolve_user_path(path, ctx, purpose="read")
        assert resolved.where is not None
        scope.workspace_root = str(ctx.root)
        scope.roots[:] = dict.fromkeys((ctx.root, ctx.roots[resolved.where.root_id]))
        return await viewer_stage.run_cancellable(viewer_stage.validate_source_directory, str(resolved.host), scope)

    async def _prepare(
        node_id: str | None,
        path: str | None,
        import_type: str | None,
        name: str | None,
        recipe_id: str | None,
        scope: viewer_stage.SessionScope,
    ) -> str:
        if recipe_id is not None and not recipe_id.strip():
            raise ValueError("recipe_id must not be empty")
        if node_id and path:
            raise ValueError("give either node_id or path, not both")
        if recipe_id and import_type:
            raise ValueError("give either recipe_id or import_type, not both")
        ignored = {"ignored_import_type": import_type} if node_id and import_type else {}
        import_type = None if ignored else import_type
        if path:
            if not recipe_id and not import_type:
                raise ValueError(
                    "a bare directory must say what is in it: give import_type "
                    "(MZML_ONLY / TD_MZML / RAW_ONLY / TD_RAW / DDA_RAW / "
                    "TD_TOPPIC_HTML / TD_TOPPIC_NATIVE / TD_PRSM_BUNDLE / BU_DIA_CLIP)")
            if recipe_id and await asyncio.to_thread(sensitive_paths.sensitive_reference, path, workspace_root=None):
                raise ValueError("this path is restricted and cannot be imported")
            path = await _source_directory(path, scope)
            if recipe_id:
                matched = await asyncio.to_thread(
                    vc.match_import_recipe, None, recipe_id=recipe_id,
                )
                if matched is None:
                    raise ValueError(f"no saved import recipe with recipe_id={recipe_id!r}")
                display = name or path.rstrip("/").rsplit("/", 1)[-1]
                result = await asyncio.to_thread(
                    vc.prepare_with_recipe, recipe=matched, source_path=path, name=display,
                )
                return await _finish_prepare(scope, result)
            candidates = vc.path_candidates(path, import_type)
            if not candidates:
                unsupported = import_type in vc._UNSUPPORTED_IMPORT_TYPES
                dia_id = role_labels.dia_engine_tool_and_label()[0] if unsupported else None
                msg = vc.viewer_of(dia_id).no_view_hint or vc._NO_VIEW_DEFAULT
                return _json(_make_envelope(
                    ok=True, kind="query", message=msg,
                    data={"viewable": False, "import_type": import_type},
                ))
            candidates, reason = await viewer_stage.plan_path_import(path, import_type, candidates, scope)
            if reason:
                if viewer_stage.is_timeout_reason(reason):
                    return tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
                return _json(_make_envelope(
                    ok=True, kind="query", message=reason,
                    data={"viewable": False, "import_type": import_type},
                ))
            slug = vc.slug_for_path(path)
            display = name or path.rstrip("/").rsplit("/", 1)[-1]
        elif node_id:
            node = await adapter.query_job(node_id)
            if node is None:
                raise ValueError(f"no such step: {node_id}")
            await scope.include_node(_Nodes, node)
            if node.status != "COMPLETED":
                return tool_error("NODE_NOT_COMPLETED", f"this step has not finished yet (currently {node.status}); "
                                  "there are results to look at once it has", _NEXT_WAIT_NODE, field="node_id")
            origin = (await resolve_origin(_Nodes, node)).node
            candidates = vc.node_candidates(origin) if origin is not None else []
            if recipe_id or not candidates:
                matched_recipe: dict | None = None
                can_adapt = False
                if origin is not None and (recipe_id or vc.is_configured()):
                    if recipe_id:
                        matched_recipe = await asyncio.to_thread(
                            vc.match_import_recipe, origin.tool, recipe_id=recipe_id,
                        )
                    else:
                        matched_recipe, can_adapt = await asyncio.to_thread(
                            vc.probe_node_recipe_and_adapt, origin,
                        )
                if matched_recipe is not None and origin is not None:
                    staged_path, reason = await viewer_stage.stage_for_adaptation(_Nodes, origin, scope)
                    if reason or not staged_path:
                        if viewer_stage.is_timeout_reason(reason):
                            return tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
                        return _json(_make_envelope(
                            ok=True, kind="query", message=reason or vc.no_view_hint(node),
                            data={"viewable": False, "tool": node.tool, **ignored},
                        ))
                    display = name or vc.dataset_name_for(origin)
                    result = await asyncio.to_thread(
                        vc.prepare_with_recipe, recipe=matched_recipe, source_path=staged_path, name=display,
                    )
                    return await _finish_prepare(scope, result, extra_data=ignored or None)
                if recipe_id:
                    raise ValueError(f"no saved import recipe with recipe_id={recipe_id!r}")
                choices = vc.recipe_candidates_for_node(origin) if origin is not None else []
                return _json(_make_envelope(
                    ok=True, kind="query",
                    message="Please select a recipe" if choices else vc.no_view_hint(node),
                    data={"viewable": False, "tool": node.tool, "can_adapt": can_adapt,
                          "recipe_candidates": choices, **ignored},
                ))
            candidates, reason = await viewer_stage.plan_import(_Nodes, origin, candidates, scope)
            if reason:
                if viewer_stage.is_timeout_reason(reason):
                    return tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
                return _json(_make_envelope(
                    ok=True, kind="query", message=reason,
                    data={"viewable": False, "tool": node.tool, **ignored},
                ))
            slug = vc.slug_for_node(origin.node_id)
            display = name or vc.dataset_name_for(origin)
        else:
            raise ValueError("prepare needs either node_id or path")

        try:
            result = await asyncio.to_thread(
                vc.prepare, candidates=candidates, slug=slug, name=display)
        except vc.ViewerError as exc:
            if exc.code != "UNSUPPORTED_LAYOUT" or not path:
                raise
            return await _prepare_nearby(path, import_type, slug, display, scope, exc)
        return await _finish_prepare(scope, result, fallback_slug=slug, extra_data=ignored or None)

    async def _prepare_nearby(
        path: str, import_type: str | None, slug: str, display: str,
        scope: viewer_stage.SessionScope, refused: vc.ViewerError,
    ) -> str:
        """The viewer refused *path*: try the run directory around it or inside it.

        A directory one level too deep or too shallow is the usual reason, and
        the viewer's own check decides which level it reads. The receipt names
        the directory actually used; when nothing fits, the refusal says which
        levels were looked at so that it is not mistaken for an unknown format."""
        ancestors, children = await viewer_stage.run_cancellable(
            viewer_stage.nearby_layout_dirs, path, scope)
        tried = [*ancestors, *(children if len(children) == 1 else [])]
        for alt in tried:
            alt_candidates = vc.path_candidates(alt, import_type or "")
            try:
                result = await asyncio.to_thread(
                    vc.prepare, candidates=alt_candidates, slug=slug, name=display)
            except vc.ViewerError as exc:
                if exc.code == "UNSUPPORTED_LAYOUT":
                    continue
                raise
            shown_alt = model_display_path(alt, scope.workspace_root) or alt
            return await _finish_prepare(
                scope, result, fallback_slug=slug, extra_data={"used_path": shown_alt},
                message=(f"The directory given was not a complete run, so {shown_alt} was used "
                         f"instead. Open it in the browser: {result['url']}"),
            )
        hint = (" This is a directory-level mismatch, not an unknown format: do not start "
                "format adaptation for it.")
        if len(children) > 1:
            hint += (" Subdirectories (not checked, pass the one that holds the whole run): "
                     + ", ".join(Path(c).name for c in children[:12]))
        raise vc.ViewerError(
            f"{refused} Parent directories and a single subdirectory were also checked."
            f"{hint} Pass the root directory of the run (the one holding the stage "
            "subdirectories).",
            code="UNSUPPORTED_LAYOUT", retryable=False,
            data={"checked": tried, "subdirectories": children[:12]})

    async def _adapt(
        node_id: str | None,
        path: str | None,
        format_name: str | None,
        data_type: str | None,
        format_details: str | None,
        scope: viewer_stage.SessionScope,
    ) -> str:
        if data_type is not None:
            vc.normalize_adaptation_data_type(data_type)
        if node_id and path:
            raise ValueError("give either node_id or path, not both")
        if node_id:
            node = await adapter.query_job(node_id)
            if node is None:
                raise ValueError(f"no such step: {node_id}")
            await scope.include_node(_Nodes, node)
            if node.status != "COMPLETED":
                return tool_error("NODE_NOT_COMPLETED", f"this step has not finished yet (currently {node.status}).",
                                  _NEXT_WAIT_NODE, field="node_id")
            origin = (await resolve_origin(_Nodes, node)).node
            if origin is None:
                raise ValueError(f"step {node_id} has no available output directory")
            staged_path, reason = await viewer_stage.stage_for_adaptation(_Nodes, origin, scope)
            if reason or not staged_path:
                if viewer_stage.is_timeout_reason(reason):
                    return tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
                return tool_error("STAGE_FAILED", reason or "failed to stage step outputs for format adaptation",
                                  _NEXT_STAGE)
            fmt = (format_name or origin.tool or node.tool or "custom-format").strip()
            dtype = data_type if data_type is not None else vc.infer_adaptation_data_type(origin.tool)
            details = format_details or f"Generated by workflow step {origin.tool} ({origin.node_id})"
        elif path:
            if await asyncio.to_thread(sensitive_paths.sensitive_reference, path, workspace_root=None):
                raise ValueError("this path is restricted and cannot be adapted")
            checked = await _source_directory(path, scope)
            # The viewer refuses a source holding links: adapt a link-free copy of it.
            staged_path, reason = await viewer_stage.stage_path_for_adaptation(checked, scope)
            if reason or not staged_path:
                if viewer_stage.is_timeout_reason(reason):
                    return tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
                return tool_error("STAGE_FAILED", reason or "failed to stage the directory for format adaptation",
                                  _NEXT_STAGE)
            p = Path(checked)
            fmt = (format_name or p.name or "custom-format").strip()
            dtype = data_type if data_type is not None else "AUTO"
            details = format_details
        else:
            raise ValueError("adapt needs either node_id or path")

        created = await asyncio.to_thread(
            vc.start_format_adaptation, source_path=staged_path, format_name=fmt,
            data_type=dtype, format_details=details,
        )
        created_case = str(created.get("case_id") or "").strip()
        if created_case and scope.workspace_root:
            await asyncio.to_thread(
                _register_thread_item, scope.workspace_root, scope.thread_id,
                _ADAPTATION_CASES_FILE, "case_ids", created_case,
            )
        return _json(_make_envelope(
            ok=True, kind="query",
            message=(f"Format adaptation case created ({created['case_id']}). It runs on its own and may need "
                     'answers from the user: follow it with visualize(action="status", '
                     f'case_id="{created["case_id"]}") and pass the user\'s answers with action="reply". '
                     f"The user can also watch it in the browser: {created['url']}"),
            data=created,
        ))

    async def _list(thread_id: str, workspace_root: str | None) -> str:
        run_dirs = await _thread_run_dirs(adapter, thread_id)
        rows = await asyncio.to_thread(vc.thread_datasets, thread_id, run_dirs=run_dirs)
        shown_rows = [
            {**r, "source_path": model_display_path(r["source_path"], workspace_root) or r["source_path"]}
            if r.get("source_path") else r for r in rows
        ]
        recipes: list[dict] = []
        if vc.is_configured():
            try:
                recipes = await asyncio.to_thread(vc.list_import_recipes)
            except vc.ViewerError:
                recipes = []
        msg = (f"This conversation has {len(shown_rows)} viewable dataset(s)"
               if shown_rows else "This conversation has no viewable datasets yet")
        return _json(_make_envelope(
            ok=True, kind="list", message=msg,
            data={"datasets": shown_rows, **({"recipes": recipes} if recipes else {})},
        ))

    async def _open(
        slug: str | None, view: str | None, entity_id: str | None, scan: str | None,
        thread_id: str, workspace_root: str | None,
    ) -> str:
        clean_slug = await _require_session_slug(adapter, workspace_root, thread_id, slug, action="open")
        checked = (
            await asyncio.to_thread(vc.check_entity, clean_slug, view, entity_id, scan)
            if (entity_id or scan) else {}
        )
        entity_id = checked.get("entity_id", entity_id)
        url = await asyncio.to_thread(vc.deep_link, clean_slug, view, entity_id, None)
        summary = checked.get("summary")
        message = f"Open it in the browser: {url}"
        if summary:
            message += (f"\nThis link opens: {_describe(summary)}. Before giving it to "
                        "the user, check that this is the same entry you described.")
        return _json(_make_envelope(
            ok=True, kind="query", message=message,
            data={"slug": clean_slug, "view": view, "entity_id": entity_id, "url": url,
                  **({"summary": summary} if summary else {})},
        ))

    async def visualize(
        action: str,
        node_id: ToolOptionalStr = None,
        path: ToolOptionalStr = None,
        import_type: ToolOptionalStr = None,
        recipe_id: ToolOptionalStr = None,
        format_name: ToolOptionalStr = None,
        data_type: ToolOptionalStr = None,
        format_details: ToolOptionalStr = None,
        name: ToolOptionalStr = None,
        slug: ToolOptionalStr = None,
        view: ToolOptionalStr = None,
        entity_id: ToolOptionalStr = None,
        scan: ToolOptionalStr = None,
        case_id: ToolOptionalStr = None,
        message: ToolOptionalStr = None,
        config: RunnableConfig = None,
        **kwargs: Any,
    ) -> str:
        configurable = (config or {}).get("configurable", {})
        thread_id = str(configurable.get("thread_id") or "")
        workspace_root = await _resolve_session_workspace(adapter, configurable, thread_id)
        try:
            if action == "prepare":
                scope = await asyncio.to_thread(viewer_stage.SessionScope, thread_id, workspace_root)
                out = await _prepare(node_id, path, import_type, name, recipe_id, scope)
            elif action == "adapt":
                scope = await asyncio.to_thread(viewer_stage.SessionScope, thread_id, workspace_root)
                out = await _adapt(node_id, path, format_name, data_type, format_details, scope)
            elif action == "status":
                out = await (
                    _case_status_action(case_id, thread_id, workspace_root)
                    if case_id is not None else _status_action(adapter, workspace_root, thread_id, slug)
                )
            elif action == "reply":
                out = await _reply_action(case_id, message, thread_id, workspace_root)
            elif action == "list":
                out = await _list(thread_id, workspace_root)
            elif action == "open":
                out = await _open(slug, view, entity_id, scan, thread_id, workspace_root)
            else:
                out = tool_error("INVALID_ARGUMENT", f"unknown action {action!r} (expected {'/'.join(_ACTIONS)})",
                                 f"Set action to one of {'/'.join(_ACTIONS)}.", field="action")
        except vc.ViewerError as exc:
            out = _viewer_error_receipt(action, exc)
        except viewer_stage.StageTimeoutError:
            out = tool_error("STAGE_TIMEOUT", _TIMEOUT_MSG, _NEXT_TIMEOUT, retryable=True)
        except WorkspaceError as exc:
            out = exception_to_error(exc, "visualize", {"path": path, "node_id": node_id, "slug": slug})
        except (ValueError, PermissionError) as exc:  # the tool's and the stager's own checks, worded for the model
            out = tool_error("INVALID_ARGUMENT", own_message(exc), _NEXT_FIX_ARGS)
        except Exception as exc:
            out = exception_to_error(exc, "visualize", {"path": path, "node_id": node_id, "slug": slug})
        return out

    return [
        StableStructuredTool.from_function(
            coroutine=visualize,
            name="visualize",
            description=(
                "Open finished outputs in the interactive viewer and return a link. "
                "Not for: chat cards/tables (use show_result) or scripts/reports (use create_artifact)."
                f"\n- prepare: node_id/path + import_type/recipe_id "
                f"({_visualize_labels()[0]}, {_visualize_labels()[1]}/AutoSearch final, saved recipes). "
                f"Deconvolution, {_visualize_labels()[2]}, {_visualize_labels()[3]} TSV, "
                f"{_visualize_labels()[4]}, and Informed Proteomics have no interactive view at present."
                "\n- adapt / status / reply / list: start/follow adaptation case (case_id/message), "
                "check dataset (slug), or list."
                "\n- open: slug + view (+ entity_id/scan); verifies row summary and names the correct id on mismatch."
            ),
            args_schema=VisualizeSchema,
            metadata={"input_examples": TOOL_INPUT_EXAMPLES["visualize"]},
        )
    ]
