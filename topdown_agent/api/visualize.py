"""POST /visualize — the button's half of the ``visualize`` tool.

HTTP plumbing only. Which directory the viewer is offered, which slug it gets
and which link comes back are decided in ``service/viewer_client``, the same
module the agent tool calls, so the button and the agent can never drift into
two different answers for one node.

The frontend reaches this as ``/api/visualize`` (Next's catch-all proxy strips
the ``/api`` prefix).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from topdown_agent.agent import sensitive_paths
from topdown_agent.agent.tools import visualize as adapt_registry
from topdown_agent.api.deps import get_job_store, get_thread_store
from topdown_agent.runtime.node_origin import resolve_origin
from topdown_agent.service import viewer_client as vc
from topdown_agent.service import viewer_stage
from topdown_agent.workspace import WorkspaceError, WorkspacePathNotFoundError
from topdown_agent.workspace.paths import classify_registered_read, path_context

router = APIRouter()


class VisualizeIn(BaseModel):
    node_id: str
    recipe_id: str | None = None


class VisualizeAdaptIn(BaseModel):
    node_id: str | None = None
    source_path: str | None = None
    format_name: str | None = None
    data_type: str | None = None
    format_details: str | None = None
    thread_id: str | None = None


async def _thread_scope(thread_id: str, *, require_workspace: bool = False) -> viewer_stage.SessionScope:
    if not thread_id:
        raise ValueError("thread_id is required")
    store = get_thread_store()
    await store.initialize()
    record = await store.get_thread(thread_id)
    if record is None:
        raise ValueError("session not found")
    workspace = record.workspace_root
    if require_workspace and not workspace:
        raise ValueError("session workspace is required")
    return await asyncio.to_thread(viewer_stage.SessionScope, thread_id, workspace)


async def _node_scope(store, node, thread_id: str | None = None) -> viewer_stage.SessionScope:
    owner = await store.get_root_thread(node.root_id)
    if not owner or (thread_id and thread_id != str(owner)):
        raise PermissionError("节点不属于当前会话 / Node does not belong to this session")
    scope = await _thread_scope(str(owner))
    await scope.include_node(store, node)
    return scope


def _stage_timeout_response(reason: str) -> JSONResponse:
    return JSONResponse({"error": reason, "code": "STAGE_TIMEOUT"}, status_code=504)


async def _adapt_directory(raw_path: str, thread_id: str) -> tuple[str, viewer_stage.SessionScope]:
    scope = await _thread_scope(thread_id, require_workspace=True)
    ctx = await path_context(thread_id, get_thread_store().database)
    try:
        host = await classify_registered_read(raw_path, ctx)
    except WorkspacePathNotFoundError:
        raise
    except WorkspaceError as exc:
        raise PermissionError(str(exc)) from exc
    checked = await viewer_stage.run_cancellable(viewer_stage.validate_source_directory, str(host), scope)
    return checked, scope


async def _record_case(scope: viewer_stage.SessionScope, created: dict) -> None:
    """Remember the case for its session, so status/reply from the chat can follow it."""
    case_id = str(created.get("case_id") or "").strip()
    if case_id and scope.workspace_root:
        await asyncio.to_thread(
            adapt_registry._register_thread_item, scope.workspace_root, scope.thread_id,
            adapt_registry._ADAPTATION_CASES_FILE, "case_ids", case_id,
        )


async def _stage_adapt_path(
    source_path: str | None, thread_id: str | None,
) -> tuple[str, str, viewer_stage.SessionScope] | JSONResponse:
    """Check and stage a directory for adaptation: ``(staged, checked, scope)`` or the refusal."""
    raw_path = str(source_path or "").strip()
    if "\x00" in raw_path:
        return JSONResponse({"error": "输入无效：路径含非法字符。 / Invalid input: the path contains an illegal character.",
                             "code": "INVALID_ARGUMENT"}, status_code=400)
    if await asyncio.to_thread(sensitive_paths.sensitive_reference, raw_path, workspace_root=None):
        return JSONResponse({"error": "path is restricted", "code": "RESTRICTED_PATH"}, status_code=403)
    try:
        checked, scope = await _adapt_directory(raw_path, thread_id or "")
        # The viewer refuses a source holding links: adapt a link-free copy of it.
        staged_path, reason = await viewer_stage.stage_path_for_adaptation(checked, scope)
    except viewer_stage.StageTimeoutError as exc:
        return _stage_timeout_response(str(exc))
    except PermissionError as exc:
        return JSONResponse({"error": str(exc), "code": "RESTRICTED_PATH"}, status_code=403)
    except ValueError as exc:
        return JSONResponse({"error": str(exc), "code": "INVALID_ARGUMENT"}, status_code=400)
    if viewer_stage.is_timeout_reason(reason):
        return _stage_timeout_response(reason or viewer_stage.STAGE_TIMEOUT_REASON)
    if reason or not staged_path:
        return JSONResponse({"error": reason or "unable to stage the directory"}, status_code=400)
    return staged_path, checked, scope


@router.get("/visualize/hub")
async def visualize_hub() -> JSONResponse:
    """Status and browser entry URLs for the standalone Visualization Hub."""
    info = await asyncio.to_thread(vc.viewer_hub_info)
    return JSONResponse(info, status_code=200)


@router.post("/visualize")
async def visualize(body: VisualizeIn) -> JSONResponse:
    """Import *node_id*'s output into the viewer and return the link."""
    if body.recipe_id is not None and not body.recipe_id.strip():
        return JSONResponse({"error": "recipe_id must not be empty", "code": "INVALID_ARGUMENT"}, status_code=400)
    store = get_job_store()
    node = await store.get_node(body.node_id)
    if node is None:
        return JSONResponse({"error": "node not found"}, status_code=404)
    if node.status != "COMPLETED":
        return JSONResponse({"error": "node not completed"}, status_code=400)

    # A step that reused an earlier one has no directory of its own: show the origin's.
    origin = (await resolve_origin(store, node)).node
    candidates = vc.node_candidates(origin) if origin is not None else []
    if body.recipe_id or not candidates:
        matched_recipe: dict | None = None
        can_adapt = False
        if origin is not None and (body.recipe_id or vc.is_configured()):
            try:
                if body.recipe_id:
                    matched_recipe = await asyncio.to_thread(
                        vc.match_import_recipe, origin.tool, recipe_id=body.recipe_id,
                    )
                else:
                    matched_recipe, can_adapt = await asyncio.to_thread(
                        vc.probe_node_recipe_and_adapt, origin,
                    )
            except vc.ViewerError as exc:
                if body.recipe_id:
                    return JSONResponse({"error": str(exc), "code": exc.code}, status_code=502)
                matched_recipe, can_adapt = None, False
        if body.recipe_id and matched_recipe is None:
            return JSONResponse({"error": "recipe_id is not available", "code": "INVALID_ARGUMENT"}, status_code=400)
        if matched_recipe is not None and origin is not None:
            try:
                scope = await _node_scope(store, node)
                staged_path, reason = await viewer_stage.stage_for_adaptation(store, origin, scope)
                if viewer_stage.is_timeout_reason(reason):
                    return _stage_timeout_response(reason or viewer_stage.STAGE_TIMEOUT_REASON)
                if reason or not staged_path:
                    return JSONResponse(
                        {"viewable": False, "reason": reason or vc.no_view_hint(node)},
                        status_code=200,
                    )
                result = await asyncio.to_thread(
                    vc.prepare_with_recipe,
                    recipe=matched_recipe,
                    source_path=staged_path,
                    name=vc.dataset_name_for(origin),
                )
            except vc.ViewerError as exc:
                status = 403 if exc.code == "IMPORT_PATH_OUTSIDE_ROOT" else 502
                return JSONResponse({"error": str(exc), "code": exc.code}, status_code=status)
            except (ValueError, PermissionError) as exc:
                return JSONResponse({"error": str(exc), "code": "INVALID_SESSION"}, status_code=403)
            return JSONResponse({"viewable": True, **result})

        # Not an error: this node's products simply have no interactive view yet.
        try:
            choices = vc.recipe_candidates_for_node(origin) if origin is not None else []
        except vc.ViewerError:
            choices = []
        return JSONResponse(
            {"viewable": False, "reason": ("请选择配方 / Please select a recipe" if choices else vc.no_view_hint(node)),
             "can_adapt": can_adapt, "recipe_candidates": choices},
            status_code=200,
        )
    try:
        scope = await _node_scope(store, node)
        candidates, reason = await viewer_stage.plan_import(store, origin, candidates, scope)
        if viewer_stage.is_timeout_reason(reason):
            return _stage_timeout_response(reason or viewer_stage.STAGE_TIMEOUT_REASON)
        if reason:
            return JSONResponse({"viewable": False, "reason": reason}, status_code=200)
        result = await asyncio.to_thread(
            vc.prepare,
            candidates=candidates,
            slug=vc.slug_for_node(origin.node_id),
            name=vc.dataset_name_for(origin),
        )
    except vc.ViewerError as exc:
        status = 403 if exc.code == "IMPORT_PATH_OUTSIDE_ROOT" else 502
        return JSONResponse({"error": str(exc), "code": exc.code}, status_code=status)
    except (ValueError, PermissionError) as exc:
        return JSONResponse({"error": str(exc), "code": "INVALID_SESSION"}, status_code=403)
    return JSONResponse({"viewable": True, **result})


@router.post("/visualize/adapt")
async def visualize_adapt(body: VisualizeAdaptIn) -> JSONResponse:
    """Stage a finished step's outputs (or a directory) and open an Agent Import Case."""
    if bool(body.node_id) == bool(body.source_path):
        return JSONResponse(
            {"error": "provide exactly one of node_id or source_path"},
            status_code=400,
        )
    try:
        if body.data_type is not None:
            vc.normalize_adaptation_data_type(body.data_type)
    except ValueError as exc:
        return JSONResponse({"error": str(exc), "code": "INVALID_ARGUMENT"}, status_code=400)
    store = get_job_store()
    if body.node_id:
        node = await store.get_node(body.node_id)
        if node is None:
            return JSONResponse({"error": "node not found"}, status_code=404)
        if node.status != "COMPLETED":
            return JSONResponse({"error": "node not completed"}, status_code=400)
        origin = (await resolve_origin(store, node)).node
        if origin is None:
            return JSONResponse({"error": "node output origin unavailable"}, status_code=400)
        try:
            scope = await _node_scope(store, node, body.thread_id)
            staged_path, reason = await viewer_stage.stage_for_adaptation(store, origin, scope)
        except (ValueError, PermissionError) as exc:
            return JSONResponse({"error": str(exc), "code": "INVALID_SESSION"}, status_code=403)
        if viewer_stage.is_timeout_reason(reason):
            return _stage_timeout_response(reason or viewer_stage.STAGE_TIMEOUT_REASON)
        if reason or not staged_path:
            return JSONResponse({"error": reason or "unable to stage outputs"}, status_code=400)
        format_name = (body.format_name or origin.tool or node.tool or "custom-format").strip()
        data_type = body.data_type if body.data_type is not None else vc.infer_adaptation_data_type(origin.tool)
        details = body.format_details or f"Generated by workflow step {origin.tool} ({origin.node_id})"
    else:
        staged = await _stage_adapt_path(body.source_path, body.thread_id)
        if isinstance(staged, JSONResponse):
            return staged
        staged_path, checked, scope = staged
        format_name = (body.format_name or Path(checked).name or "custom-format").strip()
        data_type = body.data_type if body.data_type is not None else "AUTO"
        details = body.format_details

    try:
        created = await asyncio.to_thread(
            vc.start_format_adaptation,
            source_path=staged_path,
            format_name=format_name,
            data_type=data_type,
            format_details=details,
        )
    except vc.ViewerError as exc:
        if exc.code == "IMPORT_PATH_OUTSIDE_ROOT":
            status = 403
        elif exc.code == "AGENT_IMPORT_DISABLED":
            status = 503
        else:
            status = 502
        return JSONResponse({"error": str(exc), "code": exc.code}, status_code=status)
    await _record_case(scope, created)
    return JSONResponse({"ok": True, **created}, status_code=201)
