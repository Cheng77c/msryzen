"""BE-5: Draft CRUD REST endpoints.

Implements the POST /drafts, PATCH /drafts/{id}, DELETE /nodes/{id}, and the
POST /drafts/{id}/run + /drafts/{id}/run-to-target executors from design
§5.1–5.2. All write endpoints record into ``recent_user_ops`` via UserOpsLog.

Error mapping (§5.6):
    ParamValidationError  → 400 {"error": "param_validation_failed", "field_errors": [...]}
    NodeLineageError      → 409 {"error": "<message>"}  (passes "has_children" through)
    FileNotFoundError     → 404
    other                 → 500
"""
from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from topdown_agent.api.deps import (
    get_draft_manager,
    get_job_manager,
    get_thread_store,
    get_user_ops_log,
)
from topdown_agent.runtime.deletion_gate import SessionDeletingError
from topdown_agent.runtime.draft_manager import ParamValidationError
from topdown_agent.runtime.models import (
    InputSpec,
    InputType,
    NodeLineageError,
)

logger = logging.getLogger(__name__)

router = APIRouter()


# ── Helpers ──────────────────────────────────────────────────────────────────

def _param_error_response(exc: ParamValidationError) -> JSONResponse:
    """§5.6 error contract for schema validation failures."""
    return JSONResponse(
        {
            "error": "param_validation_failed",
            "field_errors": list(exc.field_errors),
        },
        status_code=400,
    )


def _lineage_error_response(exc: NodeLineageError) -> JSONResponse:
    """409 Conflict for state-machine violations, 404 when the offending
    node doesn't exist.

    The raw message passes through so the frontend can distinguish
    ``has_children`` (cascade hint) from other failure modes. "not found"
    messages bubble up as 404 so clients follow REST semantics.
    """
    msg = str(exc)
    status = 404 if "not found" in msg.lower() else 409
    return JSONResponse({"error": msg}, status_code=status)


def _parse_input_specs(raw: Any) -> list[InputSpec]:
    if not raw:
        return []
    if not isinstance(raw, list):
        raise ValueError("input_specs must be a list")
    specs: list[InputSpec] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("input_specs entries must be objects")
        path = item.get("path")
        name = item.get("name") or ""
        raw_type = item.get("input_type") or "primary"
        try:
            input_type = InputType(raw_type)
        except ValueError as exc:
            raise ValueError(f"invalid input_type: {raw_type}") from exc
        if not path:
            raise ValueError("input_specs[].path is required")
        specs.append(
            InputSpec(
                path=str(path),
                input_type=input_type,
                name=str(name),
                source_node_id=item.get("source_node_id"),
                source_output_name=item.get("source_output_name"),
                format=item.get("format"),
                is_required=bool(item.get("is_required", True)),
                staged_as=item.get("staged_as"),
            )
        )
    return specs


def _node_to_dict(node: Any) -> dict[str, Any]:
    return {
        "node_id": node.node_id,
        "parent_node_id": node.parent_node_id,
        "parent_version": int(getattr(node, "parent_version", 1)),
        # DAG upgrade: expose the canonical multi-parent list so the
        # canvas + edit-parents flow can read the post-write state.
        "parent_node_ids": list(getattr(node, "parent_node_ids", []) or []),
        "parent_versions": list(getattr(node, "parent_versions", []) or []),
        "root_id": node.root_id,
        "tool": node.tool,
        "status": node.status,
        "params": dict(node.params or {}),
        "output_dir": node.output_dir,
        "latest_run_id": getattr(node, "latest_run_id", None),
        "submitted_at": node.submitted_at,
        "started_at": node.started_at,
        "finished_at": node.finished_at,
    }


# ── Draft CRUD ───────────────────────────────────────────────────────────────

@router.post("/drafts")
async def create_draft(request: Request) -> JSONResponse:
    body = await request.json()
    parent_node_id = body.get("parent_node_id")
    tool = body.get("tool")
    params = body.get("params") or {}
    output_dir = body.get("output_dir")
    thread_id = body.get("thread_id") or ""
    # Optional: which version of the parent's NodeRun history this child
    # binds to. Omitted → server defaults to parent's latest. Validation
    # (must exist in node_runs) lives in DraftManager.create_draft.
    raw_parent_version = body.get("parent_version")
    parent_version: int | None
    if raw_parent_version is None:
        parent_version = None
    elif isinstance(raw_parent_version, bool) or not isinstance(raw_parent_version, int):
        return JSONResponse(
            {"error": "parent_version must be an integer when set"},
            status_code=400,
        )
    else:
        parent_version = raw_parent_version

    # Multi-parent surface (spec: docs/design/dag-upgrade.md §2.5).
    # Callers either pass parent_node_id (single-parent legacy) OR
    # parent_node_ids (2+ entries for diamond merges).
    raw_parent_node_ids = body.get("parent_node_ids")
    parent_node_ids: list[str] | None
    if raw_parent_node_ids is None:
        parent_node_ids = None
    elif not isinstance(raw_parent_node_ids, list) or not all(
        isinstance(x, str) for x in raw_parent_node_ids
    ):
        return JSONResponse(
            {"error": "parent_node_ids must be a list of strings"},
            status_code=400,
        )
    else:
        parent_node_ids = list(raw_parent_node_ids)

    raw_parent_versions = body.get("parent_versions")
    parent_versions: list[int] | None
    if raw_parent_versions is None:
        parent_versions = None
    elif not isinstance(raw_parent_versions, list) or any(
        isinstance(x, bool) or not isinstance(x, int) for x in raw_parent_versions
    ):
        return JSONResponse(
            {"error": "parent_versions must be a list of integers"},
            status_code=400,
        )
    else:
        parent_versions = list(raw_parent_versions)

    # Either parent_node_id (legacy) or parent_node_ids (new) must identify
    # at least one parent. Tool is always required.
    if not tool:
        return JSONResponse(
            {"error": "tool is required"},
            status_code=400,
        )
    if not parent_node_id and not parent_node_ids:
        return JSONResponse(
            {"error": "parent_node_id (or parent_node_ids) is required"},
            status_code=400,
        )
    try:
        input_specs = _parse_input_specs(body.get("input_specs"))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    # Default output_dir when the caller didn't pick one: mirror the agent
    # tool convention — `<workspace>/.msryzen/runs/<yymmdd>-<HHMMSS>-draft-<oid6>/<tool>`
    # (via the shared alloc_output_dir_under). Without this the tool process
    # ended up running in the langgraph cwd, writing products wherever the
    # server happened to be launched from.
    if not output_dir:
        try:
            from pathlib import Path as _Path

            from topdown_agent.agent.adapter import (
                _domain_for,
                alloc_output_dir_under,
            )

            jm = get_job_manager()

            # Mirror AgentAdapter._alloc_output_dir: prefer the thread's
            # user-chosen workspace (set via /threads/{id}/workspace) so
            # drafts land next to the user's data, not in the global
            # STUDIO_WORKSPACE. Fall back to jm._workspace_root when the
            # thread has no workspace selected — matches the legacy
            # bootstrap path.
            ws_root: _Path | None = None
            if thread_id:
                try:
                    ts = get_thread_store()
                    await ts.initialize()
                    record = await ts.get_thread(str(thread_id))
                    if record and record.workspace_root:
                        ws_root = _Path(record.workspace_root)
                except Exception:  # noqa: BLE001
                    logger.exception("thread workspace lookup failed; using global")
            if ws_root is None:
                ws_root = _Path(str(jm._workspace_root))  # type: ignore[attr-defined]

            # Shared allocator → readable layout + collision-safe (no exist_ok
            # reuse). Mirrors the create_draft agent tool: label "draft" with a
            # per-tool subdir under the allocated base.
            base = await alloc_output_dir_under(
                ws_root,
                str(thread_id or ""),
                label="draft",
                domain=_domain_for(tool=str(tool)),
            )
            output_dir = str(_Path(base) / str(tool))
        except Exception as exc:  # noqa: BLE001
            logger.exception("failed to allocate default output_dir")
            return JSONResponse(
                {
                    "error": "output_dir_alloc_failed",
                    "detail": str(exc),
                },
                status_code=500,
            )

    dm = get_draft_manager()
    try:
        node = await dm.create_draft(
            parent_node_id=str(parent_node_id) if parent_node_id else (
                parent_node_ids[0] if parent_node_ids else ""
            ),
            tool=str(tool),  # type: ignore[arg-type]
            input_specs=input_specs,
            params=dict(params),
            output_dir=output_dir,
            thread_id=str(thread_id),
            parent_version=parent_version,
            parent_node_ids=parent_node_ids,
            parent_versions=parent_versions,
        )
    except ParamValidationError as exc:
        return _param_error_response(exc)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)

    await get_user_ops_log().record(
        thread_id or None,
        "draft_create",
        node.node_id,
        {"tool": tool, "parent_node_id": parent_node_id},
    )
    return JSONResponse(_node_to_dict(node), status_code=201)


@router.patch("/drafts/{node_id}")
async def edit_draft(node_id: str, request: Request) -> JSONResponse:
    body = await request.json()
    params = body.get("params")
    if not isinstance(params, dict):
        return JSONResponse({"error": "params (object) required"}, status_code=400)
    thread_id = body.get("thread_id") or ""

    dm = get_draft_manager()
    try:
        node = await dm.edit_draft_params(node_id, params)
    except ParamValidationError as exc:
        return _param_error_response(exc)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)

    await get_user_ops_log().record(
        thread_id or None,
        "draft_edit",
        node_id,
        {"params_fingerprint": node.params_fingerprint},
    )
    return JSONResponse(_node_to_dict(node))


@router.patch("/drafts/{node_id}/parents")
async def edit_draft_parents(node_id: str, request: Request) -> JSONResponse:
    """Add/remove parents on a DRAFT node (multi-parent canvas connect).

    Body: ``{"add": ["pid1", "pid2"], "remove": ["pid3"]}``. Either list
    can be omitted; both empty = no-op. The resulting parent_node_ids
    list must remain non-empty.

    Spec: docs/design/dag-upgrade.md §2.5
    """
    body = await request.json()
    raw_add = body.get("add", [])
    raw_remove = body.get("remove", [])
    if not isinstance(raw_add, list) or not all(isinstance(x, str) for x in raw_add):
        return JSONResponse(
            {"error": "add must be a list of strings"}, status_code=400,
        )
    if not isinstance(raw_remove, list) or not all(isinstance(x, str) for x in raw_remove):
        return JSONResponse(
            {"error": "remove must be a list of strings"}, status_code=400,
        )

    dm = get_draft_manager()
    try:
        node = await dm.edit_draft_parents(
            node_id, add=list(raw_add), remove=list(raw_remove),
        )
    except NodeLineageError as exc:
        return _lineage_error_response(exc)
    return JSONResponse(_node_to_dict(node))


@router.post("/nodes/{node_id}/fork")
async def fork_node(node_id: str, request: Request) -> JSONResponse:
    """Fork a node into a fresh DRAFT (unified model: re-param = new node).

    Body (optional): ``{"params": {...}, "thread_id": "..."}``. When
    ``params`` is supplied it overrides the source node's params on the
    fork; otherwise they carry over verbatim. The source node is left
    untouched — this replaces in-place re-run/versioning.
    """
    body: dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    new_params = body.get("params")
    if new_params is not None and not isinstance(new_params, dict):
        return JSONResponse(
            {"error": "params, when present, must be an object"}, status_code=400,
        )
    thread_id = body.get("thread_id") or ""

    dm = get_draft_manager()
    try:
        node = await dm.fork_node(node_id, new_params=new_params)
    except ParamValidationError as exc:
        return _param_error_response(exc)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)

    await get_user_ops_log().record(
        thread_id or None,
        "node_fork",
        node_id,
        {"fork_node_id": node.node_id},
    )
    return JSONResponse(_node_to_dict(node), status_code=201)


@router.delete("/nodes/{node_id}")
async def delete_node(
    node_id: str,
    cascade: bool = Query(default=False),
    thread_id: str = Query(default=""),
) -> JSONResponse:
    dm = get_draft_manager()
    try:
        report = await dm.delete_node(node_id, cascade=cascade)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)

    await get_user_ops_log().record(
        thread_id or None,
        "node_delete",
        node_id,
        {"cascade": cascade, "deleted_count": len(report.deleted)},
    )
    return JSONResponse(
        {"deleted": list(report.deleted), "removed_paths": list(report.removed_paths)}
    )


# ── Execution control ────────────────────────────────────────────────────────

@router.post("/drafts/{node_id}/run")
async def run_draft(node_id: str, request: Request) -> JSONResponse:
    body: dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    thread_id = body.get("thread_id") or "" if isinstance(body, dict) else ""

    dm = get_draft_manager()
    try:
        ref = await dm.run_draft(node_id)
    except ParamValidationError as exc:
        return _param_error_response(exc)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)
    except SessionDeletingError:
        raise  # the app answers 409 SESSION_DELETING
    except Exception as exc:  # noqa: BLE001
        # submit_from_draft already recorded the failure on the node (and
        # its latest NodeRun) before re-raising. Surface the cause at 422
        # instead of a generic 500 so the frontend toast can show the real
        # reason ("topfd requires exactly one input file" etc.).
        return JSONResponse(
            {
                "error": "submit_failed",
                "node_id": node_id,
                "detail": str(exc),
            },
            status_code=422,
        )

    await get_user_ops_log().record(
        thread_id or None,
        "draft_run",
        node_id,
        {"run_id": ref.job_id},
    )
    return JSONResponse(
        {"node_id": ref.node_id, "run_id": ref.job_id, "status": "PENDING"},
        status_code=202,
    )


@router.post("/drafts/{node_id}/run-to-target")
async def run_to_target(node_id: str, request: Request) -> JSONResponse:
    body: dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    thread_id = body.get("thread_id") or "" if isinstance(body, dict) else ""

    dm = get_draft_manager()
    try:
        report = await dm.run_to_target(node_id)
    except NodeLineageError as exc:
        return _lineage_error_response(exc)

    await get_user_ops_log().record(
        thread_id or None,
        "draft_run_to_target",
        node_id,
        {
            "committed_count": len(report.committed),
            "blocked": report.blocked_at is not None,
        },
    )
    return JSONResponse(
        {
            "committed": list(report.committed),
            "blocked_at": report.blocked_at,
        },
        status_code=202,
    )


__all__ = ["router"]
