"""BE-5: Cancel / Batch / Run history endpoints.

Covers §5.2 (cancel), §5.3 (batch ops), §5.4 (run listing). Run history
queries go here (not inline in /trees) per IM-1. Rerun was removed with the
versioning teardown — "change params and re-run" now forks a new draft node
(see DraftManager.fork_node / POST /nodes/{id}/fork).
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from topdown_agent.api.deps import (
    get_draft_manager,
    get_job_manager,
    get_job_store,
    get_sweep_manager,
    get_user_ops_log,
)
from topdown_agent.runtime import background, provenance, run_records, run_table, thread_events
from topdown_agent.runtime.deletion_gate import SessionDeletingError
from topdown_agent.runtime.experimentalist.store import SweepConflictError
from topdown_agent.runtime.models import NodeLineageError, NodeRun
from topdown_agent.runtime.param_suggester import (
    NodeNotEligible,
    SubagentFailed,
    SuggestError,
    preflight_suggest_params,
    suggest_params,
)
from topdown_agent.runtime.tab_summary import cancelled_tab_status
from topdown_agent.workspace import read_roots

logger = logging.getLogger(__name__)

router = APIRouter()


def _serialize_run(run: NodeRun) -> dict[str, Any]:
    # The facts the run computed, so a version list can show the numbers
    # without a request per run. A run that computed none says nothing.
    from topdown_agent.runtime.node_origin import verification_from_metadata

    execution = (run.metadata or {}).get("execution")
    facts = execution.get("facts") if isinstance(execution, dict) else None
    verification = verification_from_metadata(run.metadata)
    return {
        **({"facts": facts} if facts is not None else {}),
        **({"verification": verification} if verification is not None else {}),
        "run_id": run.run_id,
        "node_id": run.node_id,
        "version": run.version,
        "params": dict(run.params),
        "params_fingerprint": run.params_fingerprint,
        "status": run.status,
        "submitted_at": run.submitted_at,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "duration_seconds": run.duration_seconds,
        "output_dir": run.output_dir,
        "output_files": list(run.output_files),
        "log_file": run.log_file,
        "error_code": run.error_code,
        "error_message": run.error_message,
        "exit_code": run.exit_code,
        "warnings": list(run.warnings),
        "log_tail": run.log_tail,
    }


# ── Cancel ───────────────────────────────────────────────────────────────────

@router.post("/nodes/{node_id}/cancel")
async def cancel_node(node_id: str, request: Request) -> JSONResponse:
    body: dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        body = {}
    reason = body.get("reason") if isinstance(body, dict) else None
    thread_id = body.get("thread_id") or "" if isinstance(body, dict) else ""

    jm = get_job_manager()
    ok = await jm.cancel(node_id, reason)
    await get_user_ops_log().record(
        thread_id or None,
        "node_cancel",
        node_id,
        {"reason": reason, "accepted": bool(ok)},
    )
    if not ok:
        return JSONResponse(
            {"error": "cancel_not_accepted", "node_id": node_id},
            status_code=409,
        )
    return JSONResponse(
        {"node_id": node_id, "status": "CANCEL_REQUESTED"}, status_code=202,
    )


# ── Batch ops ────────────────────────────────────────────────────────────────

@router.post("/nodes/batch/delete")
async def batch_delete(request: Request) -> JSONResponse:
    body = await request.json()
    node_ids = body.get("node_ids")
    cascade = bool(body.get("cascade", False))
    thread_id = body.get("thread_id") or ""
    if not isinstance(node_ids, list) or not node_ids:
        return JSONResponse({"error": "node_ids (list) required"}, status_code=400)

    dm = get_draft_manager()
    try:
        report = await dm.batch_delete([str(n) for n in node_ids], cascade=cascade)
    except NodeLineageError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    await get_user_ops_log().record(
        thread_id or None,
        "batch_delete",
        None,
        {"count": len(node_ids), "cascade": cascade,
         "rejected": len(report.rejected)},
    )
    if report.rejected and not report.deleted:
        # Whole batch rejected (pre-validation failure).
        return JSONResponse(
            {
                "deleted": [],
                "rejected": list(report.rejected),
                "removed_paths": [],
            },
            status_code=409,
        )
    return JSONResponse(
        {
            "deleted": list(report.deleted),
            "rejected": list(report.rejected),
            "removed_paths": list(report.removed_paths),
        }
    )


@router.post("/nodes/batch/run")
async def batch_run(request: Request) -> JSONResponse:
    body = await request.json()
    node_ids = body.get("node_ids")
    thread_id = body.get("thread_id") or ""
    if not isinstance(node_ids, list) or not node_ids:
        return JSONResponse({"error": "node_ids (list) required"}, status_code=400)

    dm = get_draft_manager()
    try:
        report = await dm.batch_run([str(n) for n in node_ids])
    except NodeLineageError as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)

    await get_user_ops_log().record(
        thread_id or None,
        "batch_run",
        None,
        {"count": len(node_ids), "committed": len(report.committed),
         "blocked": len(report.blocked)},
    )
    return JSONResponse(
        {"committed": list(report.committed), "blocked": list(report.blocked)},
        status_code=202,
    )


# ── Version history (IM-1: independent from /trees) ─────────────────────────

@router.get("/nodes/{node_id}/runs")
async def list_runs(node_id: str) -> JSONResponse:
    store = get_job_store()
    runs = await store.list_node_runs(node_id)
    return JSONResponse({"runs": [_serialize_run(r) for r in runs]})


@router.get("/nodes/{node_id}/runs/{version}")
async def get_run(node_id: str, version: int) -> JSONResponse:
    store = get_job_store()
    run = await store.get_node_run(node_id, version)
    if run is None:
        return JSONResponse({"error": "run_not_found"}, status_code=404)
    return JSONResponse(_serialize_run(run))


# ── RO-Crate (design §10.5) ──────────────────────────────────────────────────

def _group_crate(job_group_id: str, node_dir: str) -> dict[str, Any] | None:
    """The workflow directory is the first of ``node_dir``'s three parents
    whose run.json names this job_group. Return the crate written there, or
    build one now without writing it."""
    for base in list(Path(node_dir).parents)[:3]:
        try:
            manifest = json.loads(
                (run_records.run_dir(base) / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if manifest.get("job_group_id") != job_group_id:
            continue
        try:
            return json.loads((base / provenance.CRATE_NAME).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return provenance.build_crate(base)
    return None


@router.get("/api/runs/{job_group_id}/crate")
async def get_run_crate(job_group_id: str) -> JSONResponse:
    nodes = await get_job_store().list_nodes_by_job_group(job_group_id)
    node_dir = next((n.output_dir for n in nodes if n.output_dir), None)
    crate = await asyncio.to_thread(_group_crate, job_group_id, node_dir) if node_dir else None
    if crate is None:
        return JSONResponse({"detail": f"找不到工作流 {job_group_id} 的运行记录"},
                            status_code=404)
    return JSONResponse(crate)


@router.post("/nodes/{node_id}/suggest-params")
async def suggest_params_endpoint(
    node_id: str, request: Request,
) -> JSONResponse:
    """LLM-driven parameter suggestion for a DRAFT / FAILED node.

    Body: ``{scope: "all" | "field", field?: str, current_params?: dict,
    thread_id?: str}``. Returns ``{fields: [{name, value, reason}],
    overall_note}``. Read-only — the frontend applies the suggestion to
    the local form state; nothing is persisted server-side.
    """
    try:
        body = await request.json() if request.headers.get("content-length") else {}
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse(
            {"error": "body must be a JSON object"}, status_code=400,
        )
    scope = body.get("scope")
    if scope not in ("all", "field"):
        return JSONResponse(
            {"error": "scope must be 'all' or 'field'"}, status_code=400,
        )
    field = body.get("field")
    if scope == "field" and not (isinstance(field, str) and field):
        return JSONResponse(
            {"error": "scope='field' requires a non-empty field name"},
            status_code=400,
        )
    current_params = body.get("current_params")
    if current_params is not None and not isinstance(current_params, dict):
        return JSONResponse(
            {"error": "current_params must be an object when set"},
            status_code=400,
        )
    thread_id = body.get("thread_id") if isinstance(body.get("thread_id"), str) else None
    store = get_job_store()
    try:
        suggestion = await suggest_params(
            store, node_id,
            scope=scope,
            field=field if scope == "field" else None,
            current_params=current_params,
            thread_id=thread_id,
        )
    except NodeNotEligible as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except SuggestError as exc:
        msg = str(exc)
        status = 404 if "not found" in msg else 409
        return JSONResponse({"error": msg}, status_code=status)
    except SubagentFailed as exc:
        return JSONResponse(
            {"error": "subagent_failed", "reason": str(exc)},
            status_code=502,
        )
    return JSONResponse(suggestion.model_dump())


@router.post("/nodes/{parent_node_id}/preflight-suggest-params")
async def preflight_suggest_params_endpoint(
    parent_node_id: str, request: Request,
) -> JSONResponse:
    """LLM-driven param suggestion for a yet-to-be-created child node.

    Body: ``{tool: str, scope, field?, current_params?, thread_id?}``.
    Same return shape as ``/nodes/{id}/suggest-params``. Used by Create
    draft / Create pipeline dialogs where no draft exists yet.
    """
    try:
        body = await request.json() if request.headers.get("content-length") else {}
    except Exception:
        body = {}
    if not isinstance(body, dict):
        return JSONResponse(
            {"error": "body must be a JSON object"}, status_code=400,
        )
    tool = body.get("tool")
    if not (isinstance(tool, str) and tool):
        return JSONResponse(
            {"error": "tool is required and must be a non-empty string"},
            status_code=400,
        )
    scope = body.get("scope")
    if scope not in ("all", "field"):
        return JSONResponse(
            {"error": "scope must be 'all' or 'field'"}, status_code=400,
        )
    field = body.get("field")
    if scope == "field" and not (isinstance(field, str) and field):
        return JSONResponse(
            {"error": "scope='field' requires a non-empty field name"},
            status_code=400,
        )
    current_params = body.get("current_params")
    if current_params is not None and not isinstance(current_params, dict):
        return JSONResponse(
            {"error": "current_params must be an object when set"},
            status_code=400,
        )
    thread_id = body.get("thread_id") if isinstance(body.get("thread_id"), str) else None
    store = get_job_store()
    try:
        suggestion = await preflight_suggest_params(
            store, parent_node_id, tool,
            scope=scope,
            field=field if scope == "field" else None,
            current_params=current_params,
            thread_id=thread_id,
        )
    except NodeNotEligible as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except SuggestError as exc:
        msg = str(exc)
        status = 404 if "not found" in msg else 409
        return JSONResponse({"error": msg}, status_code=status)
    except SubagentFailed as exc:
        return JSONResponse(
            {"error": "subagent_failed", "reason": str(exc)},
            status_code=502,
        )
    return JSONResponse(suggestion.model_dump())


class ResumeRunBody(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


def _valid_run_ident(run_id: str) -> bool:
    return bool(
        run_id and len(run_id) <= 128
        and not any(c in run_id for c in ("/", "\\", "\x00"))
        and ".." not in run_id
    )


@router.post("/runs/{run_id}/resume")
async def resume_run(run_id: str, body: ResumeRunBody | None = None) -> JSONResponse:
    """Resume an interrupted workflow run identified by ``run_id`` or ``job_group_id``."""
    if not _valid_run_ident(run_id):
        return JSONResponse({"error": "invalid_run_id", "message": "invalid run id"}, status_code=400)
    store = get_job_store()
    if await store.get_run(run_id=run_id) is None and await store.get_run(job_group_id=run_id) is None:
        return JSONResponse({"error": "RUN_NOT_FOUND", "message": "run not found"}, status_code=404)
    from topdown_agent.api.dag import _get_adapter

    try:
        out = await _get_adapter().resume_run(
            run_id, actor="user", entry="rest", foreground_waiter=False,
        )
    except SessionDeletingError as exc:
        return JSONResponse({"error": exc.error_code, "message": str(exc)}, status_code=409)
    except run_table.RunActive as exc:
        return JSONResponse(
            {"error": exc.code, "message": str(exc), "tab_id": exc.tab_id,
             "job_group_id": exc.job_group_id, "run_id": exc.run_id, "state": exc.state},
            status_code=409,
        )
    except run_table.DecisionError as exc:
        return JSONResponse({"error": exc.code, "message": exc.message}, status_code=exc.status)
    except (run_table.BackendStopping, RuntimeError) as exc:
        return JSONResponse({"error": "BACKEND_UNAVAILABLE", "message": str(exc)}, status_code=503)
    _ = body
    return JSONResponse({"ok": True, **out}, status_code=202)


_CANCEL_WINDOWS_DEVICES = frozenset({
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
})
_CANCEL_JOB_IDENT_RE = re.compile(r"(?:[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]{2,}:[A-Za-z0-9_.-]+)")


class CancelJobBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)
    thread_id: str | None = Field(default=None, max_length=128)


def _valid_job_ident(value: str) -> bool:
    if not value or len(value) > 128 or value.startswith(".") or ".." in value:
        return False
    if not _CANCEL_JOB_IDENT_RE.fullmatch(value):
        return False
    return value.split(":", 1)[0].split(".", 1)[0].upper() not in _CANCEL_WINDOWS_DEVICES


def _cancel_thread_matches(caller_tid: str | None, owner_tid: str) -> bool:
    if not owner_tid or owner_tid == "_standalone":
        return caller_tid is None or caller_tid == owner_tid
    if not caller_tid:
        return False
    return read_roots.thread_identity(caller_tid) == read_roots.thread_identity(owner_tid)


async def _cancel_workflow_job(
    store: Any, row: dict[str, Any], target: str, reason: str | None,
) -> None:
    job_group_id = row.get("job_group_id")
    try:
        jm = get_job_manager()
    except RuntimeError:
        jm = None
    if jm is not None and job_group_id:
        await jm.cancel_group(job_group_id, reason=reason)
        return
    if target == run_table.CANCEL_REQUESTED:
        nodes = await store.list_nodes_by_job_group(job_group_id) if job_group_id else []
        agg = cancelled_tab_status(n.status for n in nodes)
        await store.finish_run(row["run_id"], aggregate_status=agg, reason=reason)


async def _cancel_autosearch_job(
    store: Any, run_id: str, target: str, reason: str | None,
) -> None:
    meta = await store.get_run_metadata(run_id) or {}
    sweep_id = str(meta.get("sweep_run_id") or run_id)
    sm = await get_sweep_manager()
    try:
        res = await sm.abort(sweep_id, reason=reason)
    except (ValueError, SweepConflictError):
        res = {"ok": False}
    if not res.get("ok") and target == run_table.CANCEL_REQUESTED:
        try:
            await store.transition_run(run_id=run_id, to=run_table.CANCELLED, reason=reason)
        except run_table.IllegalRunTransition:
            pass


async def _dispatch_job_cancel(
    store: Any, row: dict[str, Any], target: str, reason: str | None,
) -> None:
    kind = str(row.get("kind") or "")
    if kind == "workflow":
        await _cancel_workflow_job(store, row, target, reason)
        return
    if kind == "autosearch":
        await _cancel_autosearch_job(store, str(row["run_id"]), target, reason)
        return
    await background.cancel_runs([str(row["run_id"])])


def _publish_cancel_events(current: Mapping[str, Any], target: str) -> None:
    tid = current.get("thread_id")
    if not tid:
        return
    thread_events.publish(tid, "jobs")
    if run_table.notice_event_for(target, notify=current.get("notify", 0), request_id=current.get("request_id")):
        run_table.kick_outbox(tid)


async def _try_user_cancel(
    store: Any, current: Mapping[str, Any], target: str, reason: str | None,
) -> bool:
    try:
        async with store.transaction() as db:
            changed = await run_table.apply_transition(
                db, str(current["run_id"]), target, reason=reason,
                end_reason=run_table.USER_CANCELLED, expect=str(current["state"]), expect_rev=current["rev"],
            )
    except run_table.IllegalRunTransition:
        return False
    if changed:
        _publish_cancel_events(current, target)
    return changed


async def _transition_for_cancel(
    store: Any, row: dict[str, Any], reason: str | None,
) -> tuple[str | None, int | None, dict[str, Any]]:
    current = row
    for _ in range(2):
        state = str(current["state"])
        if state in run_table.FINAL_STATES:
            return None, 409, current
        if state == run_table.CANCEL_REQUESTED:
            return run_table.CANCEL_REQUESTED, None, current
        target = run_table._CANCEL_TARGET.get(state)
        if target is None:
            return None, 409, current
        if await _try_user_cancel(store, current, target, reason):
            return target, None, current
        refreshed = await store.get_run(run_id=current["run_id"])
        if refreshed is None:
            return None, 404, current
        current = refreshed
    return None, 409, current


@router.post("/jobs/{run_id}/cancel")
async def cancel_job(
    run_id: str, body: CancelJobBody | None = None, thread_id: str | None = None,
) -> JSONResponse:
    """Cancel any non-terminal job tracked in ``runs`` and dispatch kind-specific stop."""
    caller_tid = body.thread_id if (body is not None and body.thread_id is not None) else thread_id
    if not _valid_job_ident(run_id) or (caller_tid is not None and not _valid_job_ident(caller_tid)):
        return JSONResponse({"error": "BAD_IDENTIFIER", "message": "invalid run_id or thread_id"}, status_code=400)
    store = get_job_store()
    row = await store.get_run(run_id=run_id)
    if row is None:
        return JSONResponse({"error": "RUN_NOT_FOUND", "run_id": run_id}, status_code=404)
    owner_tid = str(row.get("thread_id") or "")
    if not _cancel_thread_matches(caller_tid, owner_tid):
        return JSONResponse(
            {"error": "THREAD_MISMATCH", "message": "job does not belong to this conversation"},
            status_code=403,
        )
    reason = body.reason if body is not None else None
    target, err_status, latest = await _transition_for_cancel(store, row, reason)
    if err_status is not None or target is None:
        return JSONResponse(
            {"error": "ALREADY_TERMINAL" if err_status == 409 else "RUN_NOT_FOUND",
             "run_id": run_id, "state": latest["state"]},
            status_code=err_status or 409,
        )
    await _dispatch_job_cancel(store, latest, target, reason)
    after = await store.get_run(run_id=run_id)
    final_state = str(after["state"]) if after is not None else target
    return JSONResponse(
        {"run_id": run_id, "kind": latest["kind"], "state": final_state},
        status_code=202 if final_state == run_table.CANCEL_REQUESTED else 200,
    )


__all__ = ["router"]
