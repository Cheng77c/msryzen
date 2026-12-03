"""Authenticated, thread-scoped artifact file delivery."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from topdown_agent.api.deps import get_artifact_store, get_thread_store
from topdown_agent.path_bounds import str_within
from topdown_agent.workspace import (
    WorkspaceError,
    WorkspaceNotSelectedError,
    WorkspacePathNotFoundError,
    ledger,
)
from topdown_agent.workspace.paths import PathContext, classify_registered_read, display_host, path_context

router = APIRouter()


async def _workspace_root(thread_id: str) -> Path:
    """The thread's own workspace; without one there is nothing to resolve against (L9 §2.4)."""
    thread_store = get_thread_store()
    await thread_store.initialize()
    thread = await thread_store.get_thread(thread_id) if thread_id else None
    if thread is None or not thread.workspace_root:
        raise HTTPException(400, "WORKSPACE_NOT_SELECTED: this conversation has no workspace")
    return Path(thread.workspace_root).resolve()


async def _artifact_context(thread_id: str) -> PathContext:
    store = get_thread_store()
    await store.initialize()
    try:
        return await path_context(thread_id, store.database)
    except WorkspaceNotSelectedError as exc:
        raise HTTPException(400, "WORKSPACE_NOT_SELECTED: this conversation has no workspace") from exc


#: Most items /thread-outputs returns (design tab-session-naming-a §3).
THREAD_OUTPUTS_MAX = 20


@router.get("/thread-outputs")
async def thread_outputs(thread_id: str = Query(default="")) -> JSONResponse:
    """The products registered in this conversation, newest first (at most 20).

    Reads the artifact table only, scoped by ``thread_id``; no file system scan. ``path`` is
    the workspace-relative file the artifact is published from (its snapshot when it has no
    source file), never an absolute path.
    """
    records, total = await get_artifact_store().list_for_thread(thread_id, THREAD_OUTPUTS_MAX)
    if not records:
        return JSONResponse({"outputs": [], "total": total})
    ctx = await _artifact_context(thread_id)
    outputs = []
    for r in records:
        raw = r.source_path or r.path
        try:
            real = await classify_registered_read(raw, ctx)
        except WorkspacePathNotFoundError as exc:
            real = exc.host
        except WorkspaceError:
            real = None
        shown = display_host(real, ctx) if real is not None and str_within(str(ctx.root), str(real)) else Path(raw).name
        outputs.append({**r.descriptor(), "type": r.kind or r.mime or "", "path": shown,
                        "updated_at": r.created_at})
    return JSONResponse({"outputs": outputs, "total": total})


@router.get("/artifacts/{artifact_id}/versions")
async def list_artifact_versions(
    artifact_id: str,
    thread_id: str = Query(default=""),
) -> JSONResponse:
    records = await get_artifact_store().list_versions(artifact_id)
    if not records or records[-1].thread_id != thread_id:
        raise HTTPException(404, "artifact not found")
    return JSONResponse({"versions": [record.descriptor() for record in records]})


@router.delete("/artifacts/{artifact_id}/versions")
async def revert_artifact(
    artifact_id: str,
    after_version: int = Query(ge=1),
    thread_id: str = Query(default=""),
) -> JSONResponse:
    store = get_artifact_store()
    selected = await store.get(artifact_id, after_version)
    if selected is None or selected.thread_id != thread_id:
        raise HTTPException(404, "artifact not found")
    # B11: the versions about to be dropped were still this artifact's own
    # output, so their digests have to be collected before the delete —
    # otherwise the bound workspace file, which holds the newest of them,
    # reads as an outside edit and the revert would not reach it.
    discarded = {record.sha256 for record in await store.list_versions(artifact_id)}
    await store.delete_versions_after(artifact_id, after_version)
    ws_root = await _workspace_root(thread_id)
    source_sync = await store.sync_source(
        artifact_id,
        workspace_root=ws_root,
        extra_shas=discarded,
    )
    if source_sync == "synced" and selected.source_path:
        await asyncio.to_thread(
            ledger.record_write, ws_root, thread_id, Path(selected.source_path), "revert_artifact"
        )
    return JSONResponse(
        {"artifact": selected.descriptor(), "source_sync": source_sync}
    )


@router.get("/artifacts/{artifact_id}")
async def get_artifact(
    artifact_id: str,
    version: int | None = Query(default=None, ge=1),
    thread_id: str = Query(default=""),
) -> FileResponse:
    record = await get_artifact_store().get(artifact_id, version)
    if record is None or record.thread_id != thread_id:
        raise HTTPException(404, "artifact not found")

    ctx = await _artifact_context(thread_id)
    try:
        path = await classify_registered_read(record.path, ctx)
    except WorkspaceError as exc:
        raise HTTPException(404, "artifact not found") from exc
    if not await asyncio.to_thread(path.is_file):
        raise HTTPException(404, "artifact not found")

    return FileResponse(
        path,
        media_type=record.mime,
        filename=record.title,
    )
