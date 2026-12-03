"""CRUD endpoints for Settings -> Memory backed by runtime.memory.store."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from topdown_agent.api.deps import get_job_store, get_thread_store
from topdown_agent.runtime.memory import evidence, store

router = APIRouter(prefix="/api/memory", tags=["memory"])

_ERROR_STATUS: dict[str, int] = {
    "MEMORY_BAD_SCOPE": 400,
    "MEMORY_BAD_NAME": 400,
    "NO_WORKSPACE": 400,
    "MEMORY_BAD_DESCRIPTION": 400,
    "MEMORY_EMPTY": 400,
    "MEMORY_NOT_FOUND": 404,
    "MEMORY_CONFLICT": 409,
    "MEMORY_EXISTS": 409,
    "MEMORY_FULL": 422,
    "MEMORY_SENSITIVE": 422,
    "MEMORY_UNSAFE": 422,
    "MEMORY_INFRA": 422,
    "MEMORY_INVALID": 422,
    "MEMORY_BAD_EVIDENCE": 422,
}


class EvidenceRefBody(BaseModel):
    """Run-backed provenance item supplied when creating a workspace memory."""

    kind: str
    run_id: str
    tool: str | None = None
    metric_id: str | None = None
    metric_value: int | float | None = None
    constraint: dict[str, Any] | None = None


class MemoryCreateBody(BaseModel):
    """Payload for creating a new memory entry from Settings or AutoSearch."""

    description: str
    body: str
    evidence: list[EvidenceRefBody] | None = None


class MemoryUpdateBody(BaseModel):
    """Payload for optimistic-concurrency updates to a memory entry."""

    description: str
    body: str
    updated_at: str


def _http_error(exc: store.MemoryStoreError) -> HTTPException:
    return HTTPException(
        status_code=_ERROR_STATUS.get(exc.code, 400),
        detail={"code": exc.code, "message": exc.message, "next_step": exc.next_step},
    )


def _as_dict(
    entry: store.MemoryEntry,
    *,
    source_thread_exists: bool,
    include_body: bool = False,
    evidence_status: evidence.EvidenceStatus = "valid",
) -> dict[str, object]:
    payload: dict[str, object] = {
        "scope": entry.scope,
        "name": entry.name,
        "description": entry.description,
        "created_at": entry.created_at,
        "updated_at": entry.updated_at,
        "written_by": entry.written_by,
        "source_thread": entry.source_thread,
        "source_thread_exists": source_thread_exists,
        "size_bytes": entry.size_bytes,
        "stale": entry.stale,
        "evidence": [ref.to_dict() for ref in entry.evidence],
        "evidence_status": evidence_status,
    }
    if include_body:
        payload["body"] = entry.body
    return payload


async def _resolve_thread_workspace(thread_id: str | None) -> str:
    """Resolve a thread's bound workspace from ThreadStore; fail closed with 400."""
    if not thread_id or not thread_id.strip():
        raise HTTPException(
            status_code=400,
            detail={
                "code": "WORKSPACE_NOT_SELECTED",
                "message": "thread_id is required to access workspace memory.",
                "next_step": "Provide an active thread_id bound to a workspace.",
            },
        )
    ts = get_thread_store()
    await ts.initialize()
    record = await ts.get_thread(thread_id)
    if record is None or not record.workspace_root:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "WORKSPACE_NOT_SELECTED",
                "message": "Conversation does not exist or has no bound workspace.",
                "next_step": "Select a conversation with a workspace or use scope='user'.",
            },
        )
    return record.workspace_root


async def _workspace_for_scope(scope: str, thread_id: str | None) -> str | None:
    if scope != "workspace":
        return None
    return await _resolve_thread_workspace(thread_id)


def _list_all(workspace: str | None) -> list[store.MemoryEntry]:
    items = list(store.list_memories("user"))
    if workspace:
        items.extend(store.list_memories("workspace", workspace))
    items.sort(key=lambda e: (e.updated_at, e.name), reverse=True)
    return items


async def _thread_exists(thread_id: str | None) -> bool:
    if not thread_id:
        return False
    ts = get_thread_store()
    return await ts.get_thread(thread_id) is not None


async def _resolve_thread_existence(entries: list[store.MemoryEntry]) -> dict[str, bool]:
    thread_ids = {e.source_thread for e in entries if e.source_thread}
    if not thread_ids:
        return {}
    ts = get_thread_store()
    return {tid: (await ts.get_thread(tid)) is not None for tid in thread_ids}


async def list_memories(
    thread_id: str | None = Query(
        default=None,
        description="Optional thread ID; include its bound workspace memories when given",
    ),
) -> dict[str, object]:
    """List user memories, plus the given thread's workspace memories when thread_id is set."""
    ws = await _resolve_thread_workspace(thread_id) if thread_id is not None else None
    try:
        items = await asyncio.to_thread(_list_all, ws)
    except store.MemoryStoreError as exc:
        raise _http_error(exc) from exc
    exists_map = await _resolve_thread_existence(items)
    js = get_job_store() if any(m.evidence for m in items) else None
    statuses = await evidence.statuses_for_entries(js, ws, items)
    return {
        "memories": [
            _as_dict(
                m,
                source_thread_exists=exists_map.get(m.source_thread or "", False),
                evidence_status=statuses.get((m.scope, m.name), "valid"),
            )
            for m in items
        ]
    }


async def read_memory(
    scope: str,
    name: str,
    thread_id: str | None = Query(
        default=None,
        description="Thread ID whose bound workspace is queried when scope is workspace",
    ),
) -> dict[str, object]:
    """Read a single memory's metadata and full body."""
    ws = await _workspace_for_scope(scope, thread_id)
    try:
        entry = await asyncio.to_thread(store.read, scope, name, ws)
    except store.MemoryStoreError as exc:
        raise _http_error(exc) from exc
    exists = await _thread_exists(entry.source_thread)
    js = get_job_store() if entry.evidence else None
    ev_status = await evidence.check_evidence_status(js, ws, entry.evidence)
    return _as_dict(entry, source_thread_exists=exists, include_body=True, evidence_status=ev_status)


async def create_memory(
    scope: str,
    name: str,
    payload: MemoryCreateBody,
    thread_id: str | None = Query(
        default=None,
        description="Thread ID whose bound workspace receives the entry when scope is workspace",
    ),
) -> dict[str, object]:
    """Create a user-authored memory entry, validating any run evidence before writing."""
    if scope not in store.VALID_SCOPES:
        raise _http_error(
            store.MemoryStoreError(
                "MEMORY_BAD_SCOPE",
                f"Invalid memory scope {scope!r}.",
                "Use scope='user' or scope='workspace'.",
            )
        )
    ws = await _workspace_for_scope(scope, thread_id)
    validated: tuple[store.EvidenceRef, ...] = ()
    try:
        if payload.evidence:
            if scope == "user":
                raise store.MemoryStoreError(
                    "MEMORY_BAD_EVIDENCE",
                    "User-scope memory cannot carry run evidence.",
                    "Write run-backed conclusions to scope='workspace' instead.",
                )
            raw_refs = [item.model_dump() for item in payload.evidence]
            validated = await evidence.validate_evidence(get_job_store(), ws, raw_refs)
        entry = await asyncio.to_thread(
            store.create,
            scope,
            name,
            payload.description,
            payload.body,
            workspace_root=ws,
            origin=store.WriteOrigin(written_by="user", source_thread=None, evidence=validated),
        )
    except store.MemoryStoreError as exc:
        raise _http_error(exc) from exc
    return _as_dict(entry, source_thread_exists=False, include_body=True, evidence_status="valid")


async def update_memory(
    scope: str,
    name: str,
    payload: MemoryUpdateBody,
    thread_id: str | None = Query(
        default=None,
        description="Thread ID whose bound workspace is updated when scope is workspace",
    ),
) -> dict[str, object]:
    """Update an existing memory entry with optimistic concurrency on updated_at."""
    ws = await _workspace_for_scope(scope, thread_id)
    try:
        entry = await asyncio.to_thread(
            store.update,
            scope,
            name,
            payload.description,
            payload.body,
            expected_updated_at=payload.updated_at,
            workspace_root=ws,
        )
    except store.MemoryStoreError as exc:
        raise _http_error(exc) from exc
    js = get_job_store() if entry.evidence else None
    ev_status = await evidence.check_evidence_status(js, ws, entry.evidence)
    return _as_dict(entry, source_thread_exists=False, include_body=True, evidence_status=ev_status)


async def delete_memory(
    scope: str,
    name: str,
    thread_id: str | None = Query(
        default=None,
        description="Thread ID whose bound workspace entry is deleted when scope is workspace",
    ),
) -> dict[str, object]:
    """Permanently delete a memory entry."""
    ws = await _workspace_for_scope(scope, thread_id)
    try:
        await asyncio.to_thread(store.delete, scope, name, workspace_root=ws)
    except store.MemoryStoreError as exc:
        raise _http_error(exc) from exc
    return {"deleted": True, "scope": scope, "name": name}


router.add_api_route("", list_memories, methods=["GET"])
router.add_api_route("/{scope}/{name}", read_memory, methods=["GET"])
router.add_api_route("/{scope}/{name}", create_memory, methods=["POST"], status_code=201)
router.add_api_route("/{scope}/{name}", update_memory, methods=["PUT"])
router.add_api_route("/{scope}/{name}", delete_memory, methods=["DELETE"])
