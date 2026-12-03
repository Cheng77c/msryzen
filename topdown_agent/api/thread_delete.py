"""Conversation deletion endpoints (P0-11, DEC-016 / DEC-041).

    GET  /threads/deletions                 conversations being deleted (list filter)
    GET  /threads/{id}/deletion-preview     what would go, what stays
    POST /threads/{id}/delete               delete it with {"confirmed": true}
    GET  /threads/{id}/deletion-status      where a deletion is (poll after a 202)
    POST /threads/search                    LangGraph's search minus those being deleted

Deletion is ``POST .../delete`` and not ``DELETE /threads/{id}``: the last step
of a deletion calls LangGraph's own ``DELETE /threads/{id}``, and a custom route
on that path would shadow it.

Contract (for the UI card)
--------------------------
Every error is ``{"code": str, "message": str, "details": [ {kind, id, status, message} | ... ]}``.
Codes: 400 BAD_THREAD_ID, INVALID_THREAD_ID, CONFIRMATION_REQUIRED; 404 THREAD_NOT_FOUND (preview of a conversation that
exists nowhere); 409 RUN_NOT_STOPPABLE (details: {kind: node|agent_run|registration|autosearch,
id, status, message}), CROSS_SESSION_REFERENCE (details: {kind: path|..., sessions, path|node_id,
detail}), ALREADY_DELETING, CHANGED_DURING_DELETE, THREAD_DELETING, THREAD_DELETED (any write into
such a conversation); 500 INTERNAL_ERROR. Nothing was deleted in any 4xx/409 answer.

Success, always ``{"status", "thread_id", ...}``:
* 200 ``deleted`` (+ ``refused``: [{path, reason}] paths the queue refused or gave up on: NOT deleted)
* 202 ``cleaning`` (rows gone; ``files_left``, ``remaining`` paths, ``pending`` reasons) or
  ``stopping`` (still stopping runs). Poll ``GET /threads/{id}/deletion-status``:
  ``{state: none|stopping|cleaning|deleted|refused, ...}``; ``refused`` carries the code/message/details
  of the refusal that happened after the 202.

Gate: a conversation being deleted or deleted refuses EVERY write into it, LangGraph's own routes
included (409 THREAD_DELETING / THREAD_DELETED). That includes the POSTs LangGraph uses for reads
(``/threads/{id}/history``, ``/state/checkpoint``): the UI must not poll them for such a conversation.
A route marked "none" in ``thread_gate.ROUTES`` is still refused when its path or query names such a
conversation. A required thread_id that is empty is 400 INVALID_THREAD_ID, so a screen with no
conversation yet must not submit. References that are relative paths or symlink aliases are not
recognised when checking whether another conversation uses a file (known gap).

Duration: the request waits at most 2 s, then answers 202. Worst case behind the 202, the stop phase
is bounded by ~30 s per stage (agent runs, node close-out per node, registrations, AutoSearch runners);
the file cleanup by the size of the directories and, on Windows, 3 s per busy file with at most 5
tries per start. The UI should poll the status endpoint and must not time out the request itself.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel

router = APIRouter()


def default_services() -> sdel.Services:
    """The live process's services. Here and not in runtime/: it reaches the api
    layer's job / sweep manager registry (runtime/ must not import api/)."""
    from topdown_agent.agent import run_wake
    from topdown_agent.api import deps
    from topdown_agent.config.settings import studio_workspace
    from topdown_agent.runtime.state_db import get_job_store
    from topdown_agent.workspace import layout

    client = run_wake._client() if run_wake.available() else None
    root = str(studio_workspace() / layout.PRODUCT_RUNS_DIR)
    return sdel.Services(get_job_store(), client=client, get_job_manager=deps.get_job_manager,
                         get_sweep_manager=deps.get_sweep_manager, sweep_outputs_root=root)


def get_services() -> sdel.Services:
    return default_services()


def _refusal(exc: sdel.DeletionRefused) -> JSONResponse:
    status = {"BAD_THREAD_ID": 400, "INTERNAL_ERROR": 500}.get(exc.code, 409)
    return JSONResponse({"code": exc.code, "message": exc.message, "details": exc.details},
                        status_code=status)


@router.get("/threads/deletions")
async def list_deletions() -> JSONResponse:
    sv = get_services()
    return JSONResponse({"deletions": await sd.list_pending(sv.store)})


@router.get("/threads/{thread_id}/deletion-preview")
async def deletion_preview(thread_id: str) -> JSONResponse:
    if not sd.is_valid_thread_id(thread_id):
        return _refusal(sdel.DeletionRefused("BAD_THREAD_ID", f"{thread_id!r} is not a valid conversation id"))
    sv = get_services()
    if deletion_gate.is_deleted(thread_id) or await sd.is_tombstoned(sv.store, thread_id):
        return JSONResponse({"code": "THREAD_DELETED", "message": f"conversation {thread_id} was deleted",
                             "details": []}, status_code=410)
    out = await sdel.preview(sv, thread_id)
    if not await _exists(sv, thread_id, out):
        return JSONResponse({"code": "THREAD_NOT_FOUND", "message": f"no conversation {thread_id}",
                             "details": []}, status_code=404)
    return JSONResponse(out)


async def _exists(sv, thread_id: str, preview: dict) -> bool:
    """A conversation exists if the database holds anything of it, or LangGraph has the thread
    (a chat-only conversation has no database rows)."""
    if preview["will_delete"]["rows"] or preview["deleting"]:
        return True
    if sv.client is None:
        return False
    try:
        await sv.client.threads.get(thread_id)
        return True
    except Exception:  # noqa: BLE001
        return False


@router.get("/threads/{thread_id}/deletion-status")
async def deletion_status(thread_id: str) -> JSONResponse:
    if not sd.is_valid_thread_id(thread_id):
        return _refusal(sdel.DeletionRefused("BAD_THREAD_ID", f"{thread_id!r} is not a valid conversation id"))
    return JSONResponse(await sdel.status(get_services(), thread_id))


async def require_delete_confirmation(request: Request) -> JSONResponse | None:
    """Return a 400 refusal unless the JSON object contains the boolean true."""
    try:
        body = await request.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("confirmed") is True:
        return None
    return JSONResponse({"code": "CONFIRMATION_REQUIRED", "message": "Deletion requires confirmed: true",
                         "details": []}, status_code=400)


@router.post("/threads/{thread_id}/delete")
async def delete_thread(thread_id: str, request: Request) -> JSONResponse:
    refusal = await require_delete_confirmation(request)
    if refusal is not None:
        return refusal
    try:
        out = await sdel.delete(get_services(), thread_id)
    except sdel.DeletionRefused as exc:
        return _refusal(exc)
    except Exception as exc:  # noqa: BLE001 — never a bare 500 without a code
        return JSONResponse({"code": "INTERNAL_ERROR", "message": str(exc), "details": []}, status_code=500)
    result = {"status": out.status, "thread_id": out.thread_id}
    if out.status in ("cleaning", "stopping"):
        result.update(files_left=out.files_left, pending=out.pending, remaining=out.remaining)
        return JSONResponse(result, status_code=202)
    result["refused"] = out.refused
    return JSONResponse(result)


@router.post("/threads/search")
async def search_threads_without_deleting(request: Request):
    """LangGraph's ``POST /threads/search`` (same body, same headers) with the
    conversations being deleted taken out, so the sidebar never shows one."""
    # Imported here: outside a LangGraph server these read a config that is not there.
    from langgraph_api.api.threads import search_threads
    from langgraph_api.route import ApiRequest

    response = await search_threads(ApiRequest(request.scope, request.receive))
    hidden = deletion_gate.snapshot() | deletion_gate.snapshot_deleted()   # being deleted, and tombstoned (a rebuilt zombie)
    if not hidden or getattr(response, "status_code", 200) != 200:
        return response
    try:
        rows = json.loads(bytes(response.body))
    except (AttributeError, ValueError, TypeError):
        return response
    if not isinstance(rows, list):
        return response
    kept = [r for r in rows if not (isinstance(r, dict) and r.get("thread_id") in hidden)]
    if len(kept) == len(rows):
        return response
    headers = {k: v for k, v in response.headers.items()
               if k.lower() not in ("content-length", "content-type")}
    return JSONResponse(kept, headers=headers)
