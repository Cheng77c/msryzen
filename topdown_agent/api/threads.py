"""/threads endpoints — per-thread workspace and data directories.

Thread config lifecycle:
    GET  /threads/{id}              → current workspace + data directories (or null)
    PUT  /threads/{id}/workspace    → workspace selection; fixed once the conversation has messages
    POST /threads/{id}/data-roots   → register data directories outside the workspace (L9 §3.2)
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import stat
import sys
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from topdown_agent.api.idents import reject_bad_path_idents

from topdown_agent.api.deps import get_thread_store
from topdown_agent.config.settings import studio_workspace
from topdown_agent.runtime import deletion_gate
from topdown_agent.path_bounds import str_within
from topdown_agent.workspace import WorkspaceNotSelectedError
from topdown_agent.workspace.paths import resolve_host

router = APIRouter(dependencies=[Depends(reject_bad_path_idents)])


#: LangGraph's thread columns minus the two heavy ones: ``values`` is the whole
#: conversation state and ``interrupts`` can embed message-sized payloads.
_THREAD_LIGHT_FIELDS = [
    "thread_id", "created_at", "updated_at", "state_updated_at",
    "metadata", "config", "status",
]


async def _langgraph_thread(request: Request) -> dict:
    """LangGraph's own record of this thread, without ``values``, or {} when it
    has none.

    Goes through the search handler with ``select`` rather than LangGraph's
    ``GET /threads/{id}``: that one loads the whole state (14 MB on the cai2019
    BU thread, ~0.5 s of the server's single event loop) only for the caller to
    drop it. ``select`` keeps the columns out of the read altogether.
    """
    body = json.dumps({
        "ids": [request.path_params["thread_id"]], "limit": 1,
        "select": _THREAD_LIGHT_FIELDS,
    }).encode()
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    try:
        # Imported here: outside a LangGraph server (tests, tools) these read a
        # server config that is not there; this route then answers with ours only.
        from langgraph_api.api.threads import search_threads
        from langgraph_api.route import ApiRequest
        response = await search_threads(ApiRequest(request.scope, receive))
    except Exception:  # not a LangGraph thread (yet), or not a UUID
        return {}
    if getattr(response, "status_code", 200) != 200:
        return {}
    try:
        rows = json.loads(bytes(response.body))
    except (AttributeError, ValueError, TypeError):
        return {}
    return rows[0] if isinstance(rows, list) and rows and isinstance(rows[0], dict) else {}


@router.get("/thread-workspaces")
async def list_thread_workspaces(request: Request) -> JSONResponse:
    """thread_id → workspace path, for grouping the sidebar by project."""
    from topdown_agent.api.thread_gate import _DEMO_UNAVAILABLE, DemoSearchGate
    from topdown_agent.runtime.demo_presets import DemoConfigError
    from topdown_agent.workspace import read_roots

    try:
        allowed = await DemoSearchGate.allowed_threads(request.scope)
    except DemoConfigError:
        return JSONResponse(json.loads(_DEMO_UNAVAILABLE[1]), status_code=_DEMO_UNAVAILABLE[0])
    if allowed is not None and not allowed:
        return JSONResponse({})
    store = get_thread_store()
    await store.initialize()
    workspaces = await store.list_workspaces()
    if allowed is None:
        return JSONResponse(workspaces)
    return JSONResponse({
        tid: ws for tid, ws in workspaces.items()
        if read_roots.thread_identity(tid) in allowed
    })


def _is_slash_root(path: str) -> bool:
    return bool(path) and not path.strip("\\/")


def _directory_error(path: object) -> tuple[str, str | None] | None:
    """Same checks as ``put_workspace``: a non-empty path to an existing directory."""
    if not isinstance(path, str) or not path:
        return "path is required", None
    if _is_slash_root(path):
        return f"Path is a filesystem root: {path}", None
    candidate = Path(path).expanduser()
    if not candidate.exists():
        return f"Path does not exist: {path}", None
    if not candidate.is_dir():
        return f"Path is not a directory: {path}", None
    resolved = candidate.resolve()
    if resolved.parent == resolved:
        return f"Path is a filesystem root: {path}", None
    return None


def _directory_response(error: tuple[str, str | None]) -> JSONResponse:
    body: dict[str, str] = {"error": error[0]}
    if error[1]:
        body["code"] = error[1]
    return JSONResponse(body, status_code=400)


@router.get("/projects")
async def list_projects(request: Request) -> JSONResponse:
    """Project folders added from the sidebar (shown even while they hold no thread)."""
    from topdown_agent.api.thread_gate import _DEMO_UNAVAILABLE, DemoSearchGate
    from topdown_agent.runtime.demo_presets import DemoConfigError
    from topdown_agent.workspace import read_roots

    try:
        allowed = await DemoSearchGate.allowed_threads(request.scope)
    except DemoConfigError:
        return JSONResponse(json.loads(_DEMO_UNAVAILABLE[1]), status_code=_DEMO_UNAVAILABLE[0])
    if allowed is not None and not allowed:
        return JSONResponse([])
    store = get_thread_store()
    await store.initialize()
    projects = await store.list_projects()
    if allowed is None:
        return JSONResponse(projects)
    workspaces = await store.list_workspaces()
    roots = await asyncio.to_thread(lambda: {
        os.path.realpath(ws) for tid, ws in workspaces.items()
        if ws and read_roots.thread_identity(tid) in allowed})
    return JSONResponse(await asyncio.to_thread(lambda: [p for p in projects if os.path.realpath(p["path"]) in roots]))


@router.post("/projects")
async def add_project(request: Request) -> JSONResponse:
    """Register a project folder. Body: {"path": "/abs/dir"}."""
    body = await request.json()
    path = body.get("path") if isinstance(body, dict) else None
    error = await asyncio.to_thread(_directory_error, path)
    if error:
        return _directory_response(error)
    store = get_thread_store()
    await store.initialize()
    project = await store.add_project(path)
    return JSONResponse(await _with_wide_warning(project, project["path"], "项目"), status_code=201)


@router.delete("/projects")
async def remove_project(path: str = "") -> JSONResponse:
    """Remove a project from the sidebar (``?path=``). Deletes neither the folder nor its threads."""
    if not path:
        return JSONResponse({"error": "path is required"}, status_code=400)
    store = get_thread_store()
    await store.initialize()
    await store.remove_project(path)
    return JSONResponse({"path": path})


@router.get("/threads/{thread_id}")
async def get_thread(thread_id: str, request: Request) -> JSONResponse:
    """Fetch a thread's workspace, data directories and UI metadata.

    If the thread has not configured a workspace yet, returns
    ``{"workspace": null, "data_roots": [], "panel_type": "top-down"}``.

    This route shadows LangGraph's ``GET /threads/{thread_id}`` (custom routes
    come first), so LangGraph's own fields — ``metadata`` (the model picker's
    ``model_id``), ``status``... but not the state ``values`` — are merged in; before, the SDK's
    ``client.threads.get`` saw no metadata and the selection read as unset.
    """
    if deletion_gate.is_deleted(thread_id):
        # A tombstone (P0-11): not an empty shell that looks like a fresh conversation.
        return JSONResponse({"code": "THREAD_DELETED", "message": f"conversation {thread_id} was deleted",
                             "details": []}, status_code=410)
    store = get_thread_store()
    await store.initialize()
    record = await store.get_thread(thread_id)
    data_roots = await store.data_roots(thread_id)
    # Not ``values``: the whole conversation state. Callers read ``metadata``;
    # merging it made every config/panel lookup carry 14 MB on the cai2019 BU
    # thread (three of them on each page load, ~12 s each over the network).
    core = await _langgraph_thread(request)
    return JSONResponse({
        **core,
        "thread_id": thread_id,
        "workspace": record.workspace_root if record and record.workspace_root else None,
        "data_roots": data_roots,
        "panel_type": record.panel_type if record else "top-down",
    })


async def _langgraph_patch_thread(request: Request, raw: bytes):
    """LangGraph's own thread PATCH, fed the body this route already read."""
    from langgraph_api.api.threads import patch_thread as core_patch_thread
    from langgraph_api.route import ApiRequest

    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    return await core_patch_thread(ApiRequest(request.scope, receive))


@router.patch("/threads/{thread_id}")
async def patch_thread(thread_id: str, request: Request) -> JSONResponse:
    """Patch UI-side thread metadata (panel_type), or LangGraph's own thread fields.

    Body: {"panel_type": "top-down" | "bottom-up"}

    Idempotent. A thread gets its row when its workspace is selected; before
    that the preference is not stored and the answer is 409
    ``WORKSPACE_NOT_SELECTED`` (``GET`` then reports the default panel).

    This route shadows LangGraph's ``PATCH /threads/{thread_id}``: the server
    puts custom routes before its own. A body without ``panel_type`` (the SDK's
    ``client.threads.update(id, {"metadata": ...})``, which the model picker
    uses to store ``model_id``) is handed to LangGraph's own handler with the
    same bytes; before, it was answered 400 and the selection never stuck.
    """
    raw = await request.body()
    body = json.loads(raw or b"{}")
    if isinstance(body, dict) and "panel_type" not in body:
        return await _langgraph_patch_thread(request, raw)
    panel_type = body.get("panel_type") if isinstance(body, dict) else None
    if panel_type not in ("top-down", "bottom-up"):
        return JSONResponse(
            {"error": "panel_type must be 'top-down' or 'bottom-up'"},
            status_code=400,
        )

    store = get_thread_store()
    await store.initialize()
    try:
        record = await store.set_panel_type(thread_id, panel_type)
    except WorkspaceNotSelectedError as exc:
        return JSONResponse({"code": "WORKSPACE_NOT_SELECTED", "message": str(exc), "details": []},
                            status_code=409)
    return JSONResponse({
        "thread_id": record.thread_id,
        "panel_type": record.panel_type,
    })


# ── conversation name (design tab-session-naming-a §4.3) ─────────────────────


def _title_model():
    from topdown_agent.models.factory import get_model

    return get_model("aux", thinking_off=True)


@router.post("/threads/{thread_id}/title")
async def set_thread_title(thread_id: str, request: Request) -> JSONResponse:
    """Body ``{"title": "..."}``: the user's own name for the conversation (``title_by=user``,
    never overwritten by the automatic one). ``""`` withdraws it: the name is blank again and the
    automatic one may be made on a later turn."""
    from topdown_agent.agent.hooks import thread_title as title_hook
    from topdown_agent.runtime import thread_title as tt

    try:
        body = json.loads(await request.body() or b"{}")
    except ValueError:
        body = None
    raw = body.get("title") if isinstance(body, dict) else None
    if not isinstance(raw, str):
        return JSONResponse({"error": "title must be a string"}, status_code=400)
    if raw == "":
        title, by = "", ""
    else:
        title, by = tt.clean_user_title(raw), tt.BY_USER
        if title is None:
            return JSONResponse({"error": "title must not be blank"}, status_code=400)
    try:
        await tt.write(thread_id, title=title, title_by=by, tries=0 if raw == "" else None)
    except Exception as exc:  # noqa: BLE001
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return JSONResponse({"error": f"thread metadata not writable: {exc}"},
                            status_code=404 if status == 404 else 502)
    title_hook.forget(thread_id)
    return JSONResponse({"title": title, "title_by": by})


@router.post("/threads/{thread_id}/title/regenerate")
async def regenerate_thread_title(thread_id: str) -> JSONResponse:
    """Make the automatic name again now, replacing any (a user's included): ``title_by=model``."""
    from topdown_agent.agent import goal, run_wake
    from topdown_agent.agent.turn_block import is_platform_context
    from topdown_agent.api import thread_messages as tm
    from topdown_agent.runtime import thread_title as tt

    if not tm._checkpoints_db().exists():
        return JSONResponse({"error": "unsupported"}, status_code=501)
    _, messages = await tm.thread_messages_with_tip(thread_id)
    human = [
        m for m in messages
        if m.get("type") == "human"
        and not (
            goal.is_notice(m)
            or run_wake.is_notice(m)
            or is_platform_context(m)
            or (m.get("additional_kwargs") or {}).get("skill_invocation")
        )
    ]
    user_text = next((s for s in (tt.visible_text(m.get("content")).strip() for m in human) if s), "")
    if not user_text:
        return JSONResponse({"error": "nothing to name yet"}, status_code=409)
    reply = next((tt.visible_text(m.get("content")) for m in messages
                  if m.get("type") == "ai" and not m.get("tool_calls")
                  and tt.visible_text(m.get("content")).strip()), "")
    try:
        title = await tt.generate(_title_model(), user_text, reply)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"title generation failed: {exc}"}, status_code=502)
    if not title:
        return JSONResponse({"error": "the model gave no usable title"}, status_code=502)
    try:
        await tt.write(thread_id, title=title, title_by=tt.BY_MODEL)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"error": f"thread metadata not writable: {exc}"}, status_code=502)
    from topdown_agent.agent.hooks import thread_title as title_hook
    title_hook.forget(thread_id)
    return JSONResponse({"title": title, "title_by": tt.BY_MODEL})


async def _new_demo_workspace_allowed(thread_id: str, path: str, workspaces, projects) -> bool:
    from topdown_agent.path_bounds import str_within
    from topdown_agent.runtime import demo_presets
    from topdown_agent.runtime.memory_paths import memory_root
    from topdown_agent.runtime.state_db import state_dir

    try:
        valid_id = str(UUID(thread_id)) == thread_id
    except ValueError:
        valid_id = False
    if not valid_id:
        return False
    config = await asyncio.to_thread(demo_presets.load_config)
    if config is None:
        return False
    def check() -> bool:
        candidate = Path(path).expanduser().resolve()
        deployment = studio_workspace().expanduser().resolve()
        if candidate == deployment or str_within(str(candidate), str(Path(__file__).resolve().parents[2])):
            return False
        from topdown_agent.config import settings as settings_mod

        protected = [demo_presets.managed_root(config).resolve(),
                     *settings_mod.protected_tool_service_paths()]
        protected.append(memory_root().expanduser().resolve())
        state = state_dir().expanduser().resolve()
        protected.extend((state / "secrets" / "models", state / "config" / "models.yaml"))
        protected.extend(Path(p).expanduser().resolve() for p in workspaces.values() if p)
        protected.extend(Path(p["workspace"]).expanduser().resolve()
                         for p in config.presets if p.get("workspace"))
        for key in ("TOPDOWN_TEMPLATES_DIR",):
            if os.environ.get(key):
                protected.append(Path(os.environ[key]).expanduser().resolve())
        for directory in (state,
                          Path(os.environ["STUDIO_DEMO_PRESETS"]).expanduser().resolve().parent):
            if directory != deployment:
                protected.append(directory)
        if any(str_within(str(p), str(candidate)) or str_within(str(candidate), str(p)) for p in protected):
            return False
        if not candidate.is_dir():
            return False
        if not str_within(str(deployment), str(candidate)):
            return any(candidate == Path(p["path"]).expanduser().resolve() for p in projects if p.get("path"))
        with os.scandir(candidate) as entries:
            return next(entries, None) is None

    return await asyncio.to_thread(check)


@router.post("/threads/{thread_id}/workspace")
async def create_demo_workspace(thread_id: str, request: Request) -> JSONResponse:
    """Allocate an empty, session-owned workspace for a demo conversation."""
    if not os.environ.get("STUDIO_DEMO_PRESETS"):
        return JSONResponse({"detail": "Method Not Allowed"}, status_code=405, headers={"Allow": "PUT"})
    try:
        if str(UUID(thread_id)) != thread_id:
            raise ValueError("non-canonical id")
    except ValueError:
        return JSONResponse({"error": "Invalid session"}, status_code=400)

    from topdown_agent.api import demo_presets as demo_api
    from topdown_agent.api import uploads
    from topdown_agent.path_bounds import path_key, str_within
    from topdown_agent.runtime import demo_presets
    from topdown_agent.runtime.thread_store import DemoWorkspaceLimitError
    from topdown_agent.service.tool_settings import REGISTRY_DIRNAME

    created = None
    destination = None

    def remove_empty_created() -> None:
        if created is None or destination is None:
            return
        try:
            current = destination.lstat()
            if not stat.S_ISDIR(current.st_mode) or not os.path.samestat(created, current):
                return
            for made in (destination / REGISTRY_DIRNAME, *(destination / REGISTRY_DIRNAME).parents):
                with contextlib.suppress(FileNotFoundError):
                    made.rmdir()
                if made == destination:
                    break
        except OSError:
            pass  # Keep anything that is no longer the empty directory we made.

    try:
        try:
            config = await asyncio.to_thread(demo_presets.load_config)
        except demo_presets.DemoConfigError:
            return JSONResponse(
                {"code": "DEMO_CONFIG_UNAVAILABLE", "error": "demo configuration is unavailable"},
                status_code=503,
            )
        if config is None:
            return JSONResponse(
                {"code": "DEMO_CONFIG_UNAVAILABLE", "error": "demo configuration is unavailable"},
                status_code=503,
            )
        root = demo_presets.managed_root(config)
        destination = root / thread_id

        store = get_thread_store()
        await store.initialize()

        existing = await store.get_thread(thread_id)
        already_ready = False
        if existing and existing.workspace_root:
            if (
                await store.is_demo(thread_id)
                and await asyncio.to_thread(
                    lambda: path_key(existing.workspace_root) == path_key(destination)
                    and not root.is_symlink() and not destination.is_symlink() and destination.is_dir()
                )
            ):
                already_ready = True

        scheduler = getattr(request.app.state, "demo_scheduler", None)
        reserved_addr: str | None = None
        committed = False
        if not already_ready:
            def _insufficient_disk() -> bool:
                probe = destination
                while not probe.exists() and probe.parent != probe:
                    probe = probe.parent
                return uploads.shutil.disk_usage(probe).free < uploads.DEMO_DISK_RESERVE

            if await asyncio.to_thread(_insufficient_disk):
                return JSONResponse(
                    {
                        "code": "DEMO_DISK_FULL",
                        "error": "Insufficient server disk space to create a workspace. Please try again later.",
                    },
                    status_code=507,
                )
            if scheduler is not None:
                source_address = request.client.host if request.client else "unknown"
                try:
                    reserved_addr = await scheduler.reserve_workspace(config, source_address)
                except demo_api.DemoQueueFull:
                    return JSONResponse(
                        {
                            "code": "DEMO_QUEUE_FULL",
                            "error": "The demo queue is full. Please try again later.",
                        },
                        status_code=429,
                    )
                except demo_api.DemoWorkspaceRateLimit:
                    return JSONResponse(
                        {
                            "code": "DEMO_WORKSPACE_RATE_LIMIT",
                            "error": "Too many workspaces created from this address. Please try again later.",
                        },
                        status_code=429,
                    )

        async def validate(existing, workspaces, _projects):

            def prepare() -> bool:
                nonlocal created
                if any(
                    tid != thread_id and path and (
                        str_within(str(destination), str(Path(path).expanduser().resolve()))
                        or str_within(str(Path(path).expanduser().resolve()), str(destination))
                    ) for tid, path in workspaces.items()
                ):
                    return False
                root.mkdir(parents=True, exist_ok=True)
                if root.is_symlink() or not root.is_dir() or root.resolve() != root:
                    return False
                if existing and existing.workspace_root:
                    return (path_key(existing.workspace_root) == path_key(destination)
                            and not destination.is_symlink() and destination.is_dir())
                try:
                    destination.mkdir()
                except FileExistsError:   # a second check of this claim finds the folder it made
                    if created is None or not os.path.samestat(created, destination.lstat()):
                        return False
                created = destination.lstat()
                if root.is_symlink() or destination.resolve() != destination:
                    remove_empty_created()
                    return False
                (destination / REGISTRY_DIRNAME).mkdir(parents=True, exist_ok=True)
                return True

            return await asyncio.to_thread(prepare)

        try:
            try:
                record = await store.claim_demo_workspace(
                    thread_id,
                    str(destination),
                    validate,
                    mark_demo=True,
                    max_demo_workspaces=None if already_ready else config.max_workspaces,
                    cleanup=lambda: asyncio.to_thread(remove_empty_created),
                )
            except DemoWorkspaceLimitError:
                return JSONResponse(
                    {
                        "code": "DEMO_WORKSPACE_LIMIT",
                        "error": "The demo server workspace limit has been reached. Please try again later.",
                    },
                    status_code=429,
                )
            if record is None:
                await asyncio.to_thread(remove_empty_created)
                return JSONResponse({"error": "workspace is not available"}, status_code=409)
            committed = created is not None
            return JSONResponse({"thread_id": record.thread_id, "workspace": record.workspace_root})
        finally:
            if reserved_addr is not None and scheduler is not None:
                await asyncio.shield(
                    scheduler.finish_workspace(
                        reserved_addr, commit=committed, ttl_seconds=config.request_ttl_seconds
                    )
                )
    except Exception:  # noqa: BLE001 — an unavailable workspace cannot be created
        await asyncio.to_thread(remove_empty_created)
        return JSONResponse({"error": "session is unavailable"}, status_code=503)


@router.put("/threads/{thread_id}/workspace")
async def put_workspace(thread_id: str, request: Request) -> JSONResponse:
    """One-shot register the thread's workspace directory.

    Body: {"path": "/abs/path/to/dir"}
    """
    body = await request.json()
    path = body.get("path")
    if not isinstance(path, str) or not path:
        return JSONResponse({"error": "path is required"}, status_code=400)

    if os.environ.get("STUDIO_DEMO_PRESETS"):
        from topdown_agent.path_bounds import path_key

        try:
            store = get_thread_store()
            await store.initialize()
            directory_error = None

            async def validate(existing, workspaces, projects):
                nonlocal directory_error
                if existing is None or not existing.workspace_root:
                    same = await _new_demo_workspace_allowed(thread_id, path, workspaces, projects)
                else:
                    same = await asyncio.to_thread(
                        lambda: path_key(Path(path).expanduser().resolve())
                        == path_key(Path(existing.workspace_root).expanduser().resolve())
                    )
                if same:
                    directory_error = await asyncio.to_thread(_directory_error, path)
                return same and directory_error is None

            record = await store.claim_demo_workspace(thread_id, path, validate)
        except Exception:  # noqa: BLE001 — an unavailable workspace cannot be changed
            return JSONResponse({"error": "session is unavailable"}, status_code=503)
        if directory_error:
            return _directory_response(directory_error)
        if record is None:
            return JSONResponse({"error": "workspace is not available"}, status_code=403)
        return JSONResponse({"thread_id": record.thread_id, "workspace": record.workspace_root})

    return await _select_workspace(thread_id, path)


async def _select_workspace(thread_id: str, path: str) -> JSONResponse:
    """The non-demo selection: a directory check, the lock once the conversation has run."""
    error = await asyncio.to_thread(_directory_error, path)
    if error:
        return _directory_response(error)
    candidate = Path(path).expanduser()

    store = get_thread_store()
    await store.initialize()
    if await _workspace_locked(store, thread_id, candidate):
        return JSONResponse(
            {"error": "the conversation already has messages; its workspace cannot change",
             "code": "WORKSPACE_LOCKED"}, status_code=409)
    record = await store.set_workspace(thread_id, str(candidate))
    body = {"thread_id": record.thread_id, "workspace": record.workspace_root}
    return JSONResponse(await _with_wide_warning(body, record.workspace_root, "工作区"))


async def _with_wide_warning(body: dict, resolved: str, usage: str) -> dict:
    """``body`` with a ``WIDE_DIRECTORY`` warning when ``resolved`` is a wide folder (L9 §3.1)."""
    warning = await asyncio.to_thread(_wide_directory_warning, resolved, usage)
    return {**body, "warnings": [warning]} if warning else body


async def _workspace_locked(store, thread_id: str, candidate: Path) -> bool:
    """A different workspace for a conversation that has messages (L9 §2.4).

    Stored paths are relative to the workspace root, so moving it would point them
    elsewhere; the first selection and re-selecting the same folder stay allowed.
    """
    from topdown_agent.agent.checkpointer import _checkpoints_db_path
    from topdown_agent.api import thread_messages

    existing = await store.get_thread(thread_id)
    if existing is None:
        return False
    resolved = await asyncio.to_thread(lambda: str(candidate.resolve()))
    if resolved == existing.workspace_root:
        return False
    if not await asyncio.to_thread(Path(_checkpoints_db_path()).is_file):
        return False    # no checkpoint database yet: no conversation has run
    return await thread_messages.thread_tip(thread_id) is not None


def _directory_for_resolved_target(resolved: Path, workspace: str, path: str) -> tuple[str | None, str | None]:
    if resolved.parent == resolved:
        return None, f"Path is a filesystem root: {path}"
    if str_within(workspace, str(resolved)):
        return None, None
    if resolved.is_dir() and resolved.suffix.lower() != ".d":
        directory = resolved
    elif resolved.is_dir() or resolved.is_file():
        directory = resolved.parent
    else:
        return None, f"Path is not a file or directory: {path}"
    if directory.parent == directory:
        return None, f"Path is in the filesystem root: {path}"
    return str(directory), None


def _data_directories(paths: list[str], workspace: str) -> tuple[list[str], str | None]:
    """The directories to register for ``paths``: ``([realpath], first error)`` (U-019 Q-4).

    A path inside the workspace needs nothing; a file or a Bruker ``.d`` data unit
    registers the directory holding it; any other directory registers itself. The
    file-system root is refused. A relative path is relative to the workspace and
    must stay inside it. Resolved once, here, so a link swapped in later changes
    nothing that was stored.
    """
    out: list[str] = []
    for path in paths:
        if _is_slash_root(path):
            return [], f"Path is a filesystem root: {path}"
        try:
            given = Path(path).expanduser()
            resolved = resolve_host(Path(workspace) / given)
            exists = resolved.exists()
        except (OSError, RuntimeError, ValueError):
            return [], f"Path does not exist: {path}"
        if not exists:
            return [], f"Path does not exist: {path}"
        if not given.is_absolute() and not str_within(workspace, str(resolved)):
            return [], f"Relative path leads outside the workspace: {path}; give an absolute path"
        directory, err = _directory_for_resolved_target(resolved, workspace, path)
        if err is not None:
            return [], err
        if directory is not None:
            out.append(directory)
    return list(dict.fromkeys(out)), None


def _wide_directory_warning(resolved: str, usage: str = "数据目录") -> dict | None:
    """A directory that covers far more than one data folder, or None.

    ``usage`` names what the directory is registered as, for the message."""
    import ntpath
    p = Path(resolved)
    home = Path.home().resolve()
    wide = (
        p == home or p in home.parents or os.path.ismount(resolved)
        or (resolved.startswith("\\\\") and len(ntpath.splitdrive(resolved)[1].strip("\\")) == 0)
    )
    if not wide:
        return None
    return {"code": "WIDE_DIRECTORY", "path": resolved,
            "message": f"该目录范围很宽，将整个登记为{usage}：{resolved}"}


@router.post("/threads/{thread_id}/data-roots")
async def post_data_roots(thread_id: str, request: Request) -> JSONResponse:
    """Add data directories outside the workspace to this thread's project (L9 §3.2).

    Body: {"paths": ["/abs/a", "/abs/b.d", ...]}. Registration only: reading outside
    the workspace needs no grant. Every path must exist; one bad path rejects the
    whole request. 409 ``WORKSPACE_NOT_SELECTED`` when the thread has no workspace.
    """
    body = await request.json()
    paths = body.get("paths") if isinstance(body, dict) else None
    if not isinstance(paths, list) or not paths or not all(isinstance(p, str) and p for p in paths):
        return JSONResponse({"error": "paths is required"}, status_code=400)
    store = get_thread_store()
    await store.initialize()
    record = await store.get_thread(thread_id)
    if record is None:
        return JSONResponse({"error": f"conversation {thread_id} has no workspace",
                             "code": "WORKSPACE_NOT_SELECTED"}, status_code=409)
    directories, error = await asyncio.to_thread(_data_directories, paths, record.workspace_root)
    if error:
        return JSONResponse({"error": error}, status_code=400)
    try:
        data_roots = await store.add_data_roots(thread_id, directories)
    except WorkspaceNotSelectedError as exc:
        return JSONResponse({"error": str(exc), "code": "WORKSPACE_NOT_SELECTED"}, status_code=409)
    warnings = [w for d in directories for w in [await asyncio.to_thread(_wide_directory_warning, d)] if w]
    body_out: dict = {"data_roots": data_roots}
    if warnings:
        body_out["warnings"] = warnings
    return JSONResponse(body_out, status_code=201)


@router.post("/threads/{thread_id}/stop")
async def stop_thread(thread_id: str) -> JSONResponse:
    """Stop the conversation's current request and interrupt live runs."""
    from topdown_agent.agent import thread_stop

    if deletion_gate.is_deleted(thread_id):
        return JSONResponse(
            {"code": "THREAD_DELETED", "message": f"conversation {thread_id} was deleted", "details": []},
            status_code=410,
        )
    aborted = await thread_stop.stop_by_user(thread_id)
    if aborted is None:
        return JSONResponse(
            {"code": "THREAD_NOT_FOUND", "message": f"no conversation {thread_id}", "details": []},
            status_code=404,
        )
    if "langgraph_api.server" in sys.modules:
        try:
            from langgraph_sdk import get_client

            from topdown_agent.api.desktop_token import internal_client_headers

            client = get_client(url=None, headers=internal_client_headers())
            for status_val in ("running", "pending"):
                active = await client.runs.list(thread_id, status=status_val, limit=20)
                for r in active:
                    rid = str(r.get("run_id") or "")
                    if rid:
                        with contextlib.suppress(Exception), thread_stop.internal_cancel(thread_id, rid):
                            await client.runs.cancel(thread_id, rid, action="interrupt")
        except Exception:
            pass
    return JSONResponse({
        "thread_id": thread_id,
        "stopped": await thread_stop.is_stopped(thread_id),
        "aborted_in_process": aborted,
    })
