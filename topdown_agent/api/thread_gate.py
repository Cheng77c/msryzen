"""The write gate (P0-11, DEC-041 item 5).

Every route that writes in the name of a conversation refuses a conversation that is
being deleted or was deleted (409 ``THREAD_DELETING`` / ``THREAD_DELETED``), and a
write that names the conversation with an EMPTY thread_id where one is required is a
parameter error (400 ``INVALID_THREAD_ID``): an empty id used to slip past the gate.

It is an ASGI middleware, so it also covers LangGraph's own routes (run creation on
``/threads/{id}/runs`` ...), as the desktop token gate does. Passed through: the
deletion's own calls (``POST /threads/{id}/delete``, the run cancel and LangGraph's
``DELETE /threads/{id}`` once the confirmed deletion has committed its inventory).

``ROUTES`` classifies EVERY write route of the app by how it names its conversation;
``tests/api/test_thread_gate.py`` walks the route table and fails for a write route that
is not listed, so a new endpoint cannot silently skip the gate.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs
from uuid import UUID

from topdown_agent.agent import thread_stop
from topdown_agent.api.demo_presets import demo_mode_enabled
from topdown_agent.runtime import deletion_gate
from topdown_agent.runtime.demo_presets import DemoConfigError
from topdown_agent.workspace import read_roots

_WRITE = frozenset({"POST", "PUT", "PATCH", "DELETE"})

#: kind: "path"  thread id is a path segment (/threads/{thread_id}/...)
#:       "any"   thread id in the query or the JSON body, when the caller sends one
#:       "strict" like "any" but the id is required: an empty one is a parameter error
#:       "node"  the route names a node; its conversation is the node's lineage root's
#:       "none"  not about a conversation (reason in the text after the colon)
ROUTES: dict[str, str] = {
    "POST /demo-presets/{preset_id}/start": "none: starts a new conversation",
    "POST /nodes/{node_id}/diagnostics": "node",
    "PUT /api/extensions/hooks/{hook_id}/enabled": "none: settings",
    "PUT /api/extensions/mcp-servers/{name}/enabled": "none: settings",
    "POST /api/memory/{scope}/{name}": "any",
    "PUT /api/memory/{scope}/{name}": "none: settings",
    "DELETE /api/memory/{scope}/{name}": "none: settings",
    "PUT /api/model-config/roles/{role}": "none: settings",
    "DELETE /api/model-config/roles/vision": "none: settings",
    "POST /api/model-config/check": "none: settings",
    "POST /api/model-config/remote-models": "none: settings",
    "POST /api/presets": "any",
    "PATCH /api/presets/{scope}/{preset_id}": "any",
    "DELETE /api/presets/{scope}/{preset_id}": "any",
    "POST /api/templates/{template_id}": "any",
    "DELETE /api/templates/{template_id}": "any",
    "POST /api/templates/{template_id}/instantiate": "any",
    "POST /api/tool-trust/programs/confirm": "none: tool trust",
    "POST /api/tool-trust/programs/revoke": "none: tool trust",
    "POST /api/tools/packs": "none: tool packs",
    "POST /api/tools/packs/inspect": "none: tool packs",
    "DELETE /api/tools/packs/{name}": "none: tool packs",
    "PUT /api/tools/{name}/enabled": "any",
    "POST /api/tools/redetect": "none: tool supply",
    "PUT /api/tools/{name}/path": "none: tool supply",
    "DELETE /api/tools/{name}/path": "none: tool supply",
    "PUT /api/tools/{name}/license": "none: tool supply",
    "DELETE /artifacts/{artifact_id}/versions": "any",
    "POST /autosearch": "strict",
    "DELETE /autosearch/{run_id}": "none: acts on a run, which the AutoSearch manager gates",
    "POST /autosearch/{run_id}/abort": "none: stops, never starts",
    "POST /autosearch/{run_id}/pause": "none: stops, never starts",
    "POST /autosearch/{run_id}/resume": "none: the AutoSearch manager gates resume",
    "POST /autosearch/{run_id}/retry-latest-degraded": "none: the AutoSearch manager gates resume",
    "POST /autosearch/{run_id}/steering": "none: run-scoped",
    "POST /dag-snapshots": "strict",
    "DELETE /dag-snapshots": "any",
    "POST /dag-snapshots/v2": "strict",
    "DELETE /dag-tab-runs/{run_id}": "none: run-scoped",
    "GET /dag-compare": "none: a read; with write=true it only writes its own compare files under a run "
                        "directory, and the handler itself refuses a conversation being deleted",
    "POST /dag/preflight": "any",
    "POST /dag/runs/{job_group_id}/cancel": "none: stops, never starts (a deletion's own stop must pass)",
    "POST /dag/runs/{job_group_id}/decision": "none: run-scoped, goes on with a run that already exists (as DELETE /dag-tab-runs)",
    "POST /dag/submit": "strict",
    "POST /datasets/ensure": "strict",
    "POST /drafts": "strict",
    "PATCH /drafts/{node_id}": "node",
    "PATCH /drafts/{node_id}/parents": "node",
    "POST /drafts/{node_id}/run": "node",
    "POST /drafts/{node_id}/run-to-target": "node",
    "PUT /graph-docs": "strict",
    "PATCH /graph-docs": "strict",
    "POST /internal/autosearch-store": "none: the AutoSearch runner's store RPC",
    "POST /list-dir": "none: reads the file system",
    "POST /nodes/batch/delete": "any",
    "POST /nodes/batch/run": "any",
    "DELETE /nodes/{node_id}": "node",
    "POST /nodes/{node_id}/cancel": "none: stops, never starts",
    "POST /nodes/{node_id}/fork": "node",
    "PATCH /nodes/{node_id}/position": "node",
    "POST /nodes/{node_id}/suggest-params": "none: reads",
    "PATCH /nodes/{node_id}/tags": "node",
    "POST /nodes/{parent_node_id}/preflight-suggest-params": "none: reads",
    "PUT /permissions-settings": "none: settings",
    "POST /projects": "none: sidebar projects",
    "POST /sample-manifests": "any",
    "POST /sample-manifests/import": "any",
    "POST /sample-manifests/{manifest_id}/versions": "any",
    "POST /sample-manifests/{manifest_id}/versions/{version}/confirm": "any",
    "POST /sample-manifests/{manifest_id}/versions/{version}/discard": "any",
    "DELETE /projects": "none: sidebar projects",
    "POST /threads/search": "none: a search",
    "PATCH /threads/{thread_id}": "path",
    "POST /threads/{thread_id}/delete": "none: the deletion itself",
    "POST /api/state/legacy-data/delete": "none: state",
    "POST /threads/{thread_id}/data-roots": "path",
    "POST /threads/{thread_id}/title": "path",
    "POST /threads/{thread_id}/title/regenerate": "path",
    "PUT /threads/{thread_id}/goal": "path",
    "PATCH /threads/{thread_id}/goal": "path",
    "DELETE /threads/{thread_id}/goal": "path",
    "POST /threads/{thread_id}/goal/end": "path",
    "POST /threads/{thread_id}/prune": "path",
    "POST /threads/{thread_id}/stop": "path",
    "PUT /threads/{thread_id}/workspace": "path",
    "POST /threads/{thread_id}/workspace": "path",
    "POST /jobs/{run_id}/cancel": "none: stops, never starts",
    "POST /runs/{run_id}/resume": "none: run-scoped, resumes an interrupted workflow",
    "POST /uploads": "any",
    "DELETE /uploads": "any",
    "POST /visualize": "none: renders",
    "POST /visualize/adapt": "any",  # node owner or explicit thread
}

_THREAD_PATH = re.compile(r"^/threads/([^/]+)(/.*)?$")
_RUN_CANCEL = re.compile(r"^/runs/([^/]+)/cancel/?$")
_RUN_CREATE_PATHS = frozenset({"/runs", "/runs/stream", "/runs/wait", "/commands"})
_DAG_RUN = re.compile(r"^/dag/runs/([^/]+)/(?:decision|cancel)/?$")
_RUN_RESUME = re.compile(r"^/runs/([^/]+)/resume/?$")
_JOB_CANCEL = re.compile(r"^/jobs/([^/]+)/cancel/?$")
_AUTOSEARCH = re.compile(r"^/autosearch/([^/]+)(?:/.*)?$")
_MANIFEST = re.compile(r"^/sample-manifests/([^/]+)/versions(?:/(\d+)(?:/(?:confirm|discard))?)?/?$")
_READ_POSTS = frozenset({"/threads/search", "/threads/count", "/dag/preflight", "/list-dir", "/visualize", "/api/tools/packs/inspect"})
#: Not gated: the deletion's own routes and what it calls.
_PASS_THROUGH_TID = {"search", "count", "deletions"}


def _ids_in_object(value: Any) -> list[str]:
    """Collect thread identifiers from a store RPC, including its arguments."""
    found: list[str] = []
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            for key, child in item.items():
                if key in ("thread_id", "threadId") and isinstance(child, str):
                    found.append(child)
                elif key in ("thread_ids", "threadIds") and isinstance(child, list):
                    found.extend(v for v in child if isinstance(v, str))
                elif isinstance(child, (dict, list)):
                    pending.append(child)
        elif isinstance(item, list):
            pending.extend(v for v in item if isinstance(v, (dict, list)))
    return found


def _global_settings_write(method: str, path: str) -> bool:
    if method not in _WRITE or path == "/api/tools/packs/inspect":
        return False
    if method in ("POST", "DELETE") and path in ("/projects", "/projects/"):
        return True
    if path == "/permissions-settings" or path.startswith((
        "/api/memory/", "/api/presets", "/api/model-config/", "/api/tool-trust/", "/api/extensions/", "/api/tools/",
    )):
        return True
    return bool(re.fullmatch(r"/api/templates/[^/]+/?", path))


def _json_response(status: int, code: str, message: str) -> tuple[int, bytes]:
    return status, json.dumps({"code": code, "message": message, "details": []}).encode()


_DEMO_UNAVAILABLE = _json_response(503, "DEMO_CONFIG_UNAVAILABLE", "Demo configuration is unavailable.")
_READ_ONLY = _json_response(403, "EXAMPLE_READ_ONLY", "This example is read-only and cannot be changed.")
_LOOKUP_UNAVAILABLE = _json_response(503, "EXAMPLE_LOOKUP_UNAVAILABLE", "Example ownership is unavailable.")
_INVALID_TID = _json_response(400, "INVALID_THREAD_ID", "thread_id is required and must not be empty")


def _deletion_confirmation_required() -> tuple[int, bytes]:
    return _json_response(400, "CONFIRMATION_REQUIRED", "Use the confirmed conversation deletion flow.")


def _global_write_refusal(method: str, path: str) -> tuple[int, bytes] | None:
    if method == "POST" and path.rstrip("/") == "/threads/prune":
        return _deletion_confirmation_required()
    if "STUDIO_DEMO_PRESETS" in os.environ and _global_settings_write(method, path):
        return _json_response(403, "DEMO_SETTINGS_READ_ONLY", "Demo settings are read-only.")
    return None


def _path_thread_for_write(method: str, match: re.Match[str] | None) -> str | None:
    if match is None or match[1] in _PASS_THROUGH_TID:
        return None
    rest = match[2] or ""
    if rest == "/delete" or (method == "DELETE" and not rest.rstrip("/")):
        return None
    if method == "POST" and _RUN_CANCEL.fullmatch(rest):
        return None
    return match[1]


def _skip_deletion_gate(method: str, path: str) -> bool:
    if path.rstrip("/") == "/list-dir" and not os.environ.get("STUDIO_DEMO_PRESETS"):
        return True
    return method == "POST" and bool(_JOB_CANCEL.fullmatch(path))


def _native_delete_refusal(method: str, match: re.Match[str] | None) -> tuple[int, bytes] | None:
    if match is None or method != "DELETE" or (match[2] or "").rstrip("/"):
        return None
    thread_id = match[1]
    # A pending marker is also set while jobs are still stopping and deletion can be refused.
    if deletion_gate.is_deleting(thread_id) and deletion_gate.is_deleted(thread_id):
        return None
    return _deletion_confirmation_required()


async def has_pending_approval(thread_id: str) -> bool:
    """True while the thread's latest state holds an unanswered interrupt (the approval card)."""
    from topdown_agent.agent import run_wake

    try:
        state = await asyncio.wait_for(run_wake._client().threads.get_state(thread_id), timeout=5)
        if not isinstance(state, dict):
            return False
        return await run_wake.has_waiting_approval(thread_id, state)
    except Exception:  # noqa: BLE001 — an unreadable state or request lookup fails open
        return False


class ThreadWriteGate:
    def __init__(self, app) -> None:  # noqa: ANN001 — any ASGI app
        self.app = app

    async def __call__(self, scope, receive, send) -> None:  # noqa: ANN001
        if scope["type"] == "websocket":
            match = re.fullmatch(r"/threads/([^/]+)/stream/events/?", scope["path"])
            if match and os.environ.get("STUDIO_DEMO_PRESETS"):
                try:
                    examples = await read_roots.example_ids()
                except Exception:  # noqa: BLE001 — unknown ownership is not writable
                    return await send({"type": "websocket.close", "code": 1013})
                if read_roots.thread_identity(match.group(1)) in examples:
                    return await send({"type": "websocket.close", "code": 1008})
            return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope["path"]
        query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        compare_write = scope["method"] == "GET" and path == "/dag-compare" and (
            query.get("write", ["true"])[-1].lower() in ("true", "1", "yes", "on"))
        if scope["method"] not in _WRITE and not compare_write:
            return await self.app(scope, receive, send)
        if refusal := _global_write_refusal(scope["method"], path):
            return await self._reply(send, *refusal)
        m = _THREAD_PATH.match(path)
        example_ids: set[str] = set()
        if os.environ.get("STUDIO_DEMO_PRESETS") and not (
                scope["method"] == "POST" and (path in _READ_POSTS or
                re.fullmatch(r"/nodes/[^/]+/(?:suggest-params|preflight-suggest-params)/?", path) or
                (m and (m.group(2) or "").rstrip("/") in ("/history", "/state/checkpoint")))):
            try:
                example_ids = await read_roots.example_ids()
            except Exception:  # noqa: BLE001 — unknown ownership is not writable
                return await self._reply(send, *_DEMO_UNAVAILABLE)
        scope["_example_parse_all_bodies"] = bool(example_ids and scope["method"] in _WRITE and path != "/uploads")
        body_tid, receive, empty = await self._thread_in_request(scope, receive, path)
        node_tid = None
        body = scope.get("_example_body")
        if path == "/visualize/adapt" and isinstance(body, dict) and isinstance(body.get("node_id"), str):
            try:
                node_tid = await self._node_thread(f"/nodes/{body['node_id']}")
            except Exception:  # noqa: BLE001 — ownership lookup must not permit a write
                status, payload = _json_response(503, "EXAMPLE_LOOKUP_UNAVAILABLE", "Node ownership is unavailable.")
                return await self._reply(send, status, payload)
        if example_ids:
            try:
                blocked = await self._example_write(scope, path, m, example_ids)
            except Exception:  # noqa: BLE001 — all ownership lookups fail closed
                return await self._reply(send, *_LOOKUP_UNAVAILABLE)
            if blocked:
                return await self._reply(send, *_READ_ONLY)
        if refusal := _native_delete_refusal(scope["method"], m):
            return await self._reply(send, *refusal)
        if empty:
            return await self._reply(send, *_INVALID_TID)
        tid = _path_thread_for_write(scope["method"], m) or body_tid
        if tid is None and (path.startswith("/nodes/") or path.startswith("/drafts/")):
            try:
                tid = await self._node_thread(path)
            except Exception:  # noqa: BLE001 — retain the non-demo deletion gate behavior
                if example_ids:  # a later ownership lookup must fail closed too
                    return await self._reply(send, *_LOOKUP_UNAVAILABLE)
                tid = None
            if tid and read_roots.thread_identity(tid) in example_ids:
                return await self._reply(send, *_READ_ONLY)
        if not _skip_deletion_gate(scope["method"], path):
            for checked_tid in {tid, node_tid} - {None}:
                try:
                    deletion_gate.ensure_not_deleting(checked_tid)
                except deletion_gate.SessionDeletingError as exc:
                    return await self._reply(send, *_json_response(409, exc.error_code, str(exc)))
        if (reply := await self._refuse_message_during_approval(scope, m, body)) is not None:
            return await self._reply(send, *reply)
        if (reply := await self._enforce_user_stop(scope, path, m, body)) is not None:
            return await self._reply(send, *reply)
        return await self.app(scope, receive, send)

    @staticmethod
    async def _refuse_message_during_approval(scope, m, body) -> tuple[int, bytes] | None:  # noqa: ANN001
        """409 for a new user message while the conversation waits on an approval card.

        Only a run that carries a user's own message is refused. The approval's own
        resume (``command``) and the automatic runs (a finished background job's wake,
        a goal's continuation: hidden ``do-not-render-`` ids) pass; so does a lookup
        that fails, so a broken state read never locks a user out.
        """
        if scope["method"] != "POST" or not m or m.group(1) in _PASS_THROUGH_TID:
            return None
        if (m.group(2) or "").rstrip("/") not in _RUN_CREATE_PATHS:
            return None
        if not isinstance(body, dict) or body.get("command") is not None:
            return None
        inp = body.get("input")
        if not (isinstance(inp, dict) and inp.get("messages")) or thread_stop.classify_run_post(body) != "user":
            return None
        if not await has_pending_approval(m.group(1)):
            return None
        return _json_response(
            409,
            "APPROVAL_PENDING",
            "The conversation is waiting for an approval; approve or reject it before sending a new message.",
        )

    @staticmethod
    async def _enforce_user_stop(scope, path: str, m, body) -> tuple[int, bytes] | None:  # noqa: ANN001
        if scope["method"] != "POST":
            return None
        if m and m.group(1) not in _PASS_THROUGH_TID:
            m_tid = m.group(1)
            rest = m.group(2) or ""
            rest_clean = rest.rstrip("/")
            cancel_match = _RUN_CANCEL.match(rest)
            if cancel_match or rest_clean == "/runs/cancel":
                rid = cancel_match.group(1) if cancel_match else ""
                if (not deletion_gate.is_deleting(m_tid)
                        and not deletion_gate.is_deleted(m_tid)
                        and not thread_stop.is_internal_cancel(m_tid, rid)):
                    await thread_stop.stop_by_user(m_tid)
                return None
        if path.rstrip("/") == "/runs/cancel" and isinstance(body, dict):
            c_tid = body.get("thread_id") or body.get("threadId")
            if isinstance(c_tid, str) and c_tid:
                if (not deletion_gate.is_deleting(c_tid)
                        and not deletion_gate.is_deleted(c_tid)
                        and not thread_stop.is_internal_cancel(c_tid)):
                    await thread_stop.stop_by_user(c_tid)
        return None

    async def _example_write(self, scope, path: str, match, example_ids: set[str]) -> bool:  # noqa: ANN001
        body = scope.get("_example_body")
        candidates = list(scope.get("_example_thread_ids", ()))
        if match and match.group(1) not in _PASS_THROUGH_TID:
            candidates.append(match.group(1))
        if path == "/internal/autosearch-store":
            candidates.extend(_ids_in_object(body))
        if any(read_roots.thread_identity(value) in example_ids for value in candidates):
            return True
        if path == "/runs/cancel" and isinstance(body, dict) and body.get("status"):
            return True
        if path == "/uploads":
            from topdown_agent.api.uploads import _upload_root

            if candidates:
                if await self._example_thread_workspace(candidates, example_ids):
                    return True
            elif await self._example_path(str(_upload_root()), example_ids, overlap=True):
                return True
        if scope["method"] == "POST" and (path in ("/drafts", "/autosearch", "/dag/submit") or
                (match and (match.group(2) or "") in ("/runs", "/runs/stream", "/runs/wait", "/commands"))):
            if await self._example_thread_workspace(candidates, example_ids):
                return True

        node_paths: list[str] = []
        if path.startswith(("/nodes/", "/drafts/")):
            node_paths.append(path)
        if isinstance(body, dict):
            node_ids: list[Any] = []
            if path.startswith("/nodes/batch/") and isinstance(body.get("node_ids"), list):
                node_ids.extend(str(node_id) for node_id in body["node_ids"])
            if path == "/drafts" or re.fullmatch(r"/api/templates/[^/]+/instantiate/?", path):
                node_ids.append(body.get("parent_node_id"))
                if isinstance(body.get("parent_node_ids"), list):
                    node_ids.extend(body["parent_node_ids"])
            if re.fullmatch(r"/drafts/[^/]+/parents/?", path):
                for key in ("add", "remove"):
                    if isinstance(body.get(key), list):
                        node_ids.extend(body[key])
            if path == "/visualize/adapt":
                node_ids.append(body.get("node_id"))
                source = body.get("source_path")
                if isinstance(source, str) and source and await self._example_path(source, example_ids):
                    return True
                if candidates and await self._example_thread_workspace(candidates, example_ids):
                    return True
            node_paths.extend(f"/nodes/{node_id}" for node_id in node_ids if isinstance(node_id, str))
        for node_path in node_paths:
            node_tid = await self._node_thread(node_path)
            if node_tid and read_roots.thread_identity(node_tid) in example_ids:
                return True

        if await self._example_node_outputs(scope, path, body, example_ids):
            return True

        if await self._example_run_write(path, example_ids):
            return True
        if sweep_match := _AUTOSEARCH.fullmatch(path):
            from topdown_agent.api.deps import get_sweep_manager

            manager = await get_sweep_manager()
            sweep = await manager._store.get_run(sweep_match.group(1))
            if sweep and sweep.get("thread_id") and read_roots.thread_identity(sweep["thread_id"]) in example_ids:
                return True
        if path == "/internal/autosearch-store" and isinstance(body, dict):
            op, args, kwargs = body.get("op"), body.get("args"), body.get("kwargs")
            if op not in ("get_run", "get_cycles", "list_pending_proposals"):
                run_id = (args[0] if isinstance(args, list) and args else None) or (
                    kwargs.get("run_id") if isinstance(kwargs, dict) else None)
                if isinstance(run_id, str):
                    from topdown_agent.api.deps import get_job_store
                    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

                    run = await ExperimentalistStore(get_job_store()).get_run(run_id)
                    if run and run.get("thread_id") and read_roots.thread_identity(run["thread_id"]) in example_ids:
                        return True

        if await self._example_manifest(path, body, example_ids):
            return True
        if match and match.group(2) == "/workspace" and scope["method"] == "PUT" and isinstance(body, dict):
            candidate = body.get("path")
            if isinstance(candidate, str) and candidate and "\x00" not in candidate:
                if await self._example_path(candidate, example_ids, overlap=True):
                    return True
        if path == "/drafts" and isinstance(body, dict):
            output = body.get("output_dir")
            if isinstance(output, str) and output and "\x00" not in output:
                if await self._example_path(output, example_ids, overlap=True):
                    return True
        if scope["method"] == "DELETE" and (artifact := re.fullmatch(r"/artifacts/([^/]+)/versions/?", path)):
            from topdown_agent.api.deps import get_artifact_store

            store = get_artifact_store()
            selected = await store.get(artifact.group(1))
            if selected:
                records = await store.list_versions(artifact.group(1))
                for record in records:
                    if record.thread_id and read_roots.thread_identity(record.thread_id) in example_ids:
                        return True
                    for file_path in (record.source_path, record.path):
                        if file_path and await self._example_path(file_path, example_ids):
                            return True
        return False

    @staticmethod
    async def _example_run_write(path: str, example_ids: set[str]) -> bool:
        from topdown_agent.api.deps import get_job_store

        if m := _DAG_RUN.fullmatch(path):
            run = await get_job_store().get_run(job_group_id=m.group(1))
        elif m := _RUN_RESUME.fullmatch(path):
            store = get_job_store()
            run = await store.get_run(run_id=m.group(1)) or await store.get_run(job_group_id=m.group(1))
        elif m := _JOB_CANCEL.fullmatch(path):
            run = await get_job_store().get_run(run_id=m.group(1))
        else:
            return False
        return bool(run and run.get("thread_id") and read_roots.thread_identity(run["thread_id"]) in example_ids)

    @classmethod
    async def _example_node_outputs(cls, scope, path: str, body: Any, example_ids: set[str]) -> bool:  # noqa: ANN001
        method = scope["method"]
        delete = method == "DELETE" and re.fullmatch(r"/nodes/([^/]+)/?", path)
        run = method == "POST" and re.fullmatch(r"/drafts/([^/]+)/(run|run-to-target)/?", path)
        batch = method == "POST" and path.rstrip("/") in ("/nodes/batch/delete", "/nodes/batch/run")
        if not (delete or run or batch):
            return False

        if batch:
            if not isinstance(body, dict) or not isinstance(body.get("node_ids"), list):
                return False
            node_ids = [str(node_id) for node_id in body["node_ids"]]
            deleting = path.rstrip("/") == "/nodes/batch/delete"
            cascade = bool(body.get("cascade", False))
            check_chain = not deleting
        elif delete:
            node_ids = [delete.group(1)]
            deleting = True
            query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            cascade = query.get("cascade", ["false"])[-1].lower() in ("true", "1", "on", "yes", "y", "t")
            check_chain = False
        else:
            node_ids = [run.group(1)]
            deleting = cascade = False
            check_chain = run.group(2) == "run-to-target"

        if not node_ids:
            return False
        from topdown_agent.api.deps import get_job_store
        from topdown_agent.path_bounds import str_within

        store = get_job_store()
        roots = await cls._example_workspaces(example_ids)
        outputs: list[str] = []
        seen: set[str] = set()
        pending = [node for node_id in node_ids if (node := await store.get_node(node_id)) is not None]
        while pending:
            node = pending.pop()
            if node.node_id in seen:
                continue
            seen.add(node.node_id)
            if node.output_dir:
                outputs.append(node.output_dir)
            if deleting:
                children = await store.list_children(node.node_id)
                runs = await store.list_node_runs(node.node_id)
                outputs.extend(run.output_dir for run in runs if run.output_dir)
                if cascade:
                    pending.extend(children)
            elif check_chain:
                ancestors = await store.list_ancestors(node.node_id)
                outputs.extend(ancestor.output_dir for ancestor in ancestors
                               if ancestor.status == "DRAFT" and ancestor.output_dir)

        def overlaps() -> bool:
            for output in outputs:
                real = Path(output).expanduser().resolve()
                if any(str_within(str(root), str(real)) or str_within(str(real), str(root)) for root in roots):
                    return True
            return False

        return await asyncio.to_thread(overlaps)

    @staticmethod
    async def _example_workspaces(example_ids: set[str]) -> set[Path]:
        from topdown_agent.api.deps import get_thread_store

        store = get_thread_store()
        await store.initialize()
        workspaces = await store.list_workspaces()
        return await asyncio.to_thread(lambda: {
            Path(workspace).expanduser().resolve() for thread_id, workspace in workspaces.items()
            if read_roots.thread_identity(thread_id) in example_ids and workspace
        })

    @staticmethod
    async def _example_thread_workspace(candidates: list[str], example_ids: set[str]) -> bool:
        from topdown_agent.api.deps import get_thread_store
        from topdown_agent.path_bounds import str_within

        store = get_thread_store()
        await store.initialize()
        workspaces = await store.list_workspaces()
        identities = {read_roots.thread_identity(value) for value in candidates}
        def overlaps() -> bool:
            roots = [Path(workspace).expanduser().resolve() for thread_id, workspace in workspaces.items()
                     if read_roots.thread_identity(thread_id) in example_ids and workspace]
            paths = [Path(workspace).expanduser().resolve() for thread_id, workspace in workspaces.items()
                     if read_roots.thread_identity(thread_id) in identities and workspace]
            return any(str_within(str(root), str(real)) or str_within(str(real), str(root))
                       for root in roots for real in paths)
        return await asyncio.to_thread(overlaps)

    @classmethod
    async def _example_path(cls, candidate: str, example_ids: set[str], *, overlap: bool = False) -> bool:
        from topdown_agent.path_bounds import str_within

        roots = await cls._example_workspaces(example_ids)
        real = await asyncio.to_thread(lambda: Path(candidate).expanduser().resolve())
        return any(str_within(str(root), str(real)) or (overlap and str_within(str(real), str(root)))
                   for root in roots)

    @staticmethod
    async def _example_manifest(path: str, body: Any, example_ids: set[str]) -> bool:
        match = _MANIFEST.fullmatch(path)
        if not match and path not in ("/sample-manifests", "/sample-manifests/import"):
            return False
        from topdown_agent.api.deps import get_job_store
        from topdown_agent.path_bounds import path_key
        from topdown_agent.runtime import sample_manifest

        example_projects = {path_key(root) for root in await ThreadWriteGate._example_workspaces(example_ids)}
        if not example_projects:
            return False
        manifest_id = match.group(1) if match else body.get("manifest_id") if isinstance(body, dict) else None
        if isinstance(manifest_id, str) and manifest_id:
            try:
                manifest = await sample_manifest.get_version(get_job_store(), manifest_id, 1)
            except sample_manifest.ManifestError as exc:
                if exc.code != "MANIFEST_NOT_FOUND":
                    raise
            else:
                if manifest["project_path"] in example_projects:
                    return True
        project = body.get("project") if isinstance(body, dict) else None
        if not isinstance(project, str) or not project or "\x00" in project:
            return False
        return path_key(Path(project).expanduser().resolve()) in example_projects

    @staticmethod
    async def _reply(send, status: int, payload: bytes) -> None:  # noqa: ANN001
        await send({"type": "http.response.start", "status": status, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(payload)).encode())]})
        await send({"type": "http.response.body", "body": payload})

    @staticmethod
    async def _node_thread(path: str) -> str | None:
        parts = path.split("/")
        if len(parts) < 3 or not parts[2] or parts[2] == "batch":
            return None
        from topdown_agent.runtime.state_db import get_job_store

        store = get_job_store()
        node = await store.get_node(parts[2])
        return await store.get_root_thread(node.root_id) if node else None

    async def _thread_in_request(self, scope, receive, path: str):  # noqa: ANN001
        """(thread_id from query or JSON body | None, receive that replays the body, empty?).
        ``empty`` is True when a "strict" route got an empty thread_id."""
        q = parse_qs(scope.get("query_string", b"").decode("latin-1"))
        tid = (q.get("thread_id") or [None])[0]
        scope["_example_thread_ids"] = [value for key in ("thread_id", "threadId") for value in q.get(key, [])]
        scope["_example_thread_ids"].extend(value for key in ("thread_ids", "threadIds") for value in q.get(key, []))
        ctype = dict(scope.get("headers") or []).get(b"content-type", b"")
        pm = _THREAD_PATH.match(path)
        rest = (pm.group(2) or "") if pm else ""
        is_run_post = scope["method"] == "POST" and (
            path.rstrip("/") == "/runs/cancel" or rest.rstrip("/") in _RUN_CREATE_PATHS
            or rest.rstrip("/") == "/runs/cancel" or bool(_RUN_CANCEL.match(rest)))
        if b"json" not in ctype and not scope.get("_example_parse_all_bodies") and not is_run_post:
            return tid, receive, False
        raw = await _read_body(receive)
        replay = _make_replay(raw, receive)
        body_tid = None
        empty = False
        body = _parse_json(raw)
        if isinstance(body, dict):
            scope["_example_body"] = body
            scope["_example_thread_ids"].extend(
                value for key in ("thread_id", "threadId") if isinstance((value := body.get(key)), str))
            for key in ("thread_ids", "threadIds"):
                if isinstance(body.get(key), list):
                    scope["_example_thread_ids"].extend(value for value in body[key] if isinstance(value, str))
            v = body.get("thread_id", body.get("threadId"))
            if isinstance(v, str) and v:
                body_tid = v
            elif ("thread_id" in body or "threadId" in body) and v in ("", None) \
                    and self._is_strict(scope["method"], path):
                empty = True
        return tid or body_tid, replay, empty

    @staticmethod
    def _is_strict(method: str, path: str) -> bool:
        for key, kind in ROUTES.items():
            if kind != "strict":
                continue
            m, _, pat = key.partition(" ")
            if m == method and re.fullmatch(re.sub(r"\{[^/]+\}", "[^/]+", pat), path):
                return True
        return False


def uncovered_write_routes(app) -> list[str]:
    """Write routes of ``app`` that ``ROUTES`` does not classify (the guard's finding)."""
    out = []
    for path, ops in app.openapi()["paths"].items():
        for method in ops:
            key = f"{method.upper()} {path}"
            if method.upper() in _WRITE and key not in ROUTES:
                out.append(key)
    return sorted(out)


def stale_classifications(app) -> list[str]:
    """Entries of ``ROUTES`` for a route that no longer exists."""
    have = {f"{m.upper()} {p}" for p, ops in app.openapi()["paths"].items() for m in ops}
    return sorted(k for k in ROUTES if k not in have)


async def _read_body(receive: Any) -> bytes:
    chunks: list[bytes] = []
    while (msg := await receive()).get("more_body", False):
        chunks.append(msg.get("body", b""))
    chunks.append(msg.get("body", b""))
    return b"".join(chunks)


def _make_replay(raw: bytes, orig_receive: Any) -> Any:
    sent = False
    async def replay() -> dict[str, Any]:
        nonlocal sent
        if sent:
            return await orig_receive()  # Forward later polls so streams notice disconnects.
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}
    return replay


def _parse_json(raw: bytes, default: Any = None) -> Any:
    try:
        return json.loads(raw) if raw.strip() else default
    except (UnicodeDecodeError, ValueError):
        return None


def _with_cl(h: Any, size: int) -> list[tuple[bytes, bytes]]:
    return [*(p for p in (h or ()) if p[0].lower() != b"content-length"), (b"content-length", str(size).encode())]


def _scope_search_body(raw: bytes, allowed: set[str]) -> bytes | None:
    body = _parse_json(raw, {})
    raw_ids = body.get("ids") if isinstance(body, dict) else False
    if raw_ids is not None and not (isinstance(raw_ids, list) and all(isinstance(x, str) for x in raw_ids)):
        return raw
    target = sorted(allowed) if raw_ids is None else [x for x in raw_ids if read_roots.thread_identity(x) in allowed]
    uuids: list[str] = []
    for item in target:
        with suppress(ValueError, TypeError):
            UUID(item)
            uuids.append(item)
    if not target or (not uuids and "langgraph_api.server" in sys.modules):
        return None
    return json.dumps({**body, "ids": uuids}).encode("utf-8") if uuids else raw


class DemoSearchGate:
    """Filter POST /threads/search to owned non-example threads in demo mode."""
    def __init__(self, app: Any) -> None:
        self.app = app

    @staticmethod
    async def allowed_threads(scope: dict[str, Any]) -> set[str] | None:
        """Return owned non-example thread IDs in demo mode, or None when isolation is off."""
        root = scope.get("root_path") or ""
        if root == "/noauth" or root.startswith("/noauth/") or not demo_mode_enabled():
            return None
        raw = next((v for k, v in (scope.get("headers") or ()) if k.lower() == b"x-owned-threads"), b"")
        items = _parse_json(raw)
        owned = ({read_roots.thread_identity(s.strip()) for s in items if isinstance(s, str) and s.strip()}
                 if isinstance(items, list) else set())
        return owned - await read_roots.example_ids() if owned else set()

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        path = scope.get("path", "").rstrip("/")
        if scope.get("type") != "http" or scope.get("method") != "POST" or path != "/threads/search":
            return await self.app(scope, receive, send)
        try:
            allowed = await self.allowed_threads(scope)
        except DemoConfigError:
            return await ThreadWriteGate._reply(send, *_DEMO_UNAVAILABLE)
        if allowed is None:
            return await self.app(scope, receive, send)
        fwd = _scope_search_body(raw := await _read_body(receive), allowed) if allowed else None
        if fwd is None:
            return await ThreadWriteGate._reply(send, 200, b"[]")
        fwd_scope = scope if fwd is raw else {**scope, "headers": _with_cl(scope.get("headers"), len(fwd))}
        await self._forward(fwd_scope, _make_replay(fwd, receive), send, allowed)

    async def _forward(self, scope: dict[str, Any], receive: Any, send: Any, allowed: set[str]) -> None:
        status, start_msg, chunks = 0, {}, []
        async def capture(msg: dict[str, Any]) -> None:
            nonlocal status, start_msg
            if msg["type"] == "http.response.start":
                status, start_msg = msg["status"], msg
                return await send(msg) if status != 200 else None
            if status != 200:
                return await send(msg)
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                raw_out = b"".join(chunks)
                if isinstance(rows := _parse_json(raw_out), list):
                    raw_out = json.dumps([r for r in rows if isinstance(r, dict) and isinstance(
                        r.get("thread_id"), str) and read_roots.thread_identity(r["thread_id"]) in allowed]).encode()
                await send({**start_msg, "headers": _with_cl(start_msg.get("headers"), len(raw_out))})
                await send({"type": "http.response.body", "body": raw_out, "more_body": False})
        await self.app(scope, receive, capture)
