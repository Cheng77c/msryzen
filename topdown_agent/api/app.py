"""FastAPI application for the TopDown Agent frontend HTTP API layer.

Endpoints are split across routers in sibling modules:
    - logs.py          →  /log-content
    - trees.py         →  /trees /nodes /job-group /datasets/ensure
                          /nodes/{node_id}/tags
    - uploads.py       →  /uploads (multipart + chunked)
    - threads.py       →  /threads/{id} + workspace/data-roots subresources
    - browse.py        →  /list-dir /browse-roots (web file-tree picker)
    - system.py        →  /system/resources (CPU/MEM/DISK panel)

Mounted into the LangGraph API server via the `http.app` key in
langgraph.json, so it shares the same ASGI process and port as the
LangGraph runtime.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from topdown_agent.api.demo_owner import DemoOwnerGate
from topdown_agent.api.demo_presets import DemoRunGate
from topdown_agent.api.thread_gate import (
    _DEMO_UNAVAILABLE,
    DemoSearchGate,
    ThreadWriteGate,
    _parse_json,
    _read_body,
    _scope_search_body,
    _with_cl,
)
from topdown_agent.config.settings import job_monitor_enabled
from topdown_agent.obs import log_context
from topdown_agent.path_bounds import PathBoundsError
from topdown_agent.runtime import resource_monitor as _rm
from topdown_agent.runtime.deletion_gate import SessionDeletingError
from topdown_agent.runtime.demo_presets import DemoConfigError
from topdown_agent.runtime.job_monitor import run_monitor_loop as _run_job_monitor
from topdown_agent.workspace import read_roots

logger = logging.getLogger(__name__)


def _load_resource_monitor_config() -> dict:
    """Read [resource_monitor] from tool_service.toml if present."""
    from topdown_agent.service.limits import discover_config_path
    cfg_path = discover_config_path()     # the same file every other module reads
    if cfg_path is None:
        return {}
    try:
        with cfg_path.open("rb") as fh:
            data = tomllib.load(fh)
        return data.get("resource_monitor", {}) or {}
    except Exception as exc:  # noqa: BLE001
        # type only: parser messages quote text from the file
        logger.error("failed to read resource_monitor config from %s (%s)",
                     cfg_path, type(exc).__name__)
        return {}


async def _settle_thread_status(client, tid) -> None:
    """Let the thread's status follow its runs once the stale ones are cut.

    Cancelling a running run leaves the thread ``busy``, which the sidebar shows
    as running. An empty state update recomputes the status from the runs that
    are still active, so a thread with no other active run stops being busy.
    """
    for status in ("running", "pending"):
        if await client.runs.list(tid, status=status, limit=1):
            return
    await client.threads.update_state(tid, None)


async def reconcile_stale_runs(client, boot_ts: float) -> int:
    """Interrupt runs a killed process left as ``running``.

    The in-memory runtime restores them from disk and nothing ever finishes
    them (its ``Runs.sweep`` is a no-op), so a goal waiting on one never moves
    and every later run on that thread queues behind it. A run created before
    this process started cannot be running in it. One failure is logged and
    skipped; it must never keep the backend from starting.
    """
    from datetime import datetime

    n = 0
    try:
        threads = await client.threads.search(status="busy", limit=1000)
    except Exception:  # noqa: BLE001
        logger.exception("stale-run reconcile: listing threads failed")
        return 0
    for th in threads:
        tid = th.get("thread_id")
        try:
            runs = await client.runs.list(tid, status="running", limit=100)
            cut = 0
            from topdown_agent.agent import thread_stop

            for r in runs:
                if datetime.fromisoformat(str(r["created_at"])).timestamp() >= boot_ts:
                    continue
                with thread_stop.internal_cancel(str(tid), str(r["run_id"])):
                    await client.runs.cancel(tid, r["run_id"], action="interrupt")
                n += 1
                cut += 1
                logger.warning("stale-run reconcile: interrupted run %s of thread %s",
                               r["run_id"], tid)
            if cut:
                await _settle_thread_status(client, tid)
        except Exception:  # noqa: BLE001
            logger.exception("stale-run reconcile: thread %s skipped", tid)
    return n


async def _reconcile_requests(client) -> None:
    from topdown_agent.agent import run_wake
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import agent_requests
    from topdown_agent.runtime import state_db, thread_events

    db = (await asyncio.to_thread(state_db.get_job_store)).database
    await ensure_open(db)
    async with db.read() as conn:
        candidates = {row["thread_id"]: row["current_run_id"] for row in await agent_requests.working_requests(conn)}
    if not candidates:
        return
    active: set[str] = set()
    for thread_id in candidates:
        try:
            if (await client.runs.list(thread_id, status="running", limit=1)
                    or await client.runs.list(thread_id, status="pending", limit=1)):
                active.add(thread_id)
        except Exception as exc:
            # isolation point: an unavailable LangGraph lookup cannot prove a segment was lost.
            if run_wake._status_code(exc) != 404:
                active.add(thread_id)
                logger.exception("Could not reconcile active runs for %s", thread_id)
    async with db.write() as tx:
        working = {row["thread_id"]: row["current_run_id"] for row in await agent_requests.working_requests(tx)}
        active.update(
            thread_id for thread_id, run_id in working.items()
            if thread_id not in candidates or run_id != candidates[thread_id]
        )
        recovered = await agent_requests.reconcile_on_startup(tx, active)
    for thread_id in working.keys() - active:
        thread_events.publish(thread_id, "request")
    if recovered:
        logger.warning("Startup reconciliation marked %d agent requests with lost segments", recovered)


async def _resume_via_adapter(get_jm: Any, run: dict) -> bool:
    """Launch startup auto-resume for ``run`` through AgentAdapter when wired."""
    from pathlib import Path

    jm = get_jm()
    if not (hasattr(jm, "_service") and hasattr(jm, "_workspace_root")):
        return False
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.api.deps import get_thread_store
    from topdown_agent.runtime import deletion_gate, run_table
    from topdown_agent.workspace import WorkspaceResolver

    adapter = AgentAdapter(jm, jm._service, Path(jm._workspace_root), resolver=WorkspaceResolver(get_thread_store()))
    try:
        await adapter.resume_run(
            str(run["run_id"]), actor="system", entry="auto_resume", auto=True, expect_rev=run.get("rev"),
        )
        return True
    except (
        run_table.DecisionError, run_table.RunActive,
        deletion_gate.SessionDeletingError, run_table.BackendStopping,
    ):
        return False


async def _startup_auto_resume(get_jm: Any) -> None:
    from topdown_agent.runtime import auto_resume as _auto_resume

    try:
        jm = get_jm()
    except RuntimeError:
        jm = None
    if jm is not None:
        await _auto_resume.resume_startup(jm, launcher=lambda r: _resume_via_adapter(lambda: jm, r))


@asynccontextmanager
async def lifespan(app: FastAPI):
    import time as _time
    boot_ts = _time.time()
    from topdown_agent.platform_layer import proc as _proc
    _main_loop = asyncio.get_running_loop()
    _proc.register_main_loop(_main_loop)        # run_sync from a thread spawns on this loop
    # Off-load to a thread: _load_resource_monitor_config() calls Path.cwd()
    # (→ os.getcwd) and reads a file, both of which langgraph dev's blockbuster
    # flags on the event loop. The os.getcwd() fallback below is likewise
    # threaded (only evaluated when STUDIO_WORKSPACE is unset).
    cfg = await asyncio.to_thread(_load_resource_monitor_config)
    output_dir = (
        cfg.get("output_dir")
        or os.environ.get("STUDIO_WORKSPACE")
        or await asyncio.to_thread(os.getcwd)
    )
    monitor = _rm.configure(
        output_dir=output_dir,
        sample_interval_seconds=float(cfg.get("sample_interval_seconds", 1.0)),
        history_length=int(cfg.get("history_length", 60)),
    )
    await monitor.start()

    # S13: look for the customer's own tools once at startup, off the startup path
    # (a worker thread nobody awaits, 10 s limit). Until it lands every tool
    # answers from the last cache, or `unverified` — never a false `missing`.
    # TOPDOWN_TOOL_DETECT=0 turns it off (test fixtures, as with the GC above).
    detect_task: asyncio.Task | None = None
    if os.environ.get("TOPDOWN_TOOL_DETECT", "1") != "0":
        from topdown_agent.service import tool_supply as _tool_supply

        async def _startup_detect() -> None:
            try:
                await asyncio.to_thread(_tool_supply.detect)
                from topdown_agent.runtime import env_fingerprint as _env_fp
                await asyncio.to_thread(_env_fp.refresh_base, os.environ.get("STUDIO_WORKSPACE") or None)
            except Exception:  # noqa: BLE001
                logger.exception("startup tool detection failed")

        detect_task = asyncio.create_task(_startup_detect(), name="tool-detect")

    # Orphan-reconciliation monitor (periodic status reconcile). Enabled by default;
    # set JOB_MONITOR_ENABLED=0 to opt out. studio_entry.py registers the live
    # JobManager via set_job_manager during graph build; the provider below resolves
    # it lazily each tick and skips passes until it is ready.
    monitor_task: asyncio.Task | None = None
    if job_monitor_enabled():
        from topdown_agent.api.deps import get_job_manager as _get_jm

        def _safe_get_jm():
            try:
                return _get_jm()
            except RuntimeError:
                return None  # not registered yet — skip this tick

        monitor_task = asyncio.create_task(
            _run_job_monitor(_safe_get_jm), name="job-monitor",
        )

    # D152: reports promised by run_workflow receipts that a previous process
    # did not deliver. Only inside the LangGraph server — nothing else can
    # start a run — and the JobManager is looked up lazily, as above.
    from topdown_agent.agent import run_wake
    from topdown_agent.api.demo_presets import DemoScheduler
    from topdown_agent.runtime.demo_presets import load_config as _load_demo_config

    app.state.demo_scheduler = DemoScheduler()
    try:
        demo_config = await asyncio.to_thread(_load_demo_config) if os.environ.get("STUDIO_DEMO_PRESETS") else None
        if demo_config is not None:
            await asyncio.to_thread(app.state.demo_scheduler.claim, demo_config.workspace_root, demo_config.max_concurrent)
            await app.state.demo_scheduler.restore()
        if run_wake.available():
            # P0-11: conversations whose deletion a restart interrupted go behind the
            # gate first, so none of the resumes below revives them; their deletion
            # then finishes in the background.
            try:
                from topdown_agent.runtime import session_delete as _session_delete

                await _session_delete.resume_pending(_thread_delete.default_services())
            except Exception:  # noqa: BLE001
                logger.exception("session-delete resume failed")

            from topdown_agent.api.deps import get_job_manager as _get_jm_wake

            def _wake_store():
                try:
                    return _get_jm_wake()._store
                except RuntimeError:
                    return None  # not registered yet — the worker looks again

            from topdown_agent.agent.run_wake import _client as _wake_client

            try:
                from langgraph_api.feature_flags import IS_POSTGRES_BACKEND
            except ImportError:
                IS_POSTGRES_BACKEND = False
            # The Postgres runtime sweeps its own orphans; only the in-memory one
            # (desktop, langgraph dev) needs this.
            wake_client = _wake_client()
            if not IS_POSTGRES_BACKEND:
                await reconcile_stale_runs(wake_client, boot_ts)
            await _reconcile_requests(wake_client)
            await _startup_auto_resume(_get_jm_wake)
            await run_wake.resume(_wake_store)

            # Goal mode: a worker for every goal a previous process left active.
            from topdown_agent.agent import goal as goal_mode

            await goal_mode.resume()

        yield
    finally:
        # L3 §2.4: before anything is drained, the stop is declared and this process's runs
        # are booked INTERRUPTED, so no cancellation below is taken for the user's cancel.
        from topdown_agent.runtime import task_lifecycle as _lifecycle

        _lifecycle.begin_shutdown()
        await _interrupt_owned_runs()
        await app.state.demo_scheduler.shutdown()
        app.state.demo_scheduler.release()
        from topdown_agent.agent import goal as goal_mode

        await goal_mode.shutdown()
        await run_wake.shutdown()
        from topdown_agent.runtime import session_delete as _sd_shutdown

        await _sd_shutdown.shutdown()
        for _task in (monitor_task, detect_task):
            if _task is not None:
                _task.cancel()
                try:
                    await _task
                except (Exception, asyncio.CancelledError):
                    pass
        await _rm.shutdown()
        from topdown_agent.runtime import state_db, task_lifecycle

        try:
            if await task_lifecycle.drain():
                await state_db.aclose_stores()
                from topdown_agent.api.deps import clear_sweep_manager, get_user_ops_log

                clear_sweep_manager()
                get_user_ops_log.cache_clear()
            else:
                logger.error("State stores remain open: database users did not finish within the shutdown limit")
        finally:
            _proc.unregister_main_loop(_main_loop)


async def _interrupt_owned_runs() -> None:
    """The first write of the stop (L3 §2.4 step 1); a process with no job manager has no runs."""
    from topdown_agent.api.deps import get_job_manager
    from topdown_agent.runtime import run_table

    try:
        jm = get_job_manager()
    except RuntimeError:
        return
    try:
        await jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
    except Exception:  # noqa: BLE001 - isolation point: the stop goes on; the next start sums the runs up
        logger.exception("could not book this process's runs as interrupted")


async def _thread_log_context(request: Request) -> AsyncIterator[None]:
    """A route about one thread logs with its id, as the worker's lines for a run do.

    Undone when the route returns, before the response goes out: uvicorn starts the next
    request pipelined on the connection from this request's context.
    """
    thread_id = request.path_params.get("thread_id") or request.query_params.get("thread_id")
    token = log_context.bind(thread_id=thread_id) if thread_id else None
    try:
        yield
    finally:
        log_context.reset(token)


app = FastAPI(title="TopDown Agent API", docs_url=None, redoc_url=None, lifespan=lifespan,
              dependencies=[Depends(_thread_log_context, scope="function")])


@app.exception_handler(SessionDeletingError)
async def _session_deleting(_request, exc: SessionDeletingError):
    """A submission into a conversation that is being deleted (P0-11)."""
    return JSONResponse(
        {"code": exc.error_code, "message": str(exc), "details": []}, status_code=409)


@app.exception_handler(PathBoundsError)
async def _path_out_of_bounds(request: Request, exc: PathBoundsError):
    """A path or name a route did not refuse itself. The message names only what was refused;
    ``resolve_within`` has already logged the full values."""
    logger.info("%s %s refused: %s", request.method, request.url.path, exc)
    return JSONResponse(
        {"code": "PATH_OUT_OF_BOUNDS", "message": str(exc), "what": exc.what}, status_code=400)


# Compress JSON responses. A thread's state (POST /threads/{id}/history) was
# 2.3 MB and a 40-message page 1.2 MB, sent uncompressed over the public
# gateway on every open; gzipped they are ~230 KB and ~70 KB. langgraph-api
# hoists this to the global stack too, so its own routes are covered. SSE is
# excluded by Starlette (a buffered stream would stall), and so are raw file
# downloads, which are large and gain little.
from starlette.middleware.gzip import DEFAULT_EXCLUDED_CONTENT_TYPES, GZipMiddleware  # noqa: E402

GZIP_EXCLUDED = DEFAULT_EXCLUDED_CONTENT_TYPES + ("application/octet-stream",)


def _matching_thread_ids(rows: list[Any], allowed: set[str]) -> set[str]:
    out: set[str] = set()
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("thread_id"), str):
            ident = read_roots.thread_identity(row["thread_id"])
            if ident in allowed:
                out.add(ident)
    return out


def _next_offset(headers: list[tuple[bytes, bytes]], current: int) -> int | None:
    raw = next((v for k, v in headers if k.lower() == b"x-pagination-next"), None)
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return val if val > current else None


async def _send_raw_response(send: Any, status: int, headers: list[tuple[bytes, bytes]], body: bytes) -> None:
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


class DemoCountGate:
    """Count only owned non-example threads for POST /threads/count in demo mode."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path", "").rstrip("/") != "/threads/count"
        ):
            return await self.app(scope, receive, send)
        try:
            allowed = await DemoSearchGate.allowed_threads(scope)
        except DemoConfigError:
            return await ThreadWriteGate._reply(send, *_DEMO_UNAVAILABLE)
        if allowed is None:
            return await self.app(scope, receive, send)
        if not allowed:
            return await ThreadWriteGate._reply(send, 200, b"0")
        raw = await _read_body(receive)
        body = _parse_json(raw, {})
        if not isinstance(body, dict):
            status, headers, payload = await self._search_page(scope, raw)
            return await _send_raw_response(send, status, headers, payload)
        return await self._count_matching(scope, body, allowed, send)

    async def _count_matching(
        self, scope: dict[str, Any], body: dict[str, Any], allowed: set[str], send: Any,
    ) -> None:
        base = {k: v for k, v in body.items() if k not in ("ids", "limit", "offset", "select", "extract")}
        matched: set[str] = set()
        offset = 0
        while True:
            page_raw = json.dumps({**base, "limit": 1000, "offset": offset, "select": ["thread_id"]}).encode("utf-8")
            fwd = _scope_search_body(page_raw, allowed)
            if fwd is None:
                return await ThreadWriteGate._reply(send, 200, b"0")
            status, headers, payload = await self._search_page(scope, fwd)
            if status != 200:
                return await _send_raw_response(send, status, headers, payload)
            rows = _parse_json(payload)
            if not isinstance(rows, list) or not rows:
                break
            matched.update(_matching_thread_ids(rows, allowed))
            next_val = _next_offset(headers, offset)
            if next_val is None:
                break
            offset = next_val
        return await ThreadWriteGate._reply(send, 200, json.dumps(len(matched)).encode("utf-8"))

    async def _search_page(
        self, scope: dict[str, Any], payload: bytes,
    ) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
        search_scope = {
            **{k: v for k, v in scope.items() if k not in ("route", "endpoint", "path_params")},
            "path": "/threads/search",
            "raw_path": b"/threads/search",
            "headers": _with_cl(scope.get("headers"), len(payload)),
        }
        sent = False

        async def replay() -> dict[str, Any]:
            nonlocal sent
            if sent:
                return {"type": "http.disconnect"}
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}

        status = 500
        headers: list[tuple[bytes, bytes]] = []
        chunks: list[bytes] = []

        async def capture(msg: dict[str, Any]) -> None:
            nonlocal status, headers
            if msg["type"] == "http.response.start":
                status = msg["status"]
                headers = list(msg.get("headers") or ())
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        await self.app(search_scope, replay, capture)
        return status, headers, b"".join(chunks)


app.add_middleware(DemoCountGate)
app.add_middleware(DemoSearchGate)
app.add_middleware(DemoOwnerGate)
app.add_middleware(GZipMiddleware, minimum_size=1024, exclude_content_types=GZIP_EXCLUDED)

# P0-11: writes into a conversation that is being deleted, or was, are refused.
app.add_middleware(DemoRunGate, scheduler=lambda: getattr(app.state, "demo_scheduler", None))
app.add_middleware(ThreadWriteGate)


# Outside the write gate (so its 409 carries the cross-origin headers, S6-5), but inside the token
# check, which stays outermost (tests/api/test_gzip_responses.py).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["*"],
)

# Added last so it is the outermost of our middleware. langgraph-api hoists it
# to the global stack, so it also guards the built-in langgraph routes.
from topdown_agent.api.desktop_token import DesktopTokenMiddleware  # noqa: E402

app.add_middleware(DesktopTokenMiddleware)



from topdown_agent.api import logs as _logs  # noqa: E402

app.include_router(_logs.router)

from topdown_agent.api import demo_presets as _demo_presets  # noqa: E402

app.include_router(_demo_presets.router)

from topdown_agent.api import trees as _trees  # noqa: E402

app.include_router(_trees.router)

from topdown_agent.api import uploads as _uploads  # noqa: E402

app.include_router(_uploads.router)

# Before the threads router: "/threads/deletions" must win over "/threads/{thread_id}".
from topdown_agent.api import thread_delete as _thread_delete  # noqa: E402

app.include_router(_thread_delete.router)

from topdown_agent.api import threads as _threads  # noqa: E402

app.include_router(_threads.router)

from topdown_agent.api import thread_activity as _thread_activity  # noqa: E402

app.include_router(_thread_activity.router)

from topdown_agent.api import permission_settings as _permission_settings  # noqa: E402
app.include_router(_permission_settings.router)

from topdown_agent.api import goal as _goal  # noqa: E402

app.include_router(_goal.router)

from topdown_agent.api import browse as _browse  # noqa: E402

app.include_router(_browse.router)

from topdown_agent.api import drafts as _drafts  # noqa: E402

app.include_router(_drafts.router)

from topdown_agent.api import runs as _runs  # noqa: E402

app.include_router(_runs.router)

from topdown_agent.api import system as _system  # noqa: E402

app.include_router(_system.router)

from topdown_agent.api import sweeps as _sweeps  # noqa: E402

app.include_router(_sweeps.router)

from topdown_agent.api import sweep_store_rpc as _sweep_store_rpc  # noqa: E402

app.include_router(_sweep_store_rpc.router)

from topdown_agent.api import tools_meta as _tools_meta  # noqa: E402

app.include_router(_tools_meta.router)
app.include_router(_tools_meta.types_router)
app.include_router(_tools_meta.trust_router)

from topdown_agent.api import templates as _templates  # noqa: E402

app.include_router(_templates.router)

from topdown_agent.api import presets as _presets

app.include_router(_presets.router)

from topdown_agent.api import skills as _skills_api  # noqa: E402

app.include_router(_skills_api.router)

from topdown_agent.api import memory as _memory  # noqa: E402

app.include_router(_memory.router)

from topdown_agent.api import extensions as _extensions  # noqa: E402

app.include_router(_extensions.router)

from topdown_agent.api import dag as _dag  # noqa: E402

app.include_router(_dag.router)

from topdown_agent.api import sample_manifests as _sample_manifests  # noqa: E402

app.include_router(_sample_manifests.router)

from topdown_agent.api import node_output as _node_output  # noqa: E402

app.include_router(_node_output.router)

from topdown_agent.api import diagnostics as _diagnostics  # noqa: E402

app.include_router(_diagnostics.router)

from topdown_agent.api import artifacts as _artifacts  # noqa: E402

app.include_router(_artifacts.router)

from topdown_agent.api import workspace_file as _workspace_file  # noqa: E402

app.include_router(_workspace_file.router)

from topdown_agent.api import thread_messages as _thread_messages  # noqa: E402

app.include_router(_thread_messages.router)

from topdown_agent.api import thread_digest as _thread_digest  # noqa: E402
from topdown_agent.api import thread_state_lite as _thread_state_lite  # noqa: E402

app.include_router(_thread_digest.router)
app.include_router(_thread_state_lite.router)

from topdown_agent.api import threads_prune as _threads_prune  # noqa: E402

app.include_router(_threads_prune.router)

from topdown_agent.api import visualize as _visualize  # noqa: E402

app.include_router(_visualize.router)

from topdown_agent.api import model_config as _model_config

app.include_router(_model_config.router)

from topdown_agent.api import thread_events as _thread_events  # isort: skip
app.include_router(_thread_events.router)

from topdown_agent.api import run_summary as _run_summary

app.include_router(_run_summary.router)
