from __future__ import annotations

import asyncio
import logging
import os
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse

from topdown_agent.runtime import demo_presets as dp

router = APIRouter()
logger = logging.getLogger(__name__)

RESTORE_CONCURRENCY = 8


@dataclass
class DemoRequest:
    ticket_id: str
    config: dp.DemoConfig
    preset: dict[str, Any]
    language: str
    source_address: str
    status: str = "queued"
    thread_id: str | None = None
    completed_at: float | None = None


@dataclass
class DemoContinuation:
    ticket_id: str
    config: dp.DemoConfig
    thread_id: str
    ready: asyncio.Future
    admitted: bool = False


class DemoQueueFull(Exception):
    pass


class DemoWorkspaceRateLimit(Exception):
    pass


class DemoScheduler:
    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.lock = asyncio.Lock()
        self.requests: dict[str, DemoRequest | DemoContinuation] = {}
        self.queue: deque[str] = deque()
        self.active: dict[str, asyncio.Task] = {}
        self.inflight: dict[str, int] = {}
        self.workspace_creations: dict[str, deque[float]] = {}
        self.pending_workspaces: dict[str, int] = {}
        self.closed = False
        self.lock_file = None
        self.claimed_root: Path | None = None
        self.claimed_limit: int | None = None
        self.expiry_timer: asyncio.TimerHandle | None = None

    def claim(self, root: Path, limit: int | None = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        lock_file = (root / ".studio-demo-scheduler.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                if not lock_file.read(1):
                    lock_file.write(b"0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            lock_file.close()
            raise RuntimeError("A demo scheduler is already active for this workspace root") from exc
        self.lock_file = lock_file
        self.claimed_root = root.resolve()
        self.claimed_limit = limit

    def release(self) -> None:
        if self.lock_file is not None:
            self.lock_file.close()
            self.lock_file = None
            self.claimed_root = None
            self.claimed_limit = None

    def view(self, item: DemoRequest) -> dict[str, Any]:
        result: dict[str, Any] = {"ticket_id": item.ticket_id, "thread_id": item.ticket_id,
                                  "status": item.status}
        if item.status == "queued":
            result.update(self._queue_position(item.config, list(self.queue).index(item.ticket_id)))
        return result

    def _queue_position(self, config: dp.DemoConfig, position: int) -> dict[str, Any]:
        """``ahead``: sessions that must finish before this one starts (the running ones over
        the limit, then each one queued earlier); ``limit``: how many run at a time."""
        limit = config.max_concurrent
        over = len(self.active) - limit + 1 if limit is not None else len(self.active)
        return {"ahead": max(over, 0) + position, "limit": limit}

    def pump(self) -> None:
        while self.queue and not self.closed:
            item = self.requests[self.queue[0]]
            already_active = isinstance(item, DemoContinuation) and item.thread_id in self.active
            limit = item.config.max_concurrent
            if not already_active and limit is not None and len(self.active) >= limit:
                return
            self.queue.popleft()
            if isinstance(item, DemoContinuation):
                item.admitted = True
                self.inflight[item.thread_id] = self.inflight.get(item.thread_id, 0) + 1
                if not already_active:
                    self.active[item.thread_id] = asyncio.create_task(self.monitor_restored(item.thread_id))
                self.requests.pop(item.ticket_id)
                item.ready.set_result(None)
            else:
                item.status = "preparing"
                self.active[item.ticket_id] = asyncio.create_task(self.run(item))

    def _prune_workspace_creations(self, now: float) -> list[float]:
        deadlines: list[float] = []
        for address, expires in list(self.workspace_creations.items()):
            active = deque(deadline for deadline in expires if deadline > now)
            if active:
                self.workspace_creations[address] = active
                deadlines.append(min(active))
            else:
                self.workspace_creations.pop(address, None)
        return deadlines

    def expire_requests(self) -> None:
        if self.expiry_timer is not None:
            self.expiry_timer.cancel()
            self.expiry_timer = None
        now = self._clock()
        deadlines = self._prune_workspace_creations(now)
        for ticket_id, item in list(self.requests.items()):
            if isinstance(item, DemoRequest) and item.completed_at is not None:
                deadline = item.completed_at + item.config.request_ttl_seconds
                if deadline <= now:
                    self.requests.pop(ticket_id, None)
                else:
                    deadlines.append(deadline)
        if deadlines and not self.closed:
            self.expiry_timer = asyncio.get_running_loop().call_later(min(deadlines) - now, self.expire_requests)

    async def reserve_workspace(self, config: dp.DemoConfig, source_address: str) -> str:
        """Enforce demo queue backpressure and per-address workspace rate limits."""
        async with self.lock:
            if self.closed:
                raise DemoQueueFull
            now = self._clock()
            self._prune_workspace_creations(now)
            waiting_from_address = sum(
                isinstance(self.requests[ticket_id], DemoRequest)
                and self.requests[ticket_id].source_address == source_address
                for ticket_id in self.queue
            )
            if config.max_concurrent is not None and (
                    len(self.queue) >= config.max_queue or waiting_from_address >= config.max_queue_per_address):
                raise DemoQueueFull
            created = len(self.workspace_creations.get(source_address, ()))
            pending = self.pending_workspaces.get(source_address, 0)
            if created + pending >= config.max_workspaces_per_address:
                raise DemoWorkspaceRateLimit
            self.pending_workspaces[source_address] = pending + 1
            return source_address

    async def finish_workspace(self, source_address: str, *, commit: bool, ttl_seconds: float) -> None:
        """Release an in-flight workspace reservation, recording it only on success."""
        async with self.lock:
            remaining = self.pending_workspaces.get(source_address, 0) - 1
            if remaining > 0:
                self.pending_workspaces[source_address] = remaining
            else:
                self.pending_workspaces.pop(source_address, None)
            if commit:
                now = self._clock()
                self._prune_workspace_creations(now)
                self.workspace_creations.setdefault(source_address, deque()).append(now + ttl_seconds)
                self.expire_requests()

    def complete(self, item: DemoRequest, status: str) -> None:
        item.status = status
        item.completed_at = self._clock()
        self.expire_requests()

    async def submit(self, config: dp.DemoConfig, preset: dict, language: str, source_address: str) -> dict:
        item = DemoRequest(str(uuid4()), config, preset, language, source_address)
        async with self.lock:
            waiting_from_address = sum(
                isinstance(self.requests[ticket_id], DemoRequest)
                and self.requests[ticket_id].source_address == source_address
                for ticket_id in self.queue
            )
            if config.max_concurrent is not None and (
                    len(self.queue) >= config.max_queue or waiting_from_address >= config.max_queue_per_address):
                raise DemoQueueFull
            self.requests[item.ticket_id] = item
            self.queue.append(item.ticket_id)
            self.pump()
            return self.view(item)

    async def status(self, ticket_id: str) -> dict | None:
        async with self.lock:
            item = self.requests.get(ticket_id)
            return self.view(item) if isinstance(item, DemoRequest) else None

    async def followup_status(self, thread_id: str) -> dict[str, Any]:
        async with self.lock:
            for position, ticket_id in enumerate(self.queue):
                item = self.requests[ticket_id]
                if isinstance(item, DemoContinuation) and item.thread_id == thread_id:
                    return {"status": "queued", **self._queue_position(item.config, position)}
            return {"status": "idle"}

    async def enter(self, config: dp.DemoConfig, thread_id: str) -> None:
        item = DemoContinuation(str(uuid4()), config, thread_id, asyncio.get_running_loop().create_future())
        async with self.lock:
            if self.closed:
                raise RuntimeError("Demo scheduler is closed")
            if thread_id in self.active:
                self.inflight[thread_id] = self.inflight.get(thread_id, 0) + 1
                return
            self.requests[item.ticket_id] = item
            self.queue.append(item.ticket_id)
            self.pump()
        try:
            await asyncio.shield(item.ready)
        except BaseException:
            async with self.lock:
                if item.admitted:
                    self._leave(thread_id)
                elif self.requests.pop(item.ticket_id, None) is not None:
                    self.queue.remove(item.ticket_id)
                self.pump()
            raise

    def _leave(self, thread_id: str) -> None:
        count = self.inflight.get(thread_id, 0)
        if count <= 1:
            self.inflight.pop(thread_id, None)
        else:
            self.inflight[thread_id] = count - 1

    async def leave(self, thread_id: str) -> None:
        async with self.lock:
            self._leave(thread_id)

    async def finish(self, thread_id: str, removed: bool = False) -> None:
        async with self.lock:
            if removed:
                self.inflight.pop(thread_id, None)
            if self.inflight.get(thread_id) and not self.closed:
                self.active[thread_id] = asyncio.create_task(self.monitor_restored(thread_id))
            else:
                self.active.pop(thread_id, None)
                self.pump()

    async def restore(self) -> None:
        from topdown_agent.agent import run_wake
        from topdown_agent.api.deps import get_job_store, get_thread_store

        await get_job_store().initialize()
        store = get_thread_store()
        await store.initialize()
        threads = await store.demo_threads()

        gate = asyncio.Semaphore(RESTORE_CONCURRENCY)
        failures: dict[str, int] = {}

        async def exists(thread_id: str) -> bool | None:
            """True/False when known; None when the check timed out (lazy check)."""
            async with gate:
                try:
                    client = run_wake._client()
                    await asyncio.wait_for(client.threads.get(thread_id), timeout=3)
                except TimeoutError:
                    failures["timeout"] = failures.get("timeout", 0) + 1
                    return None
                except Exception as exc:
                    if run_wake._status_code(exc) == 404:
                        return False
                    kind = type(exc).__name__
                    failures[kind] = failures.get(kind, 0) + 1
                return True

        present = await asyncio.gather(*(exists(thread_id) for thread_id in threads))
        if failures:
            logger.warning(
                "Could not check %d restored demo session(s): %s",
                sum(failures.values()),
                ", ".join(f"{kind}={count}" for kind, count in sorted(failures.items())),
            )
        async with self.lock:
            # Timed-out threads get no monitor now; the first access (enter) checks them.
            for thread_id, found in zip(threads, present):
                if found:
                    self.active[thread_id] = asyncio.create_task(self.monitor_restored(thread_id))

    async def monitor_restored(self, thread_id: str) -> None:
        from topdown_agent.agent import run_wake

        removed = False
        try:
            while True:
                try:
                    client = run_wake._client()
                    break
                except Exception:
                    logger.exception("Could not connect to a demo session")
                    await asyncio.sleep(1)
            removed = await self.monitor(thread_id, client)
        finally:
            await self.finish(thread_id, removed)

    async def monitor(self, thread_id: str, client: Any, initial_run: asyncio.Task | None = None) -> bool:
        from topdown_agent.agent import goal, run_wake
        from topdown_agent.api.deps import get_job_store, get_thread_store

        while True:
            try:
                store = get_thread_store()
                await store.initialize()
                if not await store.is_demo(thread_id):
                    return True
                active_goal = await asyncio.to_thread(goal.is_active, thread_id)
                pending = await asyncio.to_thread(run_wake.pending_for, thread_id)
                job_store = get_job_store()
                await job_store.initialize()
                unfinished = await job_store.list_thread_unfinished_nodes(thread_id)
                try:
                    runs = await client.runs.list(thread_id, limit=20)
                except Exception as exc:
                    if run_wake._status_code(exc) == 404:
                        return True
                    raise
                if (initial_run is None or initial_run.done()) and not active_goal and not pending and not unfinished and not any(
                        run.get("status") in ("pending", "running") for run in runs):
                    async with self.lock:
                        if not self.inflight.get(thread_id):
                            return False
            except Exception:
                logger.exception("Could not check a demo session")
            await asyncio.sleep(1)

    async def run(self, item: DemoRequest) -> None:
        from topdown_agent.agent import run_wake
        from topdown_agent.api.deps import get_thread_store

        thread_id = item.ticket_id
        workspace: Path | None = None
        workspace_identity: os.stat_result | None = None
        marked = False
        failed = False
        removed = False

        def copy_and_identify() -> tuple[Path, os.stat_result]:
            path = dp.copy_workspace(item.config, item.preset, thread_id)
            return path, path.lstat()

        copying = asyncio.create_task(asyncio.to_thread(copy_and_identify))
        try:
            try:
                workspace, workspace_identity = await asyncio.shield(copying)
            except asyncio.CancelledError:
                try:
                    workspace, workspace_identity = await copying
                except Exception:
                    logger.warning("Could not finish copying a demo workspace", exc_info=True)
                raise
            _, prompt_file = await asyncio.to_thread(dp.prompt_for_language, item.preset, item.language)
            prompt = (await asyncio.to_thread(Path(prompt_file).read_bytes)).decode("utf-8")
            client = run_wake._client()
            await client.threads.create(thread_id=thread_id, metadata={
                "graph_id": "topdown_agent", "title": item.preset["title"][item.language], "title_by": "user",
            })
            store = get_thread_store()
            await store.initialize()
            await store.register_demo_workspace(thread_id, str(workspace))
            marked = True
            config = {"configurable": {"ui_lang": item.language}}
            if item.preset.get("goal") is True:
                # A card marked as a goal starts in goal mode, its prompt as the objective:
                # goal mode, not ordinary chat, carries multi-step work through to the end.
                config["configurable"]["goal_objective"] = prompt
            try:
                run = await client.runs.create(
                    thread_id, "topdown_agent", input={"messages": [{"type": "human", "content": [
                        {"type": "text", "text": prompt}]}], "approval_mode": "auto"},
                    config=config,
                    stream_mode=["values", "messages-tuple", "updates", "custom"],
                    stream_subgraphs=True,
                )
            except (OSError, TimeoutError, httpx.TransportError):
                logger.warning("Demo start response was interrupted; checking its state", exc_info=True)

                async def recover_start() -> dict:
                    while True:
                        try:
                            runs = await client.runs.list(thread_id, limit=20)
                            if runs:
                                return runs[0]
                        except Exception:
                            logger.exception("Could not check a demo start")
                        await asyncio.sleep(1)

                run = await asyncio.wait_for(recover_start(), timeout=item.config.start_recovery_timeout_seconds)
            async with self.lock:
                item.thread_id = thread_id
                self.complete(item, "started")
            async def join_run() -> None:
                try:
                    await client.runs.join(thread_id, run["run_id"])
                except Exception:
                    logger.warning("Could not join a demo run; checking its state", exc_info=True)

            joining = asyncio.create_task(join_run())
            try:
                removed = await self.monitor(thread_id, client, joining)
            finally:
                joining.cancel()
                await asyncio.gather(joining, return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Could not start or monitor a demo session")
            failed = item.status != "started"
        finally:
            if workspace is not None and workspace_identity is not None and not marked:
                try:
                    await asyncio.to_thread(dp.remove_created_workspace, workspace, workspace_identity)
                except Exception:
                    logger.exception("Could not remove a demo workspace")
            if failed:
                async with self.lock:
                    self.complete(item, "failed")
            await self.finish(item.ticket_id, removed)

    async def shutdown(self) -> None:
        async with self.lock:
            self.closed = True
            if self.expiry_timer is not None:
                self.expiry_timer.cancel()
                self.expiry_timer = None
            tasks = list(self.active.values())
            for ticket_id in self.queue:
                item = self.requests[ticket_id]
                if isinstance(item, DemoContinuation) and not item.ready.done():
                    item.ready.set_exception(RuntimeError("Demo scheduler is closed"))
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


_RUN_PATH = re.compile(r"^/threads/([^/]+)/runs(?:/(?:stream|wait))?/?$")


class DemoRunGate:
    def __init__(self, app, scheduler):
        self.app = app
        self.scheduler = scheduler

    async def __call__(self, scope, receive, send):
        match = _RUN_PATH.fullmatch(scope.get("path", ""))
        if scope["type"] != "http" or scope["method"] != "POST" or match is None:
            return await self.app(scope, receive, send)
        from topdown_agent.runtime.state_db import studio_db_path

        if not Path(studio_db_path()).is_file():
            return await self.app(scope, receive, send)
        scheduler = self.scheduler()
        if scheduler is None:
            if os.environ.get("STUDIO_DEMO_PRESETS"):
                return await JSONResponse({"error": "Demo capacity is unavailable"}, status_code=503)(scope, receive, send)
            return await self.app(scope, receive, send)
        if not os.environ.get("STUDIO_DEMO_PRESETS") and scheduler.claimed_root is None:
            return await self.app(scope, receive, send)
        from topdown_agent.api.deps import get_thread_store

        store = get_thread_store()
        await store.initialize()
        thread_id = match.group(1)
        if not await store.is_demo(thread_id):
            return await self.app(scope, receive, send)
        try:
            config = await asyncio.to_thread(dp.load_config)
        except dp.DemoConfigError:
            config = None
        if (config is None or (scheduler.claimed_root is not None and scheduler.claimed_root != config.workspace_root)
                or (scheduler.claimed_limit is not None and scheduler.claimed_limit != config.max_concurrent)):
            return await JSONResponse({"error": "Demo configuration is unavailable"}, status_code=503)(scope, receive, send)

        buffered: deque[dict] = deque()

        async def disconnected():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                buffered.append(message)

        async def replay():
            return buffered.popleft() if buffered else await receive()

        admission = asyncio.create_task(scheduler.enter(config, thread_id))
        disconnect = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait({admission, disconnect}, return_when=asyncio.FIRST_COMPLETED)
            if disconnect in done:
                await disconnect
                return
            try:
                await admission
            except RuntimeError:
                return await JSONResponse({"error": "Demo capacity is unavailable"}, status_code=503)(scope, receive, send)
            disconnect.cancel()
            await asyncio.gather(disconnect, return_exceptions=True)
            return await self.app(scope, replay, send)
        finally:
            disconnect.cancel()
            if not admission.done():
                admission.cancel()
            results = await asyncio.gather(admission, disconnect, return_exceptions=True)
            if results[0] is None:
                await scheduler.leave(thread_id)


def _scheduler(request: Request) -> DemoScheduler:
    return request.app.state.demo_scheduler


def demo_mode_enabled() -> bool:
    """Return True when STUDIO_DEMO_PRESETS is configured (matches X-Studio-Demo)."""
    return bool(os.environ.get("STUDIO_DEMO_PRESETS"))


@router.get("/demo-presets")
async def list_presets() -> JSONResponse:
    try:
        config = await asyncio.to_thread(dp.load_config)
    except dp.DemoConfigError:
        return JSONResponse({"error": "Demo configuration is unavailable"}, status_code=503)
    presets = await asyncio.to_thread(lambda: [dp.public_preset(p) for p in config.presets]) if config else []
    return JSONResponse({"presets": presets},
                        headers={"X-Studio-Demo": "1" if demo_mode_enabled() else "0",
                                 "Access-Control-Expose-Headers": "X-Studio-Demo"})


@router.get("/demo-presets/requests/{ticket_id}")
async def request_status(ticket_id: str, request: Request) -> JSONResponse:
    result = await _scheduler(request).status(ticket_id)
    return JSONResponse(result, status_code=200) if result else JSONResponse({"error": "Not found"}, status_code=404)


@router.get("/demo-presets/queue/{thread_id}")
async def followup_queue_status(thread_id: str, request: Request) -> JSONResponse:
    result = await _scheduler(request).followup_status(thread_id)
    if result["status"] == "idle":
        from topdown_agent.api.deps import get_thread_store

        store = get_thread_store()
        await store.initialize()
        if not await store.is_demo(thread_id):
            result = {"status": "ordinary"}
    return JSONResponse(result)


@router.get("/demo-presets/{preset_id}/cover")
async def preset_cover(preset_id: str):
    try:
        config = await asyncio.to_thread(dp.load_config)
    except dp.DemoConfigError:
        return JSONResponse({"error": "Demo configuration is unavailable"}, status_code=503)
    preset = next((p for p in config.presets if p["id"] == preset_id), None) if config else None
    cover = Path(preset["cover"]) if preset and preset.get("cover") else None
    if cover is None or not await asyncio.to_thread(cover.is_file):
        return JSONResponse({"error": "Not found"}, status_code=404)
    return FileResponse(cover)


@router.post("/demo-presets/{preset_id}/start")
async def start_preset(preset_id: str, request: Request) -> JSONResponse:
    try:
        config = await asyncio.to_thread(dp.load_config)
    except dp.DemoConfigError:
        return JSONResponse({"error": "Demo configuration is unavailable"}, status_code=503)
    preset = next((p for p in config.presets if p["id"] == preset_id), None) if config else None
    if preset is None or config is None:
        return JSONResponse({"error": "Not found"}, status_code=404)
    if preset.get("kind") == "example":
        return JSONResponse({"error": "This example is read-only and cannot be started."}, status_code=403)
    scheduler = _scheduler(request)
    if ((scheduler.claimed_root is not None and scheduler.claimed_root != config.workspace_root)
            or (scheduler.claimed_limit is not None and scheduler.claimed_limit != config.max_concurrent)):
        return JSONResponse({"error": "Demo configuration requires a restart"}, status_code=503)
    try:
        body = await request.json()
    except ValueError:
        body = {}
    language = body.get("language") if isinstance(body, dict) else None
    language = language if language in ("zh", "en") else "zh"
    address = request.client.host if request.client else "unknown"
    try:
        result = await scheduler.submit(config, preset, language, address)
    except DemoQueueFull:
        return JSONResponse({"error": "The demo queue is full. Please try again later."}, status_code=429)
    from topdown_agent.api import demo_owner  # imports demo_mode_enabled from here

    await demo_owner.record_thread_safely(result["thread_id"], demo_owner.owner_of(request.scope))
    return JSONResponse(result, status_code=202)
