"""Asynchronous background task manager for tool module installation and restricted acquisition."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from topdown_agent.common.timeutil import utcnow
from topdown_agent.config import settings
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database
from topdown_agent.launcher import config_gen, installer
from topdown_agent.launcher.generations import (
    INSTALL_LOCK_FILENAME,
    GenerationPointer,
    read_current_pointer,
    read_installed_modules,
    write_installed_modules,
)
from topdown_agent.launcher.manifest import (
    ReleaseManifest,
    RestrictedToolSpec,
    load_release_manifest,
    resolve_module_closure,
)
from topdown_agent.launcher.paths import (
    InstallLockError,
    LauncherError,
    LauncherPaths,
    load_current_runtime,
    resolve_paths,
    resolve_pg_socket_dir,
)
from topdown_agent.launcher.restricted_acquire import (
    AcquireDeps,
    AcquireError,
    acquire_direct_license,
    acquire_from_url,
)
from topdown_agent.launcher.tool_import import ImportResult, ToolsImportOptions, import_restricted_tool
from topdown_agent.platform_layer import file_lock
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.repos.tool_tasks import (
    IN_FLIGHT_STATUSES,
    TERMINAL_STATUSES,
    AwaitingUserSpec,
    ProgressPatch,
    ReconciledTask,
    TaskAwaitingUser,
    TaskKind,
    TaskStage,
    TerminalOutcome,
    ToolTaskSnapshot,
)
from topdown_agent.repos.tool_tasks import TaskStatus as TaskStatus
from topdown_agent.runtime import run_table, state_db, task_lifecycle
from topdown_agent.service import config_reload, tool_supply

logger = logging.getLogger(__name__)

_TERMINAL_STATUSES = TERMINAL_STATUSES
DEFAULT_MAX_HISTORY = 50


class TaskCancelledError(Exception):
    """Raised cooperatively inside a background worker when cancellation is requested."""


@dataclass
class _TaskRecord:
    snapshot: ToolTaskSnapshot
    cancel_event: threading.Event
    async_task: asyncio.Task[None] | None = None
    loop: asyncio.AbstractEventLoop | None = None
    persisted: bool = False


class ToolTaskContext:
    """Thread-safe progress and cooperative cancellation handle passed to worker functions."""

    def __init__(self, manager: ToolTaskManager, task_id: str, cancel_event: threading.Event) -> None:
        self._manager = manager
        self.task_id = task_id
        self.cancel_event = cancel_event

    def check_cancelled(self) -> None:
        """Raise ``TaskCancelledError`` if cancellation has been requested for this task."""
        if self.cancel_event.is_set():
            raise TaskCancelledError("Task cancelled by user")

    def set_stage(
        self, stage: TaskStage, message: str = "", *,
        downloaded_bytes: int | None = None, total_bytes: int | None = None,
    ) -> None:
        """Update and durably persist the current stage, status message, and optional byte counters."""
        self.check_cancelled()
        self._manager._update_running(
            self.task_id, stage=stage, message=message,
            downloaded_bytes=downloaded_bytes, total_bytes=total_bytes, sync_db=True,
        )

    def report_progress(self, downloaded_bytes: int, total_bytes: int | None = None) -> None:
        """Record downloaded byte progress and abort cooperatively if cancelled."""
        self.check_cancelled()
        self._manager._update_running(self.task_id, downloaded_bytes=downloaded_bytes, total_bytes=total_bytes)

    def request_user_action(
        self, *, reason: str | None = None, message: str | None = None, payload: dict[str, Any] | None = None,
        next_step: str | None = None, official_url: str | None = None, license_url: str | None = None,
    ) -> None:
        """Pause the worker in ``awaiting_user`` state and trigger a user-action wake."""
        self.check_cancelled()
        raise TaskAwaitingUser(
            reason=reason, message=message, payload=payload,
            next_step=next_step, official_url=official_url, license_url=license_url,
        )

WorkerFn = Callable[[ToolTaskContext], dict[str, Any]]

def _is_lock_busy_error(exc: BaseException) -> bool:
    return isinstance(exc, (InstallLockError, file_lock.LockTimeout)) or (
        isinstance(exc, LauncherError) and isinstance(exc.__cause__, file_lock.LockTimeout)
    )


def _failure_outcome(exc: BaseException) -> TerminalOutcome:
    if isinstance(exc, AcquireError):
        return TerminalOutcome(
            status="failed", stage="error", message=exc.message or str(exc), error_code=exc.error_code,
            next_step=exc.next_step, official_url=exc.official_url, license_url=exc.license_url,
        )
    if _is_lock_busy_error(exc):
        return TerminalOutcome(
            status="failed", stage="error", message=str(exc), error_code="INSTALL_LOCK_BUSY",
            next_step="Wait for the running install or import operation to finish, then retry.",
        )
    if isinstance(exc, LauncherError):
        return TerminalOutcome(
            status="failed", stage="error", message=str(exc), error_code="LAUNCHER_ERROR",
            next_step="Check the error details and retry.",
        )
    return TerminalOutcome(
        status="failed", stage="error", message=str(exc), error_code="INTERNAL_ERROR",
        next_step="Check backend logs for details and retry.",
    )


def _open_shared_database() -> Database | None:
    db = state_db._database
    return db if db is not None and db.is_open else None


class ToolTaskManager:
    """Persistent + in-memory tracker for tool acquisition and setup background tasks."""

    def __init__(
        self, *, max_history: int = DEFAULT_MAX_HISTORY,
        db: Database | None = None, db_provider: Callable[[], Database | None] | None = None,
    ) -> None:
        self._max_history = max(1, max_history)
        self._db, self._db_provider = db, db_provider
        self._lock = threading.Lock()
        self._records: dict[str, _TaskRecord] = {}
        self._order: list[str] = []

    def _resolve_db(self) -> Database | None:
        return self._db if self._db is not None else (self._db_provider() if self._db_provider else None)

    def _new_snapshot(
        self, kind: TaskKind, targets: Sequence[str], *,
        message: str = "", thread_id: str | None = None, request_id: str | None = None,
    ) -> ToolTaskSnapshot:
        now = utcnow()
        return ToolTaskSnapshot(
            task_id=f"tool-{secrets.token_hex(8)}", kind=kind, targets=tuple(targets), status="queued",
            stage="queued", message=message or "Queued", created_at=now, updated_at=now,
            thread_id=thread_id, request_id=request_id,
        )

    def _register_and_launch(self, snap: ToolTaskSnapshot, worker_fn: WorkerFn, *, persisted: bool) -> ToolTaskSnapshot:
        record = _TaskRecord(
            snapshot=snap, cancel_event=threading.Event(), loop=asyncio.get_running_loop(), persisted=persisted,
        )
        with self._lock:
            self._records[snap.task_id] = record
            if snap.task_id not in self._order:
                self._order.append(snap.task_id)
        task = asyncio.create_task(self._run_task(snap.task_id, worker_fn), name=f"tool-task-{snap.task_id}")
        record.async_task = task
        task_lifecycle.track(task)
        return snap

    def submit(
        self, kind: TaskKind, targets: Sequence[str], worker_fn: WorkerFn, *,
        message: str = "", thread_id: str | None = None, request_id: str | None = None,
    ) -> ToolTaskSnapshot:
        """Register and launch a background task tracked via ``task_lifecycle.track``."""
        snap = self._new_snapshot(kind, targets, message=message, thread_id=thread_id, request_id=request_id)
        return self._register_and_launch(snap, worker_fn, persisted=False)

    async def submit_async(
        self, kind: TaskKind, targets: Sequence[str], worker_fn: WorkerFn, *,
        message: str = "", thread_id: str | None = None, request_id: str | None = None,
    ) -> ToolTaskSnapshot:
        """Durably insert a queued task into SQLite (when configured) and launch its worker."""
        snap = self._new_snapshot(kind, targets, message=message, thread_id=thread_id, request_id=request_id)
        db, persisted = self._resolve_db(), False
        if db is not None:
            await ensure_open(db)
            async with db.write() as tx:
                row = await tool_tasks_repo.insert(tx, snap.to_new_task(owner_pid=os.getpid()))
            snap, persisted = ToolTaskSnapshot.from_row(row), True
        return self._register_and_launch(snap, worker_fn, persisted=persisted)

    async def resume_async(
        self, task_id: str, worker_fn: WorkerFn, *, message: str = "Resumed",
    ) -> ToolTaskSnapshot | None:
        """Resume an ``awaiting_user`` task with an incremented attempt and launch ``worker_fn``."""
        if (db := self._resolve_db()) is not None:
            await ensure_open(db)
            async with db.write() as tx:
                row = await tool_tasks_repo.resume_awaiting_user(tx, task_id, message=message, owner_pid=os.getpid())
            return self._register_and_launch(ToolTaskSnapshot.from_row(row), worker_fn, persisted=True) if row else None
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.snapshot.status != "awaiting_user":
                return None
            snap = rec.snapshot.with_resumed_attempt(message=message, now=utcnow())
        return self._register_and_launch(snap, worker_fn, persisted=False)

    def list_tasks(self) -> list[ToolTaskSnapshot]:
        """Return in-memory snapshots ordered from newest to oldest."""
        with self._lock:
            return [self._records[tid].snapshot for tid in reversed(self._order) if tid in self._records]

    async def list_tasks_async(
        self, *, thread_id: str | None = None, limit: int | None = None,
    ) -> list[ToolTaskSnapshot]:
        """Return snapshots from SQLite when configured, falling back to in-memory history."""
        if (db := self._resolve_db()) is None:
            tasks = [t for t in self.list_tasks() if thread_id is None or t.thread_id == thread_id]
            return tasks[:limit] if limit is not None else tasks
        await ensure_open(db)
        async with db.read() as conn:
            rows = await tool_tasks_repo.list_recent(conn, limit=limit or self._max_history, thread_id=thread_id)
        return [ToolTaskSnapshot.from_row(r) for r in rows]

    def get(self, task_id: str) -> ToolTaskSnapshot | None:
        """Return the latest in-memory snapshot for ``task_id``, or ``None`` if unknown."""
        with self._lock:
            rec = self._records.get(task_id)
            return rec.snapshot if rec is not None else None

    async def get_async(self, task_id: str) -> ToolTaskSnapshot | None:
        """Return the latest snapshot from SQLite when configured, else from memory."""
        if (db := self._resolve_db()) is not None:
            await ensure_open(db)
            async with db.read() as conn:
                row = await tool_tasks_repo.get(conn, task_id)
            if row is not None:
                return ToolTaskSnapshot.from_row(row)
        return self.get(task_id)

    def cancel(self, task_id: str) -> ToolTaskSnapshot | None:
        """Signal cooperative cancellation for ``task_id`` and return its current snapshot."""
        now, persist_awaiting = utcnow(), False
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.snapshot.status in _TERMINAL_STATUSES:
                return rec.snapshot if rec is not None else None
            rec.cancel_event.set()
            if rec.snapshot.status == "awaiting_user":
                outcome = TerminalOutcome(status="cancelled", stage="cancelled", message="Cancelled by user")
                updated = rec.snapshot.with_terminal_outcome(outcome, now=now)
                persist_awaiting = True
            else:
                updated = replace(rec.snapshot, message="Cancellation requested", updated_at=now)
            rec.snapshot = updated
            if persist_awaiting:
                self._prune_finished_locked()
        if persist_awaiting and self._resolve_db() is not None:
            try:
                t = asyncio.create_task(self._cancel_in_db(task_id), name=f"tool-task-cancel-{task_id}")
                task_lifecycle.track(t)
            except RuntimeError:
                pass
        return updated

    async def cancel_async(self, task_id: str) -> ToolTaskSnapshot | None:
        """Cancel a queued, running, or ``awaiting_user`` task and synchronize with SQLite."""
        if (db := self._resolve_db()) is None:
            return self.cancel(task_id)
        await ensure_open(db)
        with self._lock:
            rec = self._records.get(task_id)
            if rec is not None and rec.snapshot.status in _TERMINAL_STATUSES:
                return rec.snapshot
            if rec is not None:
                rec.cancel_event.set()
                if rec.snapshot.status == "running" and rec.async_task is not None and not rec.async_task.done():
                    rec.snapshot = replace(rec.snapshot, message="Cancellation requested", updated_at=utcnow())
                    return rec.snapshot
        return await self._cancel_in_db(task_id)

    async def _cancel_in_db(self, task_id: str) -> ToolTaskSnapshot | None:
        if (db := self._resolve_db()) is None:
            return self.get(task_id)
        await ensure_open(db)
        outcome = TerminalOutcome(status="cancelled", stage="cancelled", message="Cancelled by user")
        async with db.write() as tx:
            row, _ = await tool_tasks_repo.finish(tx, task_id, outcome, enqueue_wake=False)
            row = row or await tool_tasks_repo.get(tx, task_id)
        if row is None:
            return None
        snap = ToolTaskSnapshot.from_row(row)
        self._sync_memory_snapshot(snap)
        return snap

    async def _refresh_reconciled_memory(self, db: Database, reconciled: Sequence[ReconciledTask]) -> None:
        async with db.read() as conn:
            for item in reconciled:
                if (row := await tool_tasks_repo.get(conn, item.task_id)) is not None:
                    self._sync_memory_snapshot(ToolTaskSnapshot.from_row(row))

    async def reconcile_on_startup(self, db: Database) -> list[ReconciledTask]:
        """Reconcile orphaned in-flight rows in ``db`` after a crash and kick wake delivery."""
        await ensure_open(db)
        with self._lock:
            active_ids = {
                tid for tid, rec in self._records.items()
                if rec.snapshot.status in IN_FLIGHT_STATUSES and rec.async_task and not rec.async_task.done()
            }
        async with db.write() as tx:
            reconciled = await tool_tasks_repo.reconcile_on_startup(tx, active_task_ids=active_ids)
        for item in reconciled:
            if item.wake_enqueued and item.thread_id:
                run_table.kick_outbox(item.thread_id)
        if reconciled:
            await self._refresh_reconciled_memory(db, reconciled)
        return reconciled

    def reset(self) -> None:
        """Signal cancellation on any active workers and clear tracked history (tests)."""
        with self._lock:
            for rec in self._records.values():
                rec.cancel_event.set()
            self._records.clear()
            self._order.clear()

    def _sync_memory_snapshot(self, snap: ToolTaskSnapshot, *, cancel_worker: bool = False) -> None:
        with self._lock:
            if (rec := self._records.get(snap.task_id)) is None:
                return
            if cancel_worker:
                rec.cancel_event.set()
            rec.snapshot = snap
            if snap.status in _TERMINAL_STATUSES:
                self._prune_finished_locked()

    async def _persist_running(self, task_id: str, patch: ProgressPatch) -> None:
        if (db := self._resolve_db()) is None or not db.is_open:
            return
        async with db.write() as tx:
            row = await tool_tasks_repo.update_running(tx, task_id, patch)
            existing = await tool_tasks_repo.get(tx, task_id) if row is None else None
        if existing is not None and existing["status"] in _TERMINAL_STATUSES:
            self._sync_memory_snapshot(ToolTaskSnapshot.from_row(existing), cancel_worker=True)

    def _update_running(
        self, task_id: str, *, stage: TaskStage | None = None, message: str | None = None,
        downloaded_bytes: int | None = None, total_bytes: int | None = None, sync_db: bool = False,
    ) -> None:
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.snapshot.status in _TERMINAL_STATUSES:
                return
            snap = rec.snapshot
            updated = replace(
                snap, status="running",
                stage=stage if stage is not None else snap.stage,
                message=message if message is not None else snap.message,
                downloaded_bytes=downloaded_bytes if downloaded_bytes is not None else snap.downloaded_bytes,
                total_bytes=total_bytes if total_bytes is not None else snap.total_bytes,
                updated_at=utcnow(),
            )
            rec.snapshot = updated
            loop = rec.loop
        if not sync_db or loop is None or self._resolve_db() is None:
            return
        patch = ProgressPatch(
            stage=stage, message=message,
            downloaded_bytes=updated.downloaded_bytes, total_bytes=updated.total_bytes,
        )
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop and not loop.is_closed():
            asyncio.run_coroutine_threadsafe(self._persist_running(task_id, patch), loop).result()

    async def _ensure_persisted(self, task_id: str) -> None:
        if (db := self._resolve_db()) is None:
            return
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.persisted:
                return
            snap = rec.snapshot
        await ensure_open(db)
        async with db.write() as tx:
            if await tool_tasks_repo.get(tx, task_id) is None:
                await tool_tasks_repo.insert(tx, snap.to_new_task(owner_pid=os.getpid()))
        with self._lock:
            if (cur := self._records.get(task_id)) is not None:
                cur.persisted = True

    def _apply_db_transition(self, row: Any, woke: bool) -> None:
        if row is not None:
            self._sync_memory_snapshot(ToolTaskSnapshot.from_row(row))
            if woke and row["thread_id"]:
                run_table.kick_outbox(str(row["thread_id"]))

    async def _mark_awaiting_user_async(self, task_id: str, spec: AwaitingUserSpec) -> None:
        if (db := self._resolve_db()) is not None:
            await ensure_open(db)
            async with db.write() as tx:
                row, woke = await tool_tasks_repo.transition_awaiting_user(tx, task_id, spec, enqueue_wake=True)
                row = row or await tool_tasks_repo.get(tx, task_id)
            self._apply_db_transition(row, woke)
            return
        with self._lock:
            if (rec := self._records.get(task_id)) is not None and rec.snapshot.status not in _TERMINAL_STATUSES:
                rec.snapshot = rec.snapshot.with_awaiting_user(spec, now=utcnow())

    async def _finish_async(self, task_id: str, outcome: TerminalOutcome) -> None:
        if (db := self._resolve_db()) is not None:
            with self._lock:
                snap = self._records[task_id].snapshot if task_id in self._records else None
            if snap is not None and outcome.downloaded_bytes is None:
                outcome = replace(outcome, downloaded_bytes=snap.downloaded_bytes, total_bytes=snap.total_bytes)
            await ensure_open(db)
            async with db.write() as tx:
                row, woke = await tool_tasks_repo.finish(tx, task_id, outcome, enqueue_wake=True)
                row = row or await tool_tasks_repo.get(tx, task_id)
            return self._apply_db_transition(row, woke)
        with self._lock:
            if (rec := self._records.get(task_id)) is not None and rec.snapshot.status not in _TERMINAL_STATUSES:
                rec.snapshot = rec.snapshot.with_terminal_outcome(outcome, now=utcnow())
                self._prune_finished_locked()

    def _prune_finished_locked(self) -> None:
        finished = [
            t for t in self._order if t in self._records and self._records[t].snapshot.status in _TERMINAL_STATUSES
        ]
        if (excess := len(finished) - self._max_history) <= 0:
            return
        to_drop = set(finished[:excess])
        for tid in to_drop:
            self._records.pop(tid, None)
        self._order = [tid for tid in self._order if tid not in to_drop]

    async def _run_task(self, task_id: str, worker_fn: WorkerFn) -> None:
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None:
                return
            cancel_event = rec.cancel_event
        await self._ensure_persisted(task_id)
        if cancel_event.is_set():
            return await self._finish_async(
                task_id, TerminalOutcome(status="cancelled", stage="cancelled", message="Cancelled before start"),
            )
        self._update_running(task_id, stage="queued", message="Starting")
        await self._persist_running(task_id, ProgressPatch(stage="queued", message="Starting"))
        ctx = ToolTaskContext(self, task_id, cancel_event)
        try:
            result = await asyncio.to_thread(worker_fn, ctx)
        except TaskAwaitingUser as exc:
            await self._mark_awaiting_user_async(task_id, exc.spec)
        except TaskCancelledError as exc:
            await self._finish_async(
                task_id, TerminalOutcome(status="cancelled", stage="cancelled", message=str(exc) or "Cancelled"),
            )
        except asyncio.CancelledError:
            cancel_event.set()
            await self._finish_async(
                task_id, TerminalOutcome(status="cancelled", stage="cancelled", message="Cancelled"),
            )
            raise
        except Exception as exc:  # isolation point: background tool task records failure instead of crashing loop
            if not isinstance(exc, (AcquireError, LauncherError, file_lock.LockTimeout)):
                logger.exception("tool setup task %s failed unexpectedly", task_id)
            await self._finish_async(task_id, _failure_outcome(exc))
        else:
            await self._finish_async(
                task_id, TerminalOutcome(status="completed", stage="done", message="Completed", result=result),
            )


_DEFAULT_MANAGER = ToolTaskManager(db_provider=_open_shared_database)


def get_tool_task_manager() -> ToolTaskManager:
    """Return the process-wide ``ToolTaskManager`` singleton."""
    return _DEFAULT_MANAGER


def reset_tool_task_manager() -> None:
    """Clear tracked tasks on the process-wide manager (for test isolation)."""
    _DEFAULT_MANAGER.reset()


async def reconcile_startup_safe(db: Database) -> list[ReconciledTask]:
    """Reconcile orphaned in-flight tool tasks on startup without failing backend resume."""
    try:
        return await _DEFAULT_MANAGER.reconcile_on_startup(db)
    except Exception:  # isolation point: tool-task reconciliation failure must not block wake delivery resume
        logger.exception("failed reconciling interrupted tool tasks on startup")
        return []


# ── Worker helpers for managed module installation & restricted acquisition ──


def _noop_reload(_port: int, _token: str) -> bool:
    return False


def load_managed_release(paths: LauncherPaths) -> tuple[GenerationPointer, ReleaseManifest] | None:
    """Load the active runtime pointer and release manifest, returning ``None`` when unmanaged."""
    try:
        pointer = read_current_pointer(paths.data_dir, missing_ok=True)
    except LauncherError:
        return None
    if pointer is None:
        return None
    runtime_dir = paths.data_dir / pointer.current
    if not runtime_dir.is_dir():
        return None
    try:
        manifest = load_release_manifest(runtime_dir / "release.json")
    except LauncherError:
        return None
    return pointer, manifest


def resolve_backend_launcher_paths() -> LauncherPaths:
    """Resolve launcher paths aligned with the backend process environment.

    ``config_gen.build_backend_env`` strips ``XDG_*`` and forwards ``MSRYZEN_DATA_DIR``,
    ``STUDIO_STATE_DIR``, and ``TOOL_SERVICE_CONFIG``. Overlay those explicit paths onto
    ``resolve_paths()`` so catalog, state writes, and hot reloads stay aligned with the
    active launcher session.
    """
    base = resolve_paths()
    data_dir = settings.msryzen_data_dir_env() or base.data_dir
    state_dir = settings.studio_state_dir_env() or base.state_dir
    tool_cfg_raw = (settings.tool_service_config_env() or "").strip()
    if tool_cfg_raw:
        run_dir = Path(tool_cfg_raw).expanduser().parent
        run_from_xdg = True
    else:
        run_dir = base.run_dir
        run_from_xdg = base.run_dir_from_xdg
    pg_sock_dir, pg_fallback = resolve_pg_socket_dir(run_dir, state_dir)
    return LauncherPaths(
        data_dir=data_dir,
        state_dir=state_dir,
        run_dir=run_dir,
        run_dir_from_xdg=run_from_xdg,
        pg_sock_dir=pg_sock_dir,
        pg_sock_fallback=pg_fallback,
    )


def _reload_managed_service_config(paths: LauncherPaths, svc: Any | None) -> bool:
    with config_reload.RELOAD_LOCK:
        if load_managed_release(paths) is not None:
            cfg_path = config_gen.generate_tool_service_config(load_current_runtime(paths.data_dir), paths)
            if svc is not None and callable(getattr(svc, "reload_config", None)):
                return bool(svc.reload_config(cfg_path))
    return False


def hot_reload_managed_runtime(paths: LauncherPaths, svc: Any | None) -> bool:
    """Regenerate ``tool_service.toml`` (if managed), reload ``ToolService``, and refresh supply."""
    reloaded = _reload_managed_service_config(paths, svc)
    tool_supply.changed()
    tool_supply.detect()
    return reloaded


def reload_managed_config_nonblocking(paths: LauncherPaths, svc: Any | None) -> bool:
    """Regenerate ``tool_service.toml`` (if managed), reload ``ToolService``, and trigger async detect."""
    reloaded = _reload_managed_service_config(paths, svc)
    tool_supply.changed()
    tool_supply.trigger_detect()
    return reloaded


class _CancellableResponse:
    """Response proxy that reports download bytes and aborts cooperatively on cancellation."""

    def __init__(self, inner: Any, ctx: ToolTaskContext, base_bytes: int, total_bytes: int | None) -> None:
        self._inner = inner
        self._ctx = ctx
        self._downloaded = base_bytes
        self._total = total_bytes

    def read(self, size: int = -1) -> bytes:
        self._ctx.check_cancelled()
        chunk = self._inner.read(size)
        if chunk:
            self._downloaded += len(chunk)
            self._ctx.report_progress(self._downloaded, self._total)
        return chunk

    def __enter__(self) -> _CancellableResponse:
        if hasattr(self._inner, "__enter__"):
            self._inner.__enter__()
        return self

    def __exit__(self, *args: object) -> None:
        if hasattr(self._inner, "__exit__"):
            self._inner.__exit__(*args)


@dataclass(frozen=True)
class ModuleInstallWork:
    """Immutable inputs for a background module installation worker."""

    paths: LauncherPaths
    targets: tuple[str, ...]
    mirror: str | None = None
    offline: str | None = None
    urlopen_fn: Callable[[str, float], Any] | None = None


def _install_modules_locked(work: ModuleInstallWork, ctx: ToolTaskContext) -> tuple[list[str], list[str]]:
    loaded = load_managed_release(work.paths)
    if loaded is None:
        raise LauncherError("Managed Linux runtime is no longer available.")
    pointer, manifest = loaded
    installed = read_installed_modules(work.paths.data_dir)
    closure = resolve_module_closure(manifest, work.targets)
    pending = [
        spec for spec in closure
        if not installer.installed_module_dir_exists(work.paths.data_dir, spec, installed)
    ]
    if not pending:
        return [], [mod.name for mod in closure]
    source = installer.resolve_install_source(work.paths.data_dir, mirror=work.mirror, offline=work.offline)
    rt_python = work.paths.data_dir / pointer.current / "core" / "bin" / "python"
    py_arg: Path | None = rt_python if rt_python.is_file() else None
    total_bytes = sum(mod.payload.size for mod in pending)
    done_bytes = 0
    updated = dict(installed)
    newly_all: list[str] = []
    base_urlopen = work.urlopen_fn or installer.InstallerDeps().urlopen_fn
    for spec in pending:
        ctx.check_cancelled()
        ctx.set_stage(
            "downloading",
            f"Installing module {spec.name} ({spec.version})",
            downloaded_bytes=done_bytes,
            total_bytes=total_bytes,
        )

        def _wrapped_open(url: str, timeout: float, offset: int = done_bytes) -> Any:
            return _CancellableResponse(base_urlopen(url, timeout), ctx, offset, total_bytes)

        deps = installer.InstallerDeps(urlopen_fn=_wrapped_open)
        updated, newly = installer.stage_and_install_modules(
            (spec,), source, work.paths.data_dir, updated, deps=deps, runtime_python=py_arg,
        )
        write_installed_modules(work.paths.data_dir, updated)
        done_bytes += spec.payload.size
        ctx.report_progress(done_bytes, total_bytes)
        newly_all.extend(newly)
    return newly_all, [mod.name for mod in closure]


def run_module_install_worker(work: ModuleInstallWork, svc: Any | None, ctx: ToolTaskContext) -> dict[str, Any]:
    """Acquire the exclusive install lock, install requested modules, and hot-reload tool config."""
    ctx.check_cancelled()
    work.paths.data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = work.paths.data_dir / INSTALL_LOCK_FILENAME
    try:
        with file_lock.exclusive(lock_path, timeout=0.0):
            newly, all_mods = _install_modules_locked(work, ctx)
            ctx.check_cancelled()
            ctx.set_stage("reloading", "Reloading tool configuration")
            reloaded = hot_reload_managed_runtime(work.paths, svc)
    except file_lock.LockTimeout as exc:
        raise InstallLockError(f"another install or import is already in progress ({lock_path})") from exc
    return {"installed_modules": newly, "modules": all_mods, "reloaded": reloaded}


@dataclass(frozen=True)
class RestrictedAcquireWork:
    """Immutable inputs for a background restricted-tool acquisition worker."""

    paths: LauncherPaths
    spec: RestrictedToolSpec
    mode: str
    url: str | None = None
    path: str | None = None
    link: bool = False
    mirror: str | None = None
    offline: str | None = None
    resolver: Any = None
    http_opener: Any = None


def _run_local_import(work: RestrictedAcquireWork, ctx: ToolTaskContext) -> ImportResult:
    ctx.set_stage("verifying", f"Verifying local source for {work.spec.name}")
    opts = ToolsImportOptions(
        source=(work.path or "").strip(),
        mirror=work.mirror,
        offline=work.offline,
        accept_license=True,
        accept_vendor_licenses=True,
        link=work.link,
        expected_tool=work.spec.name,
    )
    try:
        return import_restricted_tool(work.paths, opts, reload_backend_fn=_noop_reload)
    except InstallLockError as exc:
        raise AcquireError(
            "INSTALL_LOCK_BUSY",
            str(exc),
            next_step="Wait for the running install or import operation to finish, then retry.",
            official_url=work.spec.official_url,
            license_url=work.spec.license_url,
        ) from exc
    except LauncherError as exc:
        raise AcquireError(
            "IMPORT_VERIFICATION_FAILED",
            str(exc),
            next_step=f"Check the file against {work.spec.official_url} and retry.",
            official_url=work.spec.official_url,
            license_url=work.spec.license_url,
        ) from exc


def run_restricted_acquire_worker(
    work: RestrictedAcquireWork,
    svc: Any | None,
    ctx: ToolTaskContext,
) -> dict[str, Any]:
    """Execute restricted tool download/import under M1 locks and hot-reload tool config."""
    ctx.check_cancelled()
    defaults = AcquireDeps()
    deps = AcquireDeps(
        resolver=work.resolver or defaults.resolver,
        http_opener=work.http_opener or defaults.http_opener,
        reload_backend_fn=_noop_reload,
        on_progress=ctx.report_progress,
        mirror=work.mirror,
        offline=work.offline,
        accept_vendor_licenses=True,
    )
    if work.mode == "local_path":
        res = _run_local_import(work, ctx)
    elif work.mode == "direct_license":
        ctx.set_stage("downloading", f"Downloading {work.spec.name}")
        res = acquire_direct_license(work.paths, work.spec.name, accept_license=True, deps=deps)
    else:
        ctx.set_stage("downloading", f"Downloading {work.spec.name}")
        res = acquire_from_url(
            work.paths, work.spec.name, (work.url or "").strip(), accept_license=True, deps=deps,
        )
    ctx.check_cancelled()
    ctx.set_stage("reloading", "Reloading tool configuration")
    reloaded = hot_reload_managed_runtime(work.paths, svc)
    return {
        "tool": res.tool,
        "version": res.version,
        "install_dir": str(res.install_dir),
        "binary_path": str(res.binary_path),
        "registered_tools": list(res.registered_tools),
        "installed_modules": list(res.installed_modules),
        "linked": res.linked,
        "reloaded": reloaded,
    }
