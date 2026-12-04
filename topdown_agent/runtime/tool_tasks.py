"""Asynchronous background task manager for tool module installation and restricted acquisition."""
from __future__ import annotations

import asyncio
import logging
import secrets
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from topdown_agent.common.timeutil import utcnow
from topdown_agent.config import settings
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
    acquire_nesvilab_download,
)
from topdown_agent.launcher.tool_import import ImportResult, ToolsImportOptions, import_restricted_tool
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime import task_lifecycle
from topdown_agent.service import config_reload, tool_supply

logger = logging.getLogger(__name__)

TaskKind = Literal["module_install", "restricted_acquire"]
TaskStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
TaskStage = Literal[
    "queued",
    "downloading",
    "verifying",
    "extracting",
    "installing_runtime",
    "reloading",
    "done",
    "error",
    "cancelled",
]

_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
DEFAULT_MAX_HISTORY = 50


class TaskCancelledError(Exception):
    """Raised cooperatively inside a background worker when cancellation is requested."""


@dataclass(frozen=True)
class ToolTaskSnapshot:
    """Immutable view of a tool install or restricted acquisition task."""

    task_id: str
    kind: TaskKind
    targets: tuple[str, ...]
    status: TaskStatus
    stage: TaskStage
    downloaded_bytes: int = 0
    total_bytes: int | None = None
    message: str = ""
    error_code: str | None = None
    next_step: str | None = None
    official_url: str | None = None
    license_url: str | None = None
    result: dict[str, Any] | None = None
    created_at: str = ""
    updated_at: str = ""
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into the HTTP response shape."""
        return {
            "task_id": self.task_id,
            "kind": self.kind,
            "targets": list(self.targets),
            "status": self.status,
            "stage": self.stage,
            "downloaded_bytes": self.downloaded_bytes,
            "total_bytes": self.total_bytes,
            "message": self.message,
            "error_code": self.error_code,
            "next_step": self.next_step,
            "official_url": self.official_url,
            "license_url": self.license_url,
            "result": self.result,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "finished_at": self.finished_at,
        }


@dataclass
class _TaskRecord:
    snapshot: ToolTaskSnapshot
    cancel_event: threading.Event
    async_task: asyncio.Task[None] | None = None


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
        self,
        stage: TaskStage,
        message: str = "",
        *,
        downloaded_bytes: int | None = None,
        total_bytes: int | None = None,
    ) -> None:
        """Update the current stage, status message, and optional byte counters."""
        self.check_cancelled()
        self._manager._update_running(
            self.task_id,
            stage=stage,
            message=message,
            downloaded_bytes=downloaded_bytes,
            total_bytes=total_bytes,
        )

    def report_progress(self, downloaded_bytes: int, total_bytes: int | None = None) -> None:
        """Record downloaded byte progress and abort cooperatively if cancelled."""
        self.check_cancelled()
        self._manager._update_running(
            self.task_id,
            downloaded_bytes=downloaded_bytes,
            total_bytes=total_bytes,
        )


WorkerFn = Callable[[ToolTaskContext], dict[str, Any]]


def _is_lock_busy_error(exc: BaseException) -> bool:
    if isinstance(exc, (InstallLockError, file_lock.LockTimeout)):
        return True
    return isinstance(exc, LauncherError) and isinstance(exc.__cause__, file_lock.LockTimeout)


def _failure_fields(exc: BaseException) -> dict[str, str | None]:
    if isinstance(exc, AcquireError):
        return {
            "error_code": exc.error_code,
            "message": exc.message,
            "next_step": exc.next_step,
            "official_url": exc.official_url,
            "license_url": exc.license_url,
        }
    if _is_lock_busy_error(exc):
        return {
            "error_code": "INSTALL_LOCK_BUSY",
            "message": str(exc),
            "next_step": "Wait for the running install or import operation to finish, then retry.",
            "official_url": None,
            "license_url": None,
        }
    if isinstance(exc, LauncherError):
        return {
            "error_code": "LAUNCHER_ERROR",
            "message": str(exc),
            "next_step": "Check the error details and retry.",
            "official_url": None,
            "license_url": None,
        }
    return {
        "error_code": "INTERNAL_ERROR",
        "message": str(exc),
        "next_step": "Check backend logs for details and retry.",
        "official_url": None,
        "license_url": None,
    }


class ToolTaskManager:
    """In-memory tracker for active and recently finished tool setup background tasks."""

    def __init__(self, *, max_history: int = DEFAULT_MAX_HISTORY) -> None:
        self._max_history = max(1, max_history)
        self._lock = threading.Lock()
        self._records: dict[str, _TaskRecord] = {}
        self._order: list[str] = []

    def submit(
        self,
        kind: TaskKind,
        targets: Sequence[str],
        worker_fn: WorkerFn,
        *,
        message: str = "",
    ) -> ToolTaskSnapshot:
        """Register and launch a background task tracked via ``task_lifecycle.track``."""
        task_id = f"tool-{secrets.token_hex(8)}"
        now = utcnow()
        snap = ToolTaskSnapshot(
            task_id=task_id,
            kind=kind,
            targets=tuple(targets),
            status="queued",
            stage="queued",
            message=message or "Queued",
            created_at=now,
            updated_at=now,
        )
        record = _TaskRecord(snapshot=snap, cancel_event=threading.Event())
        with self._lock:
            self._records[task_id] = record
            self._order.append(task_id)
        async_task = asyncio.create_task(self._run_task(task_id, worker_fn), name=f"tool-task-{task_id}")
        record.async_task = async_task
        task_lifecycle.track(async_task)
        return snap

    def list_tasks(self) -> list[ToolTaskSnapshot]:
        """Return snapshots ordered from newest to oldest."""
        with self._lock:
            return [
                self._records[tid].snapshot
                for tid in reversed(self._order)
                if tid in self._records
            ]

    def get(self, task_id: str) -> ToolTaskSnapshot | None:
        """Return the latest snapshot for ``task_id``, or ``None`` if unknown."""
        with self._lock:
            rec = self._records.get(task_id)
            return rec.snapshot if rec is not None else None

    def cancel(self, task_id: str) -> ToolTaskSnapshot | None:
        """Signal cooperative cancellation for ``task_id`` and return its current snapshot."""
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None:
                return None
            if rec.snapshot.status in _TERMINAL_STATUSES:
                return rec.snapshot
            rec.cancel_event.set()
            updated = replace(
                rec.snapshot,
                message="Cancellation requested",
                updated_at=utcnow(),
            )
            rec.snapshot = updated
            return updated

    def reset(self) -> None:
        """Signal cancellation on any active workers and clear tracked history (tests)."""
        with self._lock:
            for rec in self._records.values():
                rec.cancel_event.set()
            self._records.clear()
            self._order.clear()

    def _update_running(
        self,
        task_id: str,
        *,
        stage: TaskStage | None = None,
        message: str | None = None,
        downloaded_bytes: int | None = None,
        total_bytes: int | None = None,
    ) -> None:
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None or rec.snapshot.status in _TERMINAL_STATUSES:
                return
            snap = rec.snapshot
            rec.snapshot = replace(
                snap,
                status="running",
                stage=stage if stage is not None else snap.stage,
                message=message if message is not None else snap.message,
                downloaded_bytes=downloaded_bytes if downloaded_bytes is not None else snap.downloaded_bytes,
                total_bytes=total_bytes if total_bytes is not None else snap.total_bytes,
                updated_at=utcnow(),
            )

    def _finish(
        self,
        task_id: str,
        *,
        status: TaskStatus,
        stage: TaskStage,
        message: str,
        result: dict[str, Any] | None = None,
        error: dict[str, str | None] | None = None,
    ) -> None:
        now = utcnow()
        with self._lock:
            rec = self._records.get(task_id)
            if rec is None:
                return
            err = error or {}
            rec.snapshot = replace(
                rec.snapshot,
                status=status,
                stage=stage,
                message=message,
                result=result,
                error_code=err.get("error_code"),
                next_step=err.get("next_step"),
                official_url=err.get("official_url"),
                license_url=err.get("license_url"),
                updated_at=now,
                finished_at=now,
            )
            self._prune_finished_locked()

    def _prune_finished_locked(self) -> None:
        finished = [
            tid for tid in self._order
            if tid in self._records and self._records[tid].snapshot.status in _TERMINAL_STATUSES
        ]
        excess = len(finished) - self._max_history
        if excess <= 0:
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
        if cancel_event.is_set():
            self._finish(task_id, status="cancelled", stage="cancelled", message="Cancelled before start")
            return
        self._update_running(task_id, stage="queued", message="Starting")
        ctx = ToolTaskContext(self, task_id, cancel_event)
        try:
            result = await asyncio.to_thread(worker_fn, ctx)
        except TaskCancelledError as exc:
            self._finish(task_id, status="cancelled", stage="cancelled", message=str(exc) or "Cancelled")
        except asyncio.CancelledError:
            cancel_event.set()
            self._finish(task_id, status="cancelled", stage="cancelled", message="Cancelled")
            raise
        except Exception as exc:  # isolation point: background tool task records failure instead of crashing loop
            if not isinstance(exc, (AcquireError, LauncherError, file_lock.LockTimeout)):
                logger.exception("tool setup task %s failed unexpectedly", task_id)
            err = _failure_fields(exc)
            self._finish(task_id, status="failed", stage="error", message=err["message"] or str(exc), error=err)
        else:
            self._finish(task_id, status="completed", stage="done", message="Completed", result=result)


_DEFAULT_MANAGER = ToolTaskManager()


def get_tool_task_manager() -> ToolTaskManager:
    """Return the process-wide ``ToolTaskManager`` singleton."""
    return _DEFAULT_MANAGER


def reset_tool_task_manager() -> None:
    """Clear tracked tasks on the process-wide manager (for test isolation)."""
    _DEFAULT_MANAGER.reset()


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
    accepted_agreements: tuple[str, ...] = ()
    verification_code: str | None = None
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
    elif work.mode == "nesvilab_upgrader":
        ctx.set_stage("downloading", f"Downloading {work.spec.name}")
        res = acquire_nesvilab_download(
            work.paths, work.spec.name, (work.verification_code or "").strip(), work.accepted_agreements, deps=deps,
        )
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
