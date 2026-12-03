"""L3 background handover wrapper, progress streaming, and host-side bash takeover."""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import signal
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable
from weakref import WeakKeyDictionary

from topdown_agent.common.atomic import atomic_write
from topdown_agent.common.jsonio import dumps
from topdown_agent.common.timeutil import utcnow
from topdown_agent.config import settings
from topdown_agent.runtime import run_table, state_db, task_lifecycle
from topdown_agent.runtime.store import JobStore
from topdown_agent.workspace import layout

_PROGRESS_INTERVAL_S = 2.0
_REAP_TIMEOUT_S = 10.0
_CHUNK_BYTES = 64 * 1024
_DEFAULT_MAX_CAPTURE_BYTES = 8 * 1024 * 1024
_TAIL_MAX_LINES = 20
_CPU_LIMIT_EXIT_CODES = (152, -24)
_DIR_NOFOLLOW = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
_LOG_APPEND = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)

THREAD_MAX_CONCURRENT_BASH = 16
GLOBAL_MAX_CONCURRENT_BASH = 32

_NO_WAKE = ("Nothing will start you again when the run ends, so do not promise to report back later: "
            "tell the user the run is still going, where its results will be written, "
            "and that they can ask you for the outcome at any time.")
_WILL_WAKE = ("Moved to the background. When the run ends you will be started again automatically, "
              "in this conversation, with its outcome — so end this turn without waiting or polling for it.")

# (thread_id, idem_key, loop_id) -> [Lock, refcount]
_IDEM_LOCKS: dict[tuple[str, str, int], list[Any]] = {}
# run_id -> (scope_key, thread_id)
_ACTIVE_BASH_SLOTS: dict[str, tuple[str, str]] = {}
_BASH_GATE_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakKeyDictionary()
_LIVE_JOBS: dict[str, tuple[Job, str, bool]] = {}


def _kill_proc_group(proc: Any) -> None:
    """Terminate the spawned process group (when isolated) and direct process."""
    if isinstance((pid := getattr(proc, "pid", None)), int) and pid > 0:
        with suppress(ProcessLookupError, PermissionError, OSError):
            if os.getpgid(pid) == pid:
                os.killpg(pid, signal.SIGKILL)
    with suppress(ProcessLookupError, OSError):
        proc.kill()

def _accepts_new_session(exec_fn: Any) -> bool:
    if exec_fn is asyncio.create_subprocess_exec:
        return True
    with suppress(TypeError, ValueError):
        return any(p.name == "start_new_session" or p.kind is inspect.Parameter.VAR_KEYWORD
                   for p in inspect.signature(exec_fn).parameters.values())
    return False

async def _spawn_attempt_proc(exec_fn: Callable[..., Awaitable[Any]], attempt: BashAttempt) -> Any:
    kw: dict[str, Any] = {"env": attempt.spawn_env, "stdout": asyncio.subprocess.PIPE,
                          "stderr": asyncio.subprocess.STDOUT, "pass_fds": attempt.pass_fds}
    if _accepts_new_session(exec_fn):
        kw["start_new_session"] = True
    return await exec_fn(*attempt.spawn_argv, **kw)

def _register_live_job(job: Job, request_id: str, *, wrapped: bool) -> None:
    prev = _LIVE_JOBS.get(job.id)
    _LIVE_JOBS[job.id] = (job, request_id or (prev[1] if prev else ""), wrapped or (prev[2] if prev else False))

def _unregister_live_job(run_id: str, *, wrapped_only: bool = False) -> None:
    if (entry := _LIVE_JOBS.get(run_id)) is not None and (not wrapped_only or not entry[2]):
        _LIVE_JOBS.pop(run_id, None)

def _close_status_w(attempt: BashAttempt) -> None:
    if "status_w" in attempt.outcome:
        with suppress(OSError):
            os.close(attempt.outcome.pop("status_w"))

async def cancel_runs(run_ids: Iterable[str] = (), *, request_id: str | None = None, shutdown: bool = False) -> int:
    """Cancel live registered jobs matching ``run_ids`` or ``request_id``."""
    targets = set(run_ids)
    hits = [j for rid, (j, req, _w) in list(_LIVE_JOBS.items()) if rid in targets or (request_id and req == request_id)]
    for job in hits:
        if shutdown and hasattr(job, "mark_interrupted"):
            job.mark_interrupted()
        await _maybe_await(job.cancel())
    return len(hits)


@dataclass(frozen=True)
class WaitPolicy:
    """How ``run_or_background`` balances foreground wait against execution timeout."""
    mode: Literal["auto", "background_now", "verify_wait"] = "auto"
    threshold_s: float | None = None
    verify_cap_s: float = 600.0
    exec_timeout_s: float | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "background_now", "verify_wait"):
            raise ValueError(f"unsupported wait mode: {self.mode!r}")
        if not 0 < self.verify_cap_s <= 600.0:
            raise ValueError("verify_cap_s must be in (0, 600]")
        if self.threshold_s is None:
            object.__setattr__(self, "threshold_s", settings.background_threshold_s())
        elif not math.isfinite(self.threshold_s) or self.threshold_s < 0:
            raise ValueError("threshold_s must be non-negative and finite")
        if self.mode == "verify_wait" and float(self.threshold_s) > self.verify_cap_s:
            raise ValueError(f"verify_wait threshold_s ({self.threshold_s}) exceeds cap ({self.verify_cap_s})")
        if self.exec_timeout_s is not None and (not math.isfinite(self.exec_timeout_s) or self.exec_timeout_s <= 0):
            raise ValueError("exec_timeout_s must be positive and finite")


@dataclass(frozen=True)
class ToolCtx:
    """Invocation context injected from the agent graph configurable dict."""
    thread_id: str
    request_id: str
    segment_id: str
    tool_call_id: str


@dataclass(frozen=True)
class Finished:
    """Foreground completion wrapper."""
    value: Any
    run_id: str
    kind: str
    note: str | None = None


@dataclass(frozen=True)
class BackgroundReceipt:
    """Tool receipt returned when an active job crosses the wait threshold."""
    ok: bool
    status: Literal["background"]
    job_ref: dict[str, str]
    log: str
    wake: bool
    backgrounded_at: str
    message: str
    next: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "status": self.status, "job_ref": dict(self.job_ref), "log": self.log,
                "wake": self.wake, "backgrounded_at": self.backgrounded_at, "message": self.message,
                "next": dict(self.next)}

    def to_json(self) -> str: return json.dumps(self.to_dict(), ensure_ascii=False)


@runtime_checkable
class Job(Protocol):
    """Tool-side handle for any job managed by :func:`run_or_background`."""
    id: str
    kind: str
    log_path: str
    def done(self) -> Any: ...
    def progress(self) -> dict[str, Any] | None: ...
    def cancel(self) -> Any: ...
    def adopt(self) -> Any: ...


@dataclass
class BashAttempt:
    """Prepared process spawn specification and lifecycle hooks for one bash attempt."""
    argv: list[str]
    mount_points: Any
    outcome: dict[str, Any]
    spawn_argv: list[str]
    spawn_env: dict[str, str]
    pass_fds: tuple[int, ...]
    fsize_bytes: int | None
    cpu_limit_s: int | None
    max_capture_bytes: int
    mount_race_prefix: str
    on_release_mounts: Callable[[Any], None]
    on_close_status: Callable[[dict[str, Any] | None], None]
    on_read_started: Callable[[dict[str, Any]], bool]
    on_close_demo_fds: Callable[[Any], None]
    on_render: Callable[[bytes, str, int | None, int | None, float, float], Awaitable[str]]


class StaticResultJob:
    """Pre-resolved job handle used when validation or monkeypatched execution yields a string."""
    def __init__(self, runner: Callable[[], Awaitable[Any]], *, kind: str = "bash") -> None:
        self.id, self.kind = f"{kind}-{uuid.uuid4().hex[:16]}", kind
        self.log_path, self._runner = _default_log_rel(self.id), runner

    async def done(self) -> Any: return await self._runner()
    def progress(self) -> None: return None
    async def cancel(self) -> None: return None
    async def adopt(self) -> None: return None


def _default_log_rel(run_id: str) -> str: return f"{layout.PRODUCT_RUNS_DIR}/{run_id}/output.log"
def _cleanup_attempt_mounts(attempt: BashAttempt) -> None:
    attempt.on_close_status(attempt.outcome)
    attempt.on_close_demo_fds(attempt.mount_points)
    attempt.on_release_mounts(attempt.mount_points)


def _write_run_file(workspace: str, run_id: str, data: bytes | dict[str, Any]) -> None:
    run_path = layout.run_dir(workspace, run_id)
    layout.ensure_dir_nofollow(workspace, run_path)
    dir_fd = os.open(os.path.realpath(workspace), _DIR_NOFOLLOW)
    try:
        for part in run_path.relative_to(Path(workspace)).parts:
            dir_fd, prev = os.open(part, _DIR_NOFOLLOW, dir_fd=dir_fd), dir_fd
            os.close(prev)
        if isinstance(data, dict):
            with atomic_write("result.json", mode=0o600, dst_dir_fd=dir_fd) as fh:
                fh.write(dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
            return
        with os.fdopen(os.open("output.log", _LOG_APPEND, 0o600, dir_fd=dir_fd), "ab") as fh:
            fh.write(data)
    finally:
        os.close(dir_fd)


class BashTakeoverJob:
    """Host-managed bash subprocess that can transition seamlessly to background streaming."""

    def __init__(
        self, *, run_id: str, workspace: str, store: JobStore | None, first_attempt: BashAttempt, proc: Any,
    ) -> None:
        self.id, self.kind, self.log_path = run_id, "bash", _default_log_rel(run_id)
        self._workspace, self._store, self._attempt, self._proc = workspace, store, first_attempt, proc
        self._attempt_factory: Callable[[], Awaitable[BashAttempt]] | None = None
        self._spawn_exec: Callable[..., Awaitable[Any]] = asyncio.create_subprocess_exec
        self._started_at, self._chunks, self._captured_bytes = time.time(), [], 0
        self._tail_partial, self._reason, self._exec_timeout_s = "", "eof", None
        self._tail_lines: deque[str] = deque(maxlen=_TAIL_MAX_LINES)
        self._adopted = self._flushed_to_log = self._cancelled = self._interrupted = self._finalizing = False
        self._write_lock, self._pump_task = asyncio.Lock(), None
        self._done_future: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    @classmethod
    async def spawn(
        cls, attempt_factory: Callable[[], Awaitable[BashAttempt]], *, workspace: str, run_id: str,
        store: JobStore | None = None, spawn_exec: Callable[..., Awaitable[Any]] | None = None,
    ) -> BashTakeoverJob:
        exec_fn, attempt = spawn_exec or asyncio.create_subprocess_exec, await attempt_factory()
        try:
            proc = await _spawn_attempt_proc(exec_fn, attempt)
        except BaseException:
            await asyncio.to_thread(_cleanup_attempt_mounts, attempt)
            raise
        _close_status_w(attempt)
        job = cls(run_id=run_id, workspace=workspace, store=store, first_attempt=attempt, proc=proc)
        job._attempt_factory, job._spawn_exec = attempt_factory, exec_fn
        _register_live_job(job, "", wrapped=False)
        job._pump_task = task_lifecycle.track(asyncio.create_task(job._pump_loop()))
        return job

    def mark_exec_timeout(self, timeout_s: float) -> None: self._exec_timeout_s, self._reason = timeout_s, "timeout"
    def mark_interrupted(self) -> None: self._interrupted = True
    async def done(self) -> str: return await asyncio.shield(self._done_future)

    def progress(self) -> dict[str, Any] | None:
        lines = (list(self._tail_lines) + ([self._tail_partial] if self._tail_partial else []))[-_TAIL_MAX_LINES:]
        return {"message": "\n".join(lines), "updated_at": utcnow()} if lines else None

    async def adopt(self) -> bool:
        async with self._write_lock:
            if self._finalizing or self._done_future.done():
                return False
            self._adopted = True
            await self._flush_buffer_locked()
            return True

    async def cancel(self) -> None:
        self._cancelled = True
        if self._reason == "eof":
            self._reason = "cancelled"
        if self._proc is not None and self._proc.returncode is None:
            _kill_proc_group(self._proc)
        if self._pump_task is not None and not self._pump_task.done():
            with suppress(asyncio.CancelledError):
                await asyncio.shield(self._pump_task)

    def _update_tail(self, chunk: bytes) -> None:
        parts = (self._tail_partial + chunk.decode("utf-8", errors="replace")).splitlines(keepends=True)
        self._tail_partial = ""
        for part in parts:
            if part.endswith(("\n", "\r")):
                self._tail_lines.append(part.rstrip("\r\n"))
            else:
                self._tail_partial = part[-512:]

    async def _flush_buffer_locked(self) -> None:
        if self._chunks:
            payload = b"".join(self._chunks)
            self._chunks.clear()
            await asyncio.to_thread(_write_run_file, self._workspace, self.id, payload)
            self._flushed_to_log = True
        elif not self._flushed_to_log:
            await asyncio.to_thread(_write_run_file, self._workspace, self.id, b"")
            self._flushed_to_log = True

    async def _append_chunk(self, chunk: bytes) -> None:
        self._update_tail(chunk)
        async with self._write_lock:
            self._chunks.append(chunk)
            await self._flush_buffer_locked()

    def _capture_limit_bytes(self) -> int:
        lims = [v for v in (self._attempt.max_capture_bytes, self._attempt.fsize_bytes) if isinstance(v, int) and v > 0]
        return min(lims) if lims else _DEFAULT_MAX_CAPTURE_BYTES

    async def _record_output(self, chunk: bytes, cap: int) -> bool:
        remain = max(0, cap - self._captured_bytes)
        over = len(chunk) > remain
        if not (piece := chunk[:remain] if over else chunk):
            self._reason = "overflow" if over else self._reason
            return not over
        self._captured_bytes += len(piece)
        if not self._adopted:
            self._chunks.append(piece)
            self._update_tail(piece)
        else:
            try:
                await self._append_chunk(piece)
            except (OSError, ValueError):
                self._reason = "unsafe_path"
                return False
        if over:
            self._reason = "overflow"
        return not over

    async def _drain_and_finish_proc(self) -> bool:
        proc, cap = self._proc, self._capture_limit_bytes()
        while chunk := await proc.stdout.read(_CHUNK_BYTES):
            if not await self._record_output(chunk, cap):
                break
        await self._terminate_or_reap(proc)
        return self._check_started()

    async def _terminate_or_reap(self, proc: Any) -> None:
        if self._reason == "eof" and not self._cancelled and not self._interrupted:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=_REAP_TIMEOUT_S)
            return
        _kill_proc_group(proc)
        budget = min(1.5, max(0.05, task_lifecycle.CANCEL_SECONDS * 0.4))
        wait_limit = budget if (self._interrupted or task_lifecycle.shutting_down()) else _REAP_TIMEOUT_S
        for awaitable in (self._drain_eof(proc), proc.wait()):
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(awaitable, timeout=wait_limit)

    @staticmethod
    async def _drain_eof(proc: Any) -> None:
        while await proc.stdout.read(_CHUNK_BYTES):
            pass

    def _check_started(self) -> bool:
        out = self._attempt.outcome
        if "status_r" in out:
            out["started"] = self._attempt.on_read_started(out)
        self._attempt.on_close_status(out)
        self._attempt.on_close_demo_fds(self._attempt.mount_points)
        return bool(out.get("started", True))

    def _should_retry_mount_race(self, started: bool) -> bool:
        if self._adopted or self._cancelled or started:
            return False
        head = b"".join(self._chunks[:4]).decode("utf-8", errors="replace").lstrip()[:300]
        return head.startswith(self._attempt.mount_race_prefix) and "Read-only file system" in head

    async def _retry_attempt(self) -> None:
        self._chunks.clear()
        self._tail_lines.clear()
        self._captured_bytes, self._tail_partial, self._reason = 0, "", "eof"
        assert self._attempt_factory is not None
        self._attempt = await self._attempt_factory()
        self._proc = await _spawn_attempt_proc(self._spawn_exec, self._attempt)
        _close_status_w(self._attempt)

    async def _sync_store_state(self, cancelled: bool) -> tuple[bool, bool]:
        if self._store is None:
            return self._interrupted, cancelled
        with suppress(Exception):
            state = (await self._store.get_run(run_id=self.id) or {}).get("state")
            if state == run_table.INTERRUPTED:
                return True, False
            if state in (run_table.CANCEL_REQUESTED, run_table.CANCELLED):
                return self._interrupted, True
        return self._interrupted, cancelled

    async def _finalize_adopted(self, rc: int | None) -> str:
        overflow, timed_out, unsafe = (self._reason == r for r in ("overflow", "timeout", "unsafe_path"))
        no_cancel = ("timeout", "overflow", "unsafe_path")
        cancelled = self._cancelled and not self._interrupted and self._reason not in no_cancel
        skip_sync = timed_out or unsafe or overflow
        interrupted, cancelled = (
            (self._interrupted, cancelled) if skip_sync else await self._sync_store_state(cancelled)
        )
        cpu_lim = self._attempt.cpu_limit_s
        rlimit = overflow or (
            cpu_lim is not None and not skip_sync and not (cancelled or interrupted) and rc in _CPU_LIMIT_EXIT_CODES
        )
        kind = ("timeout" if timed_out else "unsafe_path" if unsafe else "overflow" if overflow
                else "interrupted" if interrupted else "cancelled" if cancelled else "rlimit" if rlimit else "eof")
        status, err_code, err_msg = _classify_bash_outcome(
            rc=rc, reason=kind, exec_timeout_s=self._exec_timeout_s, cpu_limit_s=cpu_lim,
            capture_limit_bytes=self._capture_limit_bytes(),
        )
        payload = {"run_id": self.id, "kind": self.kind, "status": status, "exit_code": rc,
                   "duration_seconds": round(max(0.0, time.time() - self._started_at), 3),
                   "resource_limit_exceeded": rlimit, "error_code": err_code, "error_message": err_msg,
                   "log_path": self.log_path, "finished_at": utcnow()}
        with suppress(OSError, ValueError):
            await asyncio.to_thread(_write_run_file, self._workspace, self.id, payload)
        with suppress(Exception):
            await _settle_terminal(self._store, self.id, state=status, error_code=err_code, reason=err_msg)
        return json.dumps(payload, ensure_ascii=False)

    async def _render_locked(self, rc: int | None) -> str:
        async with self._write_lock:
            if self._adopted:
                with suppress(OSError, ValueError):
                    await self._flush_buffer_locked()
                return await self._finalize_adopted(rc)
            raw = b"" if self._reason == "timeout" else b"".join(self._chunks)
            to_s = (self._exec_timeout_s or 0.0) if self._reason == "timeout" else 0.0
            return await self._attempt.on_render(
                raw, self._reason, None if self._reason == "timeout" else rc,
                self._attempt.cpu_limit_s, to_s, self._started_at,
            )

    async def _pump_loop(self) -> None:
        loop_exc: BaseException | None = None
        try:
            for delay_s in (0.005, 0.015, 0.030, None):
                started = await self._drain_and_finish_proc()
                if delay_s is None or not self._should_retry_mount_race(started):
                    break
                await asyncio.to_thread(self._attempt.on_release_mounts, self._attempt.mount_points)
                await asyncio.sleep(delay_s)
                await self._retry_attempt()
        except BaseException as exc:
            self._cancelled = True
            self._interrupted = self._interrupted or task_lifecycle.shutting_down()
            self._reason = "cancelled" if self._reason == "eof" else self._reason
            loop_exc = exc
            if not isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            self._finalizing = True
            if self._proc is not None and self._proc.returncode is None:
                await self._terminate_or_reap(self._proc)
            self._check_started()
            await asyncio.to_thread(self._attempt.on_release_mounts, self._attempt.mount_points)
            rendered = await self._render_locked(self._proc.returncode if self._proc is not None else None)
            if not self._done_future.done():
                if loop_exc is not None and not isinstance(loop_exc, asyncio.CancelledError):
                    self._done_future.set_exception(loop_exc)
                else:
                    self._done_future.set_result(rendered)
            _unregister_live_job(self.id, wrapped_only=True)


def _classify_bash_outcome(
    *, rc: int | None, reason: str, exec_timeout_s: float | None, cpu_limit_s: int | None,
    capture_limit_bytes: int | None = None,
) -> tuple[str, str | None, str | None]:
    fixed = {
        "timeout": ("FAILED", "EXEC_TIMEOUT", f"Command exceeded execution limit of {int(exec_timeout_s or 0)}s."),
        "unsafe_path": ("FAILED", "SANDBOX_VIOLATION", "Refused to write run output across symlink or unsafe path."),
        "overflow": ("FAILED", "RESOURCE_LIMIT_EXCEEDED",
                     f"Terminated after exceeding {capture_limit_bytes or 0}-byte output limit."),
        "interrupted": ("INTERRUPTED", run_table.BACKEND_SHUTDOWN, "Backend is shutting down."),
        "cancelled": ("CANCELLED", None, "Command was cancelled."),
        "rlimit": ("FAILED", "RESOURCE_LIMIT_EXCEEDED",
                   f"Terminated by SIGXCPU for exceeding CPU resource limit ({cpu_limit_s}s, exit {rc}), "
                   "not wall-clock timeout."),
    }
    if reason in fixed:
        return fixed[reason]
    return ("COMPLETED", None, None) if rc == 0 else ("FAILED", "NONZERO_EXIT", f"Command failed with exit code {rc}.")


def _resolve_store(explicit: JobStore | None) -> JobStore | None:
    if explicit is not None:
        return explicit
    getter = state_db.get_job_store
    ci = getattr(getter, "cache_info", None)
    return getter() if (state_db._database is not None or not callable(ci) or ci().currsize > 0) else None


async def _maybe_await(value: Any) -> Any: return await value if inspect.isawaitable(value) else value
def _scope_key(ctx: ToolCtx) -> str: return ctx.request_id or f"thread:{ctx.thread_id}"
def _idem_key(ctx: ToolCtx) -> str | None: return f"tc:{ctx.tool_call_id}" if ctx.tool_call_id else None
def _release_bash_slot(run_id: str) -> None: _ACTIVE_BASH_SLOTS.pop(run_id, None)


@asynccontextmanager
async def _idem_guard(ctx: ToolCtx, enabled: bool) -> AsyncIterator[None]:
    if not enabled or (key := _idem_key(ctx)) is None:
        yield
        return
    ek = (ctx.thread_id, key, id(asyncio.get_running_loop()))
    entry = _IDEM_LOCKS.setdefault(ek, [asyncio.Lock(), 0])
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] <= 0 and _IDEM_LOCKS.get(ek) is entry:
            _IDEM_LOCKS.pop(ek, None)


def _make_receipt(
    *, run_id: str, kind: str, log_path: str, backgrounded_at: str,
    wake_available: Callable[[], bool] | None, registered: bool,
) -> BackgroundReceipt:
    wake = bool(wake_available()) if (wake_available is not None and registered) else False
    return BackgroundReceipt(
        ok=True, status="background", job_ref={"id": run_id, "kind": kind}, log=log_path, wake=wake,
        backgrounded_at=backgrounded_at, message=_WILL_WAKE if wake else _NO_WAKE,
        next={"action": "end_turn" if wake else "check_log", "log": log_path})


def _receipt_from_row(row: dict[str, Any], *, wake_available: Callable[[], bool] | None) -> BackgroundReceipt:
    rid = str(row["run_id"])
    return _make_receipt(run_id=rid, kind=str(row["kind"]), log_path=_default_log_rel(rid),
                         backgrounded_at=str(row["backgrounded_at"] or row["submitted_at"]),
                         wake_available=wake_available, registered=bool(row.get("notify")))


@dataclass(frozen=True)
class _RuntimeEnv:
    store: JobStore | None
    emit: Callable[..., None] | None
    wake_available: Callable[[], bool] | None


def _collect_db_slots(
    rows: list[Any], ctx: ToolCtx, scope: str, req_ids: set[str], th_ids: set[str], glob_ids: set[str],
) -> None:
    for r in rows:
        rid, d_req, d_th = str(r["run_id"]), str(r["request_id"] or ""), str(r["thread_id"] or "")
        glob_ids.add(rid)
        if ctx.thread_id and d_th == ctx.thread_id:
            th_ids.add(rid)
        if (d_req or f"thread:{'' if d_th == '_standalone' else d_th}") == scope:
            req_ids.add(rid)


async def _count_active_bash(store: JobStore | None, ctx: ToolCtx) -> tuple[int, int, int]:
    scope = _scope_key(ctx)
    req_ids = {r for r, (sc, _t) in _ACTIVE_BASH_SLOTS.items() if sc == scope}
    th_ids = {r for r, (_s, t) in _ACTIVE_BASH_SLOTS.items() if ctx.thread_id and t == ctx.thread_id}
    glob_ids = set(_ACTIVE_BASH_SLOTS)
    if store is not None:
        sql = ("SELECT run_id, request_id, thread_id FROM runs WHERE kind = 'bash' AND backgrounded_at IS NOT NULL "
               "AND state IN ('QUEUED', 'RUNNING', 'CANCEL_REQUESTED', 'NEEDS_DECISION')")
        async with store.read() as db, db.execute(sql) as cur:
            _collect_db_slots(await cur.fetchall(), ctx, scope, req_ids, th_ids, glob_ids)
    return len(req_ids), len(th_ids), len(glob_ids)


async def _try_reserve_bash_slot(store: JobStore | None, ctx: ToolCtx, run_id: str) -> int | None:
    lock = _BASH_GATE_LOCKS.setdefault(asyncio.get_running_loop(), asyncio.Lock())
    async with lock:
        req_cap = settings.background_bash_max_concurrent()
        req_n, th_n, glob_n = await _count_active_bash(store, ctx)
        if req_n >= req_cap:
            return req_cap
        if ctx.thread_id and th_n >= THREAD_MAX_CONCURRENT_BASH:
            return THREAD_MAX_CONCURRENT_BASH
        if glob_n >= GLOBAL_MAX_CONCURRENT_BASH:
            return GLOBAL_MAX_CONCURRENT_BASH
        _ACTIVE_BASH_SLOTS[run_id] = (_scope_key(ctx), ctx.thread_id)
        return None


def _safe_emit(emit: Callable[..., None] | None, job: Job, ctx: ToolCtx, snap: Any) -> None:
    if emit is not None and isinstance(snap, dict):
        emit("tool_progress", tool_call_id=ctx.tool_call_id, job_id=job.id, job_kind=job.kind, **snap)


async def _wait_foreground(
    done_task: asyncio.Task[Any], job: Job, policy: WaitPolicy, ctx: ToolCtx, emit: Callable[..., None] | None,
) -> str:
    loop, threshold, exec_to = asyncio.get_running_loop(), float(policy.threshold_s or 0.0), policy.exec_timeout_s
    limit = min(threshold, exec_to) if exec_to is not None else threshold
    outcome_kind = "exec_timeout" if (exec_to is not None and exec_to <= threshold) else "threshold"
    deadline = loop.time() + limit
    while not done_task.done():
        if (remaining := deadline - loop.time()) <= 0:
            return outcome_kind
        done, _ = await asyncio.wait({done_task}, timeout=min(_PROGRESS_INTERVAL_S, remaining))
        if done:
            return "finished"
        if loop.time() < deadline:
            _safe_emit(emit, job, ctx, await _maybe_await(job.progress()))
    return "finished"


async def _ensure_run_recorded(
    store: JobStore | None, job: Job, ctx: ToolCtx, *, notify: int, backgrounded_at: str | None,
) -> tuple[dict[str, Any] | None, bool]:
    if store is None:
        return None, False
    if notify and (await store.mark_backgrounded(job.id, at=backgrounded_at)) is not None:
        return await store.get_run(run_id=job.id), False
    if (existing := await store.get_run(run_id=job.id)) is not None:
        return existing, False
    opts = {"idempotency_key": _idem_key(ctx), "state": run_table.RUNNING, "notify": notify,
            "backgrounded_at": backgrounded_at, "plan": {"log_path": job.log_path, "segment_id": ctx.segment_id}}
    try:
        return await store.create_job_run(run_id=job.id, kind=job.kind, thread_id=ctx.thread_id or "_standalone",
                                          request_id=ctx.request_id or None, options=opts), False
    except run_table.IdempotentReplay as replay:
        return replay.run, True

async def _settle_terminal(
    store: JobStore | None, job_id: str, *, state: str, error_code: str | None, reason: str | None,
) -> None:
    if store is not None:
        await store.finish_run(job_id, aggregate_status=state, reason=reason, error_code=error_code)

async def _cancel_on_timeout(done_task: asyncio.Task[Any], job: Job, timeout_s: float) -> Any:
    if hasattr(job, "mark_exec_timeout"):
        job.mark_exec_timeout(timeout_s)
    await _maybe_await(job.cancel())
    with suppress(TimeoutError, Exception):
        return await asyncio.wait_for(asyncio.shield(done_task), timeout=2.0)
    return None

async def _handle_fg_timeout(
    done_task: asyncio.Task[Any], job: Job, policy: WaitPolicy, ctx: ToolCtx, store: JobStore | None,
) -> Finished:
    timeout_s = float(policy.exec_timeout_s or 0.0)
    val = await _cancel_on_timeout(done_task, job, timeout_s)
    if not done_task.done() or not isinstance(val, str):
        val = json.dumps({"ok": False, "error_code": "EXEC_TIMEOUT",
                          "message": f"Timed out after {timeout_s}s." if not done_task.done() else str(val)})
    await _ensure_run_recorded(store, job, ctx, notify=0, backgrounded_at=None)
    await _settle_terminal(store, job.id, state="FAILED", error_code="EXEC_TIMEOUT",
                           reason=f"Execution timed out after {timeout_s}s.")
    return Finished(value=val, run_id=job.id, kind=job.kind)

async def _run_fg_fallback(
    done_task: asyncio.Task[Any], job: Job, policy: WaitPolicy, ctx: ToolCtx, env: _RuntimeEnv, cap: int,
) -> Finished:
    note = f"[Note: stayed in foreground — background bash concurrency limit ({cap}) reached.]"
    _safe_emit(env.emit, job, ctx, {"message": note, "updated_at": utcnow()})
    rem = None if policy.exec_timeout_s is None else max(0.01, policy.exec_timeout_s - float(policy.threshold_s or 0.0))
    try:
        raw_val = await (done_task if rem is None else asyncio.wait_for(asyncio.shield(done_task), timeout=rem))
    except TimeoutError:
        raw_val = (await _handle_fg_timeout(done_task, job, policy, ctx, env.store)).value
    if isinstance(raw_val, str) and not (raw_val.startswith('{"') and raw_val.endswith("}")):
        raw_val = f"{note}\n{raw_val}" if raw_val else note
    return Finished(value=raw_val, run_id=job.id, kind=job.kind, note=note)

async def _wait_bg_timeout(
    done_task: asyncio.Task[Any], job: Job, remain_timeout_s: float, store: JobStore | None, total_timeout_s: float,
) -> tuple[bool, Any]:
    try:
        return False, await asyncio.wait_for(asyncio.shield(done_task), timeout=max(0.01, remain_timeout_s))
    except TimeoutError:
        await _cancel_on_timeout(done_task, job, total_timeout_s)
        lbl = int(total_timeout_s) if total_timeout_s >= 1 else total_timeout_s
        await _settle_terminal(
            store, job.id, state="FAILED", error_code="EXEC_TIMEOUT", reason=f"Execution timed out after {lbl}s.")
        return True, None

async def _monitor_background(
    done_task: asyncio.Task[Any], job: Job, store: JobStore | None, remain_timeout_s: float | None,
    total_timeout_s: float | None = None,
) -> None:
    try:
        if remain_timeout_s is not None:
            tot = remain_timeout_s if total_timeout_s is None else total_timeout_s
            res = await _wait_bg_timeout(done_task, job, remain_timeout_s, store, tot)
            if res[0]:
                return
            val = res[1]
        else:
            val = await done_task
        if store is None or job.kind == "autosearch":
            return
        status, err_code, reason = _infer_job_result(val)
        row = None if status == run_table.NEEDS_DECISION else await store.get_run(run_id=job.id)
        skip = (*run_table.FINAL_STATES, run_table.NEEDS_DECISION, run_table.INTERRUPTED)
        if row is not None and row.get("state") not in skip:
            await _settle_terminal(store, job.id, state=status, error_code=err_code, reason=reason)
    except Exception as exc:  # noqa: BLE001 — settle arbitrary job exception as FAILED
        await _settle_terminal(store, job.id, state="FAILED", error_code=type(exc).__name__, reason=str(exc))
    finally:
        _release_bash_slot(job.id)
        _unregister_live_job(job.id)
def _infer_job_result(val: Any) -> tuple[str, str | None, str | None]:
    if isinstance(val, str) and val.startswith('{"') and val.endswith("}"):
        with suppress(ValueError, TypeError):
            if isinstance(parsed := json.loads(val), dict):
                val = parsed
    infer = (run_table.FAILED, run_table.CANCELLED, run_table.INTERRUPTED, run_table.NEEDS_DECISION)
    if isinstance(val, dict) and str(val.get("status", "")).upper() in infer:
        return str(val["status"]).upper(), val.get("error_code"), val.get("error_message")
    return "COMPLETED", None, None
async def _cancel_unhanded(done_task: asyncio.Task[Any], job: Job) -> None:
    if not done_task.done():
        await _maybe_await(job.cancel())
    done_task.cancel()
    with suppress(BaseException):
        await asyncio.wait_for(asyncio.shield(done_task), timeout=1.0)

async def _handoff_background(
    done_task: asyncio.Task[Any], job: Job, policy: WaitPolicy, ctx: ToolCtx, env: _RuntimeEnv, elapsed_s: float,
) -> Finished | BackgroundReceipt:
    if done_task.done():
        return Finished(value=await done_task, run_id=job.id, kind=job.kind)
    if task_lifecycle.shutting_down():
        await _cancel_unhanded(done_task, job)
        raise run_table.BackendStopping()
    try:
        adopted = await _maybe_await(job.adopt())
        if adopted is False or (adopted is None and done_task.done()):
            return Finished(value=await done_task, run_id=job.id, kind=job.kind)
        bg_ts = utcnow()
        row, replayed = await _ensure_run_recorded(env.store, job, ctx, notify=1, backgrounded_at=bg_ts)
        if replayed and row is not None:
            await _cancel_unhanded(done_task, job)
            _release_bash_slot(job.id)
            _unregister_live_job(job.id)
            return _receipt_from_row(row, wake_available=env.wake_available)
    except BaseException:
        await _cancel_unhanded(done_task, job)
        raise
    rem = None if policy.exec_timeout_s is None else max(0.01, policy.exec_timeout_s - elapsed_s)
    mon = _monitor_background(done_task, job, env.store, rem, policy.exec_timeout_s)
    task_lifecycle.track(asyncio.create_task(mon))
    return _make_receipt(
        run_id=job.id, kind=job.kind, log_path=job.log_path, wake_available=env.wake_available,
        backgrounded_at=str(row["backgrounded_at"] or bg_ts) if row is not None else bg_ts,
        registered=row is not None and bool(row.get("notify")),
    )

async def _run_with_job(
    start: Callable[[], Awaitable[Job]], policy: WaitPolicy, *, ctx: ToolCtx, env: _RuntimeEnv,
) -> Finished | BackgroundReceipt:
    t0, job = time.monotonic(), await start()
    _register_live_job(job, ctx.request_id, wrapped=True)
    done_task = task_lifecycle.track(asyncio.create_task(_maybe_await(job.done())))
    handed_off = False
    try:
        status = ("threshold" if policy.mode == "background_now"
                  else await _wait_foreground(done_task, job, policy, ctx, env.emit))
        if status == "finished":
            return Finished(value=await done_task, run_id=job.id, kind=job.kind)
        if status == "exec_timeout":
            return await _handle_fg_timeout(done_task, job, policy, ctx, env.store)
        if job.kind == "bash" and (cap := await _try_reserve_bash_slot(env.store, ctx, job.id)) is not None:
            return await _run_fg_fallback(done_task, job, policy, ctx, env, cap)
        res = await _handoff_background(done_task, job, policy, ctx, env, time.monotonic() - t0)
        handed_off = isinstance(res, BackgroundReceipt)
        return res
    except BaseException:
        if not handed_off:
            await _cancel_unhanded(done_task, job)
        raise
    finally:
        if not handed_off:
            _release_bash_slot(job.id)
            _unregister_live_job(job.id)

def _replay_result(prior: dict[str, Any], *, wake_available: Callable[[], bool] | None) -> Finished | BackgroundReceipt:
    if prior.get("backgrounded_at") is None and prior.get("state") in run_table.FINAL_STATES:
        payload = {"ok": prior["state"] == run_table.COMPLETED, "status": prior["state"],
                   "error_code": prior.get("error_code"), "message": prior.get("error_message") or ""}
        return Finished(value=json.dumps(payload), run_id=str(prior["run_id"]), kind=str(prior["kind"]))
    return _receipt_from_row(prior, wake_available=wake_available)
async def run_or_background(
    start: Callable[[], Awaitable[Job]], policy: WaitPolicy, *, ctx: ToolCtx, store: Any | None = None,
    emit: Callable[..., None] | None = None, wake_available: Callable[[], bool] | None = None,
) -> Finished | BackgroundReceipt:
    """Wait up to ``policy.threshold_s`` for ``start()``'s Job, then hand over to background."""
    resolved_store = _resolve_store(store if isinstance(store, JobStore) else None)
    env, key = _RuntimeEnv(resolved_store, emit, wake_available), _idem_key(ctx)
    async with _idem_guard(ctx, enabled=(resolved_store is not None and key is not None)):
        if (resolved_store is not None and key is not None
                and (prior := await resolved_store.get_run(thread_id=ctx.thread_id, idempotency_key=key)) is not None):
            return _replay_result(prior, wake_available=wake_available)
        return await _run_with_job(start, policy, ctx=ctx, env=env)
