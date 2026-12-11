"""Background-capable Job wrapper for ``integrate_tool`` sub-agent execution (L5S section 10)."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import uuid
import weakref
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool

from topdown_agent.agent import request_scope, run_wake
from topdown_agent.agent.tools._shared import _make_envelope, error_envelope, tool_error
from topdown_agent.runtime import background, run_table, task_lifecycle
from topdown_agent.runtime.models import _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.workspace import layout

if TYPE_CHECKING:
    from topdown_agent.agent.tools.task_integrate import (
        IntegrateRequest,
        SubagentProfile,
        _LoopContext,
    )

_LOG = logging.getLogger(__name__)
SUBAGENT_KIND = "subagent"
MAX_SUBAGENT_PER_REQUEST = 3
_RESULT_FILE = "result.json"
_LOG_FILE = "output.log"
_LOOP_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = weakref.WeakKeyDictionary()
_ACTIVE_WS_TOOLS: set[tuple[str, str]] = set()


def _loop_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    if (lock := _LOOP_LOCKS.get(loop)) is None:
        lock = asyncio.Lock()
        _LOOP_LOCKS[loop] = lock
    return lock

_EXEC_TIMEOUT_SPEC = (
    run_table.FAILED,
    "EXEC_TIMEOUT",
    "Sub-agent execution timed out.",
    "Resume via task(profile='integrate_tool', tool_name=...) within the 3-delegation limit to finish drafting "
    "suite.yml and meta.yml and pass check; do not run integration in bash or call register_toolpack prematurely.",
)
_OUTCOME_ERRORS: dict[str, tuple[str, str, str, str]] = {
    "blocked": (run_table.FAILED, "SUBAGENT_FAILED", "Sub-agent stopped on model error.", "Inspect data."),
    "timeout": _EXEC_TIMEOUT_SPEC,
    "exec_timeout": _EXEC_TIMEOUT_SPEC,
    "cancelled": (
        run_table.CANCELLED, "CANCELLED", "Sub-agent run was cancelled.", "Inspect partial draft under pack_path.",
    ),
    "interrupted": (
        run_table.INTERRUPTED, run_table.BACKEND_SHUTDOWN, "Sub-agent run was interrupted on backend stop.",
        "Inspect partial draft under pack_path.",
    ),
}
_CONTRACT_STOP_ALIAS: dict[str, str] = {"exec_timeout": "timeout"}
_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_BASH_END_RE = re.compile(r"\[Command (succeeded|failed) with exit code (-?\d+)\]")
_BASH_TERM_MARKER = "[Command terminated after exceeding "


def _json_outcome_code(trimmed: str) -> str | None:
    if not trimmed.startswith("{"):
        return None
    with suppress(ValueError, TypeError):
        obj = json.loads(trimmed)
        if not isinstance(obj, dict):
            return None
        if obj.get("ok") is False:
            code = obj.get("error_code")
            if isinstance(code, str) and _ERROR_CODE_RE.match(code.strip()):
                return code.strip()
            return "error"
        return "ok"
    return None


def tool_outcome_code(result_str: str) -> str:
    """Extract a sanitized result code (``ok`` or error code) without raw arguments or output."""
    text = result_str if isinstance(result_str, str) else str(result_str)
    trimmed = text.lstrip()
    if (code := _json_outcome_code(trimmed)) is not None:
        return code
    if matches := _BASH_END_RE.findall(text):
        verb, code_str = matches[-1]
        return "ok" if verb == "succeeded" and code_str == "0" else f"exit_{code_str}"
    if _BASH_TERM_MARKER in text:
        return "terminated"
    return "error" if trimmed.startswith("Error") else "ok"


@dataclass(frozen=True)
class IntegrateRunSpec:
    """Bundled execution inputs for running ``integrate_tool`` under :func:`run_or_background`."""

    adapter: Any
    config: RunnableConfig | None
    req: IntegrateRequest
    chain: Any
    history: list[BaseMessage]
    loop_ctx: _LoopContext
    attempt: int = 1
    auto_resume_count: int = 0
    prior_run_id: str | None = None


def build_wait_policy(prof: SubagentProfile) -> background.WaitPolicy:
    """Build L5S section 10.5 WaitPolicy (120s default threshold, 1800s execution timeout)."""
    return background.WaitPolicy(mode="auto", exec_timeout_s=prof.wall_clock_s)


def _run_rel(run_id: str, filename: str) -> str:
    return f"{layout.PRODUCT_RUNS_DIR}/{run_id}/{filename}"


def _tool_ctx(config: RunnableConfig | None) -> background.ToolCtx:
    cfg = (config or {}).get("configurable") or {}
    seg = str(cfg.get("segment_id") or cfg.get("run_id") or "")
    return background.ToolCtx(
        thread_id=str(cfg.get("thread_id") or ""),
        request_id=str(cfg.get("request_id") or ""),
        segment_id=seg,
        tool_call_id=str(cfg.get("tool_call_id") or ""),
    )


def _resolve_store(adapter: Any, ctx: background.ToolCtx) -> JobStore | None:
    if not ctx.thread_id:
        return None
    raw = getattr(getattr(adapter, "_jm", None), "_store", None)
    explicit = raw if isinstance(raw, JobStore) else None
    return background._resolve_store(explicit)


def _attach_attempt_fields(contract: dict[str, Any], spec: IntegrateRunSpec) -> dict[str, Any]:
    """Attach auto-resume metadata fields onto the sub-agent result payload."""
    if spec.attempt <= 1 and spec.auto_resume_count <= 0:
        return contract
    enriched = dict(contract)
    enriched["attempt"] = spec.attempt
    enriched["auto_resumed"] = True
    enriched["auto_resume_count"] = spec.auto_resume_count
    enriched["max_attempts"] = MAX_SUBAGENT_PER_REQUEST
    if spec.prior_run_id:
        enriched["prior_run_id"] = spec.prior_run_id
    return enriched


def _envelope_for_outcome(
    spec: IntegrateRunSpec, contract: dict[str, Any], stop_reason: str,
) -> tuple[str, str, str | None, str | None]:
    from topdown_agent.agent.tools.task_integrate import _clamp_envelope

    enriched = _attach_attempt_fields(contract, spec)
    tag = (
        f"auto-resumed #{spec.auto_resume_count}, delegation {spec.attempt}/{MAX_SUBAGENT_PER_REQUEST}"
        if spec.attempt > 1 or spec.auto_resume_count > 0 else ""
    )
    if (err_spec := _OUTCOME_ERRORS.get(stop_reason)) is not None:
        state, code, msg, next_step = err_spec
        msg_out = f"{msg} ({tag})" if tag else msg
        raw = _clamp_envelope(
            enriched, spec.loop_ctx.prof.max_summary_chars,
            lambda d: error_envelope(code, msg_out, next_step, data=d),
        )
        return raw, state, code, msg_out
    suffix = f"; {tag}" if tag else ""
    msg = f"{spec.req.tool_name}: {enriched['status']} ({enriched['rounds']} rounds, {enriched['stopped_by']}{suffix})."
    raw = _clamp_envelope(
        enriched, spec.loop_ctx.prof.max_summary_chars,
        lambda d: _make_envelope(ok=True, kind="subagent_result", data=d, message=msg),
    )
    return raw, run_table.COMPLETED, None, None


def _should_auto_resume(loop_ctx: _LoopContext, contract: dict[str, Any], stop_reason: str) -> bool:
    """Return True when a partial non-error integration run still lacks valid pack manifest or check."""
    from topdown_agent.service import toolpacks

    if stop_reason in _OUTCOME_ERRORS or contract.get("status") != "partial" or task_lifecycle.shutting_down():
        return False
    has_yaml = toolpacks.has_draft_manifest(loop_ctx.tracker.draft_dir)
    chk = contract.get("check") if isinstance(contract.get("check"), dict) else None
    check_ok = bool(chk and chk.get("ready_to_register")) and not loop_ctx.tracker.draft_modified_after_check
    return not (has_yaml and check_ok)


def _auto_resume_prior_summary(contract: dict[str, Any], prior_run_id: str, attempt: int) -> str:
    """Summarize the incomplete prior attempt so the resumed delegation builds on existing progress."""
    stopped = contract.get("stopped_by") or "partial"
    rounds = contract.get("rounds") or 0
    chk = contract.get("check") if isinstance(contract.get("check"), dict) else None
    chk_state = "not_run" if chk is None else ("ready" if chk.get("ready_to_register") else "failed")
    parts = [
        f"auto-resume delegation {attempt}/{MAX_SUBAGENT_PER_REQUEST} after {prior_run_id} "
        f"stopped ({stopped}, {rounds} rounds; check={chk_state})",
    ]
    if note := str(contract.get("note") or "").strip():
        parts.append(f"note={note[:200]}")
    if nxt := str(contract.get("next") or "").strip():
        parts.append(f"guidance={nxt[:240]}")
    return "; ".join(parts)


def _build_resume_spec(
    spec: IntegrateRunSpec,
    *,
    attempt: int,
    auto_resume_count: int,
    prior_run_id: str,
    prior_contract: dict[str, Any],
) -> IntegrateRunSpec:
    """Build a fresh sub-agent spec reusing draft state and incrementing delegation metadata."""
    from topdown_agent.agent.tools.task_integrate import (
        IntegrationTracker,
        _build_initial_messages,
        _build_submit_result_tool,
        _LoopContext,
    )

    new_task_id = f"task-{uuid.uuid4().hex[:12]}"
    new_req = replace(spec.req, task_id=new_task_id)
    base_cfg = dict(spec.config or {})
    cfg_extra = dict(base_cfg.get("configurable") or {})
    orig_tc = str(cfg_extra.get("tool_call_id") or "").split("#auto-")[0]
    if orig_tc:
        cfg_extra["tool_call_id"] = f"{orig_tc}#auto-{attempt}"
    new_config: Any = {**base_cfg, "configurable": cfg_extra} if (spec.config or cfg_extra) else None

    old_tr = spec.loop_ctx.tracker
    new_tr = IntegrationTracker(ws_real=old_tr.ws_real, draft_dir=old_tr.draft_dir, integ_dir=old_tr.integ_dir)
    subtools = {k: v for k, v in spec.loop_ctx.subtools.items() if k != "submit_result"}
    subtools["submit_result"] = _build_submit_result_tool(new_tr)
    chain = spec.loop_ctx.hooks.bound_model(list(subtools.values()))

    sub_base = dict(spec.loop_ctx.sub_cfg or {})
    sub_extra = {**dict(sub_base.get("configurable") or {}), "skill_scope": new_task_id}
    if orig_tc:
        sub_extra["tool_call_id"] = f"{orig_tc}#auto-{attempt}"
    new_sub_cfg = {**sub_base, "configurable": sub_extra}

    new_ctx = _LoopContext(
        subtools=subtools, allowed_names=set(subtools), tracker=new_tr,
        parent_state=dict(spec.loop_ctx.parent_state), sub_cfg=new_sub_cfg,
        hooks=spec.loop_ctx.hooks, ws_real_str=spec.loop_ctx.ws_real_str,
        tool_name=spec.loop_ctx.tool_name, prof=spec.loop_ctx.prof, adapter=spec.loop_ctx.adapter,
    )
    summary = _auto_resume_prior_summary(prior_contract, prior_run_id, attempt)
    new_history = _build_initial_messages(new_req, old_tr.ws_real, spec.loop_ctx.prof, prior_summary=summary)
    return IntegrateRunSpec(
        adapter=spec.adapter, config=new_config, req=new_req, chain=chain, history=new_history,
        loop_ctx=new_ctx, attempt=attempt, auto_resume_count=auto_resume_count, prior_run_id=prior_run_id,
    )


async def _record_new_job_run(
    job: SubagentJob,
    spec: IntegrateRunSpec,
    ctx: background.ToolCtx,
    *,
    notify: int = 0,
    backgrounded_at: str | None = None,
) -> None:
    """Persist the initial ``runs`` row and register the task ID on the active request segment."""
    cfg = (spec.config or {}).get("configurable") or {}
    ui_lang = str(cfg["ui_lang"]) if cfg.get("ui_lang") else None
    tool_name = str(spec.req.tool_name or "")
    if job._store is not None:
        meta: dict[str, Any] = {
            "tool_name": tool_name,
            "name": tool_name,
            "workspace_root": spec.loop_ctx.ws_real_str,
            "log_path": job.log_path,
            **({"ui_lang": ui_lang} if ui_lang else {}),
        }
        opts: dict[str, Any] = {
            "idempotency_key": f"tc:{ctx.tool_call_id}" if ctx.tool_call_id else None,
            "source": "inline",
            "state": run_table.RUNNING,
            "notify": notify,
            **({"backgrounded_at": backgrounded_at} if backgrounded_at is not None else {}),
            "metadata": meta,
        }
        await job._store.create_job_run(
            run_id=job.id, kind=SUBAGENT_KIND, thread_id=ctx.thread_id,
            request_id=ctx.request_id or None, options=opts,
        )
    request_scope.record_subagent_task(spec.config, job.id, thread_id=ctx.thread_id, request_id=ctx.request_id)


async def _reserve_auto_resume(
    spec: IntegrateRunSpec,
    *,
    store: JobStore,
    prior_run_id: str,
    contract: dict[str, Any],
    require_free_lock: bool,
) -> IntegrateRunSpec | None:
    """Check delegation cap (and optional workspace lock) and build the next auto-resume spec."""
    ctx1 = _tool_ctx(spec.config)
    tool_name = str(spec.req.tool_name or "")
    lock_key = (spec.loop_ctx.ws_real_str, tool_name)
    async with _loop_lock():
        count = await store.count_subagent_runs(request_id=ctx1.request_id, tool_name=tool_name)
        if count >= MAX_SUBAGENT_PER_REQUEST:
            return None
        if require_free_lock:
            in_db = await store.has_active_subagent(workspace_root=spec.loop_ctx.ws_real_str, tool_name=tool_name)
            if lock_key in _ACTIVE_WS_TOOLS or in_db:
                return None
        try:
            spec2 = _build_resume_spec(
                spec, attempt=count + 1, auto_resume_count=spec.auto_resume_count + 1,
                prior_run_id=prior_run_id, prior_contract=contract,
            )
        except Exception:  # noqa: BLE001 — preserve partial receipt if model rebinding fails
            _LOG.warning(
                "auto-resume spec rebuild failed for %s (prior run %s); returning the partial result",
                tool_name, prior_run_id, exc_info=True,
            )
            return None
        if require_free_lock:
            _ACTIVE_WS_TOOLS.add(lock_key)
        return spec2


class SubagentJob:
    """Managed ``integrate_tool`` sub-agent job implementing :class:`runtime.background.Job`."""

    def __init__(self, spec: IntegrateRunSpec, *, store: JobStore | None, wait_for_adopt: bool = False) -> None:
        run_id = spec.req.task_id or f"task-{uuid.uuid4().hex[:12]}"
        self.id, self.kind, self.log_path = run_id, SUBAGENT_KIND, _run_rel(run_id, _LOG_FILE)
        self._spec, self._store = spec, store
        self._lock_key = (spec.loop_ctx.ws_real_str, str(spec.req.tool_name or ""))
        self._adopted = self._cancelled = self._interrupted = self._finalizing = False
        self._lock_handed_off = self._lock_released = False
        self._adopt_gate: asyncio.Event | None = asyncio.Event() if wait_for_adopt else None
        self._final_contract: dict[str, Any] | None = None
        self._final_stop_reason: str = "blocked"
        self._exec_timeout_s: float | None = None
        self._loop_task: asyncio.Task[None] | None = None
        self._done_future: asyncio.Future[str] = asyncio.get_running_loop().create_future()

    def _release_lock(self) -> None:
        if not self._lock_released and not self._lock_handed_off:
            self._lock_released = True
            _ACTIVE_WS_TOOLS.discard(self._lock_key)

    def _on_loop_done(self, _task: asyncio.Task[None]) -> None:
        self._release_lock()
        if not self._done_future.done():
            interrupted = self._interrupted or task_lifecycle.shutting_down()
            code = run_table.BACKEND_SHUTDOWN if interrupted else "CANCELLED"
            msg = "Sub-agent stopped before execution completed."
            self._done_future.set_result(json.dumps(error_envelope(code, msg, "Retry integration.")))

    def begin(self) -> None:
        """Start the background-monitored sub-agent execution coroutine."""
        self._loop_task = task_lifecycle.track(asyncio.create_task(self._run()))
        self._loop_task.add_done_callback(self._on_loop_done)

    def mark_exec_timeout(self, timeout_s: float) -> None:
        """Record outer execution timeout before :meth:`cancel` settles ``FAILED/EXEC_TIMEOUT``."""
        self._exec_timeout_s = timeout_s

    def mark_interrupted(self) -> None:
        """Mark backend shutdown interruption so cancellation settles as ``INTERRUPTED``."""
        self._interrupted = True

    async def done(self) -> str:
        """Await the final JSON envelope serialized for tool return or background monitor."""
        return await asyncio.shield(self._done_future)

    def progress(self) -> dict[str, Any] | None:
        """Expose current round, check count, and sanitized latest tool step while running."""
        ctx = self._spec.loop_ctx
        rounds = int(ctx.tracker.rounds_done)
        max_r = max(1, int(ctx.prof.max_iterations))
        msg = f"{ctx.tool_name}: round {rounds}/{max_r}, checks {ctx.tracker.checks_run}"
        return {
            "message": msg,
            "fraction": round(min(0.95, rounds / max_r), 2),
            "updated_at": _utcnow(),
            "round": rounds,
            "max_rounds": max_r,
            "latest_tool": ctx.tracker.last_tool,
            "latest_status": ctx.tracker.last_outcome,
        }

    async def adopt(self) -> bool:
        """Transition into background ownership after the foreground wait threshold expires."""
        if self._finalizing or self._done_future.done():
            return False
        self._adopted = True
        with suppress(OSError, ValueError):
            ws = self._spec.loop_ctx.ws_real_str
            line = f"[subagent] {self._spec.req.tool_name} backgrounded\n".encode()
            await asyncio.to_thread(background._write_run_file, ws, self.id, line)
        if self._adopt_gate is not None:
            self._adopt_gate.set()
        return True

    async def cancel(self) -> None:
        """Cancel the running loop and wait briefly for settlement artifacts to flush."""
        self._cancelled = True
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
        with suppress(BaseException):
            await asyncio.wait_for(asyncio.shield(self._done_future), timeout=2.0)

    async def _is_interrupted(self) -> bool:
        if self._interrupted or task_lifecycle.shutting_down():
            return True
        if self._store is None:
            return False
        with suppress(Exception):
            row = await self._store.get_run(run_id=self.id)
            return row is not None and row.get("state") == run_table.INTERRUPTED
        return False

    async def _run(self) -> None:
        from topdown_agent.agent.tools.task_integrate import _run_loop

        iterations = 0
        stop_reason = "blocked"
        try:
            try:
                if self._adopt_gate is not None:
                    await self._adopt_gate.wait()
                iterations, stop_reason = await _run_loop(self._spec.chain, self._spec.history, self._spec.loop_ctx)
            except asyncio.CancelledError:
                iterations = int(self._spec.loop_ctx.tracker.rounds_done)
                if self._exec_timeout_s is not None:
                    stop_reason = "exec_timeout"
                elif await self._is_interrupted():
                    stop_reason = "interrupted"
                else:
                    stop_reason = "cancelled"
            except Exception:  # noqa: BLE001 — settle unexpected internal failures as blocked
                iterations = int(self._spec.loop_ctx.tracker.rounds_done)
                stop_reason = "blocked"
            await self._finalize(iterations, stop_reason)
        finally:
            self._release_lock()

    async def _write_settlement_files(self, raw_json: str, term_state: str) -> None:
        ws = self._spec.loop_ctx.ws_real_str
        with suppress(OSError, ValueError, TypeError):
            await asyncio.to_thread(background._write_run_file, ws, self.id, json.loads(raw_json))
            if self._adopted:
                note = f"[subagent] {term_state}\n".encode()
                await asyncio.to_thread(background._write_run_file, ws, self.id, note)

    async def _prepare_bg_auto_resume(
        self, contract: dict[str, Any], stop_reason: str,
    ) -> tuple[SubagentJob, IntegrateRunSpec, background.ToolCtx] | None:
        if (
            self._store is None or self._cancelled or self._interrupted
            or not _should_auto_resume(self._spec.loop_ctx, contract, stop_reason)
        ):
            return None
        ctx1 = _tool_ctx(self._spec.config)
        if not ctx1.request_id:
            return None
        spec2 = await _reserve_auto_resume(
            self._spec, store=self._store, prior_run_id=self.id, contract=contract, require_free_lock=False,
        )
        if spec2 is None:
            return None
        job2 = SubagentJob(spec2, store=self._store, wait_for_adopt=True)
        ctx2 = _tool_ctx(spec2.config)
        await _record_new_job_run(job2, spec2, ctx2, notify=1, backgrounded_at=_utcnow())
        self._lock_handed_off = True
        return job2, spec2, ctx2

    async def _finalize(self, iterations: int, stop_reason: str) -> None:
        from topdown_agent.agent.tools.task_integrate import _build_payload

        self._finalizing = True
        contract_stop = _CONTRACT_STOP_ALIAS.get(stop_reason, stop_reason)
        outcome = (iterations, contract_stop)
        contract = await _build_payload(self._spec.req, self._spec.loop_ctx, self._spec.history, outcome)
        if contract_stop == "timeout":
            contract["status"] = "partial"
        self._final_contract, self._final_stop_reason = contract, stop_reason
        raw_json, term_state, err_code, err_msg = _envelope_for_outcome(self._spec, contract, stop_reason)
        await self._write_settlement_files(raw_json, term_state)
        next_bundle = await self._prepare_bg_auto_resume(contract, stop_reason) if self._adopted else None
        if self._store is not None:
            await self._persist_store_state(term_state, err_code, err_msg)
        if next_bundle is not None:
            await _launch_bg_auto_resume(next_bundle, store=self._store, lock_key=self._lock_key)
        self._release_lock()
        if not self._done_future.done():
            self._done_future.set_result(raw_json)

    async def _persist_store_state(self, term_state: str, err_code: str | None, err_msg: str | None) -> None:
        assert self._store is not None
        tracker = self._spec.loop_ctx.tracker
        meta = {
            "result_path": _run_rel(self.id, _RESULT_FILE),
            "usage": {"input_tokens": int(tracker.input_tokens), "output_tokens": int(tracker.output_tokens)},
        }
        with suppress(Exception):
            await self._store.merge_run_metadata(self.id, meta)
        with suppress(Exception):
            await self._store.finish_run(self.id, aggregate_status=term_state, reason=err_msg, error_code=err_code)


async def _acquire_run_slot(
    store: JobStore | None, ctx: background.ToolCtx, ws_real_str: str, tool_name: str,
) -> tuple[str | None, bool]:
    """Check idempotent replay, per-request cap (3), and active workspace lock atomically."""
    async with _loop_lock():
        replay_key = f"tc:{ctx.tool_call_id}" if ctx.tool_call_id else ""
        if store is not None and replay_key:
            prior = await store.get_run(thread_id=ctx.thread_id, idempotency_key=replay_key)
            if prior is not None:
                return None, False
        if store is not None and ctx.request_id:
            count = await store.count_subagent_runs(request_id=ctx.request_id, tool_name=tool_name)
            if count >= MAX_SUBAGENT_PER_REQUEST:
                err = tool_error(
                    "SUBAGENT_LIMIT",
                    f"Sub-agent limit ({MAX_SUBAGENT_PER_REQUEST}) reached for '{tool_name}' in this request.",
                    "Stop retrying and report the current integration status to the user.",
                    needs_human=True,
                    data={"tool_name": tool_name, "count": count},
                )
                return err, False
        lock_key = (ws_real_str, tool_name)
        in_db = store is not None and await store.has_active_subagent(
            workspace_root=ws_real_str, tool_name=tool_name,
        )
        if lock_key in _ACTIVE_WS_TOOLS or in_db:
            err = tool_error(
                "INTEGRATION_IN_PROGRESS",
                f"Integration sub-agent for '{tool_name}' is already active in this workspace.",
                "Wait for the active integration run to complete before starting another.",
                data={"tool_name": tool_name},
            )
            return err, False
        _ACTIVE_WS_TOOLS.add(lock_key)
        return None, True


async def _launch_bg_auto_resume(
    bundle: tuple[SubagentJob, IntegrateRunSpec, background.ToolCtx],
    *,
    store: JobStore | None,
    lock_key: tuple[str, str],
) -> None:
    """Start a pre-recorded background auto-resume job cleanly without idempotent replay."""
    job2, spec2, ctx2 = bundle
    ctx_bg = background.ToolCtx(
        thread_id=ctx2.thread_id, request_id=ctx2.request_id, segment_id=ctx2.segment_id, tool_call_id="",
    )
    policy = background.WaitPolicy(mode="background_now", exec_timeout_s=spec2.loop_ctx.prof.wall_clock_s)

    async def _start_existing() -> SubagentJob:
        job2.begin()
        return job2

    try:
        await background.run_or_background(
            _start_existing, policy, ctx=ctx_bg, store=store,
            emit=spec2.loop_ctx.hooks.emit, wake_available=run_wake.available,
        )
    except BaseException:
        _ACTIVE_WS_TOOLS.discard(lock_key)
        if store is not None:
            with suppress(Exception):
                await store.finish_run(
                    job2.id, aggregate_status=run_table.FAILED, reason="Auto-resume launch failed.",
                )
        raise


def _auto_resume_receipt(res: background.BackgroundReceipt, spec2: IntegrateRunSpec, prior_run_id: str) -> str:
    tag = f"auto-resumed #{spec2.auto_resume_count}, delegation {spec2.attempt}/{MAX_SUBAGENT_PER_REQUEST}"
    msg = f"Auto-resumed '{spec2.req.tool_name}' in background ({tag}). {res.message}"
    nxt = {
        **res.next,
        "auto_resumed": True,
        "auto_resume_count": spec2.auto_resume_count,
        "attempt": spec2.attempt,
        "max_attempts": MAX_SUBAGENT_PER_REQUEST,
        "prior_run_id": prior_run_id,
    }
    return replace(res, message=msg, next=nxt).to_json()


async def _maybe_fg_auto_resume(job1: SubagentJob, *, store: JobStore | None) -> str | None:
    """Re-dispatch an incomplete foreground run in background when under delegation cap."""
    contract = job1._final_contract
    ctx1 = _tool_ctx(job1._spec.config)
    if (
        store is None or not ctx1.request_id or contract is None or job1._cancelled or job1._interrupted
        or not _should_auto_resume(job1._spec.loop_ctx, contract, job1._final_stop_reason)
    ):
        return None
    spec1 = job1._spec
    lock_key = (spec1.loop_ctx.ws_real_str, str(spec1.req.tool_name or ""))
    spec2 = await _reserve_auto_resume(
        spec1, store=store, prior_run_id=job1.id, contract=contract, require_free_lock=True,
    )
    if spec2 is None:
        return None

    ctx2 = _tool_ctx(spec2.config)
    started2 = False

    async def _start2() -> SubagentJob:
        nonlocal started2
        job2 = SubagentJob(spec2, store=store, wait_for_adopt=True)
        await _record_new_job_run(job2, spec2, ctx2)
        job2.begin()
        started2 = True
        return job2

    policy2 = background.WaitPolicy(mode="background_now", exec_timeout_s=spec2.loop_ctx.prof.wall_clock_s)
    try:
        res2 = await background.run_or_background(
            _start2, policy2, ctx=ctx2, store=store,
            emit=spec2.loop_ctx.hooks.emit, wake_available=run_wake.available,
        )
    finally:
        if not started2:
            _ACTIVE_WS_TOOLS.discard(lock_key)
    if isinstance(res2, background.BackgroundReceipt):
        return _auto_resume_receipt(res2, spec2, job1.id)
    return str(res2.value)


async def run_integrate_with_background(spec: IntegrateRunSpec) -> str:
    """Execute ``integrate_tool`` under ``run_or_background``, enforcing limits and recording facts."""
    ctx = _tool_ctx(spec.config)
    store = _resolve_store(spec.adapter, ctx)
    tool_name = str(spec.req.tool_name or "")
    lock_key = (spec.loop_ctx.ws_real_str, tool_name)

    limit_err, acquired = await _acquire_run_slot(store, ctx, spec.loop_ctx.ws_real_str, tool_name)
    if limit_err is not None:
        return limit_err

    first_job: SubagentJob | None = None

    async def _start() -> SubagentJob:
        nonlocal first_job
        job = SubagentJob(spec, store=store)
        await _record_new_job_run(job, spec, ctx)
        job.begin()
        first_job = job
        return job

    policy = build_wait_policy(spec.loop_ctx.prof)
    try:
        res = await background.run_or_background(
            _start, policy, ctx=ctx, store=store,
            emit=spec.loop_ctx.hooks.emit, wake_available=run_wake.available,
        )
    finally:
        if acquired and first_job is None:
            _ACTIVE_WS_TOOLS.discard(lock_key)
    if isinstance(res, background.BackgroundReceipt):
        return res.to_json()
    if first_job is not None and (receipt := await _maybe_fg_auto_resume(first_job, store=store)) is not None:
        return receipt
    return str(res.value)


def decide_with_thread(
    decide_fn: Any,
    call: tuple[str, dict[str, Any], dict[str, Any]],
    *,
    workspace_root: str | None,
    thread_id: str | None,
    facts: Any = None,
) -> Any:
    """Call *decide_fn* forwarding *thread_id* and *facts* when accepted."""
    name, args, parent_state = call
    try:
        params = inspect.signature(decide_fn).parameters
    except (TypeError, ValueError):
        params = {}
    has_varkw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {"workspace_root": workspace_root}
    if "thread_id" in params or has_varkw:
        kwargs["thread_id"] = thread_id
    if facts is not None and ("facts" in params or has_varkw):
        kwargs["facts"] = facts
    return decide_fn(name, args, parent_state, **kwargs)


async def ainvoke_with_demo_plan(
    tool: BaseTool,
    args: dict[str, Any],
    config: RunnableConfig | None,
    plan: dict[str, Any] | None,
    tool_call_id: str | None = None,
) -> Any:
    """Invoke *tool* with ``DEMO_CONFINED_EXECUTION`` and a sub-agent-scoped ``tool_call_id``."""
    from topdown_agent.service.sandbox import DEMO_CONFINED_EXECUTION

    base_cfg = dict(config or {})
    cfg_in = dict(base_cfg.get("configurable") or {})
    scope = str(cfg_in.get("skill_scope") or "").strip() or f"task-{uuid.uuid4().hex[:12]}"
    raw_id = str(tool_call_id or "").strip()
    if not raw_id:
        scoped_id = f"{scope}-{uuid.uuid4().hex[:8]}"
    elif raw_id.startswith((f"{scope}/", f"{scope}-")):
        scoped_id = raw_id
    else:
        scoped_id = f"{scope}/{raw_id}"
    cfg_in["tool_call_id"] = scoped_id
    sub_config: RunnableConfig = {**base_cfg, "configurable": cfg_in}

    # Never set None: require_demo_execution_plan treats membership in context as demo-scoped.
    token = DEMO_CONFINED_EXECUTION.set(plan) if plan is not None else None
    try:
        return await tool.ainvoke(args, config=sub_config)
    finally:
        if token is not None:
            DEMO_CONFINED_EXECUTION.reset(token)
