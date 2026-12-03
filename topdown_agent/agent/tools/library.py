"""Agent-visible transition conversion and streaming data verification."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
from pathlib import Path
import sys
import threading
import time
import uuid
import contextlib
from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import InjectedState

from topdown_agent.agent import run_wake
from topdown_agent.agent.goal_ledger import compute_launch_refusal
from topdown_agent.agent.request_scope import segments
from topdown_agent.agent.tools._shared import (
    Field,
    SkipJsonSchema,
    StableStructuredTool,
    ToolArgsSchema,
    exception_to_error,
    tool_error,
)
from topdown_agent.agent.tools.file_ops import _path_refused, _resolve_context
from topdown_agent.workspace.paths import PathResolutionError, display_host, resolve_user_path, to_model_path
from topdown_agent.platform_layer import proc
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import run_table, task_lifecycle
from topdown_agent.service import library_conversion as conversion
from topdown_agent.service.limits import resolve_limits
from topdown_agent.workspace import WorkspaceError, WorkspaceNotSelectedError, WorkspacePathNotFoundError


#: Longest single status wait; a longer wait is shortened to this.
MAX_WAIT_S = 600


class ConvertLibrarySchema(ToolArgsSchema):
    action: Literal["start", "status", "cancel", "verify"] = Field(default="start")
    source_path: str = Field(default="", description="Flat Parquet transition table; required for start/verify.")
    output_path: str = Field(description="New TSV path in the workspace; also identifies status/cancel/resume.")
    rt_unit: Literal["minutes", "seconds", "irt"] | None = Field(
        default=None, description="Use source metadata; otherwise declare the documented unit with rt_basis (columns with >1% sampled negatives use 'irt').")
    rt_basis: str = Field(default="", description="Producer documentation, calibration notes, or documented acquisition check; for 'irt' without external metadata, cite sampled negative RTs excluding physical units; never guess positive minutes vs seconds from range or filename alone.")
    resume: bool = Field(default=False, description="Resume the same source/parameters from its last committed batch.")
    wait: bool = Field(default=False, description="Wait through conversion and data verification; default runs in background. Engine input validation requires a workflow.")
    wait_s: float = Field(default=0, ge=0, description=(
        f"status only: wait up to this many seconds (capped at {MAX_WAIT_S:g} s) for the running conversion and "
        "return as soon as it finishes; 0 answers immediately."))
    elevated_paths: Annotated[SkipJsonSchema[list[str]], InjectedState("elevated_paths")] = Field(default_factory=list)


#: Next step for a caller whose conversion is still running without an automatic wake.
_WAIT_ACTION = ("Wait with convert_library(action='status', output_path=..., wait_s=600), which returns "
                "as soon as the conversion finishes, or do other work first and check later; cancel if it is no longer needed")


#: Aligned with run_workflow._WILL_WAKE when an end-notice wake is armed for this conversion.
_WAKE_ACTIVE_ACTION = (
    "When it ends (converted, failed or cancelled) you will be started again automatically, in this "
    "conversation, with its end state and output path — so end this turn without waiting or polling "
    "for it (or do independent work first); cancel only if it is no longer needed"
)


_log = logging.getLogger(__name__)

#: The directory prefix of an absolute path (POSIX or Windows) inside a worker's error text.
_SERVER_DIRS = re.compile(r"(?:[A-Za-z]:\\|/)(?:[^\s'\"/\\]+[/\\])+")


def _explained(error) -> str:
    """The last line of a conversion's error text with directory prefixes cut, so no server path reaches
    the model; the conversion's own refusals (missing columns, RT unit evidence ...) keep their wording."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return _SERVER_DIRS.sub("", lines[-1] if lines else "")[:2000]


def _conv_tool_ctx(config: RunnableConfig | None, adapter: Any) -> tuple[bg.ToolCtx, str | None, Any]:
    cfg = (config or {}).get("configurable") or {}
    thread_id = str(cfg.get("thread_id") or "")
    seg = segments.for_thread(thread_id) if thread_id else None
    req_id = str(cfg.get("request_id") or (seg.request_id if seg is not None else "") or "")
    seg_id = str(cfg.get("segment_id") or (seg.segment_id if seg is not None else "") or "")
    raw_lang = cfg.get("ui_lang")
    ui_lang = raw_lang if isinstance(raw_lang, str) and raw_lang else None
    ctx = bg.ToolCtx(thread_id=thread_id, request_id=req_id, segment_id=seg_id,
                     tool_call_id=str(cfg.get("tool_call_id") or ""))
    raw_store = getattr(getattr(adapter, "_jm", None), "_store", None)
    store = raw_store if inspect.iscoroutinefunction(getattr(raw_store, "create_job_run", None)) else None
    if store is None and run_wake.available():
        from topdown_agent.runtime import state_db
        store = state_db.get_job_store()
    return ctx, ui_lang, store


def _conv_policy(wait: bool) -> bg.WaitPolicy:
    if wait:
        thresh = min(max(float(MAX_WAIT_S), 0.01), 600.0)
        return bg.WaitPolicy(mode="verify_wait", threshold_s=thresh, verify_cap_s=600.0)
    return bg.WaitPolicy(mode="auto")


async def _settle_conversion_run(
    store: Any, run_id: str, result: dict[str, Any] | None = None, *, cancelled: bool = False,
) -> None:
    if store is None or not hasattr(store, "finish_run") or not run_id:
        return
    if cancelled or (result and result.get("status") == "cancelled"):
        state, code, msg = run_table.CANCELLED, "CANCELLED", (result or {}).get("error") or "Conversion cancelled"
    elif result and result.get("status") == "converted":
        state, code, msg = run_table.COMPLETED, None, None
    else:
        stop = str((result or {}).get("stop_reason") or "failed").upper()
        state = run_table.FAILED
        code = (result or {}).get("error_code") or f"CONVERSION_{stop}"
        msg = (result or {}).get("error")
    with contextlib.suppress(Exception):
        await store.finish_run(run_id, aggregate_status=state, reason=msg, error_code=code)


async def _record_conversion_run(
    run_store: Any, ctx: bg.ToolCtx, run_id: str, meta: dict[str, Any],
) -> None:
    if run_store is not None and hasattr(run_store, "create_job_run"):
        await run_store.create_job_run(
            run_id=run_id, kind="conversion", thread_id=ctx.thread_id or "_standalone",
            request_id=ctx.request_id or None,
            options={"idempotency_key": bg._idem_key(ctx), "state": run_table.RUNNING, "notify": 0, "metadata": meta},
        )


def _new_conversion_meta(
    action: str, source_path: str, output_path: str, output_abs: str, ui_lang: str | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    new_id = {"task_id": f"conversion_{uuid.uuid4().hex}",
              "submitted_at": datetime.now(timezone.utc).isoformat(), "output_path": output_path}
    what = "verification" if action == "verify" else "conversion"
    meta = {**new_id, "output_abs": output_abs, "source_path": source_path,
            "submitted": f"Library {what} of {source_path} to {output_path}",
            **({"ui_lang": ui_lang} if ui_lang else {})}
    return new_id, meta


async def _run_or_replay_conversion(start_fn: Any, wait: bool, ctx: bg.ToolCtx, run_store: Any) -> str:
    try:
        res = await bg.run_or_background(
            start_fn, _conv_policy(wait), ctx=ctx, store=run_store, emit=None, wake_available=run_wake.available,
        )
    except run_table.IdempotentReplay as replay:
        res = bg._replay_result(replay.run, wake_available=run_wake.available)
    return res.to_json() if isinstance(res, bg.BackgroundReceipt) else str(res.value)


class _ConversionBgJob:
    """Adapt an in-flight ``convert_library`` task to ``background.Job``."""

    def __init__(self, run_id: str, log_path: str, task: asyncio.Task[dict[str, Any]], output: Path) -> None:
        self.id, self.kind, self.log_path = run_id, "conversion", log_path
        self._task, self._output, self._on_adopt = task, output, None

    async def done(self) -> str:
        return _waited_result(await self._task)

    async def progress(self) -> dict[str, Any] | None:
        with contextlib.suppress(OSError, ValueError):
            snap = await asyncio.to_thread(_status, self._output)
            if isinstance(snap, dict) and snap.get("status") != "not_started":
                return snap
        return None

    async def cancel(self) -> None:
        if not self._task.done():
            self._task.cancel()

    async def adopt(self) -> bool:
        if self._task.done():
            return False
        if self._on_adopt is not None:
            self._on_adopt()
        return True


def _conversion_report(report, kind=None):
    """Keep execution outcomes explicit, including reports saved by older runs. The kind
    names what the call did: an accepted start (submission), a finished conversion
    (run_result), a status query or a cancel. A query or cancel call names it, so a
    poll that reads back a finished conversion is not reported as finishing it. The call succeeded even
    when the conversion it reports failed, so ``ok`` stays true; a failure is named by ``error_code``
    and a sanitised ``error``, while the raw text goes to the log."""
    if kind is None:
        kind = {"running": "submission", "converted": "run_result"}.get(report.get("status"), "query")
    out = {**report, "ok": True, "kind": kind}
    if report.get("status") == "failed":
        out["error_code"] = f"CONVERSION_{str(report.get('stop_reason') or 'failed').upper()}"
    if report.get("error"):
        if kind == "run_result":
            _log.warning("convert_library stopped (%s): %s", report.get("stop_reason"), report["error"])
        out["error"] = _explained(report["error"])
    return out


_NEXT_FAILED_RUN = ("Fix what data.error names (source columns, rt_unit/rt_basis) and convert again, or tell the "
                    "user why the library cannot be converted.")


def _waited_result(report) -> str:
    """The answer of a wait=True call: the conversion ran as the call, so its failure is the call's
    failure (as run_workflow with wait), unlike a status or cancel query that only reports on it."""
    out = _conversion_report(report, "run_result")
    if report.get("status") == "converted":
        return json.dumps(out)
    status = str(report.get("status") or "failed")
    code = out.pop("error_code", None) or f"CONVERSION_{status.upper()}"
    detail = {k: v for k, v in out.items() if k not in ("ok", "kind")}
    return tool_error(code, f"The conversion ended as {status}. {out.get('error') or ''}".strip(),
                      _NEXT_FAILED_RUN, data={**detail, "status": status})


_NEXT_EXISTS = "Call again with resume=true and the same source and units, or choose a new output_path."
_NEXT_REFUSED = ("Fix what the message names (source_path, rt_unit/rt_basis or output_path) and call again; "
                 "choose a new output_path when the existing conversion state cannot be reused.")
_NEXT_PATH = ("Check source_path with list_directory or file_search, and give output_path as a new file inside "
              "the workspace outside read-only inputs; then call again.")
_NEXT_RESOURCE = "Tell the user the server ran out of disk or memory while preparing the conversion."


def _preparation_error(exc: Exception, args: dict, ws) -> str:
    """A call that failed before any conversion ran. The path checks' and the conversion's own refusals
    (WorkspaceError, ValueError, FileExistsError) are model-facing text, with the workspace location cut
    out; anything else is mapped without its raw text."""
    stop, text = conversion.stop_reason(exc), str(exc)
    if ws is not None:
        text = text.replace(f"{ws.root}{os.sep}", "").replace(f" '{ws.root}'", "").replace(f" {ws.root}", "")
    if isinstance(exc, PathResolutionError):
        return _path_refused(exc)
    if isinstance(exc, WorkspaceError) and not isinstance(exc, WorkspaceNotSelectedError):
        found = isinstance(exc, WorkspacePathNotFoundError)
        return tool_error("FILE_NOT_FOUND" if found else "PATH_OUT_OF_SCOPE", text, _NEXT_PATH)
    if stop in ("disk_insufficient", "memory_insufficient"):
        return tool_error("RESOURCE_INSUFFICIENT", f"The conversion could not be prepared ({stop}).",
                          _NEXT_RESOURCE, needs_human=True, data={"stop_reason": stop})
    if isinstance(exc, FileExistsError):
        return tool_error("FILE_EXISTS", text, _NEXT_EXISTS, field="output_path", data={"stop_reason": stop})
    if isinstance(exc, ValueError) and not isinstance(exc, WorkspaceError):
        return tool_error("CONVERSION_REFUSED", text, _NEXT_REFUSED, data={"stop_reason": stop})
    return exception_to_error(exc, "convert_library", args)


#: What a progress record's status means to the caller waiting on a conversion.
_PHASES = {"not_started": "preflight", "preparing": "preflight", "converting": "converting",
           "verifying": "verifying", "converted": "done"}


def _status(output):
    directory = conversion.state_dir(output)
    if not directory.exists() and not directory.is_symlink():
        return {"status": "not_started"}
    path = conversion.checked_state(output) / "progress.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"status": "not_started"}


def _show_conversion_receipt(result: dict, output: Path, display_output: str) -> None:
    if result.get("receipt"):
        result["receipt"] = str(Path(display_output).with_name(Path(result["receipt"]).name))
    if result.get("next_action"):
        result["next_action"] = result["next_action"].replace(repr(str(output)), repr(display_output))


async def _conversion_status(output, task, identity, wait_s, clock, wake_armed):
    if task and not task.done() and wait_s and wait_s > 0:
        await asyncio.wait({task}, timeout=min(float(wait_s), MAX_WAIT_S))
    result = dict(task.result()) if task and task.done() else await asyncio.to_thread(_status, output)
    if identity:
        _show_conversion_receipt(result, output, identity["output_path"])
    result.update(identity)
    result["active"] = bool(task and not task.done())
    if result["active"] and result.get("status") == "not_started":
        # The worker is checking the source before it records any progress.
        result["status"] = "preflight"
    if result["active"] or result.get("status") == "converted":
        result["phase"] = _PHASES.get(result.get("status"), "preflight")
    if clock:
        result["elapsed_seconds"] = round((clock[1] or time.monotonic()) - clock[0], 1)
    if result["active"]:
        result["next_action"] = _WAKE_ACTIVE_ACTION if wake_armed else _WAIT_ACTION
        if wake_armed:
            result["end_notice_registered"] = True
    if not result["active"] and result.get("status") in ("preparing", "converting", "verifying", "engine_read"):
        result.update(status="interrupted", resumable=True, next_action="Resume with the same source and parameters")
    return json.dumps(_conversion_report(result, "query"))


async def _error_tail(reader):
    """Drain continuously while retaining a bounded diagnostic for the agent."""
    tail = bytearray()
    if reader is not None:
        while chunk := await reader.read(4096):
            tail.extend(chunk)
            del tail[:-16 * 1024]
    return tail.decode("utf-8", errors="replace").strip()


async def _verify_conversion(source, output):
    cancelled = threading.Event()
    verification = asyncio.create_task(asyncio.to_thread(
        conversion.verify_conversion, source, output, cancel=cancelled))
    try:
        receipt = await asyncio.shield(verification)
    except asyncio.CancelledError:
        cancelled.set()
        while not verification.done():
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await asyncio.shield(verification)
        if not verification.cancelled():
            verification.exception()
        raise
    def save_receipt():
        with conversion._state_scope(output, source=source) as state:
            conversion._durable_json(state.output_parent / conversion._receipt_path(output).name, receipt)
    await asyncio.to_thread(save_receipt)
    return receipt


def build_library_tools(adapter):
    jobs = getattr(adapter, "_library_conversion_jobs", None)
    if not isinstance(jobs, dict):
        jobs = adapter._library_conversion_jobs = {}
    # [started, finished] monotonic times per output, for the elapsed time in status.
    clocks = getattr(adapter, "_library_conversion_clocks", None)
    if not isinstance(clocks, dict):
        clocks = adapter._library_conversion_clocks = {}
    identities = getattr(adapter, "_library_conversion_identities", None)
    if not isinstance(identities, dict):
        identities = adapter._library_conversion_identities = {}
    armed_wakes = getattr(adapter, "_library_conversion_armed_wakes", None)
    if not isinstance(armed_wakes, set):
        armed_wakes = adapter._library_conversion_armed_wakes = set()

    def _is_wake_armed(cur_identity: dict) -> bool:
        tid = cur_identity.get("task_id")
        return isinstance(tid, str) and tid in armed_wakes

    def _running_next_action(cur_identity: dict) -> str:
        return _WAKE_ACTIVE_ACTION if _is_wake_armed(cur_identity) else _WAIT_ACTION

    async def run(source, output, rt_unit, rt_basis, resume, verify_only=False):
        handle = None
        errors = None
        try:
            if not verify_only:
                await asyncio.to_thread(output.parent.mkdir, parents=True, exist_ok=True)
                argv = [sys.executable, "-m", "topdown_agent.service.library_conversion", str(source), str(output)]
                if rt_unit:
                    argv += ["--rt-unit", rt_unit]
                if rt_basis:
                    argv += ["--rt-basis", rt_basis]
                if resume:
                    argv.append("--resume")
                config = getattr(getattr(adapter, "_svc", None), "_config", None)
                limits = resolve_limits("convert_library", getattr(config, "limits_default", {}),
                                        getattr(config, "tool_limits", {}))
                handle = await proc.spawn(proc.Kind.TASK, argv,
                    env={"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONUTF8": "1"},
                    cwd=str(Path(conversion.__file__).resolve().parents[2]),
                    stdout=proc.DEVNULL, stderr=proc.PIPE, kill_grace_seconds=0.2, limits=limits)
                errors = asyncio.create_task(_error_tail(handle.stderr))
                outcome = await handle.wait()
                error = await errors
                if outcome.exit_code != 0:
                    reason = {"limit:CPU": "cpu_limit", "limit:WALL": "wall_clock_limit",
                              "limit:MEM": "memory_insufficient", "limit:DISK": "disk_insufficient",
                              "limit:FSIZE": "disk_insufficient", "cancelled": "cancelled"}.get(outcome.reason)
                    if reason is None:
                        reason = next((why for why, code in conversion.STOP_EXIT_CODES.items()
                                       if code == outcome.exit_code), "failed")
                    report = await asyncio.to_thread(conversion.stopped_report, output, reason,
                        error or outcome.error or f"Conversion worker stopped ({outcome.reason}, exit {outcome.exit_code})")
                    return _conversion_report(report, "run_result")
                # The worker verifies all rows before publishing its receipt;
                # keep that work inside the same process resource limits.
                receipt = json.loads(await asyncio.to_thread(conversion._receipt_path(output).read_text, encoding="utf-8"))
            else:
                receipt = await _verify_conversion(source, output)
            protein = receipt.get("protein_annotation")   # absent from receipts made by older versions
            reason = receipt["engine_read_reason"]
            if protein and not protein["present"]:
                reason += " " + protein["note"]
            declared = receipt.get("source_rt_unit_declared")
            rt_assumption = receipt.get("rt_unit_assumption")
            if declared is False and rt_assumption:
                reason += " " + rt_assumption
            report = {"status": "converted",
                      "rows": receipt["output_rows"], "engine_read_verified": receipt["engine_read_verified"],
                      "receipt": str(conversion._receipt_path(output)),
                      "rt_sample": receipt.get("rt_sample"),
                      **({"output_rt_unit": receipt["output_rt_unit"]} if "output_rt_unit" in receipt else {}),
                      **({"source_rt_unit_declared": declared} if declared is not None else {}),
                      **({"rt_basis": receipt["rt_basis"]} if receipt.get("rt_basis") else {}),
                      **({"rt_unit_assumption": rt_assumption} if rt_assumption else {}),
                      **({"protein_annotation": protein} if protein else {}),
                      "reason": reason,
                      "next_action": receipt["engine_read_next_action"]}
            await asyncio.to_thread(conversion.progress, output, **report)
            return _conversion_report(report, "run_result")
        except asyncio.CancelledError:
            if handle is not None:
                await handle.stop()
            report = await asyncio.to_thread(conversion.stopped_report, output, "cancelled", "Conversion cancelled")
            return _conversion_report(report, "run_result")
        except Exception as exc:
            report = await asyncio.to_thread(conversion.stopped_report, output, conversion.stop_reason(exc), str(exc))
            return _conversion_report(report, "run_result")
        finally:
            if handle is not None:
                await handle.stop()
            if errors is not None:
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await errors

    async def identified_run(source, output, rt_unit, rt_basis, resume, action, identity, store=None):
        settled = False
        try:
            result = await run(source, output, rt_unit, rt_basis, resume, verify_only=action == "verify")
            _show_conversion_receipt(result, output, identity["output_path"])
            result = {**result, **identity, "completed_at": datetime.now(timezone.utc).isoformat()}
            # A completed task's progress survives rebuilding the adapter. Some failures
            # occur before a state directory exists; their in-memory result is still returned.
            with contextlib.suppress(OSError, ValueError, MemoryError):
                await asyncio.to_thread(conversion.progress, output, **result)
            await _settle_conversion_run(store, identity["task_id"], result)
            settled = True
            return result
        except asyncio.CancelledError:
            if not settled:
                await _settle_conversion_run(store, identity["task_id"], cancelled=True)
            raise

    async def convert_library(action="start", source_path="", output_path="", rt_unit=None,
                              rt_basis="", resume=False, wait=False, wait_s=0, elevated_paths=[], config: RunnableConfig = None):
        ws = None
        try:
            if action in ("start", "verify") and (refusal := await compute_launch_refusal(config, "conversion")):
                return json.dumps(refusal)
            ws = await _resolve_context(adapter, config, elevated_paths)
            purpose = "create" if action in ("start", "verify") else "write"
            resolved = await resolve_user_path(output_path, ws, purpose=purpose)
            output = resolved.host
            output_path = to_model_path(resolved.where, ws) if resolved.where is not None else str(output)
            key = str(output)
            task, identity = jobs.get(key), identities.get(key, {})
            if action == "cancel":
                if task and not task.done():
                    task.cancel()
                    return json.dumps(_conversion_report(await task, "cancel"))
                res = dict(task.result()) if task and task.done() else await asyncio.to_thread(_status, output)
                return json.dumps(_conversion_report(res, "cancel"))
            for path in (await asyncio.to_thread(conversion.state_dir, output), conversion._receipt_path(output)):
                await resolve_user_path(str(path), ws, purpose=purpose)
            if action == "status":
                return await _conversion_status(output, task, identity, wait_s, clocks.get(key), _is_wake_armed(identity))
            if task and not task.done():
                running = {"status": "running", "next_action": _running_next_action(identity), **identity}
                if _is_wake_armed(identity):
                    running["end_notice_registered"] = True
                return json.dumps(_conversion_report(running, "query"))
            if not source_path:
                raise ValueError("source_path is required for start/verify")
            source = (await resolve_user_path(source_path, ws, purpose="read")).host
            source_path = display_host(source, ws)
            directory = await asyncio.to_thread(conversion.state_dir, output)
            if await asyncio.to_thread(directory.exists):
                await asyncio.to_thread(conversion.checked_state, output, source=source)
                if action == "start" and not resume:
                    raise FileExistsError("A conversion state directory exists; use resume=true or choose a new output")
            ctx, ui_lang, run_store = _conv_tool_ctx(config, adapter)

            async def _start_conv() -> bg.Job:
                new_id, meta = _new_conversion_meta(action, source_path, output_path, key, ui_lang)
                await _record_conversion_run(run_store, ctx, new_id["task_id"], meta)
                identities[key] = new_id
                bg_task = task_lifecycle.track(asyncio.create_task(
                    identified_run(source, output, rt_unit, rt_basis, resume, action, new_id, run_store)))
                jobs[key] = bg_task
                clocks[key] = clock = [time.monotonic(), None]
                bg_task.add_done_callback(lambda _, c=clock: c.__setitem__(1, time.monotonic()))
                log_rel = display_host(conversion.state_dir(output) / "progress.json", ws)
                job = _ConversionBgJob(new_id["task_id"], log_rel, bg_task, output)

                def _mark_wake() -> None:
                    from topdown_agent.agent import wake_delivery

                    if run_wake.available() and ctx.thread_id:
                        wake_delivery.ensure_started(lambda: run_store)
                        wake_delivery.remember_config(ctx.thread_id, new_id["task_id"], config)
                        armed_wakes.add(new_id["task_id"])
                        bg_task.add_done_callback(lambda _, k=new_id["task_id"]: armed_wakes.discard(k))

                job._on_adopt = _mark_wake
                return job

            return await _run_or_replay_conversion(_start_conv, wait, ctx, run_store)
        except run_table.BackendStopping:
            raise
        except Exception as exc:
            return _preparation_error(exc, {"source_path": source_path, "output_path": output_path}, ws)

    return [StableStructuredTool.from_function(name="convert_library", coroutine=convert_library,
        args_schema=ConvertLibrarySchema, description=(
            "Convert a Parquet transition library to TSV, keeping mods, decoys, and RT units without rescaling RT (background, resumable). "
            "Use source RT metadata or rt_unit/rt_basis (sampled negatives >1% allow 'irt'). "
            "Verifies data only (engine_read_verified remains false; validate via run_workflow). Agent utility, not a workflow step."))]
