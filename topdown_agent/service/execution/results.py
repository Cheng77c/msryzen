"""Result construction and failure-diagnosis helpers for tool execution."""
from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from topdown_agent.platform_layer import proc

from .. import failure_words, sac, staging, stepplan, toolsandbox
from ..models import InputError, ParamError, ToolProgress, ToolResult
from ..specs import ToolSpec
from .context import RunContext, _emit_progress, _inventory_thread, _utcnow
from .staging_io import StagedNameClash


def _tail_text(lines: deque[str], limit: int = 20) -> str:
    return "\n".join(list(lines)[-limit:])


def _build_result(
    *,
    spec: ToolSpec,
    output_root: Path,
    runtime_params: dict[str, Any],
    started_at: str,
    started_monotonic: float,
    log_file: Path,
    status: Literal["completed", "failed", "cancelled"],
    exit_code: int | None,
    output_files: tuple[str, ...],
    warnings: tuple[str, ...] = (),
    metadata: dict[str, Any] | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    log_tail: str | None = None,
    cancelled_reason: str | None = None,
) -> ToolResult:
    return ToolResult(
        tool=spec.name,
        run_id=str(runtime_params.get("run_id", "")),
        status=status,
        output_dir=str(output_root),
        output_files=output_files,
        # `_`-prefixed names are internal context for the spec (the workspace), not
        # something the user set.
        params_used={k: v for k, v in runtime_params.items()
                     if k not in {"binary_path", "run_id"} and not k.startswith("_")},
        exit_code=exit_code,
        started_at=started_at,
        finished_at=_utcnow(),
        duration_seconds=round(time.monotonic() - started_monotonic, 3),
        warnings=warnings,
        metadata=metadata or {},
        log_file=str(log_file),
        error_code=error_code,
        error_message=error_message,
        log_tail=log_tail,
        cancelled_reason=cancelled_reason,
    )


def from_ctx(ctx: RunContext, status: Literal["completed", "failed", "cancelled"], **kw: Any) -> ToolResult:
    """Build a ``ToolResult`` from ``ctx``, attaching accumulated warnings."""
    kw.setdefault("exit_code", None)
    kw.setdefault("output_files", ())
    kw.setdefault("metadata", {})
    kw.setdefault("log_tail", _tail_text(ctx.log_tail))
    kw["warnings"] = tuple(kw.get("warnings", ())) + tuple(ctx.display_warnings)
    return _build_result(
        spec=ctx.cfg.spec,
        output_root=ctx.cfg.output_root,
        runtime_params=ctx.runtime_params,
        started_at=ctx.started_at,
        started_monotonic=ctx.started_monotonic,
        log_file=ctx.log_file,
        status=status,
        **kw,
    )


async def cancelled(
    ctx: RunContext,
    *,
    stopped: bool = False,
    during_staging: bool = False,
    reason: str | None = None,
) -> ToolResult:
    """Emit terminal cancel/interrupted progress and build the corresponding ``ToolResult``."""
    spec = ctx.cfg.spec
    elapsed = round(time.monotonic() - ctx.started_monotonic, 3)
    if during_staging:
        await _emit_progress(
            ctx.cfg.on_progress,
            ToolProgress(
                tool=spec.name,
                status="failed",
                message=f"{spec.name} cancelled",
                timestamp=_utcnow(),
                elapsed_seconds=elapsed,
                last_log_line=None,
            ),
        )
        return _build_result(
            spec=spec,
            output_root=ctx.cfg.output_root,
            runtime_params=ctx.runtime_params,
            started_at=ctx.started_at,
            started_monotonic=ctx.started_monotonic,
            log_file=ctx.log_file,
            status="cancelled",
            exit_code=None,
            output_files=(),
            metadata={},
            error_code="CANCELLED",
            error_message=f"{spec.name} cancelled",
            cancelled_reason=reason or "run cancelled",
        )
    # stopped: the backend's stop, not the user's cancel; the run can be resumed.
    word = "interrupted: the backend stopped" if stopped else "cancelled"
    base = ctx.last_progress
    assert base is not None
    last_line = list(ctx.log_tail)[-1] if ctx.log_tail else base.last_log_line
    await _emit_progress(
        ctx.cfg.on_progress,
        replace(
            base,
            status="failed",
            message=f"{spec.name} {word}",
            timestamp=_utcnow(),
            elapsed_seconds=elapsed,
            last_log_line=last_line,
        ),
    )
    if stopped:
        return from_ctx(ctx, "failed", error_code="INTERRUPTED", error_message=f"{spec.name} {word}")
    return from_ctx(
        ctx, "cancelled", error_code="CANCELLED",
        error_message=f"{spec.name} cancelled", cancelled_reason="run cancelled",
    )


def wall(ctx: RunContext, now: float, limit_seconds: int) -> ToolResult:
    """Build a wall-clock timeout failure result."""
    elapsed = round(now - ctx.started_monotonic, 3)
    return from_ctx(
        ctx,
        "failed",
        metadata={"limit_dimension": "WALL", "elapsed_seconds": elapsed, "wall_limit_seconds": limit_seconds},
        error_code="RESOURCE_LIMIT_EXCEEDED",
        error_message=(
            f"{ctx.cfg.spec.name} exceeded its wall-clock limit: "
            f"{elapsed:.0f}s elapsed > {limit_seconds}s limit"
        ),
    )


def limit(ctx: RunContext, outcome: proc.Outcome, limits: Any) -> ToolResult | None:
    """The run's result when a limit ended the step, else ``None``."""
    dim = outcome.limit
    if dim is None:
        return None
    if dim == "WALL":
        return wall(ctx, time.monotonic(), limits.wall_seconds)
    gib = 1024**3
    spec = ctx.cfg.spec
    if dim == "MEM":
        rss_used = int(outcome.peak_memory_bytes or 0)
        return from_ctx(
            ctx,
            "failed",
            metadata={
                "limit_dimension": "MEM",
                "rss_used_bytes": rss_used,
                "rss_limit_bytes": limits.rss_bytes,
            },
            error_code="RESOURCE_LIMIT_EXCEEDED",
            error_message=(
                f"{spec.name} exceeded memory limit: "
                f"{rss_used / gib:.2f} GiB used > {limits.rss_bytes / gib:.2f} GiB limit"
            ),
        )
    # rlimit breaches kill the tool with a specific signal: SIGXCPU (cpu
    # time) / SIGXFSZ (file size).
    return from_ctx(
        ctx,
        "failed",
        exit_code=outcome.exit_code,
        metadata={"limit_dimension": dim},
        error_code="RESOURCE_LIMIT_EXCEEDED",
        error_message=f"{spec.name} terminated: exceeded {dim} resource limit",
    )


def stall(ctx: RunContext, idle: float) -> ToolResult:
    """Build a stall-watchdog failure result."""
    spec = ctx.cfg.spec
    return from_ctx(
        ctx,
        "failed",
        metadata={
            "limit_dimension": "STALL",
            "idle_seconds": idle,
            "stall_limit_seconds": ctx.limits.stall_seconds,
            "elapsed_seconds": round(time.monotonic() - ctx.started_monotonic, 3),
        },
        error_code="RESOURCE_LIMIT_EXCEEDED",
        error_message=(
            f"{spec.name} made no progress for {idle:.0f}s "
            f"(no output written, nothing logged); the limit is "
            f"{ctx.limits.stall_seconds}s"
        ),
    )


def staging_error(ctx: RunContext, exc: BaseException) -> ToolResult:
    """Build an input-staging failure result without opening the run log."""
    if isinstance(exc, StagedNameClash):
        code = "INPUT_NAME_CLASH"
    elif isinstance(exc, staging.StagingNoSpace):
        code = exc.code
    else:
        code = "STAGING_FAILED"
    return _build_result(
        spec=ctx.cfg.spec,
        output_root=ctx.cfg.output_root,
        runtime_params=ctx.runtime_params,
        started_at=ctx.started_at,
        started_monotonic=ctx.started_monotonic,
        log_file=ctx.log_file,
        status="failed",
        exit_code=None,
        output_files=(),
        metadata={},
        error_code=code,
        error_message="; ".join([str(exc), *getattr(exc, "__notes__", ())]),
    )


def wrapper_error_result(ctx: RunContext, exc: InputError | ParamError, exit_code: int | None) -> ToolResult:
    """A wrapper's structured refusal as a failed run, keeping its error type and message."""
    return from_ctx(
        ctx,
        "failed",
        exit_code=exit_code,
        error_code="INPUT_ERROR" if isinstance(exc, InputError) else "PARAM_ERROR",
        error_message=str(exc),
        metadata={"wrapper_error": {"type": type(exc).__name__, "message": str(exc)}},
    )


def _wrapper_structured_error(ctx: RunContext) -> ToolResult | None:
    if not ctx.return_code or not toolsandbox.is_wrapper_pack(ctx.cfg.spec):
        return None
    from ..executors import script_support

    mapped = script_support.parse_wrapper_error(ctx.return_code, ctx.stderr_tail)
    return None if mapped is None else wrapper_error_result(ctx, mapped, ctx.return_code)


def check_step_outcome(
    ctx: RunContext, step_no: int, step: stepplan.Run, outcome: proc.Outcome,
) -> tuple[bool, ToolResult | None]:
    """Interpret a finished step outcome; return ``(stop_plan, early_result)``."""
    if outcome.detail:
        ctx.execution.setdefault("launcher", []).append(dict(outcome.detail))
    if (limited := limit(ctx, outcome, ctx.limits)) is not None:
        return True, limited
    if outcome.reason != proc.EXITED:
        raise RuntimeError(f"the launcher reported {outcome.reason}" + (f": {outcome.error}" if outcome.error else ""))
    ctx.return_code = outcome.exit_code
    if (wrapper_err := _wrapper_structured_error(ctx)) is not None:
        return True, wrapper_err
    if step.prepare and ctx.return_code != 0:
        raise RuntimeError(f"Command {list(step.argv)!r} returned non-zero exit status {ctx.return_code}.")
    if ctx.return_code == 0:
        return False, None
    if step_no != ctx.main_steps[-1]:
        ctx.interrupted = (ctx.main_steps.index(step_no) + 1, len(ctx.main_steps))
    return True, None


async def exception_result(ctx: RunContext, exc: Exception) -> ToolResult:
    """Diagnose an unexpected execution exception (including Windows SAC spawn blocks)."""
    spec = ctx.cfg.spec
    logging.getLogger(__name__).exception("%s run failed in the wrapper", spec.name)
    if sac.on_windows() and ctx.last_program and isinstance(exc, proc.SpawnFailed):
        refused = await asyncio.to_thread(sac.diagnose_spawn, exc, program=ctx.last_program)
        if refused is not None:
            return from_ctx(
                ctx, "failed", exit_code=None, error_code=sac.ERROR_CODE,
                error_message=refused.message, metadata=refused.as_metadata(),
            )
    what = (
        failure_words.spawn_failure_note(exc)
        if isinstance(exc, proc.SpawnFailed)
        else "; ".join([str(exc), *getattr(exc, "__notes__", ())])
    )
    words = ""
    with suppress(Exception):
        words = await _inventory_thread(
            failure_words.tool_words, spec, ctx.cfg.output_root, list(ctx.log_tail), ctx.fresh_file,
            workspace_root=ctx.runtime_params.get("_workspace_root"),
        )
    return from_ctx(
        ctx,
        "failed",
        exit_code=ctx.handle.returncode if ctx.handle is not None else None,
        error_code=("STAGING_NO_SPACE" if isinstance(exc, staging.StagingNoSpace) else "EXECUTION_ERROR"),
        error_message=failure_words.append_words(f"{spec.name} failed: {what}", words),
    )
