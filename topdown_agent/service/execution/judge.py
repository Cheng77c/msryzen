"""Output claiming, verdict judgement, SAC diagnosis, and spec verification."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.runtime import run_records

from .. import claiming, failure_words, sac, toolsandbox_mounts
from ..claiming import judge, known_runtime_failure
from ..models import ToolResult
from ..specs import ToolSpec
from . import results
from .context import RunContext, _inventory_thread

_ORIG_WRITE_OUTPUTS_RECORD = run_records.write_outputs_record


@dataclass(slots=True)
class VerdictOutcome:
    """Judged outputs and warnings when ``judge_and_verify`` succeeds."""

    result: ToolResult | None = None
    output_files: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def _record_judgement(
    ctx: RunContext,
    judge_spec: ToolSpec,
    claimed: claiming.Claim,
    judged: tuple[str, ...],
) -> dict[str, Any]:
    """Write the run's outputs record and return verdict summary metadata. Sync."""
    output_root = ctx.cfg.output_root
    run = str(ctx.runtime_params.get("run_id") or "")
    _, empty = claiming.required_problems(judge_spec, judged, output_root)
    stale = [claiming.entry_record(output_root, p) for p in claimed.stale]
    record = ""
    if run:
        if run_records.write_outputs_record is not _ORIG_WRITE_OUTPUTS_RECORD:
            record = run_records.write_outputs_record(
                output_root, run,
                outputs=[claiming.entry_record(output_root, p) for p in claimed.fresh],
                stale=stale, baseline_entries=len(ctx.before), empty_required=empty,
            )
        else:
            ws_root = ctx.runtime_params.get("_workspace_root")
            rec_name = run_records.outputs_record_path(output_root, run).name
            toolsandbox_mounts.write_host_run_json(
                output_root, rec_name,
                {"schema": run_records.OUTPUTS_SCHEMA, "run_id": run,
                 "outputs": [claiming.entry_record(output_root, p) for p in claimed.fresh],
                 "stale": stale, "baseline_entries": len(ctx.before), "empty_required": empty},
                workspace_root=ws_root,
            )
            record = f"{run_records.RUN_SUBDIR}/{rec_name}"
    return {
        "fresh_outputs": len(claimed.fresh),
        "stale_outputs": [e["path"] for e in stale],
        "reused_outputs": [claiming.entry_record(output_root, p)["path"] for p in claimed.reused],
        "empty_required": empty,
        "interrupted_step": list(ctx.interrupted) if ctx.interrupted else None,
        "outputs_record": record or None,
    }


async def _failed_verdict(ctx: RunContext, verdict: Any, judgement: dict[str, Any]) -> ToolResult:
    spec = ctx.cfg.spec
    output_root = ctx.cfg.output_root
    if sac.on_windows() and ctx.last_program:
        blocked = await asyncio.to_thread(
            sac.diagnose, ctx.return_code, list(ctx.log_tail),
            program=ctx.last_program, started=ctx.started_wall,
        )
        if blocked is not None:
            return results.from_ctx(
                ctx, "failed", exit_code=ctx.return_code, error_code=sac.ERROR_CODE,
                error_message=blocked.message, metadata={**blocked.as_metadata(), "judgement": judgement},
            )
    runtime_note = known_runtime_failure(spec, results._tail_text(ctx.log_tail))
    words = await _inventory_thread(
        failure_words.tool_words, spec, output_root, list(ctx.log_tail), ctx.fresh_file,
        workspace_root=ctx.runtime_params.get("_workspace_root"),
    )
    message = f"{verdict.message} | {runtime_note}" if runtime_note else verdict.message
    if ctx.output_cut:
        message += f" | output was cut after the program exited; full log: {ctx.log_file}"
    return results.from_ctx(
        ctx, "failed", exit_code=ctx.return_code, error_code=verdict.error_code,
        error_message=failure_words.append_words(message, words),
        metadata={"judgement": {**judgement, "tool_words": words}},
    )


async def _verify_outputs(
    ctx: RunContext, output_files: tuple[str, ...], judgement: dict[str, Any],
) -> ToolResult | None:
    spec = ctx.cfg.spec
    verify_run = spec.hook("verify_run")
    verify_params = spec.hook("verify_params")
    if verify_run is None and verify_params is None:
        return None
    await asyncio.to_thread(ctx.log_fh.flush)
    problems = []
    if verify_run is not None:
        problems += await _inventory_thread(verify_run, output_files, ctx.log_file)
    if verify_params is not None:
        problems += await _inventory_thread(verify_params, output_files, ctx.runtime_params)
    if not problems:
        return None
    words = await _inventory_thread(
        failure_words.tool_words, spec, ctx.cfg.output_root, list(ctx.log_tail), ctx.fresh_file,
        workspace_root=ctx.runtime_params.get("_workspace_root"),
    )
    return results.from_ctx(
        ctx, "failed", exit_code=ctx.return_code, error_code="OUTPUT_VALIDATION_FAILED",
        error_message=failure_words.append_words(f"{spec.name} failed: " + "; ".join(problems), words),
        metadata={"judgement": {**judgement, "tool_words": words}},
    )


async def judge_and_verify(ctx: RunContext) -> VerdictOutcome:
    """Claim outputs, judge exit status and required files, and run verify hooks."""
    spec = ctx.cfg.spec
    output_root = ctx.cfg.output_root
    claimed = await _inventory_thread(
        claiming.claim, spec, output_root, ctx.before,
        frozenset(Path(s.path).stem for s in ctx.cfg.input_specs) or None,
    )
    output_files = claimed.fresh
    judge_spec = claiming.with_alt(spec, ctx.alt)
    judge_files = await _inventory_thread(
        claiming.drop_unchanged, output_files, output_root, ctx.alt, ctx.alt_before,
    )
    verdict = judge(
        judge_spec, ctx.return_code, judge_files, output_root,
        stale=claimed.stale, interrupted=ctx.interrupted,
        signal_as_exit_code=bool(ctx.want_sandbox or spec.java_launched),
    )
    judgement = await asyncio.to_thread(_record_judgement, ctx, judge_spec, claimed, judge_files)
    if verdict.status != "completed":
        return VerdictOutcome(result=await _failed_verdict(ctx, verdict, judgement))
    verify_err = await _verify_outputs(ctx, output_files, judgement)
    if verify_err is not None:
        return VerdictOutcome(result=verify_err)
    ctx.claimed_outputs = {Path(p) for p in output_files}
    reused_warnings = tuple(
        f"{spec.name} reused the already existing "
        f"{claiming.entry_record(output_root, p)['path']} (the tool does not "
        "regenerate it); it is not new in this run"
        for p in claimed.reused
    )
    return VerdictOutcome(
        output_files=output_files,
        warnings=verdict.warnings + reused_warnings,
        metadata={"judgement": judgement},
    )
