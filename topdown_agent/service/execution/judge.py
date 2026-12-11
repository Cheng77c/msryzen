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
from ..result_checks import l4
from ..result_checks.models import CheckStatus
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
    stale: tuple[str, ...] = ()
    judge_files: tuple[str, ...] = ()
    l4_outcome: Any = None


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


def _fail_run_problem(res: Any) -> str | None:
    if not res.fail_run or res.status is CheckStatus.PASSED:
        return None
    detail = res.reason or res.status.value
    if res.status is CheckStatus.FAILED:
        return res.reason or f"L4 check {res.name} failed"
    if res.status is CheckStatus.ERROR:
        return f"L4 check {res.name} errored: {detail}"
    if res.status is CheckStatus.SKIPPED:
        return f"L4 check {res.name} could not verify (skipped): {detail}"
    return f"L4 check {res.name} did not pass ({res.status.value}): {detail}"


async def _run_l4_in_judge(ctx: RunContext, output_files: tuple[str, ...]) -> tuple[Any, list[str]]:
    spec = ctx.cfg.spec
    if not l4.has_l4_checks(spec):
        return None, []
    ws_raw = ctx.runtime_params.get("_workspace_root")
    eff_params = {
        k: v for k, v in ctx.runtime_params.items()
        if k not in {"binary_path", "run_id"} and not k.startswith("_")
    }
    outcome = await asyncio.to_thread(
        l4.run_l4_checks,
        l4.L4Input(
            spec=spec,
            output_root=ctx.cfg.output_root,
            output_files=output_files,
            log_file=ctx.log_file,
            params=eff_params,
            workspace_root=Path(ws_raw) if ws_raw else None,
        ),
    )
    l4.publish_l4_outcome(outcome)
    problems = [msg for res in outcome.results if (msg := _fail_run_problem(res)) is not None]
    return outcome, problems


async def _verify_outputs(
    ctx: RunContext, output_files: tuple[str, ...], judgement: dict[str, Any],
) -> tuple[ToolResult | None, Any]:
    spec = ctx.cfg.spec
    if not l4.has_l4_checks(spec):
        return None, None
    if ctx.log_fh is not None:
        await asyncio.to_thread(ctx.log_fh.flush)
    l4_outcome, problems = await _run_l4_in_judge(ctx, output_files)
    if not problems:
        return None, l4_outcome
    words = await _inventory_thread(
        failure_words.tool_words, spec, ctx.cfg.output_root, list(ctx.log_tail), ctx.fresh_file,
        workspace_root=ctx.runtime_params.get("_workspace_root"),
    )
    err = results.from_ctx(
        ctx, "failed", exit_code=ctx.return_code, error_code="OUTPUT_VALIDATION_FAILED",
        error_message=failure_words.append_words(f"{spec.name} failed: " + "; ".join(problems), words),
        metadata={"judgement": {**judgement, "tool_words": words}},
    )
    return err, l4_outcome


async def judge_and_verify(ctx: RunContext) -> VerdictOutcome:
    """Claim outputs, judge exit status and required files, and run L4 verification."""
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
    verify_err, l4_outcome = await _verify_outputs(ctx, output_files, judgement)
    if verify_err is not None:
        return VerdictOutcome(result=verify_err, l4_outcome=l4_outcome)
    if l4_outcome is not None and l4_outcome.facts:
        try:
            updated = l4.apply_l4_effective_params(spec, ctx.runtime_params, l4_outcome.facts)
        except l4.L4EffectiveParamConflictError as exc:
            err = results.from_ctx(
                ctx, "failed", exit_code=ctx.return_code, error_code="OUTPUT_VALIDATION_FAILED",
                error_message=f"{spec.name} failed: {exc}", metadata={"judgement": judgement},
            )
            return VerdictOutcome(result=err, l4_outcome=l4_outcome)
        if updated:
            ctx.runtime_params.update(updated)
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
        stale=claimed.stale,
        judge_files=judge_files,
        l4_outcome=l4_outcome,
    )
