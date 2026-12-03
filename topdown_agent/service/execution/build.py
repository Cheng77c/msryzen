"""Command-plan building, pre-run snapshots, and JVM heap leasing."""
from __future__ import annotations

import logging
from typing import Any

from .. import claiming, stepplan
from .. import limits as jvm_memory
from ..models import ToolResult
from ..modification_contract import modification_configuration
from . import results
from .context import RunContext, _inventory_thread


def _build_command(ctx: RunContext) -> tuple[Any, Any]:
    jvm_memory.take_decision()  # clear any leftover thread-local decision from an earlier build
    command = ctx.cfg.spec.build_command(ctx.runtime_params, ctx.prepared_inputs, ctx.cfg.output_root)
    ctx.execution["modifications"] = modification_configuration(
        ctx.cfg.spec, ctx.runtime_params, workspace=ctx.cfg.output_root,
    )
    return command, jvm_memory.take_decision()


async def build_plan(ctx: RunContext) -> ToolResult | None:
    """Build the command step plan and snapshot the pre-execution output directory."""
    spec = ctx.cfg.spec
    while True:
        try:
            command, jvm_decision = await _inventory_thread(_build_command, ctx)
            break
        except jvm_memory.HeapsHeld as exc:
            logging.getLogger(__name__).info(
                "%s waits for a running JVM job to give back memory (it may still not fit afterwards): %s",
                spec.name, exc,
            )
            if not await jvm_memory.wait_for_heap_release(exc.releases, ctx.cfg.cancel_requested):
                return await results.cancelled(ctx)

    plan = stepplan.as_plan(command)
    ctx.plan = plan
    ctx.jvm_decision = jvm_decision
    ctx.jvm_steps = (
        {i for i, st in enumerate(plan.steps) if isinstance(st, stepplan.Run) and any("-Xmx" in a for a in st.argv)}
        if isinstance(jvm_decision, jvm_memory.HeapDecision)
        else set()
    )
    # Only what the program writes after this point counts as its product (taking
    # the snapshot before the builder caused copied input tables to count as outputs).
    ctx.before = await _inventory_thread(claiming.snapshot_outputs, ctx.cfg.output_root)
    ctx.alt = claiming.alt_patterns(spec, ctx.runtime_params)
    ctx.alt_before = await _inventory_thread(claiming.digests, ctx.cfg.output_root, ctx.alt)
    ctx.snapped = True
    ctx.execution["argv"] = [str(part) for part in plan.preview()]
    if len(plan.steps) > 1:
        ctx.execution["plan"] = plan.record()
    ctx.shown_steps = list(plan.steps)
    ctx.main_steps = [i for i, st in enumerate(plan.steps) if isinstance(st, stepplan.Run) and not st.prepare]
    return None


def _record_heap_lease(ctx: RunContext, step_no: int, step: stepplan.Run, argv: list[str], heap_now: int) -> list[str]:
    dec = ctx.jvm_decision
    ctx.execution.setdefault("heap", []).append({
        "step": step_no,
        "tool": dec.tool,
        "planned_gb": dec.wanted,
        "started_gb": heap_now,
        **({"reason": "AVAILABLE_MEMORY"} if heap_now != dec.wanted else {}),
    })
    if any(h["started_gb"] != h["planned_gb"] for h in ctx.execution["heap"]):
        ctx.runtime_params["ram_gb"] = heap_now
    if heap_now == dec.heap_gb:
        return argv
    old_flag, new_flag = f"-Xmx{dec.heap_gb}G", f"-Xmx{heap_now}G"
    rewritten = [a.replace(old_flag, new_flag) for a in argv]
    ctx.shown_steps[step_no] = stepplan.Run(
        tuple(a.replace(old_flag, new_flag) for a in step.argv), step.cwd, step.prepare,
    )
    shown = stepplan.StepPlan(tuple(ctx.shown_steps))
    ctx.execution["argv"] = list(rewritten) if len(ctx.shown_steps) == 1 else [str(p) for p in shown.preview()]
    if len(ctx.shown_steps) > 1:
        ctx.execution["plan"] = shown.record()
    return rewritten


async def _lease_with_wait(ctx: RunContext, dec: Any) -> tuple[int, Any] | ToolResult:
    while True:
        try:
            return await jvm_memory.lease_heap_async(dec)
        except jvm_memory.HeapsHeld as exc:
            logging.getLogger(__name__).info(
                "%s waits for a running JVM job to give back memory (it may still not fit afterwards): %s",
                ctx.cfg.spec.name, exc,
            )
            if not await jvm_memory.wait_for_heap_release(exc.releases, ctx.cfg.cancel_requested):
                return await results.cancelled(ctx)


async def acquire_step_heap(
    ctx: RunContext, step_no: int, step: stepplan.Run, argv: list[str],
) -> tuple[list[str], ToolResult | None]:
    """Acquire a JVM heap lease for ``step_no`` if required, adjusting ``-Xmx`` flags."""
    if step_no not in ctx.jvm_steps:
        return argv, None
    dec = ctx.jvm_decision
    try:
        leased = await _lease_with_wait(ctx, dec)
    except jvm_memory.InsufficientMemoryError as exc:
        return argv, results.from_ctx(
            ctx, "failed", error_code="RESOURCE_LIMIT_EXCEEDED",
            metadata={"limit_dimension": "MEM", "reason": "INSUFFICIENT_FREE_MEMORY", "heap_min_gb": dec.min_gb},
            error_message=str(exc),
        )
    if isinstance(leased, ToolResult):
        return argv, leased
    heap_now, lease = leased
    ctx.jvm_leases.append(lease)
    return _record_heap_lease(ctx, step_no, step, argv, heap_now), None


def release_heaps(ctx: RunContext) -> None:
    """Release all JVM heap leases currently held by ``ctx``."""
    for held in ctx.jvm_leases:
        held.release()
