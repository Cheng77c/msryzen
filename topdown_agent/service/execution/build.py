"""Command-plan building, pre-run snapshots, and JVM heap leasing."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.runtime import resource_gate

from .. import beneath_io, claiming, jvm_heap, seccomp, stepplan
from .. import limits as jvm_memory
from ..models import ToolResult
from ..modification_contract import modification_configuration
from ..packs import param_rules
from . import results
from .context import RunContext, _inventory_thread

_HEAP_LOG = logging.getLogger(__name__)


def _spec_keep_null(spec: Any) -> frozenset[str]:
    pack = getattr(spec, "pack", None)
    meta = getattr(pack, "meta", None) if pack is not None else None
    run = meta.get("run") if isinstance(meta, Mapping) else None
    steps_sec = run.get("steps") if isinstance(run, Mapping) else None
    raw = steps_sec.get("keep_null") if isinstance(steps_sec, Mapping) else None
    return frozenset(p for p in raw if isinstance(p, str)) if isinstance(raw, list) else frozenset()


def _staged_source_map(ctx: RunContext) -> dict[Path, Path]:
    staged = ctx.staged_inputs
    if not staged:
        return {}
    staged_set = set(staged)
    return {
        prep: Path(spec_in.path)
        for prep, spec_in in zip(ctx.prepared_inputs, ctx.cfg.input_specs, strict=False)
        if prep in staged_set and prep != Path(spec_in.path)
    }


def _build_command(ctx: RunContext) -> tuple[Any, Any]:
    spec = ctx.cfg.spec
    jvm_memory.take_decision()  # clear any leftover thread-local decision from an earlier build
    jvm_heap.take_heap_env()
    jvm_heap.take_deferred_heap_configs()
    inputs = tuple(ctx.prepared_inputs)
    raw_inputs = tuple(Path(s.path) for s in ctx.cfg.input_specs) or inputs
    keep_null = _spec_keep_null(spec)
    resolved = param_rules.apply_default_when(spec, ctx.runtime_params, inputs=raw_inputs)
    applied = {
        k: v
        for k, v in resolved.applied.items()
        if not (k in keep_null and k in ctx.runtime_params and ctx.runtime_params[k] is None)
    }
    if applied:
        ctx.runtime_params.update(applied)
    build_params = (
        {**ctx.runtime_params, **ctx.staged_param_overrides}
        if ctx.staged_param_overrides else ctx.runtime_params
    )
    with param_rules.staged_source_scope(_staged_source_map(ctx)), jvm_heap.defer_heap_token_substitution():
        command = spec.build_command(build_params, ctx.prepared_inputs, ctx.cfg.output_root)
    ctx.deferred_heap_configs = jvm_heap.take_deferred_heap_configs()
    ctx.execution["modifications"] = modification_configuration(
        spec, ctx.runtime_params, workspace=ctx.cfg.output_root,
    )
    plan = jvm_heap.evaluate_spec_jvm_heap(spec, ctx.runtime_params, inputs)
    if plan is not None:
        return command, plan
    return command, jvm_memory.take_decision()


async def build_plan(ctx: RunContext) -> ToolResult | None:
    """Build the command step plan and snapshot the pre-execution output directory."""
    spec = ctx.cfg.spec
    while True:
        try:
            command, jvm_decision = await _inventory_thread(_build_command, ctx)
            break
        except jvm_memory.HeapsHeld as exc:
            _HEAP_LOG.info(
                "%s waits for a running JVM job to give back memory (it may still not fit afterwards): %s",
                spec.name, exc,
            )
            if not await jvm_memory.wait_for_heap_release(exc.releases, ctx.cfg.cancel_requested):
                return await results.cancelled(ctx)

    plan = stepplan.as_plan(command)
    ctx.plan = plan
    ctx.jvm_decision = jvm_decision
    if isinstance(jvm_decision, jvm_heap.JvmHeapPlan):
        ctx.jvm_steps = {
            i for i, st in enumerate(plan.steps) if isinstance(st, stepplan.Run) and not st.prepare
        }
    elif isinstance(jvm_decision, jvm_memory.HeapDecision):
        ctx.jvm_steps = {
            i for i, st in enumerate(plan.steps) if isinstance(st, stepplan.Run) and any("-Xmx" in a for a in st.argv)
        }
    else:
        ctx.jvm_steps = set()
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
            _HEAP_LOG.info(
                "%s waits for a running JVM job to give back memory (it may still not fit afterwards): %s",
                ctx.cfg.spec.name, exc,
            )
            if not await jvm_memory.wait_for_heap_release(exc.releases, ctx.cfg.cancel_requested):
                return await results.cancelled(ctx)


def substitute_heap_tokens(
    tokens: list[str],
    env_var: str,
    heap_mb: int,
    *,
    max_heap_mb: int | None = None,
) -> list[str]:
    """Replace MiB and GiB JVM heap placeholders in ``tokens`` using leased bounds."""
    return jvm_heap.substitute_heap_tokens(tokens, env_var, heap_mb, max_heap_mb=max_heap_mb)


def inject_heap_into_argv(
    argv: list[str],
    env_var: str,
    heap_mb: int,
    *,
    max_heap_mb: int | None = None,
) -> list[str]:
    """Substitute heap placeholders in ``argv`` and inject ``--setenv`` for bwrap commands."""
    valid_env = jvm_heap.validate_heap_env_var(env_var)
    valid_mb = jvm_heap.validate_heap_mb(heap_mb)
    valid_max_mb = jvm_heap.validate_heap_mb(max_heap_mb) if max_heap_mb is not None else None
    mb_value = str(valid_mb)
    gb_value = str(jvm_heap.heap_mb_to_gb(valid_mb))
    detached = seccomp.detach(argv)
    prefix_len = len(argv) - len(detached)
    if detached and detached[0] == "bwrap" and "--" in detached:
        sep = detached.index("--")
        env_flags: list[str] = []
        if valid_env != jvm_heap.DEFAULT_JVM_HEAP_GB_ENV:
            env_flags.extend(["--setenv", jvm_heap.DEFAULT_JVM_HEAP_GB_ENV, gb_value])
            env_flags.extend(["--setenv", valid_env, mb_value])
        else:
            env_flags.extend(["--setenv", valid_env, gb_value])
        if valid_max_mb is not None:
            env_flags.extend(["--setenv", jvm_heap.DEFAULT_JVM_HEAP_MAX_ENV, str(valid_max_mb)])
            env_flags.extend([
                "--setenv", jvm_heap.DEFAULT_JVM_HEAP_MAX_GB_ENV, str(jvm_heap.heap_mb_to_gb(valid_max_mb)),
            ])
        head = [*detached[:sep], *env_flags]
        tail = substitute_heap_tokens(detached[sep:], valid_env, valid_mb, max_heap_mb=valid_max_mb)
        return [*argv[:prefix_len], *head, *tail]
    return substitute_heap_tokens(list(argv), valid_env, valid_mb, max_heap_mb=valid_max_mb)


def _record_declarative_heap_lease(
    ctx: RunContext,
    step_no: int,
    step: stepplan.Run,
    argv: list[str],
    lease: resource_gate.JvmHeapLease,
) -> list[str]:
    entry: dict[str, Any] = {
        "step": step_no,
        "tool": lease.tool,
        "wanted_mb": lease.wanted_mb,
        "planned_mb": lease.planned_mb,
        "granted_mb": lease.granted_mb,
        "env": lease.env_var,
    }
    if lease.granted_max_mb is not None:
        entry["max_planned_mb"] = lease.max_planned_mb
        entry["granted_max_mb"] = lease.granted_max_mb
    if lease.clamped_to_host:
        entry["clamped_to_host"] = True
        entry["reason"] = "HOST_CAP"
    if lease.clamped_to_available:
        entry["clamped_to_available"] = True
        entry["reason"] = "AVAILABLE_MEMORY"
    ctx.execution.setdefault("heap", []).append(entry)
    _, proc_env = jvm_heap.heap_env_values(lease.env_var, lease.granted_mb, max_heap_mb=lease.granted_max_mb)
    ctx.env.update(proc_env)
    updated_argv = inject_heap_into_argv(argv, lease.env_var, lease.granted_mb, max_heap_mb=lease.granted_max_mb)
    shown_step_argv = tuple(
        substitute_heap_tokens(list(step.argv), lease.env_var, lease.granted_mb, max_heap_mb=lease.granted_max_mb),
    )
    if shown_step_argv != step.argv:
        ctx.shown_steps[step_no] = stepplan.Run(shown_step_argv, step.cwd, step.prepare)
        shown = stepplan.StepPlan(tuple(ctx.shown_steps))
        ctx.execution["argv"] = (
            list(shown_step_argv) if len(ctx.shown_steps) == 1 else [str(p) for p in shown.preview()]
        )
        if len(ctx.shown_steps) > 1:
            ctx.execution["plan"] = shown.record()
    return updated_argv


def _materialize_leased_heap_configs(ctx: RunContext, lease: resource_gate.JvmHeapLease) -> None:
    """Render each deferred heap config from its preserved template using the current step's lease."""
    for rel, template in ctx.deferred_heap_configs:
        rendered = jvm_heap.substitute_heap_tokens(
            [template], lease.env_var, lease.granted_mb, max_heap_mb=lease.granted_max_mb,
        )[0]
        beneath_io.write_text_atomic(ctx.cfg.output_root, rel, rendered, mkdir_parents="/" in rel)
    snap = claiming.snapshot_outputs(ctx.cfg.output_root)
    for rel, _ in ctx.deferred_heap_configs:
        if rel in snap:
            ctx.before[rel] = snap[rel]


async def _acquire_declarative_heap(
    ctx: RunContext, step_no: int, step: stepplan.Run, argv: list[str],
) -> tuple[list[str], ToolResult | None]:
    plan: jvm_heap.JvmHeapPlan = ctx.jvm_decision
    if plan.clamped_to_host and plan.note:
        _HEAP_LOG.info("%s JVM heap plan: %s", plan.tool, plan.note)
    try:
        lease = await resource_gate.GATE.lease_jvm_heap(plan, cancel_requested=ctx.cfg.cancel_requested)
    except jvm_memory.InsufficientMemoryError as exc:
        return argv, results.from_ctx(
            ctx, "failed", error_code="RESOURCE_LIMIT_EXCEEDED",
            metadata={"limit_dimension": "MEM", "reason": "INSUFFICIENT_FREE_MEMORY", "heap_min_mb": plan.min_mb},
            error_message=str(exc),
        )
    if lease is None:
        return argv, await results.cancelled(ctx)
    ctx.jvm_leases.append(lease)
    if ctx.deferred_heap_configs:
        await _inventory_thread(_materialize_leased_heap_configs, ctx, lease)
    return _record_declarative_heap_lease(ctx, step_no, step, argv, lease), None


async def acquire_step_heap(
    ctx: RunContext, step_no: int, step: stepplan.Run, argv: list[str],
) -> tuple[list[str], ToolResult | None]:
    """Acquire a JVM heap lease for ``step_no`` if required."""
    if step_no not in ctx.jvm_steps:
        return argv, None
    if isinstance(ctx.jvm_decision, jvm_heap.JvmHeapPlan):
        return await _acquire_declarative_heap(ctx, step_no, step, argv)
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
