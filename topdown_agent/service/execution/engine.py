"""Orchestrator driving a single tool run through staging, build, launch, and verdict."""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import is_link_or_junction, str_within
from topdown_agent.runtime import task_lifecycle
from topdown_agent.runtime.models import InputSpec

from .. import beneath_io, hookkit, sandbox, stepplan, toolsandbox, toolsandbox_host, toolsandbox_mounts
from ..models import InputError, ParamError, ToolResult, ToolServiceConfig
from ..specs import ToolSpec
from . import build, judge, launch, monitor, post, results, stage
from .context import RunConfig, RunContext, _emit_progress, _inventory_thread

_HostLinkMap = dict[str, tuple[str, str]]


@dataclass(frozen=True)
class _SanitizeOpts:
    out_state: dict[str, bool] | None = None
    allow_prior_run: bool = False
    allowed_inputs: frozenset[str] = frozenset()
    missing_inputs: frozenset[str] = frozenset()
    pre_run: bool = False


@dataclass(frozen=True)
class _SanitizeSpec:
    out_real: str
    policy: toolsandbox_mounts.HostPathPolicy
    allowed: _HostLinkMap
    ledger: dict[str, str]
    forbidden: frozenset[str]
    forged_rels: frozenset[str] = frozenset()
    allowed_inputs: frozenset[str] = frozenset()
    missing_inputs: frozenset[str] = frozenset()
    pre_run: bool = False
    forged: bool = False


def _record_host_links(
    ctx: RunContext, paths: Iterable[str | Path], recorded: _HostLinkMap, *,
    prune_missing: bool = False, allow_carryover: bool = False,
) -> None:
    out_real = os.path.realpath(str(ctx.cfg.output_root))
    ws_root = ctx.runtime_params.get("_workspace_root")
    run_id = str(ctx.runtime_params.get("run_id") or "")
    to_record: list[str] = []
    for raw in paths:
        entry = str(raw)
        if not is_link_or_junction(entry):
            continue
        p_norm = os.path.join(os.path.realpath(os.path.dirname(entry)), os.path.basename(entry))
        if not str_within(out_real, p_norm):
            continue
        try:
            rel = os.path.relpath(p_norm, out_real).replace(os.sep, "/")
            recorded[rel] = (os.readlink(entry), os.path.realpath(entry))
            to_record.append(entry)
        except OSError:
            continue
    if (to_record or prune_missing) and not os.path.islink(out_real):
        toolsandbox_host.record_host_symlinks(
            out_real, to_record, workspace_root=ws_root, prune_missing=prune_missing,
            run_id=run_id, allow_prior_run_carryover=allow_carryover,
        )


def _matches_recorded_link(
    rel: str, actual_link: str, entry: str, resolved: str, ctx_spec: _SanitizeSpec,
) -> bool | None:
    if rel in ctx_spec.ledger and actual_link == ctx_spec.ledger[rel]:
        return toolsandbox_host.is_allowed_ledger_target(
            resolved, out_real=ctx_spec.out_real, policy=ctx_spec.policy, allowed_inputs=ctx_spec.allowed_inputs,
        )
    if rel in ctx_spec.allowed:
        with suppress(OSError):
            if (actual_link, os.path.realpath(entry)) == ctx_spec.allowed[rel]:
                return toolsandbox_host.is_allowed_ledger_target(
                    resolved, out_real=ctx_spec.out_real, policy=ctx_spec.policy,
                    allowed_inputs=ctx_spec.allowed_inputs,
                )
    return None


def _is_harmless_missing_staged(rel: str, parent_fd: int, name: str, ctx_spec: _SanitizeSpec) -> bool:
    if not ctx_spec.missing_inputs or rel in ctx_spec.forbidden or rel in ctx_spec.forged_rels:
        return False
    expected = (ctx_spec.ledger[rel] if rel in ctx_spec.ledger
                else (ctx_spec.allowed[rel][0] if rel in ctx_spec.allowed else None))
    if expected is None:
        return False
    try:
        actual_link = beneath_io.readlink_entry(parent_fd, name)
    except (OSError, beneath_io.BeneathPathError):
        return False
    if actual_link != expected:
        return False
    target_real = os.path.realpath(os.path.join(os.path.dirname(os.path.join(ctx_spec.out_real, rel)), actual_link))
    if target_real not in ctx_spec.missing_inputs or os.path.lexists(target_real):
        return False
    return toolsandbox_host.is_allowed_ledger_target(
        target_real, out_real=ctx_spec.out_real, policy=ctx_spec.policy, allowed_inputs=ctx_spec.allowed_inputs,
    )


def _keep_output_link(parent_fd: int, name: str, rel: str, ctx_spec: _SanitizeSpec) -> bool:
    if ".run" in Path(rel).parts or rel in ctx_spec.forbidden or rel in ctx_spec.forged_rels:
        return False
    try:
        actual_link = beneath_io.readlink_entry(parent_fd, name)
    except (OSError, beneath_io.BeneathPathError):
        return False
    entry = os.path.join(ctx_spec.out_real, rel)
    resolved = _resolved_existing_target(parent_fd, name, entry)
    if not resolved or str_within(os.path.join(ctx_spec.out_real, ".run"), resolved):
        return False
    if (rec := _matches_recorded_link(rel, actual_link, entry, resolved, ctx_spec)) is not None:
        return rec
    if str_within(ctx_spec.out_real, resolved):
        return True
    if not ctx_spec.policy.isolate_sessions:
        try:
            toolsandbox_mounts.validate_host_output_read(entry, output_root=ctx_spec.out_real, policy=ctx_spec.policy)
            return True
        except toolsandbox_mounts.ProgramLocationRefused:
            return False
    return False


def _resolved_existing_target(parent_fd: int, name: str, entry: str) -> str:
    try:
        beneath_io.stat_entry(parent_fd, name, follow=True)
        return os.path.realpath(entry)
    except (OSError, beneath_io.BeneathPathError):
        return ""


def _unlink_child_symlink(parent_fd: int, name: str) -> None:
    with suppress(OSError):
        beneath_io.drop_child(parent_fd, name, repair_dir_perm=True)


def _is_pre_run_allowed_stale(parent_fd: int, name: str, rel: str, ctx_spec: _SanitizeSpec) -> bool:
    if not ctx_spec.pre_run or ctx_spec.forged or rel in ctx_spec.forbidden or rel in ctx_spec.forged_rels:
        return False
    resolved = _resolved_existing_target(parent_fd, name, os.path.join(ctx_spec.out_real, rel))
    if not resolved or str_within(os.path.join(ctx_spec.out_real, ".run"), resolved):
        return False
    return toolsandbox_host.is_allowed_ledger_target(
        resolved, out_real=ctx_spec.out_real, policy=ctx_spec.policy, allowed_inputs=ctx_spec.allowed_inputs,
    )


def _sanitize_dir_entries(dfd: int, rel_dir: str, entries: list[os.DirEntry[str]], ctx_spec: _SanitizeSpec) -> int:
    removed = 0
    for entry in entries:
        rel = entry.name if rel_dir == "." else f"{rel_dir}/{entry.name}"
        full = os.path.join(ctx_spec.out_real, rel)
        if not (entry.is_symlink() or is_link_or_junction(full)):
            continue
        if rel_dir == "." and entry.name == ".run":
            _unlink_child_symlink(dfd, ".run")
            removed += 1
            continue
        if not _keep_output_link(dfd, entry.name, rel, ctx_spec):
            harmless = (_is_harmless_missing_staged(rel, dfd, entry.name, ctx_spec)
                        or _is_pre_run_allowed_stale(dfd, entry.name, rel, ctx_spec))
            _unlink_child_symlink(dfd, entry.name)
            if not harmless:
                removed += 1
    return removed


def _sanitize_output_tree(
    output_root: Path, *, workspace_root: str | Path | None,
    allowed_links: _HostLinkMap, forbidden_symlinks: frozenset[str],
    run_id: str = "", opts: _SanitizeOpts | None = None,
) -> tuple[int, bool]:
    if is_link_or_junction(str(output_root)):
        return 1, True
    out_real = os.path.realpath(str(output_root))
    if not os.path.isdir(out_real):
        return 0, False
    cfg = opts or _SanitizeOpts()
    policy = toolsandbox_mounts.build_host_policy(workspace_root, output_root=out_real)
    forged_rels: frozenset[str] = frozenset()
    forged = False
    with beneath_io.anchor_scope(workspace_root):
        try:
            ledger, forged, forged_rels = toolsandbox_host.inspect_host_symlink_ledger(
                out_real, run_id=run_id, workspace_root=workspace_root, allow_prior_run=cfg.allow_prior_run,
            )
        except (toolsandbox_mounts.ProgramLocationRefused, OSError):
            ledger, forged = {}, True
        if cfg.out_state is not None:
            cfg.out_state["forged"] = forged
        ctx_spec = _SanitizeSpec(
            out_real, policy, allowed_links, ledger, forbidden_symlinks, forged_rels,
            cfg.allowed_inputs, cfg.missing_inputs, pre_run=cfg.pre_run, forged=forged,
        )
        removed = 0
        unreadable = False

        def _mark_unreadable(_rel: str, _exc: OSError) -> None:
            nonlocal unreadable
            unreadable = True

        try:
            for dfd, rel_dir, entries in beneath_io.walk_fd(
                out_real, repair_dir_perms=True, on_unreadable=_mark_unreadable,
            ):
                removed += _sanitize_dir_entries(dfd, rel_dir, entries, ctx_spec)
        except (beneath_io.BeneathPathError, OSError):
            return removed, True
        return removed, unreadable


def _sanitize_output_symlinks(
    output_root: Path, *, workspace_root: str | Path | None,
    allowed_links: _HostLinkMap, forbidden_symlinks: frozenset[str],
    run_id: str = "",
) -> int:
    removed, _ = _sanitize_output_tree(
        output_root, workspace_root=workspace_root, allowed_links=allowed_links,
        forbidden_symlinks=forbidden_symlinks, run_id=run_id, opts=_SanitizeOpts(allow_prior_run=(not run_id)),
    )
    return removed


async def _sanitize_ctx_outputs(
    ctx: RunContext, host_links: _HostLinkMap, *, pre_run: bool = False,
) -> ToolResult | None:
    ws_root = ctx.runtime_params.get("_workspace_root")
    state: dict[str, bool] = {}
    opts = _SanitizeOpts(
        out_state=state,
        allowed_inputs=frozenset(os.path.realpath(s.path) for s in ctx.cfg.input_specs),
        missing_inputs=frozenset(os.path.realpath(s.path) for s in ctx.cfg.input_specs if not os.path.lexists(s.path)),
        pre_run=pre_run,
    )
    removed, unreadable = await _inventory_thread(
        _sanitize_output_tree,
        ctx.cfg.output_root,
        workspace_root=ws_root,
        allowed_links=host_links,
        forbidden_symlinks=frozenset({ctx.log_file.name}),
        run_id=str(ctx.runtime_params.get("run_id") or ""),
        opts=opts,
    )
    if unreadable:
        msg = "output directory refused: unreadable subdirectory or symlink"
        ctx.execution["output_unreadable"] = True
        ctx.execution["output_symlink_refused"] = msg
        return results.from_ctx(ctx, "failed", error_code="TOOL_LOCATION_REFUSED", error_message=msg, output_files=())
    if state.get("forged"):
        msg = "output refused: forged platform symlink ledger"
        ctx.execution["output_symlink_refused"] = msg
        return results.from_ctx(ctx, "failed", error_code="TOOL_LOCATION_REFUSED", error_message=msg, output_files=())
    if removed:
        ctx.execution["output_symlink_refused"] = "output refused: symlink escapes allowed scope"
    return None


def _apply_symlink_refusal(ctx: RunContext, res: ToolResult) -> ToolResult:
    msg = ctx.execution.get("output_symlink_refused")
    if not msg or res.status == "cancelled":
        return res
    if res.status == "completed":
        return replace(res, status="failed", error_code="TOOL_LOCATION_REFUSED", error_message=msg, output_files=())
    err = f"{msg} | {res.error_message}" if res.error_message else msg
    return replace(res, error_message=err, output_files=())


async def _run_single_step(
    ctx: RunContext, step_no: int, step: stepplan.Run, host_links: _HostLinkMap,
) -> tuple[bool, ToolResult | None]:
    now = time.monotonic()
    if ctx.limits.wall_seconds and now - ctx.started_monotonic >= ctx.limits.wall_seconds:
        return True, results.wall(ctx, now, ctx.limits.wall_seconds)
    remaining = ctx.limits.wall_seconds - (now - ctx.started_monotonic) if ctx.limits.wall_seconds else None
    step_limits = replace(ctx.limits, wall_seconds=remaining, rss_bytes=ctx.limits.rss_bytes)
    prep = await launch.prepare_step(ctx, step)
    if prep.error is not None:
        return True, prep.error
    prep.argv, heap_err = await build.acquire_step_heap(ctx, step_no, step, prep.argv)
    if heap_err is not None:
        return True, heap_err
    await launch.start_step(ctx, step_no, step, step_limits, prep)
    early = await monitor.pump(ctx, step, step_limits)
    if early is not None:
        await launch._stop(ctx.handle, ctx.reader, ctx.cfg.config.kill_grace_seconds)
        san_err = await _sanitize_ctx_outputs(ctx, host_links)
        if san_err is not None:
            build.release_heaps(ctx)
            ctx.close_step()
            return True, san_err
        return True, (await results.cancelled(ctx) if early[0] == "cancel" else results.stall(ctx, early[1]))
    outcome = await ctx.handle.wait()
    san_err = await _sanitize_ctx_outputs(ctx, host_links)
    build.release_heaps(ctx)
    ctx.close_step()
    if san_err is not None:
        return True, san_err
    return results.check_step_outcome(ctx, step_no, step, outcome)


def _check_output_targets(
    output_root: Path, log_name: str, workspace_root: str | Path | None, pack_root: str | Path | None,
) -> None:
    toolsandbox_mounts.validate_host_output_dir(output_root, workspace_root=workspace_root, pack_root=pack_root)
    log_path = output_root / log_name
    if os.path.lexists(log_path):
        toolsandbox_mounts.validate_host_output_write(
            log_path, output_root=output_root, workspace_root=workspace_root, pack_root=pack_root,
        )
    toolsandbox_mounts.check_host_dir_nofollow(
        output_root / ".run", output_root=output_root, workspace_root=workspace_root,
        pack_root=pack_root, check_entries=True,
    )


async def _refuse_invalid_output(
    spec: ToolSpec,
    output_root: Path,
    params: dict[str, Any],
    extra_ro: tuple[str, ...] = (),
    *,
    execution: dict[str, Any] | None = None,
) -> ToolResult | None:
    pack_root = extra_ro[0] if spec.origin in ("workspace", "user") and extra_ro else None
    try:
        await _inventory_thread(
            _check_output_targets,
            output_root,
            f"{spec.name}_stdout.log",
            params.get("_workspace_root"),
            pack_root,
        )
    except (toolsandbox_mounts.ProgramLocationRefused, sandbox.SandboxConfigError) as exc:
        code = "SANDBOX_CONFIG_ERROR" if isinstance(exc, sandbox.SandboxConfigError) else "TOOL_LOCATION_REFUSED"
        meta = {"execution": {**execution, "params_effective": {}}} if execution is not None else {}
        return results._build_result(
            spec=spec,
            output_root=output_root,
            runtime_params=params,
            started_at=datetime.now(UTC).isoformat(),
            started_monotonic=time.monotonic(),
            log_file=output_root / f"{spec.name}_stdout.log",
            status="failed",
            exit_code=None,
            output_files=(),
            metadata=meta,
            error_code=code,
            error_message=str(exc),
        )
    return None


def _run_local_step(ctx: RunContext, step: stepplan.Step, host_links: _HostLinkMap) -> None:
    ws_root = ctx.runtime_params.get("_workspace_root")
    with beneath_io.anchor_scope(ws_root):
        if isinstance(step, stepplan.Link):
            policy = toolsandbox_mounts.build_host_policy(ws_root, output_root=ctx.cfg.output_root)
            toolsandbox_mounts.validate_host_read_path(step.src, policy, output_root=ctx.cfg.output_root)
            if os.path.lexists(step.dst):
                toolsandbox_mounts.validate_host_read_path(step.dst, policy, output_root=ctx.cfg.output_root)
            else:
                toolsandbox_mounts.validate_host_output_write(
                    step.dst, output_root=ctx.cfg.output_root, workspace_root=ws_root,
                )
        stepplan.do_local(step, workspace_root=ws_root, output_root=ctx.cfg.output_root)
        if isinstance(step, stepplan.Link) and is_link_or_junction(step.dst):
            _record_host_links(ctx, (step.dst,), host_links)


async def _run_steps(ctx: RunContext, host_links: _HostLinkMap) -> ToolResult | None:
    for step_no, step in enumerate(ctx.plan.steps):
        if ctx.cfg.cancel_requested is not None and ctx.cfg.cancel_requested.is_set():
            return await results.cancelled(ctx)
        if not isinstance(step, stepplan.Run):
            try:
                await asyncio.to_thread(_run_local_step, ctx, step, host_links)
            except toolsandbox_mounts.ProgramLocationRefused as exc:
                return results.from_ctx(ctx, "failed", error_code="TOOL_LOCATION_REFUSED", error_message=str(exc))
            continue
        stop_plan, step_res = await _run_single_step(ctx, step_no, step, host_links)
        if step_res is not None:
            return step_res
        if stop_plan:
            break
    return None


def _find_build_links(out_real: str, log_name: str, policy: Any) -> list[str]:
    found: list[str] = []
    for _dfd, rel_dir, entries in beneath_io.walk_fd(out_real, skip_names=frozenset({".run"})):
        for entry in entries:
            if entry.name in (".run", log_name):
                continue
            rel = entry.name if rel_dir == "." else f"{rel_dir}/{entry.name}"
            full = os.path.join(out_real, rel)
            if entry.is_symlink() or is_link_or_junction(full):
                toolsandbox_mounts.validate_host_read_path(full, policy, output_root=out_real)
                found.append(full)
    return found


def _snapshot_builtin_build_links(ctx: RunContext, host_links: _HostLinkMap) -> None:
    if ctx.cfg.spec.origin != "builtin":
        return
    out_real = os.path.realpath(str(ctx.cfg.output_root))
    if not os.path.isdir(out_real):
        return
    ws_root = ctx.runtime_params.get("_workspace_root")
    policy = toolsandbox_mounts.build_host_policy(ws_root, output_root=out_real)
    found = beneath_io.call_with_anchor(ws_root, _find_build_links, out_real, ctx.log_file.name, policy)
    _record_host_links(ctx, found, host_links)


async def _wrapper_validate(ctx: RunContext) -> ToolResult | None:
    """Run a wrapper's ``run.validate`` script: after approval, before the first step,
    never in the preview (which starts no process). Other failures propagate."""
    if not toolsandbox.is_wrapper_pack(ctx.cfg.spec):
        return None
    from ..executors import script as wrapper_exec

    inputs = tuple(Path(s.path) for s in ctx.cfg.input_specs)
    try:
        await asyncio.to_thread(wrapper_exec.validate_wrapper_inputs, ctx.cfg.spec, inputs, ctx.runtime_params)
    except (InputError, ParamError) as exc:
        return results.wrapper_error_result(ctx, exc, None)
    return None


async def _execute_lifecycle(ctx: RunContext, host_links: _HostLinkMap) -> ToolResult:
    if (pre_err := await _sanitize_ctx_outputs(ctx, host_links, pre_run=True)) is not None:
        return pre_err
    with hookkit.workspace_scope(ctx.runtime_params.get("_workspace_root")):
        try:
            if (planned := await build.build_plan(ctx)) is not None:
                return planned
        except (toolsandbox_mounts.ProgramLocationRefused, beneath_io.BeneathPathError) as exc:
            return results.from_ctx(
                ctx, "failed", error_code="TOOL_LOCATION_REFUSED", error_message=str(exc), output_files=(),
            )
    try:
        await _inventory_thread(_snapshot_builtin_build_links, ctx, host_links)
    except (toolsandbox_mounts.ProgramLocationRefused, beneath_io.BeneathPathError) as exc:
        return results.from_ctx(ctx, "failed", error_code="TOOL_LOCATION_REFUSED", error_message=str(exc))
    await launch.configure_runtime(ctx)
    if (gated := await launch.wait_receipt_gate(ctx)) is not None:
        return gated
    if (refused := await _wrapper_validate(ctx)) is not None:
        return refused
    if (step_err := await _run_steps(ctx, host_links)) is not None:
        return step_err
    if (post_err := await _sanitize_ctx_outputs(ctx, host_links)) is not None:
        return post_err
    with toolsandbox_host.host_read_scope(
        output_root=ctx.cfg.output_root, workspace_root=ctx.runtime_params.get("_workspace_root"),
    ):
        verdict = await judge.judge_and_verify(ctx)
        if verdict.result is not None:
            return verdict.result
        return await post.finalize_completed(ctx, verdict)


def _open_log_handle(ctx: RunContext, extra_ro: tuple[str, ...]) -> Any:
    spec = ctx.cfg.spec
    pack_root = extra_ro[0] if spec.origin in ("workspace", "user") and extra_ro else None
    fd = toolsandbox_mounts.open_host_output_write(
        ctx.log_file,
        output_root=ctx.cfg.output_root,
        workspace_root=ctx.runtime_params.get("_workspace_root"),
        pack_root=pack_root,
    )
    return os.fdopen(
        fd, "w", encoding=ctx.cfg.config.log_encoding, errors=ctx.cfg.config.log_decode_errors,
    )


async def _prepare_log_fh(
    ctx: RunContext, params: dict[str, Any], execution: dict[str, Any], extra_ro: tuple[str, ...],
) -> tuple[Any | None, ToolResult | None]:
    try:
        return await asyncio.to_thread(_open_log_handle, ctx, extra_ro), None
    except (toolsandbox_mounts.ProgramLocationRefused, OSError) as exc:
        await stage.cleanup_staged(ctx)
        return None, results._build_result(
            spec=ctx.cfg.spec, output_root=ctx.cfg.output_root, runtime_params=params,
            started_at=ctx.started_at, started_monotonic=ctx.started_monotonic,
            log_file=ctx.log_file, status="failed", exit_code=None, output_files=(),
            metadata={"execution": {**execution, "params_effective": {}}},
            error_code="TOOL_LOCATION_REFUSED", error_message=str(exc),
        )


async def _prepare_host_links(ctx: RunContext, host_links: _HostLinkMap) -> ToolResult | None:
    try:
        await _inventory_thread(
            _record_host_links, ctx, ctx.staged_inputs or (), host_links,
            prune_missing=True, allow_carryover=True,
        )
    except toolsandbox_mounts.ProgramLocationRefused:
        await stage.cleanup_staged(ctx)
        if (forged_err := await _sanitize_ctx_outputs(ctx, host_links)) is not None:
            return forged_err
        raise
    return None


def _uncancel_current_task() -> None:
    current_task = asyncio.current_task()
    while current_task is not None and current_task.cancelling():
        current_task.uncancel()


async def _cancel_before_launch(
    cfg: RunConfig, ctx: RunContext | None, params: dict[str, Any], execution: dict[str, Any],
) -> ToolResult:
    _uncancel_current_task()
    if ctx is None:
        pre_ctx = RunContext.open_run(cfg, {**params, "binary_path": params.get("binary_path", "")}, execution)
        return await results.cancelled(pre_ctx, during_staging=True, stopped=task_lifecycle.shutting_down())
    try:
        with beneath_io.anchor_scope(ctx.runtime_params.get("_workspace_root")):
            await stage.cleanup_staged(ctx)
    finally:
        if ctx.log_fh is not None:
            with suppress(Exception):
                await asyncio.to_thread(ctx.log_fh.close)
    return await results.cancelled(ctx, during_staging=True, stopped=task_lifecycle.shutting_down())


async def _prepare_step_context(
    cfg: RunConfig, params: dict[str, Any], execution: dict[str, Any], host_links: _HostLinkMap,
) -> tuple[RunContext | None, ToolResult | None]:
    ctx: RunContext | None = None
    ws_param = params.get("_workspace_root")
    out_abs = os.path.abspath(os.fspath(cfg.output_root))
    anchor = (ws_param if ws_param and beneath_io._best_anchor_match(out_abs, (Path(ws_param),)) is not None else None)
    try:
        with beneath_io.anchor_scope(ws_param):
            await asyncio.to_thread(beneath_io.ensure_root_dir, cfg.output_root, anchor=anchor)
            ctx = RunContext.open_run(cfg, params, execution)
            if (staged_err := await stage.prepare_step_inputs(ctx)) is not None:
                return None, staged_err
            if (link_err := await _prepare_host_links(ctx, host_links)) is not None:
                return None, link_err
            log_fh, log_err = await _prepare_log_fh(ctx, params, execution, cfg.extra_ro)
            if log_err is not None:
                return None, log_err
            started = ctx.mark_started(launch._tool_env(cfg.config, cfg.spec), log_fh)
            await _emit_progress(cfg.on_progress, started)
            return ctx, None
    except asyncio.CancelledError:
        return None, await _cancel_before_launch(cfg, ctx, params, execution)


async def run_step(
    spec: ToolSpec,
    input_specs: tuple[InputSpec, ...],
    output_dir: str | Path,
    params: dict[str, Any],
    config: ToolServiceConfig,
    execution: dict[str, Any],
    **kw: Any,
) -> ToolResult:
    """Execute one tool run from staging through judging, preserving cleanup invariants."""
    output_root = Path(output_dir)
    extra_ro = tuple(kw.get("extra_ro", ()))
    try:
        if (out_err := await _refuse_invalid_output(
                spec, output_root, params, extra_ro, execution=execution)) is not None:
            return out_err
    except asyncio.CancelledError:
        pre_cfg = RunConfig(
            spec=spec, input_specs=input_specs, output_root=output_root,
            config=config, on_progress=kw.get("on_progress"),
        )
        return await _cancel_before_launch(pre_cfg, None, params, execution)
    cfg = RunConfig.from_kwargs(spec, input_specs, output_root, config, kw)
    host_links: _HostLinkMap = {}
    ctx, early_err = await _prepare_step_context(cfg, params, execution, host_links)
    if early_err is not None:
        return early_err
    assert ctx is not None
    return await _run_guarded_lifecycle(ctx, config, host_links)


async def _run_guarded_lifecycle(ctx: RunContext, config: ToolServiceConfig, host_links: _HostLinkMap) -> ToolResult:
    with beneath_io.anchor_scope(ctx.runtime_params.get("_workspace_root")):
        try:
            return _apply_symlink_refusal(ctx, await _execute_lifecycle(ctx, host_links))
        except asyncio.CancelledError:
            _uncancel_current_task()
            if ctx.handle is not None:
                await launch._stop(ctx.handle, ctx.reader, config.kill_grace_seconds)
            await _sanitize_ctx_outputs(ctx, host_links)
            return _apply_symlink_refusal(
                ctx, await results.cancelled(ctx, stopped=task_lifecycle.shutting_down()),
            )
        except Exception as exc:  # noqa: BLE001 — outer wrapper converts any failure into a structured ToolResult
            if ctx.handle is not None and ctx.handle.returncode is None:
                await launch._stop(ctx.handle, ctx.reader, config.kill_grace_seconds)
            await _sanitize_ctx_outputs(ctx, host_links)
            return _apply_symlink_refusal(ctx, await results.exception_result(ctx, exc))
        finally:
            build.release_heaps(ctx)
            with suppress(Exception):
                ctx.pty_cleanup()
            await stage.cleanup_staged(ctx)
            with suppress(Exception):
                await asyncio.to_thread(ctx.log_fh.close)
