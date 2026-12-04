"""Async SearchHarness execution engine with multi-phase CompositeProgram support."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from topdown_agent.service import beneath_io

from ._engine_helpers import (
    _adapt_heldout_inputs,
    _allocate_phase_cycles,
    _baseline_config,
    _bind_evidence_source,
    _build_dispatcher,
    _build_harness_report,
    _merge_authorized_params,
    _outcome_to_trial,
    _report_to_json,
    _restore_pipelines,
    _RunContext,
    _safe_elapsed_s,
    _TrialExecSpec,
    _TrialMeta,
)
from .contracts import (
    Action,
    BudgetSpec,
    CascadeResult,
    EvidenceBundle,
    HarnessReport,
    PhaseSpec,
    PipelineSpec,
    SearchRequest,
    StopReason,
    TrialNode,
    TrialStatus,
    TuneParamsAction,
    VerdictKind,
    is_incomparable,
)
from .protocols import (
    ActionContext,
    CascadeJudge,
    HarnessObserver,
    PipelineOutcome,
    Policy,
    SearchProgram,
    SplitProvider,
)
from .service_executor import ActionDispatcher, CompositeProgram, IdentitySplitProvider
from .tool_adapter import DeclarativePipelineExecutor, ExecuteOptions, RegistryToolAdapter
from .world_state import WorldState

logger = logging.getLogger(__name__)

MAX_DEGRADED_STREAK = 3
CHECKPOINT_REL = "checkpoint.json"
REPORT_REL = "harness_report.json"

__all__ = ["CompositeProgram", "SearchHarness"]


class SearchHarness:
    """Async decoupled search harness coordinating phases, concurrency, budgets, and checkpoints."""

    def __init__(
        self,
        *,
        adapter: RegistryToolAdapter,
        executor: DeclarativePipelineExecutor,
        clock: Callable[[], float] = time.monotonic,
        split_provider: SplitProvider | None = None,
    ) -> None:
        self._adapter = adapter
        self._executor = executor
        self._clock = clock
        self._split_provider: SplitProvider = split_provider if split_provider is not None else IdentitySplitProvider()
        self._pipelines: dict[str, PipelineSpec] = {}

    async def run(
        self,
        request: SearchRequest,
        program: SearchProgram,
        *,
        observer: HarnessObserver | None = None,
    ) -> HarnessReport:
        """Execute *program* under *request*, persisting atomic checkpoints and a final report."""
        await asyncio.to_thread(self._adapter.validate_pipeline, request.pipeline)
        output_root = Path(request.output_root)
        state = await self._load_or_create_state(output_root, request)
        pipelines = await asyncio.to_thread(
            _restore_pipelines, state, self._pipelines, request.pipeline, self._adapter,
        )
        self._pipelines.update(pipelines)
        inc = state.get_trial(state.incumbent_id)
        active_pipe = pipelines.get(inc.pipeline_id, request.pipeline) if inc is not None else request.pipeline
        axes = await asyncio.to_thread(
            self._adapter.discover_axes, active_pipe, locked=request.locked_params,
        )
        ctx = _RunContext(
            request=request,
            state=state,
            axes=axes,
            observer=observer,
            output_root=output_root,
            started_at=self._clock(),
            active_pipeline=active_pipe,
            pipelines=pipelines,
            trial_counter=len(state.query_trials()),
        )
        single_phase = PhaseSpec(
            phase_id=program.metadata.name,
            program_name=program.metadata.name,
            objective=request.objective,
        )
        phases = program.phases if isinstance(program, CompositeProgram) else ((single_phase, program),)
        try:
            await self._ensure_baseline(ctx, phases[0][0].phase_id, program.elite_dimensions(request))
            stop_reason = await self._run_phases(ctx, phases)
            heldout = await self._maybe_run_heldout(ctx, program, stop_reason)
            return await self._finalize(ctx, stop_reason, heldout)
        except Exception:
            # isolation point: persist checkpoint and observable FAILED stop reason on unexpected fatal error
            logger.exception("SearchHarness run_id=%s failed unexpectedly", request.run_id)
            return await self._finalize(ctx, StopReason.FAILED, None)

    async def _load_or_create_state(self, output_root: Path, request: SearchRequest) -> WorldState:
        anchor = request.workspace_anchor
        exists = await asyncio.to_thread(WorldState.checkpoint_exists, output_root, CHECKPOINT_REL, anchor=anchor)
        if exists:
            loaded = await asyncio.to_thread(WorldState.load_checkpoint, output_root, CHECKPOINT_REL, anchor=anchor)
            if loaded.run_id != request.run_id or loaded.program_name != request.program_name:
                raise ValueError(
                    f"checkpoint mismatch: expected ({request.run_id!r}, {request.program_name!r}), "
                    f"got ({loaded.run_id!r}, {loaded.program_name!r})"
                )
            return loaded
        return WorldState(run_id=request.run_id, program_name=request.program_name)

    async def _save_checkpoint(self, ctx: _RunContext) -> None:
        await asyncio.to_thread(
            ctx.state.save_checkpoint, ctx.output_root, CHECKPOINT_REL, anchor=ctx.request.workspace_anchor,
        )

    async def _emit(self, ctx: _RunContext, event: str, payload: Mapping[str, Any]) -> None:
        if ctx.observer is not None:
            await ctx.observer.on_event(event, payload)

    def _budget_exceeded(self, ctx: _RunContext, *, reserve_validation: bool = True) -> bool:
        budget: BudgetSpec = ctx.request.budget
        wall_limit = budget.max_wall_s * (1.0 - budget.validation_reserve_ratio if reserve_validation else 1.0)
        wall_used = self._clock() - ctx.started_at
        return wall_used >= wall_limit or ctx.cpu_used_s >= budget.max_cpu_s

    async def _ensure_baseline(self, ctx: _RunContext, phase_id: str, dims: Mapping[str, str]) -> None:
        if ctx.state.baseline_id is not None:
            return
        cfg = await asyncio.to_thread(_baseline_config, ctx.request.pipeline, self._adapter)
        tid = ctx.next_trial_id("base_")
        action = TuneParamsAction(step_id=ctx.request.pipeline.steps[0].step_id, params={}, rationale="baseline")
        outcome, split_inputs = await self._execute_trial_pipeline(
            ctx, _TrialExecSpec(tid, cfg, "selection"),
        )
        meta = _TrialMeta(
            tid, None, phase_id, 0, "selection", action, cfg, ctx.request.pipeline.pipeline_id, split_inputs,
        )
        node = _outcome_to_trial(meta, outcome)
        ctx.state.add_trial(node)
        ctx.state.evidence.add_bundle(EvidenceBundle(records=_bind_evidence_source(outcome.evidence, tid)))
        ctx.state.archive.consider(node, dims)
        ctx.state.baseline_id = tid
        if node.status is TrialStatus.OK and not is_incomparable(node):
            ctx.state.set_incumbent(tid, phase=phase_id)
        await self._save_checkpoint(ctx)

    async def _run_phases(
        self,
        ctx: _RunContext,
        phases: tuple[tuple[PhaseSpec, SearchProgram], ...],
    ) -> StopReason:
        budgets = _allocate_phase_cycles(ctx.request.budget.max_cycles, phases)
        remaining_cycles = ctx.request.budget.max_cycles - ctx.state.cycle
        last_reason: StopReason | None = None
        for (phase_spec, sub_prog), phase_cycles in zip(phases, budgets, strict=True):
            if phase_spec.phase_id in ctx.state.completed_phases:
                continue
            if remaining_cycles <= 0:
                return StopReason.BUDGET_EXHAUSTED
            prior = ctx.state.phase_cycles_used.get(phase_spec.phase_id, 0)
            allowed = min(max(0, phase_cycles - prior), remaining_cycles)
            reason, used = await self._run_single_phase(ctx, phase_spec, sub_prog, allowed)
            remaining_cycles -= used
            last_reason = reason
            if reason is not None and reason is not StopReason.CONVERGED:
                return reason
            if phase_spec.phase_id not in ctx.state.completed_phases:
                ctx.state.completed_phases.append(phase_spec.phase_id)
            await self._save_checkpoint(ctx)
        if last_reason is StopReason.CONVERGED:
            return StopReason.CONVERGED
        return StopReason.BUDGET_EXHAUSTED

    async def _run_single_phase(
        self,
        ctx: _RunContext,
        phase_spec: PhaseSpec,
        program: SearchProgram,
        max_phase_cycles: int,
    ) -> tuple[StopReason | None, int]:
        ctrl = self._check_control_signals(ctx)
        if ctrl is not None:
            await self._save_checkpoint(ctx)
            return ctrl, 0
        ctx.state.phase = phase_spec.phase_id
        phase_req = replace(ctx.request, objective=phase_spec.objective) if phase_spec.objective else ctx.request
        policy = program.build_policy(self._adapter, phase_req)
        fallback = program.build_fallback_policy(self._adapter, phase_req)
        judge = program.build_judge(phase_req)
        dims = program.elite_dimensions(phase_req)
        dispatcher = _build_dispatcher(program)
        used = 0
        for _ in range(max_phase_cycles):
            ctrl = self._check_control_signals(ctx)
            if ctrl is not None:
                await self._save_checkpoint(ctx)
                return ctrl, used
            if self._budget_exceeded(ctx):
                await self._save_checkpoint(ctx)
                return StopReason.BUDGET_EXHAUSTED, used
            actions, degraded_limit = await self._propose_with_fallback(ctx, policy, fallback, phase_spec.phase_id)
            if actions:
                ctx.state.cycle += 1
                used += 1
                ctx.state.phase_cycles_used[phase_spec.phase_id] = (
                    ctx.state.phase_cycles_used.get(phase_spec.phase_id, 0) + 1
                )
                await self._evaluate_batch(ctx, actions, (phase_spec.phase_id, judge, dims, dispatcher))
                await self._save_checkpoint(ctx)
                await self._emit(ctx, "cycle_completed", {"phase": phase_spec.phase_id, "cycle": ctx.state.cycle})
            if degraded_limit:
                await self._save_checkpoint(ctx)
                return StopReason.DEGRADED_LIMIT, used
            if not actions:
                await self._save_checkpoint(ctx)
                return StopReason.CONVERGED, used
        return None, used

    def _check_control_signals(self, ctx: _RunContext) -> StopReason | None:
        obs = ctx.observer
        if obs is None:
            return None
        notes = obs.drain_steering()
        if notes:
            ctx.state.steering_notes.extend(notes)
        if obs.should_abort():
            return StopReason.USER_ABORTED
        if obs.should_pause():
            return StopReason.PAUSED
        return None

    async def _propose_with_fallback(
        self,
        ctx: _RunContext,
        policy: Policy,
        fallback: Policy,
        phase_id: str,
    ) -> tuple[tuple[Action, ...], bool]:
        max_cand = ctx.request.budget.max_concurrency
        try:
            actions = await policy.propose(
                ctx.state, ctx.axes, phase=phase_id, cycle=ctx.state.cycle + 1, max_candidates=max_cand,
            )
            ctx.state.degraded_streak = 0
            return tuple(actions[:max_cand]), False
        except Exception:
            # isolation point: degrade to deterministic fallback instead of aborting on external policy fault
            logger.exception(
                "Policy failed in phase=%s cycle=%d; falling back to deterministic policy",
                phase_id,
                ctx.state.cycle + 1,
            )
            ctx.state.degraded_streak += 1
            ctx.state.degraded_total += 1
            actions = await fallback.propose(
                ctx.state, ctx.axes, phase=phase_id, cycle=ctx.state.cycle + 1, max_candidates=max_cand,
            )
            return tuple(actions[:max_cand]), ctx.state.degraded_streak >= MAX_DEGRADED_STREAK

    async def _evaluate_batch(
        self,
        ctx: _RunContext,
        actions: tuple[Action, ...],
        eval_ctx: tuple[str, CascadeJudge, Mapping[str, str], ActionDispatcher],
    ) -> None:
        phase_id, judge, dims, dispatcher = eval_ctx
        inc = ctx.state.get_trial(ctx.state.incumbent_id)
        base_cfg = (
            inc.config
            if inc is not None
            else await asyncio.to_thread(_baseline_config, ctx.active_pipeline, self._adapter)
        )
        sem = asyncio.Semaphore(ctx.request.budget.max_concurrency)

        async def _run_one(act: Action) -> tuple[_TrialMeta, PipelineOutcome]:
            async with sem:
                tid = ctx.next_trial_id("t")
                return await self._run_isolated_candidate(ctx, tid, act, (base_cfg, inc), phase_id, dispatcher)

        batch = await asyncio.gather(*(_run_one(a) for a in actions))
        baseline = ctx.state.get_trial(ctx.state.baseline_id)
        for meta, out in batch:
            await self._record_evaluated_trial(ctx, meta, out, (phase_id, judge, dims, baseline))

    async def _record_evaluated_trial(
        self,
        ctx: _RunContext,
        meta: _TrialMeta,
        out: PipelineOutcome,
        eval_state: tuple[str, CascadeJudge, Mapping[str, str], TrialNode | None],
    ) -> None:
        phase_id, judge, dims, baseline = eval_state
        raw_node = _outcome_to_trial(meta, out)
        screen_res = judge.screen(baseline, raw_node)
        verdict = screen_res.verdict
        if screen_res.adopted and not is_incomparable(raw_node):
            cur_inc = ctx.state.get_trial(ctx.state.incumbent_id)
            sel_res = judge.evaluate_selection(cur_inc, raw_node, baseline=baseline)
            verdict = sel_res.verdict
        else:
            sel_res = screen_res
        node = replace(raw_node, verdict=verdict)
        ctx.state.add_trial(node)
        ctx.state.evidence.add_bundle(EvidenceBundle(records=_bind_evidence_source(out.evidence, meta.trial_id)))
        ctx.state.archive.consider(node, dims)
        if (
            sel_res.adopted
            and verdict.kind is VerdictKind.ADOPTED
            and node.status is TrialStatus.OK
            and not is_incomparable(node)
        ):
            ctx.state.set_incumbent(node.trial_id, phase=phase_id)
            await self._sync_active_pipeline(ctx, node.pipeline_id)

    async def _sync_active_pipeline(self, ctx: _RunContext, pipeline_id: str) -> None:
        if not pipeline_id or pipeline_id == ctx.active_pipeline.pipeline_id:
            return
        next_pipe = ctx.pipelines.get(pipeline_id)
        if next_pipe is None:
            return
        ctx.active_pipeline = next_pipe
        ctx.axes = await asyncio.to_thread(
            self._adapter.discover_axes, next_pipe, locked=ctx.request.locked_params,
        )

    async def _execute_resolved_candidate(
        self,
        ctx: _RunContext,
        tid: str,
        act: Action,
        inc_state: tuple[Mapping[str, Mapping[str, Any]], TrialNode | None],
        phase_id: str,
        dispatcher: ActionDispatcher,
    ) -> tuple[_TrialMeta, PipelineOutcome]:
        base_cfg, inc = inc_state
        active_pipe = ctx.active_pipeline
        base_auth = inc.authorized_file_params if inc is not None else {}
        trial_work_dir = ctx.output_root / "trials" / tid
        base_inputs = (
            inc.inputs
            if inc is not None and inc.inputs
            else await self._split_provider.resolve_inputs(ctx.request.inputs, "selection", trial_work_dir)
        )
        action_ctx = ActionContext(
            trial_id=tid, base_config=base_cfg, pipeline=active_pipe, inputs=base_inputs,
            work_dir=trial_work_dir, workspace_anchor=ctx.request.workspace_anchor, state=ctx.state,
        )
        resolution = await asyncio.to_thread(dispatcher.resolve, act, action_ctx)
        if resolution.pipeline != active_pipe:
            await asyncio.to_thread(self._adapter.validate_pipeline, resolution.pipeline)
            ctx.register_pipeline(resolution.pipeline)
            self._pipelines[resolution.pipeline.pipeline_id] = resolution.pipeline
            ctx.state.pipelines[resolution.pipeline.pipeline_id] = resolution.pipeline.to_dict()
        effective_inputs = resolution.inputs if resolution.inputs is not None else base_inputs
        effective_auth = (
            _merge_authorized_params(base_auth, resolution.authorized_file_params)
            if resolution.pipeline.pipeline_id == active_pipe.pipeline_id
            else {k: tuple(v) for k, v in resolution.authorized_file_params.items()}
        )
        if resolution.direct_outcome is not None:
            out = resolution.direct_outcome
            ctx.cpu_used_s += _safe_elapsed_s(out.elapsed_s, trial_id=tid)
            split_inputs = effective_inputs
        else:
            out, split_inputs = await self._execute_trial_pipeline(
                ctx,
                _TrialExecSpec(
                    tid, resolution.config, "selection",
                    pipeline=resolution.pipeline,
                    authorized_file_params=effective_auth,
                    inputs=effective_inputs,
                ),
            )
        meta = _TrialMeta(
            tid, ctx.state.incumbent_id, phase_id, ctx.state.cycle, "selection", act,
            resolution.config, resolution.pipeline.pipeline_id, split_inputs, effective_auth,
        )
        return meta, out

    async def _run_isolated_candidate(
        self,
        ctx: _RunContext,
        tid: str,
        act: Action,
        inc_state: tuple[Mapping[str, Mapping[str, Any]], TrialNode | None],
        phase_id: str,
        dispatcher: ActionDispatcher,
    ) -> tuple[_TrialMeta, PipelineOutcome]:
        base_cfg, inc = inc_state
        parent_id = ctx.state.incumbent_id
        base_auth = inc.authorized_file_params if inc is not None else {}
        try:
            return await self._execute_resolved_candidate(ctx, tid, act, inc_state, phase_id, dispatcher)
        except Exception as exc:
            # isolation point: isolate single candidate validation or execution fault so sibling trials continue
            logger.exception("Candidate trial %s failed in phase=%s", tid, phase_id)
            meta = _TrialMeta(
                tid, parent_id, phase_id, ctx.state.cycle, "selection", act,
                {k: dict(v) for k, v in base_cfg.items()},
                ctx.active_pipeline.pipeline_id, ctx.request.inputs, base_auth,
            )
            return meta, PipelineOutcome(status=TrialStatus.FAILED, metrics={}, artifacts={}, error=str(exc))

    async def _execute_trial_pipeline(
        self,
        ctx: _RunContext,
        spec: _TrialExecSpec,
    ) -> tuple[PipelineOutcome, tuple[str, ...]]:
        work_dir = ctx.output_root / "trials" / spec.trial_id
        split_inputs = (
            spec.inputs
            if spec.inputs is not None
            else await self._split_provider.resolve_inputs(ctx.request.inputs, spec.split, work_dir)
        )
        opts = ExecuteOptions(
            locked_params=ctx.request.locked_params,
            authorized_file_params=spec.authorized_file_params or {},
            anchor=ctx.request.workspace_anchor,
        )
        outcome = await self._executor.execute(
            spec.pipeline or ctx.request.pipeline,
            config=spec.cfg,
            inputs=split_inputs,
            split=spec.split,
            work_dir=work_dir,
            options=opts,
        )
        ctx.cpu_used_s += _safe_elapsed_s(outcome.elapsed_s, trial_id=spec.trial_id)
        return outcome, split_inputs

    async def _maybe_run_heldout(
        self,
        ctx: _RunContext,
        program: SearchProgram,
        stop_reason: StopReason,
    ) -> CascadeResult | None:
        if stop_reason in (StopReason.USER_ABORTED, StopReason.PAUSED, StopReason.FAILED):
            return None
        if self._check_control_signals(ctx) is not None or self._budget_exceeded(ctx, reserve_validation=False):
            return None
        base_sel = ctx.state.get_trial(ctx.state.baseline_id)
        inc_sel = ctx.state.get_trial(ctx.state.incumbent_id)
        if base_sel is None or inc_sel is None or base_sel.trial_id == inc_sel.trial_id:
            return None
        base_pipe = ctx.pipeline_for(base_sel.pipeline_id)
        inc_pipe = ctx.pipeline_for(inc_sel.pipeline_id)
        sem = asyncio.Semaphore(ctx.request.budget.max_concurrency)

        async def _run_held(
            tid: str, trial: TrialNode, pipe: PipelineSpec, adapt: bool,
        ) -> tuple[PipelineOutcome, tuple[str, ...]]:
            async with sem:
                raw_in = await self._split_provider.resolve_inputs(
                    ctx.request.inputs, "heldout", ctx.output_root / "trials" / tid,
                )
                held_in = _adapt_heldout_inputs(base_sel.inputs, trial.inputs, raw_in) if adapt else raw_in
                return await self._execute_trial_pipeline(
                    ctx,
                    _TrialExecSpec(
                        tid, trial.config, "heldout",
                        pipeline=pipe,
                        authorized_file_params=trial.authorized_file_params,
                        inputs=held_in,
                    ),
                )

        base_tid, inc_tid = ctx.next_trial_id("held_base_"), ctx.next_trial_id("held_inc_")
        (base_out, base_in), (inc_out, inc_in) = await asyncio.gather(
            _run_held(base_tid, base_sel, base_pipe, False),
            _run_held(inc_tid, inc_sel, inc_pipe, True),
        )
        base_meta = _TrialMeta(
            base_tid, base_sel.trial_id, ctx.state.phase, ctx.state.cycle, "heldout",
            base_sel.action, base_sel.config, base_pipe.pipeline_id, base_in, base_sel.authorized_file_params,
        )
        inc_meta = _TrialMeta(
            inc_tid, inc_sel.trial_id, ctx.state.phase, ctx.state.cycle, "heldout",
            inc_sel.action, inc_sel.config, inc_pipe.pipeline_id, inc_in, inc_sel.authorized_file_params,
        )
        base_node, inc_node = _outcome_to_trial(base_meta, base_out), _outcome_to_trial(inc_meta, inc_out)
        judge = program.build_judge(ctx.request)
        res = judge.evaluate_heldout(base_node, inc_node, baseline_selection=base_sel, incumbent_selection=inc_sel)
        ctx.state.add_trial(base_node)
        ctx.state.add_trial(replace(inc_node, verdict=res.verdict))
        return res

    async def _finalize(
        self,
        ctx: _RunContext,
        stop_reason: StopReason,
        heldout: CascadeResult | None,
    ) -> HarnessReport:
        await self._save_checkpoint(ctx)
        report = _build_harness_report(
            ctx, stop_reason, heldout, self._clock() - ctx.started_at, (CHECKPOINT_REL, REPORT_REL),
        )
        report_text = _report_to_json(report)
        await asyncio.to_thread(
            beneath_io.call_with_anchor,
            ctx.request.workspace_anchor,
            beneath_io.write_text_atomic,
            ctx.output_root,
            REPORT_REL,
            report_text,
            mode=0o600,
            mkdir_parents=True,
            sync=True,
        )
        await self._emit(ctx, "completed", {"stop_reason": stop_reason.value, "incumbent": report.incumbent_trial_id})
        return report
