"""Internal run context and pure helper functions for SearchHarness."""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from .contracts import (
    Action,
    EvidenceRecord,
    HarnessReport,
    PhaseSpec,
    PipelineSpec,
    SearchAxis,
    SearchRequest,
    TrialNode,
)
from .protocols import HarnessObserver, PipelineOutcome, SearchProgram
from .service_executor import ActionDispatcher
from .tool_adapter import RegistryToolAdapter, ValidationOptions
from .world_state import WorldState, _sanitize_json_value

logger = logging.getLogger(__name__)


@dataclass
class _RunContext:
    request: SearchRequest
    state: WorldState
    axes: tuple[SearchAxis, ...]
    observer: HarnessObserver | None
    output_root: Path
    started_at: float
    active_pipeline: PipelineSpec
    pipelines: dict[str, PipelineSpec] = field(default_factory=dict)
    cpu_used_s: float = 0.0
    trial_counter: int = 0

    def next_trial_id(self, prefix: str = "t") -> str:
        tid = f"{prefix}{self.trial_counter}"
        self.trial_counter += 1
        return tid

    def register_pipeline(self, pipeline: PipelineSpec) -> None:
        self.pipelines[pipeline.pipeline_id] = pipeline

    def pipeline_for(self, pipeline_id: str) -> PipelineSpec:
        return self.pipelines.get(pipeline_id, self.request.pipeline)


@dataclass(frozen=True, slots=True)
class _TrialExecSpec:
    trial_id: str
    cfg: Mapping[str, Mapping[str, Any]]
    split: str
    pipeline: PipelineSpec | None = None
    authorized_file_params: Mapping[str, tuple[str, ...]] | None = None
    inputs: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True)
class _TrialMeta:
    trial_id: str
    parent_id: str | None
    phase: str
    cycle: int
    split: str
    action: Action
    cfg: dict[str, dict[str, Any]]
    pipeline_id: str
    inputs: tuple[str, ...]
    authorized_file_params: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _allocate_phase_cycles(total_cycles: int, phases: tuple[tuple[PhaseSpec, SearchProgram], ...]) -> list[int]:
    if len(phases) == 1:
        return [total_cycles]
    weights = [spec.budget_weight for spec, _ in phases]
    weight_sum = sum(weights)
    counts = [max(1, int(total_cycles * w / weight_sum)) for w in weights]
    while sum(counts) > total_cycles and any(c > 1 for c in counts):
        idx = max(range(len(counts)), key=lambda i: counts[i])
        counts[idx] -= 1
    while sum(counts) < total_cycles:
        idx = min(range(len(counts)), key=lambda i: counts[i] / weights[i])
        counts[idx] += 1
    return counts


def _bind_evidence_source(records: tuple[EvidenceRecord, ...], trial_id: str) -> tuple[EvidenceRecord, ...]:
    return tuple(replace(r, source_trial_id=trial_id) if r.source_trial_id == "pending" else r for r in records)


def _baseline_config(pipeline: PipelineSpec, adapter: RegistryToolAdapter) -> dict[str, dict[str, Any]]:
    return {
        step.step_id: adapter.validate_params(
            adapter.resolve_step_tool(step),
            step.base_params,
            options=ValidationOptions(enforce_non_tunable=False),
        )
        for step in pipeline.steps
    }


def _report_to_json(report: HarnessReport) -> str:
    doc = asdict(report)
    doc["stop_reason"] = report.stop_reason.value
    if report.heldout_result is not None:
        doc["heldout_result"]["verdict"]["kind"] = report.heldout_result.verdict.kind.value
    return (
        json.dumps(
            _sanitize_json_value(doc), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False, default=str,
        )
        + "\n"
    )


def _restore_pipelines(
    state: WorldState,
    cached: Mapping[str, PipelineSpec],
    request_pipeline: PipelineSpec,
    adapter: RegistryToolAdapter,
) -> dict[str, PipelineSpec]:
    restored: dict[str, PipelineSpec] = dict(cached)
    for pid, raw_doc in state.pipelines.items():
        spec = PipelineSpec.from_dict(raw_doc)
        adapter.validate_pipeline(spec)
        restored[pid] = spec
    restored[request_pipeline.pipeline_id] = request_pipeline
    state.pipelines[request_pipeline.pipeline_id] = request_pipeline.to_dict()
    return restored


def _safe_elapsed_s(elapsed_s: float, *, trial_id: str) -> float:
    val = float(elapsed_s)
    if not math.isfinite(val) or val < 0.0:
        logger.warning("Trial %s reported non-finite or negative elapsed_s=%r; clamping to 0.0", trial_id, elapsed_s)
        return 0.0
    return val


def _outcome_to_trial(meta: _TrialMeta, outcome: PipelineOutcome) -> TrialNode:
    return TrialNode(
        trial_id=meta.trial_id,
        parent_id=meta.parent_id,
        phase=meta.phase,
        cycle=meta.cycle,
        split=meta.split,
        action=meta.action,
        config=meta.cfg,
        metrics=dict(outcome.metrics),
        artifacts=dict(outcome.artifacts),
        status=outcome.status,
        elapsed_s=_safe_elapsed_s(outcome.elapsed_s, trial_id=meta.trial_id),
        error=outcome.error,
        paired_keys=dict(outcome.paired_keys),
        pipeline_id=meta.pipeline_id,
        inputs=meta.inputs,
        authorized_file_params={k: tuple(v) for k, v in meta.authorized_file_params.items()},
    )


def _build_dispatcher(program: SearchProgram) -> ActionDispatcher:
    getter = getattr(program, "action_handlers", None)
    custom = getter() if callable(getter) else None
    return ActionDispatcher(custom)


def _merge_authorized_params(
    inherited: Mapping[str, tuple[str, ...]],
    added: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    merged: dict[str, list[str]] = {k: list(v) for k, v in inherited.items()}
    for step_id, params in added.items():
        bucket = merged.setdefault(step_id, [])
        for pname in params:
            if pname not in bucket:
                bucket.append(pname)
    return {k: tuple(v) for k, v in merged.items() if v}


def _build_harness_report(
    ctx: _RunContext,
    stop_reason: Any,
    heldout: Any,
    elapsed_s: float,
    rels: tuple[str, str],
) -> HarnessReport:
    inc = ctx.state.get_trial(ctx.state.incumbent_id)
    total_trials = len(ctx.state.query_trials())
    return HarnessReport(
        run_id=ctx.request.run_id,
        program_name=ctx.request.program_name,
        stop_reason=stop_reason,
        incumbent_trial_id=ctx.state.incumbent_id,
        best_config=inc.config if inc is not None else {},
        elites=ctx.state.elites,
        heldout_result=heldout,
        total_trials=total_trials,
        cycles_completed=ctx.state.cycle,
        elapsed_s=round(elapsed_s, 4),
        degraded_cycles=ctx.state.degraded_total,
        evidence_count=len(ctx.state.evidence.all_records()),
        checkpoint_rel=rels[0],
        report_rel=rels[1],
        summary=f"stop={stop_reason.value}, trials={total_trials}, incumbent={ctx.state.incumbent_id}",
    )


def _adapt_heldout_inputs(
    base_sel_inputs: tuple[str, ...],
    inc_sel_inputs: tuple[str, ...],
    heldout_inputs: tuple[str, ...],
) -> tuple[str, ...]:
    """Carry incumbent input overrides (such as variant FASTAs) onto held-out split inputs."""
    if not inc_sel_inputs or inc_sel_inputs == base_sel_inputs:
        return heldout_inputs
    if heldout_inputs == base_sel_inputs:
        return inc_sel_inputs
    base_set = set(base_sel_inputs)
    removed = base_set - set(inc_sel_inputs)
    added = tuple(x for x in inc_sel_inputs if x not in base_set)
    kept = tuple(x for x in heldout_inputs if x not in removed)
    return (*kept, *(x for x in added if x not in kept))
