"""Internal run context and pure helper functions for SearchHarness."""
from __future__ import annotations

import inspect
import json
import logging
import math
import os
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from topdown_agent.service import beneath_io

from .contracts import (
    Action,
    BuildVariantFastaAction,
    CascadeResult,
    EvidenceRecord,
    HarnessReport,
    JudgeVerdict,
    PhaseSpec,
    PipelineSpec,
    PipelineStepSpec,
    SearchAxis,
    SearchRequest,
    TrialNode,
    VerdictKind,
)
from .protocols import ActionResolution, HarnessObserver, PipelineOutcome, SearchProgram
from .service_executor import ActionDispatcher, CompositeProgram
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
    baseline_artifacts: Mapping[str, str] | None = None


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
    is_direct_outcome: bool = False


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
    bound: list[EvidenceRecord] = []
    for rec in records:
        eid = rec.evidence_id
        if eid.startswith("pending:"):
            eid = f"{trial_id}:{eid.removeprefix('pending:')}"
        src = trial_id if rec.source_trial_id == "pending" else rec.source_trial_id
        if eid != rec.evidence_id or src != rec.source_trial_id:
            bound.append(replace(rec, evidence_id=eid, source_trial_id=src))
        else:
            bound.append(rec)
    return tuple(bound)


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


def _build_dispatcher(
    program: SearchProgram,
    adapter: RegistryToolAdapter | None = None,
    request: SearchRequest | None = None,
) -> ActionDispatcher:
    getter = getattr(program, "action_handlers", None)
    if not callable(getter):
        return ActionDispatcher(adapter=adapter)
    sig = inspect.signature(getter)
    pos_params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(pos_params) >= 2 and request is not None:
        custom = getter(adapter, request)
    elif pos_params and adapter is not None:
        custom = getter(adapter)
    else:
        custom = getter()
    return ActionDispatcher(custom, adapter=adapter)


@contextmanager
def _scoped_program_parsers(
    executor: Any,
    program: SearchProgram,
    request: SearchRequest | None = None,
) -> Iterator[None]:
    registry = getattr(executor, "parsers", None)
    if registry is None or not hasattr(registry, "scoped_extras"):
        yield
        return
    getter = getattr(program, "extra_parsers", None)
    if not callable(getter):
        yield
        return
    sig = inspect.signature(getter)
    pos_params = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    extras = getter(request) if pos_params and request is not None else getter()
    if not extras:
        yield
        return
    with registry.scoped_extras(extras):
        yield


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


def _step_identity(step: PipelineStepSpec) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    return (step.tool_name, step.required_capabilities, step.required_families)


def _inherit_authorized_params(
    prev_pipe: PipelineSpec,
    next_pipe: PipelineSpec,
    base_auth: Mapping[str, tuple[str, ...]],
    added: Mapping[str, tuple[str, ...]],
) -> dict[str, tuple[str, ...]]:
    if prev_pipe.pipeline_id == next_pipe.pipeline_id:
        return _merge_authorized_params(base_auth, added)
    prev_steps = {step.step_id: _step_identity(step) for step in prev_pipe.steps}
    retained = {
        step.step_id: tuple(base_auth[step.step_id])
        for step in next_pipe.steps
        if step.step_id in base_auth and prev_steps.get(step.step_id) == _step_identity(step)
    }
    return _merge_authorized_params(retained, added)


_BASELINE_ANALYZER_SUFFIXES = (":proteoform_table", ":ic_identification_tables")


def _iter_baseline_artifact_candidates(artifacts: Mapping[str, str]) -> list[str]:
    prioritized: list[str] = []
    for suffix in _BASELINE_ANALYZER_SUFFIXES:
        for key, rel in artifacts.items():
            if key.endswith(suffix) and isinstance(rel, str) and rel.strip():
                prioritized.append(rel.strip())
    for rel in artifacts.values():
        if isinstance(rel, str) and rel.strip().lower().endswith(".tsv") and rel.strip() not in prioritized:
            prioritized.append(rel.strip())
    return prioritized


def _stat_confined_tsv(rfd: int, output_root: Path, raw_rel: str) -> str | None:
    try:
        rel = (
            beneath_io.rel_from_path(output_root, raw_rel)
            if os.path.isabs(raw_rel)
            else "/".join(beneath_io.split_rel(raw_rel))
        )
        st = beneath_io.stat_entry(rfd, rel, follow=False)
    except (beneath_io.BeneathPathError, OSError):
        return None
    return str(output_root / rel) if stat.S_ISREG(st.st_mode) else None


def _first_confined_tsv(rfd: int, output_root: Path, candidates: list[str]) -> str | None:
    for raw_rel in candidates:
        if (found := _stat_confined_tsv(rfd, output_root, raw_rel)) is not None:
            return found
    return None


def _resolve_baseline_tsv_path(
    artifacts: Mapping[str, str],
    output_root: Path,
    *,
    anchor: str | Path | None = None,
) -> str | None:
    candidates = _iter_baseline_artifact_candidates(artifacts)
    if not candidates or not os.path.lexists(output_root):
        return None

    def _probe() -> str | None:
        try:
            with beneath_io.open_root(output_root, anchor=anchor) as rfd:
                return _first_confined_tsv(rfd, output_root, candidates)
        except (beneath_io.BeneathPathError, OSError):
            return None

    return beneath_io.call_with_anchor(anchor, _probe)


def _build_baseline_parser_context(
    artifacts: Mapping[str, str] | None,
    output_root: Path,
    anchor: str | Path | None = None,
) -> dict[str, Any] | None:
    if not artifacts:
        return None
    base_tsv = _resolve_baseline_tsv_path(artifacts, output_root, anchor=anchor)
    if base_tsv is None:
        return None
    ctx: dict[str, Any] = {"baseline_tsv_path": base_tsv, "root": str(output_root)}
    if anchor is not None:
        ctx["anchor"] = anchor
    return ctx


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


def _same_execution_target(left: TrialNode, right: TrialNode) -> bool:
    return (
        left.config == right.config
        and left.pipeline_id == right.pipeline_id
        and left.inputs == right.inputs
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


def _merge_resolution_extras(outcome: PipelineOutcome, resolution: ActionResolution) -> PipelineOutcome:
    if not resolution.extra_metrics and not resolution.extra_evidence:
        return outcome
    # Trusted ActionHandler telemetry takes precedence over step/parser metrics.
    merged_metrics = {**outcome.metrics, **resolution.extra_metrics}
    merged_evidence = (*resolution.extra_evidence, *outcome.evidence)
    return replace(outcome, metrics=merged_metrics, evidence=merged_evidence)


def _heldout_trial_node(
    ctx: _RunContext,
    tid: str,
    sel: TrialNode,
    pipe: PipelineSpec,
    outcome_inputs: tuple[PipelineOutcome, tuple[str, ...]],
) -> TrialNode:
    out, held_in = outcome_inputs
    meta = _TrialMeta(
        tid, sel.trial_id, ctx.state.phase, ctx.state.cycle, "heldout",
        sel.action, sel.config, pipe.pipeline_id, held_in, sel.authorized_file_params,
    )
    return _outcome_to_trial(meta, out)


def _uses_synthesized_variant_fasta(base_sel: TrialNode, inc_sel: TrialNode, state: WorldState) -> bool:
    """Return True when *inc_sel* inherits a synthesized variant FASTA differing from *base_sel*."""
    if inc_sel.inputs == base_sel.inputs:
        return False
    cur: TrialNode | None = inc_sel
    seen: set[str] = set()
    while cur is not None and cur.trial_id not in seen:
        seen.add(cur.trial_id)
        if isinstance(cur.action, BuildVariantFastaAction):
            return True
        cur = state.get_trial(cur.parent_id) if cur.parent_id else None
    return False


def _incomparable_variant_heldout(base_sel: TrialNode, inc_sel: TrialNode) -> CascadeResult:
    """Build a fail-closed INCOMPARABLE heldout result when a variant FASTA lacks a SAV judge."""
    return CascadeResult(
        verdict=JudgeVerdict(
            kind=VerdictKind.INCOMPARABLE,
            reason="heldout skipped: incumbent uses synthesized variant FASTA without SAV judge",
        ),
        incumbent_trial_id=base_sel.trial_id,
        candidate_trial_id=inc_sel.trial_id,
        stage="heldout",
        adopted=False,
    )


def _select_heldout_phase(
    program: SearchProgram,
    inc_phase: str | None,
    request: SearchRequest,
    *,
    variant_fasta_active: bool = False,
) -> tuple[SearchProgram, SearchRequest]:
    if not isinstance(program, CompositeProgram):
        return program, request
    chosen_spec, chosen_prog = program.phases[-1]
    if variant_fasta_active:
        for spec, sub_prog in program.phases:
            if spec.program_name == "sav_mutation":
                held_req = replace(request, objective=spec.objective) if spec.objective else request
                return sub_prog, held_req
    if inc_phase:
        for spec, sub_prog in program.phases:
            if spec.phase_id == inc_phase:
                chosen_spec, chosen_prog = spec, sub_prog
                break
    held_req = replace(request, objective=chosen_spec.objective) if chosen_spec.objective else request
    return chosen_prog, held_req
