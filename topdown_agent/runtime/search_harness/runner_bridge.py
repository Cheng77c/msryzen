"""CLI runner bridge, store observer, and declarative pipeline builder for SearchHarness."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import stat
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from topdown_agent.path_bounds import is_within, is_within_nofollow
from topdown_agent.service import beneath_io

from .contracts import (
    BudgetSpec,
    CascadeResult,
    HarnessReport,
    PipelineSpec,
    ProgramMetadata,
    SearchRequest,
    StopReason,
    TrialNode,
    TrialStatus,
    VerdictKind,
)
from .custom_phases import build_custom_phases_metadata, build_custom_phases_program
from .engine import CHECKPOINT_REL, CompositeProgram, SearchHarness
from .llm_proposer import HybridProposerPolicy, build_llm_proposer
from .pipeline_builder import (
    apply_fixed_params,
    build_declarative_pipeline,
    infer_metric_pair,
    validate_v2_pipeline_and_fixed,
)
from .protocols import CascadeJudge, Policy, SearchProgram, SplitProvider, StepExecutor, ToolAdapter
from .registry import HarnessRegistry, default_registry
from .service_executor import (
    IdentitySplitProvider,
    SpectrumSplitProvider,
    ToolServiceStepExecutor,
    ensure_holdout_splittable,
)
from .tool_adapter import DeclarativePipelineExecutor, RegistryToolAdapter
from .world_state import WorldState, _sanitize_json_value

if TYPE_CHECKING:
    from topdown_agent.runtime.experimentalist.config import RunConfig

logger = logging.getLogger(__name__)

_ALLOWED_CLI_OVERRIDES = frozenset({
    "adapter", "step_executor", "registry", "llm_proposer", "split_provider", "stub_mode",
})


class StoreHarnessObserver:
    """HarnessObserver persisting cycles via RUNNER_OPS and polling PAUSED/ABORTED/finish + steering."""

    def __init__(
        self,
        store: Any,
        run_id: str,
        outputs_dir: Path,
        *,
        anchor: str | Path | None = None,
    ) -> None:
        self._store = store
        self._run_id = run_id
        self._outputs_dir = Path(outputs_dir)
        self._anchor = anchor
        self._paused = False
        self._aborted = False
        self._finish_requested = False
        self._seen_steering = 0
        self._pending_steering: list[str] = []
        self._recorded_cycles: set[int] = set()

    async def initialize(self) -> None:
        """Load already-recorded cycle IDs and initial control/steering state."""
        existing = await self._store.get_cycles(self._run_id)
        self._recorded_cycles = {int(c["cycle_id"]) for c in (existing or ()) if "cycle_id" in c}
        await self.refresh_control_state()

    def _poll_files(self) -> tuple[list[str], bool]:
        from topdown_agent.runtime.experimentalist import steering

        all_notes = beneath_io.call_with_anchor(self._anchor, steering.read_steering, self._outputs_dir)
        fin = bool(beneath_io.call_with_anchor(self._anchor, steering.finish_requested, self._outputs_dir))
        if len(all_notes) <= self._seen_steering:
            return [], fin
        fresh = list(all_notes[self._seen_steering:])
        self._seen_steering = len(all_notes)
        return fresh, fin

    async def refresh_control_state(self) -> None:
        """Poll run state from store and drain new steering/finish signals off the event loop."""
        row = await self._store.get_run(self._run_id)
        if isinstance(row, Mapping):
            st = str(row.get("state") or "")
            if st == "ABORTED":
                self._aborted = True
            elif st == "PAUSED":
                self._paused = True
        fresh, fin = await asyncio.to_thread(self._poll_files)
        if fresh:
            self._pending_steering.extend(fresh)
        if fin:
            self._finish_requested = True

    async def _record_cycle_completed(self, payload: Mapping[str, Any]) -> None:
        cycle_id = int(payload.get("cycle", 0))
        phase = str(payload.get("phase") or "search_harness")
        if cycle_id < 1:
            return
        if cycle_id not in self._recorded_cycles:
            await self._store.insert_cycle(self._run_id, cycle_id, status="ok")
            self._recorded_cycles.add(cycle_id)
        await self._store.insert_stage_output(
            run_id=self._run_id,
            cycle_id=cycle_id,
            stage_order=1,
            stage_name=phase,
            summary=f"phase={phase} cycle={cycle_id}",
            metadata=dict(payload),
            replace=True,
        )
        best_val = payload.get("best_metric")
        await self._store.finish_cycle(
            self._run_id,
            cycle_id,
            status="ok",
            stage_outputs={phase: dict(payload)},
            best_metric_value=float(best_val) if isinstance(best_val, (int, float)) else None,
            replace=True,
        )

    async def on_event(self, event: str, payload: Mapping[str, Any]) -> None:
        """Persist cycle/stage telemetry strictly via RUNNER_OPS and refresh control signals."""
        if event == "cycle_completed":
            await self._record_cycle_completed(payload)
        await self._store.touch_heartbeat(self._run_id)
        await self.refresh_control_state()

    def should_pause(self) -> bool:
        return self._paused

    def should_abort(self) -> bool:
        return self._aborted

    def should_finish(self) -> bool:
        return self._finish_requested

    def drain_steering(self) -> tuple[str, ...]:
        if not self._pending_steering:
            return ()
        out = tuple(self._pending_steering)
        self._pending_steering.clear()
        return out


class _HybridPolicyProgram:
    """Thin SearchProgram wrapper injecting a live LLM proposer with deterministic fallback."""

    def __init__(self, inner: SearchProgram, hook: Any) -> None:
        self._inner = inner
        self._hook = hook

    @property
    def metadata(self) -> ProgramMetadata:
        return self._inner.metadata

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return HybridProposerPolicy(hook=self._hook, fallback=self._inner.build_fallback_policy(adapter, request))

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_fallback_policy(adapter, request)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        return self._inner.build_judge(request)

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        return self._inner.elite_dimensions(request)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _attach_llm_proposer(program: SearchProgram, hook: Any) -> SearchProgram:
    if isinstance(program, CompositeProgram):
        wrapped_phases = tuple(
            (spec, _HybridPolicyProgram(sub, hook) if spec.program_name == "param_tuning" else sub)
            for spec, sub in program.phases
        )
        return CompositeProgram(
            name=program.metadata.name,
            phases=wrapped_phases,
            title=program.metadata.title,
            description=program.metadata.description,
        )
    return _HybridPolicyProgram(program, hook) if program.metadata.name == "param_tuning" else program


def _summarize_evidence(state: WorldState) -> dict[str, Any]:
    records = state.evidence.all_records()
    by_kind = dict(sorted(Counter(rec.kind for rec in records).items()))
    return {"total": len(records), "by_kind": by_kind, "top": state.evidence.fold_context(max_items=10)}


_PAIRED_STAT_KEYS = ("gained", "lost", "delta", "z", "p_gain", "p_loss", "p_two_sided")


def _extract_paired_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    if not all(k in raw for k in ("gained", "lost", "delta", "p_gain")):
        return None
    return {k: raw[k] for k in _PAIRED_STAT_KEYS if k in raw}


def _is_paired_resolvable(paired: Mapping[str, Any] | None) -> bool:
    if not isinstance(paired, Mapping):
        return False
    p_two = paired.get("p_two_sided")
    if isinstance(p_two, (int, float)) and not isinstance(p_two, bool) and math.isfinite(p_two):
        return float(p_two) <= 0.05
    p_gain = paired.get("p_gain")
    if isinstance(p_gain, (int, float)) and not isinstance(p_gain, bool) and math.isfinite(p_gain):
        return float(p_gain) * 2.0 <= 0.05
    return False


def _heldout_trials(state: WorldState | None, hr: CascadeResult) -> tuple[TrialNode | None, TrialNode | None]:
    if state is None:
        return None, None
    held_base = state.get_trial(hr.incumbent_trial_id) if hr.incumbent_trial_id else None
    held_inc = state.get_trial(hr.candidate_trial_id) if hr.candidate_trial_id else None
    held_all = state.query_trials(split="heldout")
    if held_base is None or held_base.split != "heldout":
        held_base = next((t for t in reversed(held_all) if t.trial_id.startswith("held_base_")), held_base)
    if held_inc is None or held_inc.split != "heldout":
        held_inc = next((t for t in reversed(held_all) if t.trial_id.startswith("held_inc_")), held_inc)
    return held_base, held_inc


def _step_to_tool_map(
    pipeline: PipelineSpec | None,
    adapter: RegistryToolAdapter | None,
    state: WorldState | None,
    trial: TrialNode | None,
) -> dict[str, str]:
    active = pipeline
    if trial is not None and trial.pipeline_id and state is not None and trial.pipeline_id in state.pipelines:
        active = PipelineSpec.from_dict(state.pipelines[trial.pipeline_id])
    if active is None:
        return {}
    mapping: dict[str, str] = {}
    for step in active.steps:
        tool_name = adapter.resolve_step_tool(step) if adapter is not None else (step.tool_name or step.step_id)
        mapping[step.step_id] = tool_name
    return mapping


def _config_by_tool_name(
    raw_cfg: Mapping[str, Mapping[str, Any]],
    step_map: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for step_id, params in raw_cfg.items():
        tool_name = step_map.get(step_id, step_id)
        out.setdefault(tool_name, {}).update(dict(params))
    return out


def _find_full_split_trial(
    state: WorldState | None,
    chosen_raw_cfg: Mapping[str, Mapping[str, Any]],
) -> TrialNode | None:
    if state is None:
        return None
    full_trials = [t for t in state.query_trials(split="full") if t.status is TrialStatus.OK]
    if not full_trials:
        return None
    for trial in reversed(full_trials):
        if trial.config == chosen_raw_cfg:
            return trial
    return full_trials[-1]


def _verification_from_heldout(
    cfg: RunConfig,
    report: HarnessReport,
    state: WorldState | None,
    primary_metric: str,
    base_cfg: dict[str, dict[str, Any]],
    step_map: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    hr = report.heldout_result
    assert hr is not None
    held_doc = asdict(hr)
    held_doc["verdict"]["kind"] = hr.verdict.kind.value
    decision = "tuned" if (hr.adopted and hr.verdict.kind is VerdictKind.ADOPTED) else "default"
    chosen_raw = report.best_config if decision == "tuned" else base_cfg
    mapped_base = _config_by_tool_name(base_cfg, step_map)
    mapped_inc = _config_by_tool_name(report.best_config, step_map)
    adopted_cfg = mapped_inc if decision == "tuned" else mapped_base
    stats = dict(hr.verdict.stats)
    if isinstance(stats.get("primary"), Mapping):
        primary_paired = _extract_paired_dict(stats.get("primary"))
        secondary_paired = _extract_paired_dict(stats.get("secondary"))
    else:
        primary_paired = _extract_paired_dict(stats)
        secondary_paired = None
    held_base, held_inc = _heldout_trials(state, hr)
    base_val = held_base.metrics.get(primary_metric) if held_base is not None else stats.get("baseline_val")
    inc_val = held_inc.metrics.get(primary_metric) if held_inc is not None else stats.get("candidate_val")
    resolvable = _is_paired_resolvable(primary_paired) or (
        hr.verdict.adopted_by == "annotation" and _is_paired_resolvable(secondary_paired)
    )
    ver: dict[str, Any] = {
        "decision": decision,
        "objective": cfg.objective,
        "validation": cfg.validation,
        "adopted_by": hr.verdict.adopted_by,
        "reason": hr.verdict.reason or report.summary,
        "baseline_config": mapped_base,
        "incumbent_config": mapped_inc,
        "heldout_resolvable": bool(resolvable),
        "heldout_result": held_doc,
    }
    if base_val is not None:
        ver["baseline_heldout"] = base_val
    if inc_val is not None:
        ver["incumbent_heldout"] = inc_val
    if primary_paired is not None:
        ver["heldout_paired"] = primary_paired
    if secondary_paired is not None:
        ver["heldout_annotation_paired"] = secondary_paired
    return ver, adopted_cfg, chosen_raw


def _verification_without_heldout(
    cfg: RunConfig,
    report: HarnessReport,
    base_t: Any,
    inc_t: Any,
    step_map: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    base_cfg = base_t.config if base_t is not None else {}
    mapped_base = _config_by_tool_name(base_cfg, step_map)
    mapped_inc = _config_by_tool_name(report.best_config, step_map)
    if report.stop_reason in (StopReason.PAUSED, StopReason.USER_ABORTED, StopReason.FAILED):
        return {
            "decision": "unverified", "objective": cfg.objective, "validation": cfg.validation,
            "reason": f"run stopped before verification ({report.stop_reason.value})",
            "baseline_config": mapped_base, "incumbent_config": mapped_inc,
        }, mapped_base, base_cfg
    if cfg.validation == "none":
        changed = inc_t is not None and base_t is not None and inc_t.trial_id != base_t.trial_id
        decision = "tuned" if changed else "default"
        reason = (
            "validation=none: selection incumbent kept without held-out split"
            if changed else "no configuration beat the baseline during selection"
        )
        return {
            "decision": decision, "objective": cfg.objective, "validation": "none", "reason": reason,
            "baseline_config": mapped_base, "incumbent_config": mapped_inc,
        }, (mapped_inc if changed else mapped_base), (report.best_config if changed else base_cfg)
    if base_t is None:
        return {"decision": "none", "objective": cfg.objective, "validation": cfg.validation,
                "reason": "no comparable baseline completed"}, {}, {}
    if inc_t is None or inc_t.trial_id == base_t.trial_id:
        return {
            "decision": "default", "objective": cfg.objective, "validation": cfg.validation,
            "reason": "no configuration beat the baseline during selection",
            "baseline_config": mapped_base, "incumbent_config": mapped_base,
        }, mapped_base, base_cfg
    return {
        "decision": "unverified", "objective": cfg.objective, "validation": cfg.validation,
        "reason": f"held-out verification not completed (stop_reason={report.stop_reason.value})",
        "baseline_config": mapped_base, "incumbent_config": mapped_inc,
    }, mapped_base, base_cfg


def _build_verification_and_final(
    cfg: RunConfig,
    report: HarnessReport,
    state: WorldState | None,
    primary_metric: str,
    step_map: Mapping[str, str],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any] | None]:
    base_t = state.get_trial(state.baseline_id) if state is not None else None
    inc_t = state.get_trial(report.incumbent_trial_id) if state is not None else None
    base_cfg = base_t.config if base_t is not None else {}
    if report.heldout_result is not None:
        ver, adopted_cfg, chosen_raw = _verification_from_heldout(
            cfg, report, state, primary_metric, base_cfg, step_map,
        )
    else:
        ver, adopted_cfg, chosen_raw = _verification_without_heldout(cfg, report, base_t, inc_t, step_map)
    decision = ver["decision"]
    full_trial = _find_full_split_trial(state, chosen_raw) if decision in ("tuned", "default") else None
    pfm_val = full_trial.metrics.get(primary_metric) if full_trial is not None else None
    final_doc = (
        {"status": "ok", "split": "full", "pfm": pfm_val, "trial_id": full_trial.trial_id}
        if full_trial is not None and pfm_val is not None
        else None
    )
    return ver, adopted_cfg, final_doc


def _build_results_doc(
    cfg: RunConfig,
    report: HarnessReport,
    state: WorldState | None,
    *,
    primary_metric: str = "proteoform_pass_count",
    pipeline: PipelineSpec | None = None,
    adapter: RegistryToolAdapter | None = None,
) -> dict[str, Any]:
    inc = state.get_trial(report.incumbent_trial_id) if state is not None else None
    step_map = _step_to_tool_map(pipeline, adapter, state, inc)
    verification, adopted_cfg, final_doc = _build_verification_and_final(
        cfg, report, state, primary_metric, step_map,
    )
    ev_summary = (
        _summarize_evidence(state)
        if state is not None
        else {"total": report.evidence_count, "by_kind": {}, "top": []}
    )
    extra_meta: dict[str, Any] = {}
    if cfg.template is not None:
        extra_meta["template"] = cfg.template
    if cfg.phases is not None:
        extra_meta["phases"] = list(cfg.phases)
        extra_meta["program_metadata"] = build_custom_phases_metadata(cfg.phases).to_dict()
    return _sanitize_json_value({
        "run_id": report.run_id,
        "harness": "v2",
        "program_name": report.program_name,
        "objective": cfg.objective,
        "stop_reason": report.stop_reason.value,
        "decision": verification.get("decision"),
        "verification": verification,
        "adopted_config": adopted_cfg,
        "final": final_doc,
        "incumbent_trial_id": report.incumbent_trial_id,
        "best_config": report.best_config,
        "best_params": adopted_cfg or report.best_config,
        "best_metric_values": dict(inc.metrics) if inc is not None else {},
        "elites": dict(report.elites),
        "elite_scores": dict(state.archive.scores) if state is not None else {},
        "evidence_count": report.evidence_count,
        "evidence_summary": ev_summary,
        "total_trials": report.total_trials,
        "cycles_completed": report.cycles_completed,
        "completed_phases": list(state.completed_phases) if state is not None else [],
        "phase": state.phase if state is not None else "",
        "elapsed_s": report.elapsed_s,
        "degraded_cycles": report.degraded_cycles,
        "checkpoint_rel": report.checkpoint_rel,
        "report_rel": report.report_rel,
        "summary": report.summary,
        "heldout_result": verification.get("heldout_result"),
        **extra_meta,
    })


async def _transition_terminal_state(
    store: Any,
    run_id: str,
    stop_reason: StopReason,
    results_path: Path,
) -> None:
    from topdown_agent.runtime.experimentalist.remote_store import RemoteStoreError
    from topdown_agent.runtime.experimentalist.store import SweepConflictError

    target_map: dict[StopReason, tuple[str, bool]] = {
        StopReason.CONVERGED: ("COMPLETED", True),
        StopReason.BUDGET_EXHAUSTED: ("COMPLETED", True),
        StopReason.DEGRADED_LIMIT: ("COMPLETED", True),
        StopReason.PAUSED: ("PAUSED", False),
        StopReason.USER_ABORTED: ("ABORTED", True),
        StopReason.FAILED: ("INTERRUPTED", True),
    }
    target_state, finished = target_map[stop_reason]
    row = await store.get_run(run_id)
    cur_state = row.get("state") if isinstance(row, Mapping) else None
    if cur_state == target_state or cur_state in ("COMPLETED", "ABORTED"):
        return
    try:
        await store.update_run_state(
            run_id,
            target_state,
            expected_state=(cur_state,) if cur_state else ("RUNNING", "CREATED"),
            finished_at=finished,
            final_report_path=str(results_path),
        )
    except SweepConflictError:
        logger.info("Skipping terminal update for %s after concurrent state transition", run_id)
    except RemoteStoreError as exc:
        if "HTTP 409" not in str(exc):
            raise
        logger.info("Skipping terminal update for %s after remote HTTP 409 conflict", run_id)


def _discover_sibling_feature(dataset_path: Path, anchor: Path | None = None) -> Path | None:
    if dataset_path.suffix.lower() != ".msalign":
        return None
    cand = dataset_path.with_suffix(".feature")
    root = Path(anchor) if anchor is not None else dataset_path.parent
    if not is_within_nofollow(root, cand) or not is_within(root, cand):
        return None
    try:
        rel = beneath_io.rel_from_path(root, cand)
        st = beneath_io.call_with_anchor(root, beneath_io.stat_entry, root, rel, follow=False)
    except (FileNotFoundError, OSError, beneath_io.BeneathPathError, ValueError):
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return None
    from topdown_agent.runtime.experimentalist import config as exp_cfg

    scope_cm = (
        exp_cfg.input_read_scope(root)
        if anchor is not None and exp_cfg._INPUT_READ_SCOPE.get() is None
        else nullcontext()
    )
    try:
        with scope_cm:
            exp_cfg.validate_input_read_path(cand, field="feature_path")
    except exp_cfg.ScopedInputRefused:
        return None
    return cand


def _collect_run_inputs(cfg: RunConfig, *, anchor: Path | None = None) -> tuple[str, ...]:
    feat = cfg.feature_path
    if feat is None and cfg.dataset_path is not None:
        feat = _discover_sibling_feature(Path(cfg.dataset_path), anchor=anchor)
    return tuple(
        str(p)
        for p in (cfg.mzml_path, cfg.dataset_path, feat, cfg.fasta_path)
        if p is not None
    )


def _resolve_v2_program(cfg: RunConfig, reg: HarnessRegistry) -> tuple[SearchProgram, str]:
    if cfg.phases:
        program = build_custom_phases_program(cfg.phases, registry=reg)
        return program, program.metadata.name
    program_name = cfg.program_name or "param_tuning"
    return reg.get(program_name), program_name


def preflight_v2_run_config(cfg: RunConfig, *, anchor: Path | None = None) -> None:
    """Validate v2 run inputs, holdout splittability, pipeline, and program preflight before spawn."""
    run_inputs = _collect_run_inputs(cfg, anchor=anchor)
    if cfg.validation == "holdout":
        ensure_holdout_splittable(run_inputs)
    adapter = RegistryToolAdapter(workspace=anchor)
    pipe = build_declarative_pipeline(
        adapter, inputs=run_inputs, explicit_pipeline=cfg.pipeline, template_name=cfg.template,
    )
    reg = default_registry()
    program, _name = _resolve_v2_program(cfg, reg)
    reg.preflight_program(program, adapter, pipe)


def _parse_cli_overrides(overrides: Mapping[str, Any]) -> dict[str, Any]:
    unknown = set(overrides) - _ALLOWED_CLI_OVERRIDES
    if unknown:
        raise TypeError(f"unexpected keyword argument(s): {sorted(unknown)}")
    return dict(overrides)


def _build_search_request(
    cfg: RunConfig,
    program_name: str,
    pipeline: PipelineSpec,
    locked_map: dict[str, tuple[str, ...]],
    outputs_dir: Path,
    meta_bundle: tuple[int, Path | None, str, str | None, tuple[str, ...]],
) -> SearchRequest:
    eff_max_cycles, eff_anchor, primary_metric, secondary_metric, run_inputs = meta_bundle
    budget = BudgetSpec(
        max_cycles=max(1, eff_max_cycles),
        max_wall_s=max(1.0, float(cfg.budget_max_wall_clock_hours) * 3600.0),
        max_cpu_s=max(1.0, float(cfg.budget_max_cpu_hours) * 3600.0),
        max_concurrency=max(1, int(cfg.max_concurrent_jobs or 2)),
    )
    req_meta: dict[str, Any] = {
        "validation": cfg.validation,
        "disable_heldout": cfg.validation == "none",
    }
    if cfg.variant_table_path is not None:
        req_meta["variant_table_path"] = str(cfg.variant_table_path)
    return SearchRequest(
        run_id=cfg.run_id,
        program_name=program_name,
        pipeline=pipeline,
        inputs=run_inputs,
        output_root=str(outputs_dir),
        budget=budget,
        objective=cfg.objective,
        primary_metric=primary_metric,
        secondary_metric=secondary_metric,
        locked_params=locked_map,
        metadata=req_meta,
        workspace_anchor=str(eff_anchor) if eff_anchor is not None else None,
    )


async def _persist_v2_results(
    cfg: RunConfig,
    report: HarnessReport,
    outputs_dir: Path,
    eff_anchor: Path | None,
    result_ctx: tuple[str, PipelineSpec | None, RegistryToolAdapter | None, HarnessRegistry | None],
) -> None:
    primary_metric, pipeline, adapter, reg = result_ctx
    state: WorldState | None = None
    if await asyncio.to_thread(WorldState.checkpoint_exists, outputs_dir, CHECKPOINT_REL, anchor=eff_anchor):
        state = await asyncio.to_thread(WorldState.load_checkpoint, outputs_dir, CHECKPOINT_REL, anchor=eff_anchor)
    doc = _build_results_doc(
        cfg, report, state, primary_metric=primary_metric, pipeline=pipeline, adapter=adapter,
    )
    if cfg.phases is not None and reg is not None:
        doc["program_metadata"] = _sanitize_json_value(
            build_custom_phases_metadata(cfg.phases, registry=reg).to_dict(),
        )
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    await asyncio.to_thread(
        beneath_io.call_with_anchor,
        eff_anchor,
        beneath_io.write_text_atomic,
        outputs_dir,
        "results.json",
        text,
        mode=0o600,
        mkdir_parents=True,
        sync=True,
    )


def _resolve_split_provider(
    cfg: RunConfig,
    outputs_dir: Path,
    eff_anchor: Path | None,
    override: SplitProvider | None,
    run_inputs: Sequence[str],
) -> SplitProvider:
    if override is not None:
        return override
    if cfg.validation == "holdout":
        ensure_holdout_splittable(run_inputs)
        return SpectrumSplitProvider(
            split_root=outputs_dir / "splits",
            salt=cfg.split_salt or cfg.run_id,
            anchor=eff_anchor,
            feature_path=cfg.feature_path,
        )
    return IdentitySplitProvider()


async def _effective_cycle_limit(outputs_dir: Path, eff_anchor: Path | None, max_cycles: int | None) -> int:
    prior_cycle = 0
    if await asyncio.to_thread(WorldState.checkpoint_exists, outputs_dir, CHECKPOINT_REL, anchor=eff_anchor):
        prior_state = await asyncio.to_thread(
            WorldState.load_checkpoint, outputs_dir, CHECKPOINT_REL, anchor=eff_anchor,
        )
        prior_cycle = prior_state.cycle
    if max_cycles is not None:
        return prior_cycle + max(1, int(max_cycles))
    return max(prior_cycle + 1000, 1000)


async def _ensure_run_started(store: Any, cfg: RunConfig, outputs_dir: Path, eff_anchor: Path | None) -> None:
    await asyncio.to_thread(beneath_io.call_with_anchor, eff_anchor, beneath_io.ensure_root_dir, outputs_dir)
    if await store.get_run(cfg.run_id) is None:
        await store.insert_run(
            cfg.run_id,
            json.dumps(cfg.to_serializable_dict(), default=str),
            state="CREATED",
            outputs_dir=str(outputs_dir),
            thread_id=cfg.thread_id,
        )
    await store.mark_started(cfg.run_id)


async def run_harness_cli(
    cfg: RunConfig,
    store: Any,
    outputs_dir: Path,
    *,
    anchor: str | Path | None = None,
    max_cycles: int | None = None,
    **overrides: Any,
) -> HarnessReport:
    """Assemble and execute a SearchHarness v2 run, persisting reports and mirroring DB state."""
    opts = _parse_cli_overrides(overrides)
    reg: HarnessRegistry = opts.get("registry") or default_registry()
    eff_anchor = Path(anchor) if anchor is not None else None
    adapter: RegistryToolAdapter = opts.get("adapter") or RegistryToolAdapter(workspace=eff_anchor)
    run_inputs = await asyncio.to_thread(_collect_run_inputs, cfg, anchor=eff_anchor)
    split_prov = _resolve_split_provider(cfg, outputs_dir, eff_anchor, opts.get("split_provider"), run_inputs)
    raw_pipeline = await asyncio.to_thread(
        build_declarative_pipeline,
        adapter,
        inputs=run_inputs,
        explicit_pipeline=cfg.pipeline,
        template_name=cfg.template,
    )
    pipeline, locked_map = await asyncio.to_thread(
        apply_fixed_params, raw_pipeline, adapter, cfg.fixed_params, lock_search_when_deconv=cfg.deconv_only_mode,
    )
    program, program_name = _resolve_v2_program(cfg, reg)
    await asyncio.to_thread(reg.preflight_program, program, adapter, pipeline)
    primary_metric, inferred_secondary = await asyncio.to_thread(infer_metric_pair, adapter, pipeline)
    secondary_metric = inferred_secondary if program_name == "param_tuning" else "secondary"

    llm_hook = opts.get("llm_proposer")
    if llm_hook is None and cfg.proposer != "classic" and not bool(opts.get("stub_mode", False)):
        llm_hook = build_llm_proposer(program_metadata=program.metadata)
    if llm_hook is not None:
        program = _attach_llm_proposer(program, llm_hook)

    await _ensure_run_started(store, cfg, outputs_dir, eff_anchor)
    observer = StoreHarnessObserver(store, cfg.run_id, outputs_dir, anchor=eff_anchor)
    await observer.initialize()
    step_exec: StepExecutor = opts.get("step_executor") or ToolServiceStepExecutor(
        workspace=eff_anchor, anchor=eff_anchor,
    )
    harness = SearchHarness(
        adapter=adapter,
        executor=DeclarativePipelineExecutor(adapter=adapter, step_executor=step_exec),
        split_provider=split_prov,
    )
    eff_cycles = await _effective_cycle_limit(outputs_dir, eff_anchor, max_cycles)
    meta_bundle = (eff_cycles, eff_anchor, primary_metric, secondary_metric, run_inputs)
    request = _build_search_request(cfg, program_name, pipeline, locked_map, outputs_dir, meta_bundle)
    report = await harness.run(request, program, observer=observer)
    await _persist_v2_results(cfg, report, outputs_dir, eff_anchor, (primary_metric, pipeline, adapter, reg))
    await _transition_terminal_state(store, cfg.run_id, report.stop_reason, outputs_dir / "results.json")
    return report


__all__ = [
    "StoreHarnessObserver",
    "build_declarative_pipeline",
    "preflight_v2_run_config",
    "run_harness_cli",
    "validate_v2_pipeline_and_fixed",
]
