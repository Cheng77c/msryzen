"""Truncation boundary profiling, cleavage motif enrichment, and lineage plugin."""
from __future__ import annotations

import stat
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.common import jsonio
from topdown_agent.path_bounds import check_ident
from topdown_agent.service import beneath_io

from ..contracts import (
    Action,
    ProgramMetadata,
    RunAnalysisAction,
    SearchAxis,
    SearchRequest,
    TrialStatus,
    TuneParamsAction,
)
from ..judges import JudgeConfig, PairedMetricCascadeJudge
from ..protocols import (
    ActionContext,
    ActionHandler,
    ActionResolution,
    CascadeJudge,
    PipelineOutcome,
    Policy,
    ResultParser,
    ToolAdapter,
)
from ..service_executor import UnsupportedActionError
from ..world_state import WorldState
from ._truncation_parser import _NTERM_FORMS, _PROTEOFORM_TYPES, TruncationEvidenceParser

_TRUNC_AXIS_KEYWORDS = ("proteoform_type", "n_terminal_form", "truncat", "cleav", "termini", "terminal_form")
_ANALYZER_IDS = frozenset({"truncation_profiling", "truncation_profile"})

__all__ = [
    "TruncationAnalysisActionHandler",
    "TruncationEvidenceParser",
    "TruncationProfilingPolicy",
    "TruncationProfilingProgram",
]


def _candidate_artifact_roots(
    parts: tuple[str, ...],
    context: ActionContext,
    source_trial_id: str | None,
) -> list[Path]:
    roots: list[Path] = [context.work_dir]
    if context.work_dir.parent.name != "trials":
        return roots
    # Only allow output_root lookup for explicitly scoped trials/<valid_trial_id>/... paths.
    if len(parts) >= 3 and parts[0] == "trials":
        check_ident(parts[1], what="trial_id")
        roots.append(context.work_dir.parent.parent)
    if source_trial_id:
        check_ident(source_trial_id, what="source_trial_id")
        roots.append(context.work_dir.parent / source_trial_id)
    return roots


def _locate_confined_artifact(
    rel: str,
    context: ActionContext,
    source_trial_id: str | None,
) -> tuple[Path, Path]:
    parts = beneath_io.split_rel(rel)
    if context.workspace_anchor is not None:
        anchor_check_root = (
            context.work_dir.parent.parent if context.work_dir.parent.name == "trials" else context.work_dir
        )
        with beneath_io.open_root(anchor_check_root, anchor=context.workspace_anchor):
            pass
    for root in _candidate_artifact_roots(parts, context, source_trial_id):
        try:
            st = beneath_io.call_with_anchor(
                context.workspace_anchor, beneath_io.stat_entry, root, rel, follow=False,
            )
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise beneath_io.BeneathPathError(f"artifact symlink refused: {rel!r}")
        if not stat.S_ISREG(st.st_mode):
            raise beneath_io.BeneathPathError(f"artifact is not a regular file: {rel!r}")
        return root, root / rel
    raise FileNotFoundError(f"artifact {rel!r} not found beneath confined run roots")


class TruncationAnalysisActionHandler:
    """ActionHandler for RunAnalysisAction returning direct_outcome without re-running search."""

    def __init__(self, *, parser: TruncationEvidenceParser | None = None) -> None:
        self._parser = parser if parser is not None else TruncationEvidenceParser()

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        if not isinstance(action, RunAnalysisAction):
            raise UnsupportedActionError(f"TruncationAnalysisActionHandler cannot handle {action.kind!r}")
        if action.analyzer_id not in _ANALYZER_IDS:
            raise UnsupportedActionError(f"unsupported analyzer_id {action.analyzer_id!r}")
        rel = "/".join(beneath_io.split_rel(action.artifact_rel))
        src_tid = str(action.params.get("source_trial_id") or "") or None
        t0 = time.monotonic()
        root, artifact_path = _locate_confined_artifact(rel, context, src_tid)
        parsed = self._parser.parse(
            artifact_path,
            context={
                "root": root,
                "anchor": context.workspace_anchor,
                "source_trial_id": context.trial_id,
                "artifact_rel": rel,
            },
        )
        direct = PipelineOutcome(
            status=TrialStatus.OK,
            metrics=parsed.metrics,
            artifacts={"truncation_analysis": rel},
            paired_keys=parsed.paired_keys,
            evidence=parsed.evidence,
            elapsed_s=time.monotonic() - t0,
        )
        return ActionResolution(
            config={s: dict(p) for s, p in context.base_config.items()},
            pipeline=context.pipeline,
            direct_outcome=direct,
        )


def _action_signature(action: Action) -> str:
    if isinstance(action, RunAnalysisAction):
        return jsonio.dumps(
            {"kind": action.kind, "analyzer_id": action.analyzer_id, "artifact_rel": action.artifact_rel},
            sort_keys=True,
            ensure_ascii=True,
        )
    if isinstance(action, TuneParamsAction):
        return jsonio.dumps(
            {"kind": action.kind, "step_id": action.step_id, "params": dict(action.params)},
            sort_keys=True,
            ensure_ascii=True,
        )
    return jsonio.dumps({"kind": action.kind}, sort_keys=True, ensure_ascii=True)


def _truncation_axis_candidates(axis: SearchAxis, current: Any) -> list[Any]:
    desc_upper = axis.description.upper()
    if axis.value_type == "bool":
        return [not bool(current)]
    if axis.value_type == "enum" or axis.enum_values:
        return [v for v in axis.enum_values if v != current]
    if axis.value_type == "str":
        if all(tok in desc_upper for tok in _PROTEOFORM_TYPES):
            all_types = ",".join(_PROTEOFORM_TYPES)
            return [v for v in (all_types, "COMPLETE,PREFIX,SUFFIX") if v != current]
        if all(tok in desc_upper for tok in _NTERM_FORMS):
            all_forms = ",".join(_NTERM_FORMS)
            return [v for v in (all_forms, "NONE,NME,NME_ACETYLATION") if v != current]
    return []


_PRSM_ARTIFACT_SUFFIXES = ("_prsm.tsv", "_prsm_single.tsv")


def _is_prsm_artifact(key: str, path_str: str) -> bool:
    return key.endswith(":prsm_table") or path_str.lower().endswith(_PRSM_ARTIFACT_SUFFIXES)


def _ordered_trial_tsv_artifacts(trial: Any) -> list[tuple[str, str]]:
    preferred: list[tuple[str, str]] = []
    fallback: list[tuple[str, str]] = []
    for key, raw_path in trial.artifacts.items():
        key_str, path_str = str(key), str(raw_path)
        if not path_str.lower().endswith(".tsv") or _is_prsm_artifact(key_str, path_str):
            continue
        rel = path_str if path_str.startswith("trials/") else f"trials/{trial.trial_id}/{key_str}/{path_str}"
        if key_str.endswith((":proteoform_table", ":truncation_evidence")):
            preferred.append((key_str, rel))
        else:
            fallback.append((key_str, rel))
    return preferred if preferred else fallback


def _propose_pending_analysis(
    trials: tuple[Any, ...],
    tried: set[str],
    phase: str,
    cycle: int,
) -> list[Action]:
    for trial in reversed(trials):
        if trial.status is not TrialStatus.OK or isinstance(trial.action, RunAnalysisAction):
            continue
        for _key, artifact_rel in _ordered_trial_tsv_artifacts(trial):
            act = RunAnalysisAction(
                analyzer_id="truncation_profiling",
                artifact_rel=artifact_rel,
                params={"source_trial_id": trial.trial_id},
                rationale=f"{phase} cycle {cycle}: profile truncation boundaries on {trial.trial_id}",
            )
            if _action_signature(act) not in tried:
                return [act]
    return []


def _propose_truncation_tuning(
    axes: tuple[SearchAxis, ...],
    inc_cfg: Mapping[str, Mapping[str, Any]],
    tried: set[str],
    phase: str,
    cycle: int,
) -> list[Action]:
    proposals: list[Action] = []
    for axis in axes:
        if axis.locked:
            continue
        haystack = f"{axis.name} {axis.description}".lower()
        if not any(kw in haystack for kw in _TRUNC_AXIS_KEYWORDS):
            continue
        cur = inc_cfg.get(axis.step_id, {}).get(axis.name, axis.default)
        for val in _truncation_axis_candidates(axis, cur):
            tune_act = TuneParamsAction(
                step_id=axis.step_id,
                params={axis.name: val},
                rationale=f"{phase} cycle {cycle}: explore truncation axis {axis.step_id}.{axis.name}={val!r}",
            )
            if _action_signature(tune_act) not in tried:
                proposals.append(tune_act)
    return proposals


class TruncationProfilingPolicy:
    """Proposes direct RunAnalysisAction on existing TSVs and declarative truncation-axis tuning."""

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        trials = state.query_trials(split="selection")
        tried = {_action_signature(t.action) for t in trials}
        candidates = _propose_pending_analysis(trials, tried, phase, cycle)
        inc = state.get_trial(state.incumbent_id)
        inc_cfg = inc.config if inc is not None else {}
        candidates.extend(_propose_truncation_tuning(axes, inc_cfg, tried, phase, cycle))
        return tuple(candidates[:max_candidates])


class TruncationProfilingProgram:
    """Decoupled SearchProgram for proteoform truncation profiling and cleavage analysis."""

    def __init__(
        self,
        *,
        target_metric: str = "truncated_proteoform_count",
        max_primary_loss_ratio: float = 0.05,
        require_paired_stats: bool = True,
    ) -> None:
        self._target_metric = target_metric
        self._max_primary_loss_ratio = max_primary_loss_ratio
        self._require_paired_stats = require_paired_stats
        self._metadata = ProgramMetadata(
            name="truncation_profiling",
            title="Truncation & Cleavage Profiling",
            description="Proteoform boundary classification, cleavage motif enrichment, and per-protein lineages.",
            supported_objectives=("annotation", "balanced", "depth"),
            supported_actions=("run_analysis", "tune_params"),
            metric_dimensions=("truncated_proteoform_count", "cleavage_site_count", "proteoform_pass_count"),
        )

    @property
    def metadata(self) -> ProgramMetadata:
        return self._metadata

    def action_handlers(self, adapter: ToolAdapter | None = None) -> dict[str, ActionHandler]:
        del adapter
        return {"run_analysis": TruncationAnalysisActionHandler()}

    def extra_parsers(self) -> dict[str, ResultParser]:
        """Declare TruncationEvidenceParser so SearchHarness mounts it alongside built-in analyzers."""
        return {"proteoform_table": TruncationEvidenceParser()}

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        del adapter, request
        return TruncationProfilingPolicy()

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        del adapter, request
        return TruncationProfilingPolicy()

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        if request.objective not in self._metadata.supported_objectives:
            raise ValueError(f"unsupported objective for truncation_profiling: {request.objective!r}")
        primary = "proteoform_pass_count" if request.primary_metric == "primary" else request.primary_metric
        secondary = (
            self._target_metric
            if request.secondary_metric in (None, "secondary")
            else request.secondary_metric
        )
        loss_ratio = float(request.metadata.get("max_primary_loss_ratio", self._max_primary_loss_ratio))
        require_paired = bool(request.metadata.get("require_paired_stats", self._require_paired_stats))
        return PairedMetricCascadeJudge(
            JudgeConfig(
                objective=request.objective,  # type: ignore[arg-type]  # validated against supported_objectives
                primary_metric=primary,
                secondary_metric=secondary,
                max_primary_loss_ratio=loss_ratio,
                require_paired_stats=require_paired,
            )
        )

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        dims = {
            "depth": "proteoform_pass_count",
            "truncation": "truncated_proteoform_count",
            "cleavage_sites": "cleavage_site_count",
        }
        extra = request.metadata.get("elite_dimensions")
        if isinstance(extra, Mapping):
            for dim, metric in extra.items():
                dims[str(dim)] = str(metric)
        return dims
