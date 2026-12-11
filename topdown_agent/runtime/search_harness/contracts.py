"""Typed immutable contracts for the decoupled search harness."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from topdown_agent.path_bounds import check_ident


def _require_mapping(raw: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(raw).__name__}")
    return raw


def _require_nonempty_str(data: Mapping[str, Any], key: str) -> str:
    raw = data.get(key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{key} must be a non-empty string, got {raw!r}")
    return raw


def _require_str_tuple(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = data.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{key} must be a list or tuple of strings, got {type(raw).__name__}")
    if not all(isinstance(x, str) for x in raw):
        raise ValueError(f"{key} entries must all be strings")
    return tuple(raw)


class StopReason(StrEnum):
    """Observable terminal reason for a search harness execution."""

    CONVERGED = "converged"
    BUDGET_EXHAUSTED = "budget_exhausted"
    USER_ABORTED = "user_aborted"
    PAUSED = "paused"
    DEGRADED_LIMIT = "degraded_limit"
    FAILED = "failed"


class TrialStatus(StrEnum):
    """Execution outcome status of a single search trial."""

    OK = "ok"
    FAILED = "failed"
    INCOMPARABLE = "incomparable"
    SKIPPED = "skipped"


class VerdictKind(StrEnum):
    """Decision emitted by a CascadeJudge stage."""

    SCREENED = "screened"
    ADOPTED = "adopted"
    REJECTED = "rejected"
    INCOMPARABLE = "incomparable"


@dataclass(frozen=True, slots=True)
class TuneParamsAction:
    """Propose parameter overrides for a declarative pipeline step."""

    step_id: str
    params: dict[str, Any]
    rationale: str = ""
    kind: Literal["tune_params"] = "tune_params"


@dataclass(frozen=True, slots=True)
class GenerateModTableAction:
    """Propose generating a candidate modification table for a step."""

    step_id: str
    modifications: tuple[dict[str, Any], ...]
    output_name: str
    rationale: str = ""
    kind: Literal["generate_mod_table"] = "generate_mod_table"


@dataclass(frozen=True, slots=True)
class BuildVariantFastaAction:
    """Propose synthesizing a sequence-variant FASTA database."""

    base_fasta: str
    variants: tuple[dict[str, Any], ...]
    output_name: str
    rationale: str = ""
    kind: Literal["build_variant_fasta"] = "build_variant_fasta"


@dataclass(frozen=True, slots=True)
class SwitchPipelineAction:
    """Propose switching to another declarative pipeline definition."""

    pipeline_id: str
    reason: str = ""
    kind: Literal["switch_pipeline"] = "switch_pipeline"


@dataclass(frozen=True, slots=True)
class RunAnalysisAction:
    """Propose invoking a registered analyzer on an existing artifact."""

    analyzer_id: str
    artifact_rel: str
    params: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    kind: Literal["run_analysis"] = "run_analysis"


Action = (
    TuneParamsAction
    | GenerateModTableAction
    | BuildVariantFastaAction
    | SwitchPipelineAction
    | RunAnalysisAction
)


def action_to_dict(action: Action) -> dict[str, Any]:
    """Serialize any discriminated Action union member into a plain JSON mapping."""
    if isinstance(action, TuneParamsAction):
        return {
            "kind": action.kind,
            "step_id": action.step_id,
            "params": dict(action.params),
            "rationale": action.rationale,
        }
    if isinstance(action, GenerateModTableAction):
        return {
            "kind": action.kind,
            "step_id": action.step_id,
            "modifications": [dict(m) for m in action.modifications],
            "output_name": action.output_name,
            "rationale": action.rationale,
        }
    if isinstance(action, BuildVariantFastaAction):
        return {
            "kind": action.kind,
            "base_fasta": action.base_fasta,
            "variants": [dict(v) for v in action.variants],
            "output_name": action.output_name,
            "rationale": action.rationale,
        }
    if isinstance(action, SwitchPipelineAction):
        return {"kind": action.kind, "pipeline_id": action.pipeline_id, "reason": action.reason}
    return {
        "kind": action.kind,
        "analyzer_id": action.analyzer_id,
        "artifact_rel": action.artifact_rel,
        "params": dict(action.params),
        "rationale": action.rationale,
    }


def action_from_dict(data: dict[str, Any]) -> Action:
    """Deserialize a plain mapping into a typed Action union member."""
    kind = data.get("kind")
    if kind == "tune_params":
        return TuneParamsAction(
            step_id=str(data["step_id"]),
            params=dict(data.get("params") or {}),
            rationale=str(data.get("rationale") or ""),
        )
    if kind == "generate_mod_table":
        return GenerateModTableAction(
            step_id=str(data["step_id"]),
            modifications=tuple(dict(m) for m in (data.get("modifications") or ())),
            output_name=str(data["output_name"]),
            rationale=str(data.get("rationale") or ""),
        )
    if kind == "build_variant_fasta":
        return BuildVariantFastaAction(
            base_fasta=str(data["base_fasta"]),
            variants=tuple(dict(v) for v in (data.get("variants") or ())),
            output_name=str(data["output_name"]),
            rationale=str(data.get("rationale") or ""),
        )
    if kind == "switch_pipeline":
        return SwitchPipelineAction(
            pipeline_id=str(data["pipeline_id"]),
            reason=str(data.get("reason") or ""),
        )
    if kind == "run_analysis":
        return RunAnalysisAction(
            analyzer_id=str(data["analyzer_id"]),
            artifact_rel=str(data["artifact_rel"]),
            params=dict(data.get("params") or {}),
            rationale=str(data.get("rationale") or ""),
        )
    raise ValueError(f"unknown action kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class SearchAxis:
    """Tunable parameter axis derived declaratively from a tool ParamDef."""

    step_id: str
    name: str
    value_type: Literal["str", "int", "float", "bool", "enum", "str_list"]
    default: Any = None
    min_value: float | None = None
    max_value: float | None = None
    exclusive_min: bool = False
    enum_values: tuple[str | int, ...] = ()
    locked: bool = False
    effect: str = ""
    description: str = ""


@dataclass(frozen=True, slots=True)
class PipelineStepSpec:
    """Declarative step binding using capabilities and families rather than hardcoded tool names."""

    step_id: str
    required_capabilities: tuple[str, ...] = ()
    required_families: tuple[str, ...] = ()
    tool_name: str | None = None
    base_params: dict[str, Any] = field(default_factory=dict)
    locked_params: tuple[str, ...] = ()
    input_from: tuple[str, ...] = ()
    static_inputs: tuple[str, ...] = ()
    analyzer_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize PipelineStepSpec to a plain JSON-compatible mapping."""
        return {
            "step_id": self.step_id,
            "required_capabilities": list(self.required_capabilities),
            "required_families": list(self.required_families),
            "tool_name": self.tool_name,
            "base_params": dict(self.base_params),
            "locked_params": list(self.locked_params),
            "input_from": list(self.input_from),
            "static_inputs": list(self.static_inputs),
            "analyzer_ids": list(self.analyzer_ids),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineStepSpec:
        """Deserialize a PipelineStepSpec from a plain mapping, failing closed on invalid shapes."""
        doc = _require_mapping(data, "PipelineStepSpec")
        step_id = _require_nonempty_str(doc, "step_id")
        check_ident(step_id, what="step_id")
        raw_tool = doc.get("tool_name")
        if raw_tool is not None and (not isinstance(raw_tool, str) or not raw_tool.strip()):
            raise ValueError(f"tool_name must be a non-empty string or None, got {raw_tool!r}")
        raw_base = doc.get("base_params")
        base_params: dict[str, Any] = {}
        if raw_base is not None:
            base_map = _require_mapping(raw_base, "base_params")
            if not all(isinstance(k, str) for k in base_map):
                raise ValueError("base_params keys must all be strings")
            base_params = dict(base_map)
        return cls(
            step_id=step_id,
            required_capabilities=_require_str_tuple(doc, "required_capabilities"),
            required_families=_require_str_tuple(doc, "required_families"),
            tool_name=raw_tool,
            base_params=base_params,
            locked_params=_require_str_tuple(doc, "locked_params"),
            input_from=_require_str_tuple(doc, "input_from"),
            static_inputs=_require_str_tuple(doc, "static_inputs"),
            analyzer_ids=_require_str_tuple(doc, "analyzer_ids"),
        )


@dataclass(frozen=True, slots=True)
class PipelineSpec:
    """Ordered declarative pipeline composed of capability-addressed steps."""

    pipeline_id: str
    steps: tuple[PipelineStepSpec, ...]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize PipelineSpec to a plain JSON-compatible mapping."""
        return {
            "pipeline_id": self.pipeline_id,
            "steps": [step.to_dict() for step in self.steps],
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PipelineSpec:
        """Deserialize a PipelineSpec from a plain mapping, failing closed on invalid specs."""
        doc = _require_mapping(data, "PipelineSpec")
        pipeline_id = _require_nonempty_str(doc, "pipeline_id")
        raw_steps = doc.get("steps")
        if not isinstance(raw_steps, (list, tuple)) or not raw_steps:
            raise ValueError(f"pipeline {pipeline_id!r} must contain a non-empty list of steps")
        steps = tuple(PipelineStepSpec.from_dict(item) for item in raw_steps)
        raw_desc = doc.get("description")
        if raw_desc is not None and not isinstance(raw_desc, str):
            raise ValueError(f"description must be a string, got {type(raw_desc).__name__}")
        return cls(pipeline_id=pipeline_id, steps=steps, description=raw_desc or "")


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """Structured scientific evidence with mandatory provenance back to a trial and artifact."""

    evidence_id: str
    kind: str
    source_trial_id: str
    payload: dict[str, Any]
    confidence: float
    artifact_rel: str

    def __post_init__(self) -> None:
        if not self.evidence_id or not self.evidence_id.strip():
            raise ValueError("evidence_id must be non-empty")
        if not self.kind or not self.kind.strip():
            raise ValueError("kind must be non-empty")
        if not self.source_trial_id or not self.source_trial_id.strip():
            raise ValueError("source_trial_id must be non-empty")
        if not self.artifact_rel or not self.artifact_rel.strip():
            raise ValueError("artifact_rel must be non-empty")
        if not math.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be finite within [0.0, 1.0], got {self.confidence!r}")


@dataclass(frozen=True, slots=True)
class EvidenceBundle:
    """Collection of EvidenceRecord entries emitted by a trial or analyzer."""

    records: tuple[EvidenceRecord, ...] = ()
    summary: str = ""


@dataclass(frozen=True, slots=True)
class JudgeVerdict:
    """Structured verdict emitted by a CascadeJudge."""

    kind: VerdictKind
    adopted_by: str | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CascadeResult:
    """Outcome of a screen, selection, or held-out evaluation stage."""

    verdict: JudgeVerdict
    incumbent_trial_id: str | None = None
    candidate_trial_id: str | None = None
    stage: Literal["screen", "selection", "heldout"] = "selection"
    adopted: bool = False


@dataclass(frozen=True, slots=True)
class TrialNode:
    """Single node in the search trial tree."""

    trial_id: str
    parent_id: str | None
    phase: str
    cycle: int
    split: str
    action: Action
    config: dict[str, dict[str, Any]]
    metrics: dict[str, float]
    artifacts: dict[str, str]
    verdict: JudgeVerdict | None = None
    status: TrialStatus = TrialStatus.OK
    elapsed_s: float = 0.0
    error: str | None = None
    paired_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pipeline_id: str = ""
    inputs: tuple[str, ...] = ()
    authorized_file_params: dict[str, tuple[str, ...]] = field(default_factory=dict)


def is_incomparable(trial: TrialNode) -> bool:
    """Unified comparability predicate shared by judges, archives, and WorldState."""
    if trial.status is TrialStatus.INCOMPARABLE:
        return True
    if trial.verdict is not None and trial.verdict.kind is VerdictKind.INCOMPARABLE:
        return True
    if "incomparable" in trial.metrics:
        flag = float(trial.metrics["incomparable"])
        return not math.isfinite(flag) or flag > 0.0
    return False


@dataclass(frozen=True, slots=True)
class PhaseSpec:
    """Declarative phase descriptor for multi-stage CompositeProgram execution."""

    phase_id: str
    program_name: str
    budget_weight: float = 1.0
    required_capabilities: tuple[str, ...] = ()
    objective: str = "balanced"
    description: str = ""

    def __post_init__(self) -> None:
        if not self.phase_id.strip():
            raise ValueError("phase_id must be non-empty")
        if not self.program_name.strip():
            raise ValueError("program_name must be non-empty")
        if not math.isfinite(self.budget_weight) or self.budget_weight <= 0.0:
            raise ValueError(f"budget_weight must be positive, got {self.budget_weight!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize PhaseSpec to a plain JSON-compatible mapping."""
        return {
            "phase_id": self.phase_id,
            "program_name": self.program_name,
            "budget_weight": float(self.budget_weight),
            "required_capabilities": list(self.required_capabilities),
            "objective": self.objective,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PhaseSpec:
        """Deserialize a PhaseSpec from a plain mapping, failing closed on invalid fields."""
        doc = _require_mapping(data, "PhaseSpec")
        phase_id = _require_nonempty_str(doc, "phase_id")
        program_name = _require_nonempty_str(doc, "program_name")
        raw_weight = doc.get("budget_weight", 1.0)
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
            raise ValueError(f"budget_weight must be numeric, got {raw_weight!r}")
        raw_obj = doc.get("objective", "balanced")
        if not isinstance(raw_obj, str) or not raw_obj.strip():
            raise ValueError(f"objective must be a non-empty string, got {raw_obj!r}")
        raw_desc = doc.get("description", "")
        if raw_desc is not None and not isinstance(raw_desc, str):
            raise ValueError(f"description must be a string, got {type(raw_desc).__name__}")
        return cls(
            phase_id=phase_id,
            program_name=program_name,
            budget_weight=float(raw_weight),
            required_capabilities=_require_str_tuple(doc, "required_capabilities"),
            objective=raw_obj,
            description=raw_desc or "",
        )


@dataclass(frozen=True, slots=True)
class ProgramMetadata:
    """Public metadata exposed to API and UI layers for dynamic discovery."""

    name: str
    title: str
    description: str
    required_capabilities: tuple[str, ...] = ()
    required_families: tuple[str, ...] = ()
    supported_objectives: tuple[str, ...] = ("balanced", "depth", "annotation")
    phases: tuple[PhaseSpec, ...] = ()
    version: str = "1"
    supported_actions: tuple[str, ...] = ("tune_params",)
    metric_dimensions: tuple[str, ...] = ()
    phase_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.phases and not self.phase_names:
            object.__setattr__(self, "phase_names", tuple(p.phase_id for p in self.phases))

    def to_dict(self) -> dict[str, Any]:
        """Serialize ProgramMetadata for API/UI discovery."""
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "required_capabilities": list(self.required_capabilities),
            "required_families": list(self.required_families),
            "supported_objectives": list(self.supported_objectives),
            "phases": [p.to_dict() for p in self.phases],
            "phase_names": list(self.phase_names),
            "version": self.version,
            "supported_actions": list(self.supported_actions),
            "metric_dimensions": list(self.metric_dimensions),
        }


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    """Hard execution budget enforced deterministically by the harness."""

    max_cycles: int = 10
    max_wall_s: float = 3600.0
    max_cpu_s: float = 7200.0
    validation_reserve_ratio: float = 0.2
    max_concurrency: int = 2

    def __post_init__(self) -> None:
        if self.max_cycles < 1:
            raise ValueError(f"max_cycles must be >= 1, got {self.max_cycles}")
        if not math.isfinite(self.max_wall_s) or self.max_wall_s <= 0.0:
            raise ValueError(f"max_wall_s must be finite and > 0, got {self.max_wall_s!r}")
        if not math.isfinite(self.max_cpu_s) or self.max_cpu_s <= 0.0:
            raise ValueError(f"max_cpu_s must be finite and > 0, got {self.max_cpu_s!r}")
        if not (0.0 <= self.validation_reserve_ratio <= 0.9):
            raise ValueError(
                f"validation_reserve_ratio must be in [0.0, 0.9], got {self.validation_reserve_ratio}"
            )
        if self.max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {self.max_concurrency}")


@dataclass(frozen=True, slots=True)
class SearchRequest:
    """Immutable launch specification for a search harness run."""

    run_id: str
    program_name: str
    pipeline: PipelineSpec
    inputs: tuple[str, ...]
    output_root: str
    budget: BudgetSpec = field(default_factory=BudgetSpec)
    objective: str = "balanced"
    primary_metric: str = "primary"
    secondary_metric: str | None = "secondary"
    locked_params: dict[str, tuple[str, ...]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    workspace_anchor: str | None = None


@dataclass(frozen=True, slots=True)
class HarnessReport:
    """Final persisted report summarizing a completed or stopped search run."""

    run_id: str
    program_name: str
    stop_reason: StopReason
    incumbent_trial_id: str | None
    best_config: dict[str, dict[str, Any]]
    elites: dict[str, str]
    heldout_result: CascadeResult | None
    total_trials: int
    cycles_completed: int
    elapsed_s: float
    degraded_cycles: int
    evidence_count: int
    checkpoint_rel: str
    report_rel: str
    summary: str = ""
