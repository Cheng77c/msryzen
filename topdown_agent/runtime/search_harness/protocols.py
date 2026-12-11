"""Stable Protocol interfaces and step-execution exchange records."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from .contracts import (
    Action,
    CascadeResult,
    EvidenceRecord,
    PipelineSpec,
    PipelineStepSpec,
    ProgramMetadata,
    SearchAxis,
    SearchRequest,
    TrialNode,
    TrialStatus,
)

if TYPE_CHECKING:
    from .world_state import WorldState


@dataclass(frozen=True, slots=True)
class ParsedResult:
    """Normalized metrics, paired keys, and evidence parsed from tool outputs."""

    metrics: dict[str, float] = field(default_factory=dict)
    paired_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    evidence: tuple[EvidenceRecord, ...] = ()
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StepExecutionRequest:
    """Typed request passed to a StepExecutor implementation."""

    step_id: str
    tool_name: str
    params: dict[str, Any]
    inputs: tuple[str, ...]
    split: str
    work_dir: Path
    anchor: str | None = None


@dataclass(frozen=True, slots=True)
class StepExecutionOutcome:
    """Typed result returned by a StepExecutor for a single step."""

    step_id: str
    tool_name: str
    status: Literal["ok", "failed", "incomparable"] = "ok"
    output_files: tuple[str, ...] = ()
    metrics: dict[str, float] = field(default_factory=dict)
    paired_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    evidence: tuple[EvidenceRecord, ...] = ()
    elapsed_s: float = 0.0
    cached: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PipelineOutcome:
    """Aggregated outcome of executing an entire declarative pipeline."""

    status: TrialStatus
    metrics: dict[str, float]
    artifacts: dict[str, str]
    paired_keys: dict[str, tuple[str, ...]] = field(default_factory=dict)
    evidence: tuple[EvidenceRecord, ...] = ()
    step_outcomes: tuple[StepExecutionOutcome, ...] = ()
    cache_hits: int = 0
    elapsed_s: float = 0.0
    error: str | None = None


@runtime_checkable
class ResultParser(Protocol):
    """Parses one tool output artifact into normalized metrics and evidence."""

    def parse(self, artifact_path: Path, *, context: Mapping[str, Any] | None = None) -> ParsedResult: ...


@runtime_checkable
class StepExecutor(Protocol):
    """Executes one resolved tool step asynchronously."""

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome: ...


@dataclass(frozen=True, slots=True)
class ActionContext:
    """Execution context supplied to ActionHandler.resolve off the event loop."""

    trial_id: str
    base_config: Mapping[str, Mapping[str, Any]]
    pipeline: PipelineSpec
    inputs: tuple[str, ...]
    work_dir: Path
    workspace_anchor: str | None
    state: WorldState


@dataclass(frozen=True, slots=True)
class ActionResolution:
    """Resolved pipeline, parameter config, inputs, and optional direct outcome for an Action."""

    config: dict[str, dict[str, Any]]
    pipeline: PipelineSpec
    authorized_file_params: dict[str, tuple[str, ...]] = field(default_factory=dict)
    inputs: tuple[str, ...] | None = None
    direct_outcome: PipelineOutcome | None = None
    extra_metrics: dict[str, float] = field(default_factory=dict)
    extra_evidence: tuple[EvidenceRecord, ...] = ()


@runtime_checkable
class ActionHandler(Protocol):
    """Translates one Action kind into a validated execution plan or direct outcome."""

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution: ...


@runtime_checkable
class SplitProvider(Protocol):
    """Provides isolated dataset inputs for selection, held-out, or full splits."""

    async def resolve_inputs(
        self,
        inputs: tuple[str, ...],
        split: str,
        work_dir: Path,
    ) -> tuple[str, ...]: ...


@runtime_checkable
class ToolAdapter(Protocol):
    """Declarative capability discovery and parameter validation boundary."""

    def get_spec(self, tool_name: str) -> Any: ...

    def resolve_step_tool(self, step: PipelineStepSpec) -> str: ...

    def validate_pipeline(self, pipeline: PipelineSpec) -> None: ...

    def discover_axes(
        self,
        pipeline: PipelineSpec,
        *,
        locked: Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[SearchAxis, ...]: ...

    def validate_params(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        locked: tuple[str, ...] = (),
        base_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...


@runtime_checkable
class Policy(Protocol):
    """Proposes candidate actions from folded world state and tunable axes."""

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]: ...


@runtime_checkable
class CascadeJudge(Protocol):
    """Immutable multi-stage statistical evaluator for search trials."""

    def screen(self, baseline: TrialNode | None, candidate: TrialNode) -> CascadeResult: ...

    def evaluate_selection(
        self,
        incumbent: TrialNode | None,
        candidate: TrialNode,
        *,
        baseline: TrialNode | None = None,
    ) -> CascadeResult: ...

    def evaluate_heldout(
        self,
        baseline: TrialNode,
        incumbent: TrialNode,
        *,
        baseline_selection: TrialNode | None = None,
        incumbent_selection: TrialNode | None = None,
    ) -> CascadeResult: ...


@runtime_checkable
class SearchProgram(Protocol):
    """Pluggable search strategy bound to policies, judge, and elite dimensions."""

    @property
    def metadata(self) -> ProgramMetadata: ...

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy: ...

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy: ...

    def build_judge(self, request: SearchRequest) -> CascadeJudge: ...

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]: ...


@runtime_checkable
class HarnessObserver(Protocol):
    """Observer and control-signal bridge for pause, abort, and user steering."""

    async def on_event(self, event: str, payload: Mapping[str, Any]) -> None: ...

    def should_pause(self) -> bool: ...

    def should_abort(self) -> bool: ...

    def drain_steering(self) -> tuple[str, ...]: ...
