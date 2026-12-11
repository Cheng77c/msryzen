"""Decoupled coordinate-exploration parameter tuning plugin."""
from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from topdown_agent.common import jsonio

from ..contracts import (
    Action,
    ProgramMetadata,
    SearchAxis,
    SearchRequest,
    TuneParamsAction,
)
from ..judges import JudgeConfig, PairedMetricCascadeJudge
from ..protocols import CascadeJudge, Policy, ResultParser, ToolAdapter
from ..world_state import WorldState
from ._ic_parser import IcEvidenceParser
from ._ptm_parser import PtmEvidenceParser

ProposerHook = Callable[[dict[str, Any], tuple[SearchAxis, ...], int], Awaitable[Sequence[Action]]]


def _config_signature(config: Mapping[str, Mapping[str, Any]]) -> str:
    return jsonio.dumps({k: dict(v) for k, v in config.items()}, sort_keys=True, ensure_ascii=True)


def _clamp_numeric(axis: SearchAxis, val: float) -> float | int:
    lo = axis.min_value
    hi = axis.max_value
    if axis.value_type == "int":
        rounded = int(round(val))
        if lo is not None:
            lo_int = math.floor(lo) + 1 if axis.exclusive_min else math.ceil(lo)
            rounded = max(rounded, lo_int)
        if hi is not None:
            rounded = min(rounded, math.floor(hi))
        return rounded
    if lo is not None:
        val = max(val, lo + (1e-6 if axis.exclusive_min else 0.0))
    if hi is not None:
        val = min(val, hi)
    return round(float(val), 6)


def _axis_candidates(axis: SearchAxis, current: Any) -> list[Any]:
    if axis.value_type == "bool":
        return [not bool(current)]
    if axis.value_type == "enum" or axis.enum_values:
        return [v for v in axis.enum_values if v != current]
    if axis.value_type == "int":
        base = int(current if current is not None else (axis.default or 0))
        probes = [base - 1, base + 1, base * 2 if base > 0 else 2]
        return list(dict.fromkeys(_clamp_numeric(axis, p) for p in probes if _clamp_numeric(axis, p) != base))
    if axis.value_type == "float":
        base = float(current if current is not None else (axis.default or 1.0))
        probes = [base * 0.5, base * 1.5, base * 0.25, base * 2.0]
        return list(dict.fromkeys(_clamp_numeric(axis, p) for p in probes if _clamp_numeric(axis, p) != base))
    return []


class DeterministicCoordinatePolicy:
    """Zero-hardcoding coordinate explorer over unlocked SearchAxes."""

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        """Generate up to *max_candidates* untried single-axis perturbations around incumbent."""
        inc = state.get_trial(state.incumbent_id)
        inc_cfg = inc.config if inc is not None else {}
        tried = {_config_signature(t.config) for t in state.query_trials(split="selection")}
        # Round-robin across axes so every pipeline step is probed before exhausting one axis.
        axis_queues: list[tuple[SearchAxis, list[Any]]] = []
        for axis in axes:
            if axis.locked:
                continue
            cur_val = inc_cfg.get(axis.step_id, {}).get(axis.name, axis.default)
            cands = _axis_candidates(axis, cur_val)
            if cands:
                axis_queues.append((axis, cands))
        proposals: list[Action] = []
        depth = 0
        while axis_queues and len(proposals) < max_candidates:
            progressed = False
            for axis, cands in axis_queues:
                if depth >= len(cands):
                    continue
                progressed = True
                cand_val = cands[depth]
                trial_cfg = {s: dict(p) for s, p in inc_cfg.items()}
                trial_cfg.setdefault(axis.step_id, {})[axis.name] = cand_val
                sig = _config_signature(trial_cfg)
                if sig in tried:
                    continue
                tried.add(sig)
                proposals.append(
                    TuneParamsAction(
                        step_id=axis.step_id,
                        params={axis.name: cand_val},
                        rationale=f"{phase} cycle {cycle}: explore {axis.step_id}.{axis.name}={cand_val!r}",
                    )
                )
                if len(proposals) >= max_candidates:
                    return tuple(proposals)
            if not progressed:
                break
            depth += 1
        return tuple(proposals)


class _HookedProposerPolicy:
    """Bridges an optional async external/LLM proposer callable to the Policy protocol."""

    def __init__(self, proposer: ProposerHook) -> None:
        self._proposer = proposer

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        context = state.fold_context()
        context["phase"] = phase
        context["cycle"] = cycle
        proposed = await self._proposer(context, axes, max_candidates)
        return tuple(proposed[:max_candidates])


class ParamTuningProgram:
    """Declarative parameter-tuning plugin decoupled from any specific tool or workflow."""

    def __init__(
        self,
        *,
        proposer: ProposerHook | None = None,
        require_paired_stats: bool = True,
    ) -> None:
        self._proposer = proposer
        self._require_paired_stats = require_paired_stats
        self._metadata = ProgramMetadata(
            name="param_tuning",
            title="Parameter Tuning",
            description="Declarative coordinate and model-assisted parameter optimization over unlocked tool axes.",
            supported_objectives=("balanced", "depth", "annotation"),
            metric_dimensions=("proteoform_pass_count", "named_ptm_count"),
        )

    @property
    def metadata(self) -> ProgramMetadata:
        return self._metadata

    def extra_parsers(self) -> dict[str, ResultParser]:
        """Mount confined proteoform and IC parsers so param_tuning gets real paired metrics."""
        return {
            "proteoform_table": PtmEvidenceParser(),
            "ic_identification_tables": IcEvidenceParser(),
        }

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        if self._proposer is not None:
            return _HookedProposerPolicy(self._proposer)
        return DeterministicCoordinatePolicy()

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return DeterministicCoordinatePolicy()

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        if request.objective not in ("balanced", "depth", "annotation"):
            raise ValueError(f"unsupported objective for param_tuning: {request.objective!r}")
        require_paired = bool(request.metadata.get("require_paired_stats", self._require_paired_stats))
        return PairedMetricCascadeJudge(
            JudgeConfig(
                objective=request.objective,  # type: ignore[arg-type]  # validated against supported objective literals
                primary_metric=request.primary_metric,
                secondary_metric=request.secondary_metric,
                require_paired_stats=require_paired,
            )
        )

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        dims: dict[str, str] = {"depth": request.primary_metric}
        if request.secondary_metric:
            dims["annotation"] = request.secondary_metric
        extra = request.metadata.get("elite_dimensions")
        if isinstance(extra, Mapping):
            for dim, metric in extra.items():
                dims[str(dim)] = str(metric)
        return dims
