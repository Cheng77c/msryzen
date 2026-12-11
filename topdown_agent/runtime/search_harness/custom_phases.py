"""Custom multi-phase SearchProgram validation, observer continuity, and v2 scenario resolution."""
from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from topdown_agent.path_bounds import check_ident

from .contracts import PhaseSpec, PipelineSpec, ProgramMetadata, SearchRequest
from .programs._ic_parser import IcEvidenceParser
from .programs._ptm_parser import PtmEvidenceParser
from .programs._truncation_parser import TruncationEvidenceParser
from .protocols import ActionHandler, CascadeJudge, Policy, ResultParser, SearchProgram, ToolAdapter
from .registry import HarnessRegistry, default_registry
from .service_executor import CompositeProgram

CUSTOM_PHASES_PROGRAM_NAME = "custom_phases"
MAX_CUSTOM_PHASES = 12
_ALLOWED_PHASE_KEYS = frozenset({
    "phase_id", "program_name", "program", "budget_weight",
    "required_capabilities", "objective", "description",
})
_PTM_NEEDS_DOWNSTREAM = frozenset({"ptm_discovery", "sav_mutation", "param_tuning"})
_TRUNC_NEEDS_DOWNSTREAM = frozenset({"truncation_profiling"})
_IC_NEEDS_DOWNSTREAM = frozenset({"param_tuning"})
_PRIMARY_TO_DEFAULT_SECONDARY: dict[str, str] = {
    "proteoform_pass_count": "named_ptm_count",
    "prsm_pass_count": "unique_proteins_pass",
}


def _call_extra_parsers(
    prog: SearchProgram,
    request: SearchRequest | None,
) -> dict[str, tuple[ResultParser, ...]]:
    getter = getattr(prog, "extra_parsers", None)
    if not callable(getter):
        return {}
    sig = inspect.signature(getter)
    pos = [
        p for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    raw = getter(request) if pos and request is not None else getter()
    out: dict[str, tuple[ResultParser, ...]] = {}
    for key, val in (raw or {}).items():
        items = tuple(val) if isinstance(val, (list, tuple)) else (val,)
        out[str(key)] = items
    return out


class _ObserverCarryProgram:
    """Thin SearchProgram wrapper adding downstream observer parsers and composite metric defaults."""

    def __init__(
        self,
        inner: SearchProgram,
        *,
        extra_parsers_by_analyzer: Mapping[str, tuple[ResultParser, ...]] = (),
        map_secondary_default: bool = False,
    ) -> None:
        self._inner = inner
        self._extra_parsers = dict(extra_parsers_by_analyzer)
        self._map_secondary_default = map_secondary_default

    @property
    def metadata(self) -> ProgramMetadata:
        return self._inner.metadata

    def extra_parsers(self, request: SearchRequest | None = None) -> dict[str, tuple[ResultParser, ...]]:
        """Merge inner parsers with downstream observer parsers, deduplicated by parser class."""
        merged = {k: list(v) for k, v in _call_extra_parsers(self._inner, request).items()}
        for analyzer_id, parsers in self._extra_parsers.items():
            bucket = merged.setdefault(analyzer_id, [])
            for parser in parsers:
                if all(type(existing) is not type(parser) for existing in bucket):
                    bucket.append(parser)
        return {k: tuple(v) for k, v in merged.items()}

    def action_handlers(
        self, adapter: ToolAdapter | None = None, request: SearchRequest | None = None,
    ) -> dict[str, ActionHandler]:
        getter = getattr(self._inner, "action_handlers", None)
        if not callable(getter):
            return {}
        sig = inspect.signature(getter)
        pos = [
            p for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos) >= 2 and request is not None:
            return getter(adapter, request)
        return getter(adapter) if pos else getter()

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_policy(adapter, request)

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return self._inner.build_fallback_policy(adapter, request)

    def _resolve_effective_request(self, request: SearchRequest) -> SearchRequest:
        if self._map_secondary_default and request.secondary_metric in (None, "secondary"):
            mapped = _PRIMARY_TO_DEFAULT_SECONDARY.get(request.primary_metric)
            if mapped is not None:
                return replace(request, secondary_metric=mapped)
        return request

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        return self._inner.build_judge(self._resolve_effective_request(request))

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        return self._inner.elite_dimensions(self._resolve_effective_request(request))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _extract_phase_program_name(doc: Mapping[str, Any], phase_id: str) -> str:
    raw_pn = doc.get("program_name")
    raw_alias = doc.get("program")
    if raw_pn is not None and raw_alias is not None and str(raw_pn).strip() != str(raw_alias).strip():
        raise ValueError(f"phase {phase_id!r} specifies conflicting 'program_name' and 'program'")
    raw = raw_pn if raw_pn is not None else raw_alias
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"phase {phase_id!r} program_name must be a non-empty string, got {raw!r}")
    return raw.strip()


def _parse_phase_objective_and_weight(
    raw_doc: Mapping[str, Any],
    explicit_obj: Any,
    phase_id: str,
    prog_name: str,
    supported: tuple[str, ...],
) -> tuple[str, float, str, tuple[str, ...]]:
    if explicit_obj is None:
        eff_obj = supported[0]
    else:
        if not isinstance(explicit_obj, str) or not explicit_obj.strip():
            raise ValueError(f"phase {phase_id!r} objective must be a non-empty string, got {explicit_obj!r}")
        eff_obj = explicit_obj.strip().casefold()
        if eff_obj not in supported:
            raise ValueError(
                f"phase {phase_id!r} objective {explicit_obj!r} is not supported by {prog_name!r}; "
                f"expected one of {supported}"
            )
    raw_weight = raw_doc.get("budget_weight", 1.0)
    if isinstance(raw_weight, bool) or not isinstance(raw_weight, (int, float)):
        raise ValueError(f"phase {phase_id!r} budget_weight must be numeric, got {raw_weight!r}")
    weight = float(raw_weight)
    if not math.isfinite(weight) or weight <= 0.0:
        raise ValueError(f"phase {phase_id!r} budget_weight must be positive and finite, got {raw_weight!r}")
    raw_desc = raw_doc.get("description", "")
    if raw_desc is not None and not isinstance(raw_desc, str):
        raise ValueError(f"phase {phase_id!r} description must be a string, got {type(raw_desc).__name__}")
    raw_caps = raw_doc.get("required_capabilities")
    if raw_caps is None:
        req_caps: tuple[str, ...] = ()
    elif isinstance(raw_caps, (list, tuple)) and all(isinstance(c, str) and c.strip() for c in raw_caps):
        req_caps = tuple(c.strip() for c in raw_caps)
    else:
        raise ValueError(f"phase {phase_id!r} required_capabilities must be a list of non-empty strings")
    return eff_obj, weight, raw_desc or "", req_caps


def _parse_single_phase(
    item: Any,
    idx: int,
    reg: HarnessRegistry,
    seen_ids: set[str],
) -> PhaseSpec:
    if isinstance(item, PhaseSpec):
        raw_doc: Mapping[str, Any] = item.to_dict()
        explicit_obj: Any = item.objective
    elif isinstance(item, Mapping):
        unknown = sorted(set(item) - _ALLOWED_PHASE_KEYS)
        if unknown:
            raise ValueError(f"phases[{idx}] contains unknown key(s): {unknown}")
        raw_doc = item
        explicit_obj = item.get("objective")
    else:
        raise ValueError(f"phases[{idx}] must be a PhaseSpec or mapping, got {type(item).__name__}")
    raw_id = raw_doc.get("phase_id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"phases[{idx}].phase_id must be a non-empty string")
    phase_id = check_ident(raw_id.strip(), what="phase_id")
    if phase_id in seen_ids:
        raise ValueError(f"duplicate phase_id in phases: {phase_id!r}")
    seen_ids.add(phase_id)
    prog_name = _extract_phase_program_name(raw_doc, phase_id)
    try:
        sub_prog = reg.get(prog_name)
    except KeyError as exc:
        raise ValueError(f"phase {phase_id!r} references unknown search program: {prog_name!r}") from exc
    if isinstance(sub_prog, CompositeProgram):
        raise ValueError(
            f"phase {phase_id!r} cannot reference composite program {prog_name!r}; use single-phase programs"
        )
    eff_obj, weight, desc, req_caps = _parse_phase_objective_and_weight(
        raw_doc, explicit_obj, phase_id, prog_name, sub_prog.metadata.supported_objectives,
    )
    return PhaseSpec(
        phase_id=phase_id,
        program_name=prog_name,
        budget_weight=weight,
        required_capabilities=req_caps,
        objective=eff_obj,
        description=desc,
    )


def parse_custom_phases(
    raw: Any,
    *,
    registry: HarnessRegistry | None = None,
) -> tuple[PhaseSpec, ...]:
    """Validate and normalize a user-supplied custom phases list into canonical PhaseSpecs."""
    if not isinstance(raw, (list, tuple)) or isinstance(raw, (str, bytes)):
        raise ValueError(f"phases must be a non-empty list of phase specs, got {type(raw).__name__}")
    if not raw:
        raise ValueError("phases must not be empty")
    if len(raw) > MAX_CUSTOM_PHASES:
        raise ValueError(f"phases exceeds maximum length of {MAX_CUSTOM_PHASES}, got {len(raw)}")
    reg = registry if registry is not None else default_registry()
    seen_ids: set[str] = set()
    return tuple(_parse_single_phase(item, idx, reg, seen_ids) for idx, item in enumerate(raw))


def _downstream_observers_for_phase(
    specs: tuple[PhaseSpec, ...],
    index: int,
) -> dict[str, tuple[ResultParser, ...]]:
    later_names = {s.program_name for s in specs[index + 1 :]}
    out: dict[str, tuple[ResultParser, ...]] = {}
    pf_extras: list[ResultParser] = []
    if later_names & _PTM_NEEDS_DOWNSTREAM:
        pf_extras.append(PtmEvidenceParser())
    if later_names & _TRUNC_NEEDS_DOWNSTREAM:
        pf_extras.append(TruncationEvidenceParser())
    if pf_extras:
        out["proteoform_table"] = tuple(pf_extras)
    if later_names & _IC_NEEDS_DOWNSTREAM:
        out["ic_identification_tables"] = (IcEvidenceParser(),)
    return out


def build_custom_phases_program(
    raw_phases: Sequence[PhaseSpec | Mapping[str, Any]],
    *,
    registry: HarnessRegistry | None = None,
    name: str = CUSTOM_PHASES_PROGRAM_NAME,
) -> CompositeProgram:
    """Assemble a CompositeProgram from validated custom phases with automatic observer continuity."""
    reg = registry if registry is not None else default_registry()
    specs = parse_custom_phases(raw_phases, registry=reg)
    bound: list[tuple[PhaseSpec, SearchProgram]] = []
    for idx, spec in enumerate(specs):
        sub_prog = reg.get(spec.program_name)
        extras = _downstream_observers_for_phase(specs, idx)
        map_sec = spec.program_name == "param_tuning"
        if extras or map_sec:
            sub_prog = _ObserverCarryProgram(
                sub_prog, extra_parsers_by_analyzer=extras, map_secondary_default=map_sec,
            )
        bound.append((spec, sub_prog))
    phase_desc = " -> ".join(f"{s.phase_id}({s.program_name})" for s in specs)
    return CompositeProgram(
        name=name,
        phases=tuple(bound),
        title="Custom Multi-Phase Program",
        description=f"Custom composable search program: {phase_desc}.",
    )


def build_custom_phases_metadata(
    raw_phases: Sequence[PhaseSpec | Mapping[str, Any]],
    *,
    registry: HarnessRegistry | None = None,
) -> ProgramMetadata:
    """Build ProgramMetadata for a custom-phases specification without mutating the registry."""
    return build_custom_phases_program(raw_phases, registry=registry).metadata


def _validate_objective_choice(label: str, raw_obj: Any, supported: tuple[str, ...]) -> str:
    if raw_obj is None:
        return supported[0]
    norm = str(raw_obj).strip().casefold() if isinstance(raw_obj, str) else ""
    if norm not in supported:
        raise ValueError(f"objective {raw_obj!r} is not supported by {label}; expected one of {supported}")
    return norm


def _resolve_template_and_pipeline(
    data: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    raw_pipe = data.get("pipeline")
    raw_tpl = data.get("template")
    if raw_pipe is not None and raw_tpl is not None:
        raise ValueError("cannot specify both 'pipeline' and 'template'")
    pipe_doc = PipelineSpec.from_dict(raw_pipe).to_dict() if raw_pipe is not None else None
    tpl_name: str | None = None
    if raw_tpl is not None:
        if not isinstance(raw_tpl, str) or not raw_tpl.strip():
            raise ValueError(f"template must be a non-empty string, got {raw_tpl!r}")
        tpl_name = raw_tpl.strip()
    return pipe_doc, tpl_name


def resolve_v2_scenario_fields(
    data: Mapping[str, Any],
) -> tuple[
    str | None,
    Literal["v1", "v2"] | None,
    str,
    dict[str, Any] | None,
    str | None,
    list[dict[str, Any]] | None,
]:
    """Validate and resolve program_name, harness, objective, pipeline, template, and phases."""
    from topdown_agent.runtime.experimentalist.objective import parse_objective

    raw_prog = data.get("program_name") if data.get("program_name") is not None else data.get("program")
    raw_harness = data.get("harness")
    if raw_harness is not None and raw_harness not in ("v1", "v2"):
        raise ValueError(f"harness must be 'v1' or 'v2', got {raw_harness!r}")
    pipe_doc, tpl_name = _resolve_template_and_pipeline(data)
    raw_phases = data.get("phases")
    if raw_prog is not None and raw_phases is not None:
        raise ValueError("cannot specify both 'program_name' and 'phases'")
    implies_v2 = (
        raw_prog is not None or pipe_doc is not None or tpl_name is not None or raw_phases is not None
    )
    if implies_v2 and raw_harness == "v1":
        raise ValueError("v2 scenario fields (program_name/pipeline/template/phases) require harness='v2'")
    eff_harness: Literal["v1", "v2"] | None = "v2" if implies_v2 else raw_harness
    if raw_phases is not None:
        specs = parse_custom_phases(raw_phases)
        meta = build_custom_phases_metadata(specs)
        raw_obj = data.get("objective")
        eff_obj = (
            specs[0].objective
            if raw_obj is None
            else _validate_objective_choice("custom phases", raw_obj, meta.supported_objectives)
        )
        return None, "v2", eff_obj, pipe_doc, tpl_name, [s.to_dict() for s in specs]
    if raw_prog is None:
        return None, eff_harness, parse_objective(data.get("objective")), pipe_doc, tpl_name, None
    if not isinstance(raw_prog, str) or not raw_prog.strip():
        raise ValueError(f"program_name must be a non-empty string, got {raw_prog!r}")
    prog_name = raw_prog.strip()
    try:
        meta = default_registry().get(prog_name).metadata
    except KeyError as exc:
        raise ValueError(f"unknown search program: {prog_name!r}") from exc
    eff_obj = _validate_objective_choice(f"program {prog_name!r}", data.get("objective"), meta.supported_objectives)
    return prog_name, "v2", eff_obj, pipe_doc, tpl_name, None


__all__ = [
    "CUSTOM_PHASES_PROGRAM_NAME",
    "MAX_CUSTOM_PHASES",
    "build_custom_phases_metadata",
    "build_custom_phases_program",
    "parse_custom_phases",
    "resolve_v2_scenario_fields",
]
