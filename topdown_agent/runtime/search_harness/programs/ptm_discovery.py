"""PTM discovery, modification-table generation, and localization optimization plugin."""
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Any

from topdown_agent.common import jsonio
from topdown_agent.path_bounds import PathBoundsError, check_ident, is_device_name
from topdown_agent.runtime.ptm_format import AMINO_ACIDS, PTM_POSITIONS
from topdown_agent.service import beneath_io

from ..contracts import (
    Action,
    GenerateModTableAction,
    PipelineSpec,
    ProgramMetadata,
    SearchAxis,
    SearchRequest,
    TuneParamsAction,
)
from ..judges import JudgeConfig, PairedMetricCascadeJudge
from ..protocols import (
    ActionContext,
    ActionHandler,
    ActionResolution,
    CascadeJudge,
    Policy,
    ResultParser,
    ToolAdapter,
)
from ..ptm_catalog import (
    CustomShiftSpec,
    PtmCatalog,
    default_ptm_catalog,
    render_ptm_table,
)
from ..service_executor import UnsupportedActionError
from ..tool_adapter import CapabilityError, ParameterValidationError, RegistryToolAdapter
from ..world_state import WorldState
from ._ptm_parser import PtmEvidenceParser
from ._tsv_io import parse_finite_float

_PTM_AXIS_KEYWORDS = ("miscore", "localiz", "variable_ptm", "var_mod", "num_shift", "max_mod")

__all__ = [
    "GenerateModTableActionHandler",
    "PtmDiscoveryPolicy",
    "PtmDiscoveryProgram",
    "PtmEvidenceParser",
]


def _validate_mod_filename(output_name: str) -> str:
    if not isinstance(output_name, str) or not output_name or "\x00" in output_name:
        raise PathBoundsError(f"invalid modification table filename: {output_name!r}", "output_name")
    if "/" in output_name or "\\" in output_name or output_name.startswith(".") or ".." in output_name:
        raise PathBoundsError(f"unsafe modification table filename: {output_name!r}", "output_name")
    if is_device_name(output_name):
        raise PathBoundsError(f"device filename refused: {output_name!r}", "output_name")
    stem, dot, ext = output_name.partition(".")
    check_ident(stem, what="output_name")
    if dot:
        if "." in ext or not ext:
            raise PathBoundsError(f"invalid extension in output_name: {output_name!r}", "output_name")
        check_ident(ext, what="output_name_ext", max_len=16)
    return output_name


def _discover_ptm_table_params(spec: Any, step_id: str, tool_name: str) -> tuple[str, ...]:
    ptm_fps = [fp for fp in getattr(spec, "file_params", ()) if getattr(fp, "format", "") == "ptm_table"]
    if not ptm_fps:
        raise CapabilityError(f"step {step_id!r} tool {tool_name!r} declares no file_format='ptm_table' parameter")
    fp_names = {fp.param for fp in ptm_fps}
    mods_meta = getattr(spec, "modifications", None)
    tables = tuple(getattr(mods_meta, "tables", ())) if mods_meta is not None else ()
    selected: list[str] = []
    for preferred_role in ("variable", "local"):
        matched = next((str(p) for p, r in tables if r == preferred_role and p in fp_names), None)
        if matched is not None and matched not in selected:
            selected.append(matched)
    loc = getattr(mods_meta, "localization", None) if mods_meta is not None else None
    if loc and str(loc[1]) in fp_names and str(loc[1]) not in selected:
        selected.append(str(loc[1]))
    if selected:
        return tuple(selected)
    non_named = [fp.param for fp in ptm_fps if not getattr(fp, "named_values", ())]
    return (str(non_named[0] if non_named else ptm_fps[0].param),)


def _find_ptm_step_id(adapter: ToolAdapter, pipeline: PipelineSpec) -> str | None:
    for step in pipeline.steps:
        spec = adapter.get_spec(adapter.resolve_step_tool(step))
        if any(getattr(fp, "format", "") == "ptm_table" for fp in getattr(spec, "file_params", ())):
            return step.step_id
    return None


class GenerateModTableActionHandler:
    """Declarative ActionHandler that writes five-field PTM tables confined to work_dir."""

    def __init__(self, adapter: ToolAdapter, *, catalog: PtmCatalog | None = None) -> None:
        self._adapter = adapter
        self._catalog = catalog

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        if not isinstance(action, GenerateModTableAction):
            raise UnsupportedActionError(f"GenerateModTableActionHandler cannot handle {action.kind!r}")
        step = next((s for s in context.pipeline.steps if s.step_id == action.step_id), None)
        if step is None:
            raise ParameterValidationError(
                f"unknown step_id {action.step_id!r} in pipeline {context.pipeline.pipeline_id!r}"
            )
        tool_name = self._adapter.resolve_step_tool(step)
        spec = self._adapter.get_spec(tool_name)
        target_params = _discover_ptm_table_params(spec, step.step_id, tool_name)
        safe_name = _validate_mod_filename(action.output_name)
        catalog = self._catalog if self._catalog is not None else default_ptm_catalog()
        entries = [str(m["ptm_id"]) for m in action.modifications if m.get("ptm_id")]
        customs = [m for m in action.modifications if not m.get("ptm_id")]
        table_text = render_ptm_table(entries=entries, custom_shifts=customs, catalog=catalog)

        beneath_io.ensure_root_dir(context.work_dir, anchor=context.workspace_anchor)
        with beneath_io.open_root(context.work_dir, anchor=context.workspace_anchor) as root_fd:
            beneath_io.write_text_atomic(
                root_fd, safe_name, table_text, mode=0o600, mkdir_parents=False, sync=True,
            )
        merged = {s: dict(p) for s, p in context.base_config.items()}
        step_cfg = merged.setdefault(step.step_id, {})
        written_path = str(context.work_dir / safe_name)
        for param_name in target_params:
            step_cfg[param_name] = written_path
        return ActionResolution(
            config=merged,
            pipeline=context.pipeline,
            authorized_file_params={step.step_id: target_params},
        )


def _novel_spec_from_payload(payload: Mapping[str, Any], mass_val: float | None) -> CustomShiftSpec | None:
    if mass_val is None or mass_val == 0.0:
        return None
    raw_res = payload.get("candidate_residues") or payload.get("residues") or ()
    res_raw_str = "".join(raw_res) if isinstance(raw_res, list) else str(raw_res)
    res_str = "".join(dict.fromkeys(c for c in res_raw_str.upper() if c in AMINO_ACIDS))
    if not res_str:
        return None
    raw_pos = payload.get("positions") or payload.get("position") or "any"
    pos = str(raw_pos[0] if isinstance(raw_pos, list) and raw_pos else raw_pos)
    if pos not in PTM_POSITIONS:
        pos = "any"
    cname = f"Custom_{mass_val:.2f}".replace(".", "p").replace("-", "neg")
    return CustomShiftSpec(name=cname, mass_da=round(mass_val, 6), residues=res_str[:4], position=pos, unimod_id=-1)


def _matched_ptm_id(payload: Mapping[str, Any], mass_val: float | None, catalog: PtmCatalog) -> str | None:
    matched_ids = [str(x) for x in (payload.get("catalog_matches") or ()) if x]
    if payload.get("ptm_id"):
        matched_ids.append(str(payload["ptm_id"]))
    if not matched_ids and mass_val is not None and not payload.get("is_novel"):
        matched_ids = [m.entry.ptm_id for m in catalog.match_catalog(mass_val).matches]
    for pid in matched_ids:
        if catalog.get(pid) is not None:
            return pid
    return None


def _extract_evidence_candidates(
    state: WorldState,
    catalog: PtmCatalog,
    min_support: int,
) -> tuple[list[str], list[CustomShiftSpec]]:
    known_support: dict[str, int] = {}
    novel_specs: dict[str, tuple[int, CustomShiftSpec]] = {}
    records = (*state.evidence.by_kind("ptm_shift_cluster"), *state.evidence.by_kind("ptm_candidate"))
    for rec in records:
        p = rec.payload
        support = int(p.get("support") or 0)
        if support < min_support:
            continue
        mass_val = parse_finite_float(p.get("center_mass_da") if "center_mass_da" in p else p.get("mass_da"))
        pid = _matched_ptm_id(p, mass_val, catalog)
        if pid is not None:
            known_support[pid] = max(known_support.get(pid, 0), support)
            continue
        spec = _novel_spec_from_payload(p, mass_val)
        if spec is not None and (spec.name not in novel_specs or support > novel_specs[spec.name][0]):
            novel_specs[spec.name] = (support, spec)
    ordered_known = [k for k, _ in sorted(known_support.items(), key=lambda kv: (-kv[1], kv[0]))][:8]
    ordered_novel = [sp for _, sp in sorted(novel_specs.values(), key=lambda pair: (-pair[0], pair[1].mass_da))][:4]
    return ordered_known, ordered_novel


def _action_signature(action: Action) -> str:
    if isinstance(action, GenerateModTableAction):
        return jsonio.dumps(
            {"kind": action.kind, "step_id": action.step_id, "mods": list(action.modifications)},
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


def _select_ptm_tune_axes(
    axes: tuple[SearchAxis, ...],
    step_id: str,
    spec: Any,
    inc_step_cfg: Mapping[str, Any],
) -> tuple[SearchAxis, ...]:
    declared: set[str] = set()
    blocked_loc_param: str | None = None
    mods_meta = getattr(spec, "modifications", None)
    if mods_meta is not None:
        if getattr(mods_meta, "limit_param", ""):
            declared.add(str(mods_meta.limit_param))
        loc = getattr(mods_meta, "localization", None)
        if loc:
            when_param, file_param = str(loc[0]), str(loc[1])
            if inc_step_cfg.get(file_param):
                declared.add(when_param)
            else:
                blocked_loc_param = when_param
    selected: list[SearchAxis] = []
    for axis in axes:
        if axis.locked or axis.step_id != step_id or axis.name == blocked_loc_param:
            continue
        haystack = f"{axis.name} {axis.description}".lower()
        if axis.name in declared or any(kw in haystack for kw in _PTM_AXIS_KEYWORDS):
            selected.append(axis)
    return tuple(selected)


def _axis_tune_values(axis: SearchAxis, current: Any) -> list[Any]:
    if axis.enum_values:
        return [v for v in axis.enum_values if v != current]
    if axis.value_type == "bool":
        return [not bool(current)]
    if axis.value_type == "int":
        base = int(current if current is not None else (axis.default or 1))
        lo = int(axis.min_value) if axis.min_value is not None else 0
        hi = int(axis.max_value) if axis.max_value is not None else base + 2
        return list(dict.fromkeys(v for v in (base + 1, base - 1) if lo <= v <= hi and v != base))
    if axis.value_type == "float":
        base = float(current if current is not None else (axis.default or 0.15))
        lo = axis.min_value if axis.min_value is not None else 0.0
        hi = axis.max_value if axis.max_value is not None else 1.0
        return list(dict.fromkeys(round(v, 4) for v in (0.15, 0.30, 0.50) if lo <= v <= hi and abs(v - base) > 1e-6))
    return []


def _build_mod_table_proposals(
    step_id: str,
    known_ids: list[str],
    novel_specs: list[CustomShiftSpec],
    tried: set[str],
    meta: tuple[str, int],
) -> list[Action]:
    phase, cycle = meta
    proposals: list[Action] = []
    if known_ids:
        cat_act = GenerateModTableAction(
            step_id=step_id,
            modifications=tuple({"ptm_id": pid} for pid in known_ids),
            output_name=f"ptm_catalog_c{cycle}.txt",
            rationale=f"{phase} cycle {cycle}: catalog PTM table ({', '.join(known_ids)})",
        )
        if _action_signature(cat_act) not in tried:
            proposals.append(cat_act)
    if novel_specs:
        combined: list[dict[str, Any]] = [{"ptm_id": pid} for pid in known_ids]
        combined.extend(
            {
                "name": sp.name,
                "mass": sp.mass_da,
                "residues": sp.residues,
                "position": sp.position,
                "unimod_id": sp.unimod_id,
            }
            for sp in novel_specs
        )
        custom_act = GenerateModTableAction(
            step_id=step_id,
            modifications=tuple(combined),
            output_name=f"ptm_custom_c{cycle}.txt",
            rationale=f"{phase} cycle {cycle}: promote {len(novel_specs)} novel shift(s) to custom mods",
        )
        if _action_signature(custom_act) not in tried:
            proposals.append(custom_act)
    return proposals


class PtmDiscoveryPolicy:
    """Evidence-driven policy proposing catalog mod tables, custom shift promotion, and PTM tuning."""

    def __init__(
        self,
        *,
        adapter: ToolAdapter,
        pipeline: PipelineSpec,
        catalog: PtmCatalog | None = None,
        min_support: int = 2,
    ) -> None:
        self._adapter = adapter
        self._pipeline = pipeline
        self._catalog = catalog
        self._min_support = min_support

    async def propose(
        self,
        state: WorldState,
        axes: tuple[SearchAxis, ...],
        *,
        phase: str,
        cycle: int,
        max_candidates: int,
    ) -> tuple[Action, ...]:
        catalog = self._catalog if self._catalog is not None else await asyncio.to_thread(default_ptm_catalog)
        step_id = await asyncio.to_thread(_find_ptm_step_id, self._adapter, self._pipeline)
        if step_id is None:
            return ()
        step = next(s for s in self._pipeline.steps if s.step_id == step_id)
        tool_name = await asyncio.to_thread(self._adapter.resolve_step_tool, step)
        spec = await asyncio.to_thread(self._adapter.get_spec, tool_name)
        tried = {_action_signature(t.action) for t in state.query_trials(split="selection")}
        known_ids, novel_specs = _extract_evidence_candidates(state, catalog, self._min_support)
        candidates = _build_mod_table_proposals(step_id, known_ids, novel_specs, tried, (phase, cycle))

        inc = state.get_trial(state.incumbent_id)
        inc_step_cfg = inc.config.get(step_id, {}) if inc is not None else {}
        for axis in _select_ptm_tune_axes(axes, step_id, spec, inc_step_cfg):
            cur = inc_step_cfg.get(axis.name, axis.default)
            for val in _axis_tune_values(axis, cur):
                tune_act = TuneParamsAction(
                    step_id=step_id,
                    params={axis.name: val},
                    rationale=f"{phase} cycle {cycle}: tune PTM axis {step_id}.{axis.name}={val!r}",
                )
                if _action_signature(tune_act) not in tried:
                    candidates.append(tune_act)
        return tuple(candidates[:max_candidates])


class PtmDiscoveryProgram:
    """Decoupled SearchProgram for PTM discovery, custom-shift promotion, and localization."""

    def __init__(
        self,
        *,
        target_metric: str = "localized_ptm_count",
        max_primary_loss_ratio: float = 0.05,
        require_paired_stats: bool = True,
        min_support: int = 2,
    ) -> None:
        self._target_metric = target_metric
        self._max_primary_loss_ratio = max_primary_loss_ratio
        self._require_paired_stats = require_paired_stats
        self._min_support = min_support
        self._metadata = ProgramMetadata(
            name="ptm_discovery",
            title="PTM Discovery & Localization",
            description="Evidence-driven PTM catalog matching, novel shift promotion, and localization tuning.",
            supported_objectives=("annotation", "balanced", "depth"),
            supported_actions=("generate_mod_table", "tune_params"),
            metric_dimensions=("localized_ptm_count", "named_ptm_count", "proteoform_pass_count"),
        )

    @property
    def metadata(self) -> ProgramMetadata:
        return self._metadata

    def action_handlers(self, adapter: ToolAdapter | None = None) -> dict[str, ActionHandler]:
        eff_adapter = adapter if adapter is not None else RegistryToolAdapter()
        return {"generate_mod_table": GenerateModTableActionHandler(eff_adapter)}

    def extra_parsers(self) -> dict[str, ResultParser]:
        """Declare PtmEvidenceParser so SearchHarness mounts it alongside built-in analyzers."""
        return {"proteoform_table": PtmEvidenceParser(min_support=self._min_support)}

    def build_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return PtmDiscoveryPolicy(adapter=adapter, pipeline=request.pipeline, min_support=self._min_support)

    def build_fallback_policy(self, adapter: ToolAdapter, request: SearchRequest) -> Policy:
        return PtmDiscoveryPolicy(adapter=adapter, pipeline=request.pipeline, min_support=self._min_support)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        if request.objective not in self._metadata.supported_objectives:
            raise ValueError(f"unsupported objective for ptm_discovery: {request.objective!r}")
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
            "named_ptm": "named_ptm_count",
            "localized_ptm": "localized_ptm_count",
        }
        extra = request.metadata.get("elite_dimensions")
        if isinstance(extra, Mapping):
            for dim, metric in extra.items():
                dims[str(dim)] = str(metric)
        return dims
