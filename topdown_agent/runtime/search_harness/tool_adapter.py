"""Declarative RegistryToolAdapter and fail-closed parameter/capability validation."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from topdown_agent.path_bounds import check_ident
from topdown_agent.service import checks

from .contracts import PipelineSpec, PipelineStepSpec, SearchAxis

_NON_TUNABLE_EFFECTS = frozenset({"resource", "output_format"})
_KNOWN_PARAM_TYPES = frozenset({"bool", "int", "float", "str", "str_list", "enum"})
_EXEC_PARAM_SUFFIXES = ("_bin", "_jar", "_exe", "_binary", "binary_path", "launcher_path")
_PATH_PARAM_SUFFIXES = (
    "_file",
    "_path",
    "_paths",
    "_dir",
    "_log",
    *_EXEC_PARAM_SUFFIXES,
    "_xml",
    "_fasta",
    "_reference",
    "_weights",
    "_output",
    "_lib",
)
# Fallback set for tools without tuning.yml (user/workspace packs and packs without tuning).
_DEFAULT_PATH_PARAM_NAMES = frozenset({
    "filelist",
    "contact_info",
    "mod_file",
    "param_file",
    "scans_file",
    "ini_file",
    "config_file",
    "glycodatabase",
    "add_sequences",
    "combined_protein",
    "annotation_by_group",
})


def _pack_tuning(spec: Any) -> Mapping[str, Any] | None:
    pack = getattr(spec, "pack", None)
    tuning = getattr(pack, "tuning", None) if pack is not None else None
    return tuning if isinstance(tuning, Mapping) else None


def comparability_locks_for_spec(spec: Any) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Return enforced comparability defaults and locked params from pack tuning.yml or ParamDefs."""
    tuning = _pack_tuning(spec)
    if tuning is not None:
        comp = tuning.get("comparability_locks") or {}
        return dict(comp.get("defaults") or {}), tuple(comp.get("locked") or ())
    from topdown_agent.service.packs import schema as pack_schema

    return pack_schema.infer_required_comparability_locks(getattr(spec, "param_defs", {}))


class CapabilityError(ValueError):
    """Raised when a pipeline or program requests unavailable tool capabilities or families."""


class ParameterValidationError(ValueError):
    """Raised when candidate parameters violate ParamDef schema, bounds, or lock rules."""


def _spec_fasta_input_params(spec: Any) -> set[str]:
    out: set[str] = set()
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:") and getattr(inp, "type", "") == "fasta":
            out.add(as_val.split(":", 1)[1])
    return out


def _spec_hard_locked_params(spec: Any) -> set[str]:
    locked: set[str] = {eh.param for eh in getattr(spec, "escape_hatches", ())}
    locked.update((getattr(spec, "resource_params", None) or {}).keys())
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:") and getattr(inp, "type", "") != "fasta":
            locked.add(as_val.split(":", 1)[1])
    for pname, pdef in spec.param_defs.items():
        if pdef.effect in _NON_TUNABLE_EFFECTS:
            locked.add(pname)
    return locked


def _is_path_like_param_name(pname: str, *, include_default_names: bool = False) -> bool:
    low = pname.lower()
    return (include_default_names and low in _DEFAULT_PATH_PARAM_NAMES) or low.endswith(_PATH_PARAM_SUFFIXES)


def _spec_path_like_params(spec: Any) -> set[str]:
    """Collect all declared file, resource, modification, input, tuning, and path-like parameter names."""
    out: set[str] = {fp.param for fp in getattr(spec, "file_params", ())}
    out.update(getattr(spec, "reuse_blocked_by_params", ()))
    out.update((getattr(spec, "resource_params", None) or {}).keys())
    tuning = _pack_tuning(spec)
    if tuning is not None:
        out.update(tuning.get("path_params") or ())
    mods = getattr(spec, "modifications", None)
    if mods is not None:
        out.update(getattr(mods, "files", ()) or ())
    for inp in (*getattr(spec, "inputs", ()), *getattr(spec, "input_roles", ())):
        as_val = getattr(inp, "as_", None)
        if isinstance(as_val, str) and as_val.startswith("param:"):
            out.add(as_val.split(":", 1)[1])
    include_defaults = tuning is None
    for pname, pdef in getattr(spec, "param_defs", {}).items():
        if pdef.type in ("file", "path") or (
            pdef.type in ("str", "str_list")
            and _is_path_like_param_name(pname, include_default_names=include_defaults)
        ):
            out.add(pname)
    return out


def _spec_file_params(spec: Any) -> set[str]:
    return {fp.param for fp in getattr(spec, "file_params", ())} | _spec_fasta_input_params(spec)


def _spec_non_tunable_params(spec: Any) -> set[str]:
    out = _spec_hard_locked_params(spec) | _spec_path_like_params(spec)
    tuning = _pack_tuning(spec)
    if tuning is not None:
        out.update(tuning.get("non_tunable") or ())
    return out


def _check_scalar_type(name: str, ptype: str, value: Any) -> Any:
    if ptype == "bool":
        if not isinstance(value, bool):
            raise ParameterValidationError(f"parameter {name!r} type error: expected bool, got {type(value).__name__}")
        return value
    if ptype == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ParameterValidationError(f"parameter {name!r} type error: expected int, got {type(value).__name__}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ParameterValidationError(f"parameter {name!r} type error: expected float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ParameterValidationError(f"parameter {name!r} must be finite, got {value!r}")
    return out


def _check_param_type(name: str, pdef: Any, value: Any) -> Any:
    ptype = pdef.type
    if ptype not in _KNOWN_PARAM_TYPES:
        raise ParameterValidationError(f"parameter {name!r} has unknown type {ptype!r}")
    if ptype in ("bool", "int", "float"):
        return _check_scalar_type(name, ptype, value)
    if ptype == "str":
        if not isinstance(value, str):
            raise ParameterValidationError(f"parameter {name!r} type error: expected str, got {type(value).__name__}")
        return value
    if ptype == "str_list":
        if not isinstance(value, (list, tuple)) or not all(isinstance(x, str) for x in value):
            raise ParameterValidationError(f"parameter {name!r} type error: expected list of str")
        return list(value)
    return value


def _enum_contains(allowed: tuple[Any, ...], value: Any) -> bool:
    for item in allowed:
        if isinstance(value, bool) != isinstance(item, bool):
            continue
        if item == value:
            return True
    return False


def _check_param_bounds(name: str, pdef: Any, value: Any) -> None:
    if pdef.type == "enum" or pdef.enum_values is not None:
        allowed = tuple(pdef.enum_values or ())
        if not allowed:
            raise ParameterValidationError(f"parameter {name!r} enum error: empty enum_values")
        if not _enum_contains(allowed, value):
            raise ParameterValidationError(f"parameter {name!r} enum error: {value!r} not in {allowed!r}")
        return
    if pdef.type not in ("int", "float"):
        return
    if pdef.min_value is not None:
        too_low = value <= pdef.min_value if pdef.exclusive_min else value < pdef.min_value
        if too_low:
            op = ">" if pdef.exclusive_min else ">="
            raise ParameterValidationError(f"parameter {name!r} range error: {value!r} must be {op} {pdef.min_value}")
    if pdef.max_value is not None and value > pdef.max_value:
        raise ParameterValidationError(f"parameter {name!r} range error: {value!r} must be <= {pdef.max_value}")


def _check_validate_rules(spec: Any, normalized: dict[str, Any]) -> None:
    for rule in getattr(spec, "validate_rules", ()):
        if rule.rule in ("requires", "conflicts"):
            msg = checks.rule_message(
                rule, normalized, step=spec.name, context={}, run_inputs={}, submitting=False,
            )
            if msg:
                raise ParameterValidationError(msg)
        elif rule.rule == "file_exists":
            msg = checks._file_exists(rule, normalized)
            if msg:
                raise ParameterValidationError(msg)


def _validate_single_value(name: str, pdef: Any, raw_val: Any) -> Any:
    if raw_val is None:
        if pdef.required:
            raise ParameterValidationError(f"required parameter {name!r} cannot be None")
        return None
    checked = _check_param_type(name, pdef, raw_val)
    _check_param_bounds(name, pdef, checked)
    return checked


@dataclass(frozen=True, slots=True)
class ValidationOptions:
    """Bundled lock and policy options for RegistryToolAdapter.validate_params."""

    locked: tuple[str, ...] = ()
    base_params: Mapping[str, Any] | None = None
    authorized_file_params: tuple[str, ...] = ()
    enforce_non_tunable: bool = True


class RegistryToolAdapter:
    """Declarative capability and parameter adapter over TOOL_SPECS or RegistryView."""

    def __init__(
        self,
        *,
        specs: Mapping[str, Any] | None = None,
        workspace: Path | None = None,
    ) -> None:
        self._specs: dict[str, Any] | None = dict(specs) if specs is not None else None
        self._workspace = workspace

    def _load_specs(self) -> dict[str, Any]:
        if self._specs is None:
            from topdown_agent.service import registry as svc_registry

            view = svc_registry.view(self._workspace)
            self._specs = dict(view.tools)
        return self._specs

    def get_spec(self, tool_name: str) -> Any:
        """Return the ToolSpec for *tool_name*, failing closed when unknown."""
        specs = self._load_specs()
        if tool_name not in specs:
            raise CapabilityError(f"unknown tool {tool_name!r}")
        return specs[tool_name]

    def find_tools(
        self,
        *,
        capabilities: tuple[str, ...] = (),
        families: tuple[str, ...] = (),
    ) -> tuple[str, ...]:
        """Discover registered tool names declaring all required capabilities and families."""
        need_caps = set(capabilities)
        need_fams = set(families)
        matched: list[str] = []
        for name, spec in sorted(self._load_specs().items()):
            caps = set(getattr(spec, "capabilities", ()))
            fams = set(getattr(spec, "family", ()))
            if need_caps.issubset(caps) and need_fams.issubset(fams):
                matched.append(name)
        return tuple(matched)

    def resolve_step_tool(self, step: PipelineStepSpec) -> str:
        """Resolve a declarative PipelineStepSpec to a capable registered tool name."""
        need_caps = set(step.required_capabilities)
        need_fams = set(step.required_families)
        if step.tool_name is not None:
            spec = self.get_spec(step.tool_name)
            missing_caps = need_caps - set(getattr(spec, "capabilities", ()))
            missing_fams = need_fams - set(getattr(spec, "family", ()))
            if missing_caps or missing_fams:
                raise CapabilityError(
                    f"tool {step.tool_name!r} missing required capabilities={sorted(missing_caps)} "
                    f"families={sorted(missing_fams)}"
                )
            return step.tool_name
        candidates = self.find_tools(capabilities=step.required_capabilities, families=step.required_families)
        if not candidates:
            raise CapabilityError(
                f"no tool satisfies step {step.step_id!r} capabilities={step.required_capabilities!r} "
                f"families={step.required_families!r}"
            )
        return candidates[0]

    def validate_pipeline(self, pipeline: PipelineSpec) -> None:
        """Fail-closed validation of pipeline step IDs, DAG topology, capabilities, and base params."""
        if not pipeline.steps:
            raise CapabilityError(f"pipeline {pipeline.pipeline_id!r} has no steps")
        seen_ids: set[str] = set()
        for step in pipeline.steps:
            check_ident(step.step_id, what="step_id")
            if step.step_id in seen_ids:
                raise CapabilityError(f"duplicate step_id {step.step_id!r} in pipeline {pipeline.pipeline_id!r}")
            for upstream in step.input_from:
                if upstream not in seen_ids:
                    raise CapabilityError(
                        f"step {step.step_id!r} references unknown or non-topological upstream {upstream!r}"
                    )
            tool_name = self.resolve_step_tool(step)
            self.validate_params(
                tool_name,
                step.base_params,
                options=ValidationOptions(enforce_non_tunable=False),
            )
            seen_ids.add(step.step_id)

    def discover_axes(
        self,
        pipeline: PipelineSpec,
        *,
        locked: Mapping[str, tuple[str, ...]] | None = None,
    ) -> tuple[SearchAxis, ...]:
        """Derive declarative SearchAxis objects from each resolved step's ParamDefs and tuning.yml."""
        axes: list[SearchAxis] = []
        extra_locked = locked or {}
        for step in pipeline.steps:
            spec = self.get_spec(self.resolve_step_tool(step))
            tuning = _pack_tuning(spec)
            tuning_axes = tuning.get("axes") if tuning is not None else None
            step_locked = (
                set(step.locked_params)
                | set(extra_locked.get(step.step_id, ()))
                | _spec_non_tunable_params(spec)
            )
            for pname, pdef in spec.param_defs.items():
                axis_ovr = tuning_axes.get(pname) if isinstance(tuning_axes, Mapping) else None
                axes.append(_build_search_axis(step, pname, pdef, step_locked, axis_ovr))
        return tuple(axes)

    def validate_params(
        self,
        tool_name: str,
        params: Mapping[str, Any],
        *,
        locked: tuple[str, ...] = (),
        base_params: Mapping[str, Any] | None = None,
        options: ValidationOptions | None = None,
    ) -> dict[str, Any]:
        """Validate parameter overrides against ParamDef schema, locks, requiredness, and rules."""
        opts = options or ValidationOptions(locked=locked, base_params=base_params)
        spec = self.get_spec(tool_name)
        res_params = set((getattr(spec, "resource_params", None) or {}).keys())
        # Leave unset resource_params omitted so ToolService._coerce_params resolves them via cfg.roots.
        baseline = {name: pdef.default for name, pdef in spec.param_defs.items() if name not in res_params}
        if opts.base_params:
            baseline.update({k: v for k, v in opts.base_params.items() if not (k in res_params and v is None)})
        locked_set = set(opts.locked)
        if opts.enforce_non_tunable:
            hard_locked = _spec_hard_locked_params(spec)
            allowed_file = (_spec_file_params(spec) - hard_locked) & set(opts.authorized_file_params)
            locked_set |= _spec_non_tunable_params(spec) - allowed_file
        normalized = dict(baseline)
        for name, raw_val in params.items():
            if name not in spec.param_defs:
                raise ParameterValidationError(f"unknown parameter {name!r} for tool {tool_name!r}")
            pdef = spec.param_defs[name]
            checked = _validate_single_value(name, pdef, raw_val)
            if name in locked_set and checked != baseline.get(name):
                raise ParameterValidationError(f"parameter {name!r} is locked and cannot be modified")
            if name in res_params and checked is None:
                continue
            normalized[name] = checked
        for name, pdef in spec.param_defs.items():
            if pdef.required and name not in res_params and normalized.get(name) is None:
                raise ParameterValidationError(f"missing required parameter {name!r} for tool {tool_name!r}")
        _check_validate_rules(spec, normalized)
        return normalized


def _build_search_axis(
    step: PipelineStepSpec,
    pname: str,
    pdef: Any,
    step_locked: set[str],
    axis_ovr: Mapping[str, Any] | None,
) -> SearchAxis:
    default = step.base_params.get(pname, pdef.default)
    min_value = pdef.min_value
    max_value = pdef.max_value
    exclusive_min = pdef.exclusive_min
    enum_values = tuple(pdef.enum_values or ())
    is_locked = pname in step_locked
    if axis_ovr is not None:
        if pname not in step.base_params and "default" in axis_ovr:
            default = axis_ovr["default"]
        if "min" in axis_ovr:
            min_value = axis_ovr["min"]
        if "max" in axis_ovr:
            max_value = axis_ovr["max"]
        if "exclusive_min" in axis_ovr:
            exclusive_min = bool(axis_ovr["exclusive_min"])
        if "values" in axis_ovr:
            enum_values = tuple(axis_ovr["values"])
        if axis_ovr.get("locked") is True:
            is_locked = True
    return SearchAxis(
        step_id=step.step_id,
        name=pname,
        value_type=pdef.type,
        default=default,
        min_value=min_value,
        max_value=max_value,
        exclusive_min=exclusive_min,
        enum_values=enum_values,
        locked=is_locked,
        effect=pdef.effect,
        description=pdef.description,
    )


# Re-export execution/cache/parser helpers so callers importing from tool_adapter stay unaffected.
from .pipeline_executor import (
    ArtifactCache,
    CacheEntry,
    DeclarativePipelineExecutor,
    ExecuteOptions,
    ResultParserRegistry,
    resolve_confined_output,
)

__all__ = [
    "ArtifactCache",
    "CacheEntry",
    "CapabilityError",
    "DeclarativePipelineExecutor",
    "ExecuteOptions",
    "ParameterValidationError",
    "RegistryToolAdapter",
    "ResultParserRegistry",
    "ValidationOptions",
    "comparability_locks_for_spec",
    "resolve_confined_output",
]
