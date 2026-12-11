"""Declarative pipeline derivation, comparability locking, metric inference, and fixed-param validation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import PipelineSpec, PipelineStepSpec
from .tool_adapter import (
    _EXEC_PARAM_SUFFIXES,
    CapabilityError,
    RegistryToolAdapter,
    _spec_path_like_params,
    comparability_locks_for_spec,
)

_FASTA_EXTS = frozenset({".fasta", ".fa", ".fas", ".faa"})
_AUX_INPUT_EXTS = frozenset({".feature", ".ms1ft"})


def _spec_spectra_exts(spec: Any) -> set[str]:
    exts = {
        str(ext).lower()
        for inp in getattr(spec, "inputs", ())
        if getattr(inp, "type", "") != "fasta" and getattr(inp, "role", "") not in ("database", "feature")
        for ext in getattr(inp, "extensions", ())
    }
    if exts:
        return exts
    return {
        str(ext).lower()
        for ext in getattr(spec, "supported_input_extensions", ())
        if str(ext).lower() not in _FASTA_EXTS and str(ext).lower() not in _AUX_INPUT_EXTS
    }


def _spec_output_exts(spec: Any) -> set[str]:
    return {
        suffix
        for out in getattr(spec, "outputs", ())
        if (suffix := Path(str(getattr(out, "pattern", "") or "").lower()).suffix)
    }


def _spec_has_required_output_ext(spec: Any, target_exts: set[str]) -> bool:
    return any(
        getattr(out, "required", False)
        and Path(str(getattr(out, "pattern", "") or "").lower()).suffix in target_exts
        for out in getattr(spec, "outputs", ())
    )


def _search_tool_rank(spec: Any, name: str) -> tuple[int, int, str]:
    has_ptm = int(any(getattr(fp, "format", "") == "ptm_table" for fp in getattr(spec, "file_params", ())))
    has_analyzers = int(bool(getattr(spec, "analyzers", ())))
    return (-has_ptm, -has_analyzers, name)


def _pair_matches(
    up_outs: set[str],
    s_spec: Any,
    spectrum_exts: set[str],
    require_search_accepts_spectrum: bool,
) -> bool:
    s_supported = {str(e).lower() for e in getattr(s_spec, "supported_input_extensions", ())}
    s_spectra = _spec_spectra_exts(s_spec)
    if require_search_accepts_spectrum:
        return not s_spectra.isdisjoint(spectrum_exts) and not up_outs.isdisjoint(s_supported)
    return not up_outs.isdisjoint(s_spectra)


def _rank_upstream_search_pair(
    adapter: RegistryToolAdapter,
    upstream_names: tuple[str, ...],
    search_names: tuple[str, ...],
    spectrum_exts: set[str],
    *,
    require_search_accepts_spectrum: bool,
) -> tuple[str, str] | None:
    pairs: list[tuple[tuple[Any, ...], str, str]] = []
    for up_name in upstream_names:
        up_spec = adapter.get_spec(up_name)
        up_outs = _spec_output_exts(up_spec)
        if not up_outs or _spec_spectra_exts(up_spec).isdisjoint(spectrum_exts):
            continue
        for s_name in search_names:
            s_spec = adapter.get_spec(s_name)
            if not _pair_matches(up_outs, s_spec, spectrum_exts, require_search_accepts_spectrum):
                continue
            s_supported = {str(e).lower() for e in getattr(s_spec, "supported_input_extensions", ())}
            req_match = int(_spec_has_required_output_ext(up_spec, s_supported))
            key = (_search_tool_rank(s_spec, s_name), -req_match, -len(_spec_spectra_exts(up_spec)), up_name)
            pairs.append((key, up_name, s_name))
    pairs.sort(key=lambda item: item[0])
    return (pairs[0][1], pairs[0][2]) if pairs else None


def _enforce_comparability_locks(pipeline: PipelineSpec, adapter: RegistryToolAdapter) -> PipelineSpec:
    steps: list[PipelineStepSpec] = []
    for step in pipeline.steps:
        spec = adapter.get_spec(adapter.resolve_step_tool(step))
        comp_base, comp_locked = comparability_locks_for_spec(spec)
        merged_base = {**step.base_params, **comp_base}
        merged_locked = tuple(dict.fromkeys((*step.locked_params, *comp_locked)))
        steps.append(
            PipelineStepSpec(
                step_id=step.step_id,
                required_capabilities=step.required_capabilities,
                required_families=step.required_families,
                tool_name=step.tool_name,
                base_params=merged_base,
                locked_params=merged_locked,
                input_from=step.input_from,
                static_inputs=step.static_inputs,
                analyzer_ids=step.analyzer_ids,
            )
        )
    locked_pipe = PipelineSpec(pipeline.pipeline_id, tuple(steps), pipeline.description)
    adapter.validate_pipeline(locked_pipe)
    return locked_pipe


def _pipeline_from_template(
    adapter: RegistryToolAdapter,
    template_name: str,
    spectrum_exts: set[str],
) -> PipelineSpec:
    from topdown_agent.templates import loader as tpl_loader

    templates, _warnings = tpl_loader.load_all(Path(__file__).resolve().parents[3] / "templates")
    tpl = templates.get(template_name)
    if tpl is None:
        raise CapabilityError(f"unknown official template {template_name!r}")
    upstream_of: dict[str, list[str]] = {}
    for edge in tpl.edges:
        upstream_of.setdefault(edge.dst, []).append(edge.src)
    kept: list[PipelineStepSpec] = []
    kept_ids: set[str] = set()
    for step in tpl.steps:
        if getattr(step, "kind", "tool") != "tool":
            continue
        spec = adapter.get_spec(step.tool)
        skip_conv = not kept and "convert" in getattr(spec, "family", ()) and spectrum_exts
        if skip_conv and _spec_spectra_exts(spec).isdisjoint(spectrum_exts):
            continue
        parents = tuple(u for u in upstream_of.get(step.step_id, ()) if u in kept_ids)
        kept.append(
            PipelineStepSpec(
                step_id=step.step_id, tool_name=step.tool, base_params=dict(step.params), input_from=parents,
            )
        )
        kept_ids.add(step.step_id)
    return _enforce_comparability_locks(PipelineSpec(f"tpl_{tpl.id}", tuple(kept), tpl.description), adapter)


def _make_two_step_pipeline(
    adapter: RegistryToolAdapter,
    pipe_id: str,
    up_step: PipelineStepSpec,
    search_tool: str,
    description: str,
) -> PipelineSpec:
    pipe = PipelineSpec(
        pipeline_id=pipe_id,
        steps=(
            up_step,
            PipelineStepSpec(
                step_id="search",
                required_families=("top-down", "search-engine"),
                tool_name=search_tool,
                input_from=(up_step.step_id,),
            ),
        ),
        description=description,
    )
    return _enforce_comparability_locks(pipe, adapter)


def _derive_pipeline_from_adapter(adapter: RegistryToolAdapter, spectrum_exts: set[str]) -> PipelineSpec:
    search_tools = adapter.find_tools(families=("top-down", "search-engine"))
    deconv_tools = adapter.find_tools(families=("top-down", "deconvolution"))
    feature_tools = adapter.find_tools(families=("top-down", "feature"))

    if pair := _rank_upstream_search_pair(
        adapter, deconv_tools, search_tools, spectrum_exts, require_search_accepts_spectrum=False,
    ):
        d_step = PipelineStepSpec(
            step_id="deconv", required_capabilities=("deconvolution",),
            required_families=("top-down", "deconvolution"), tool_name=pair[0],
        )
        return _make_two_step_pipeline(
            adapter, "auto_deconv_search", d_step, pair[1], "Auto-derived deconvolution and search pipeline.",
        )

    if pair := _rank_upstream_search_pair(
        adapter, feature_tools, search_tools, spectrum_exts, require_search_accepts_spectrum=True,
    ):
        f_step = PipelineStepSpec(
            step_id="features", required_families=("top-down", "feature"), tool_name=pair[0],
        )
        return _make_two_step_pipeline(
            adapter, "auto_feature_search", f_step, pair[1], "Auto-derived feature-finding and search pipeline.",
        )

    direct = [
        (name, adapter.get_spec(name))
        for name in search_tools
        if not _spec_spectra_exts(adapter.get_spec(name)).isdisjoint(spectrum_exts)
    ]
    if not direct:
        raise CapabilityError(f"no declarative pipeline supports input extensions {sorted(spectrum_exts)}")
    direct.sort(key=lambda item: _search_tool_rank(item[1], item[0]))
    s_name, _s_spec = direct[0]
    pipe = PipelineSpec(
        pipeline_id="auto_direct_search",
        steps=(PipelineStepSpec(step_id="search", required_families=("top-down", "search-engine"), tool_name=s_name),),
        description="Auto-derived direct database search pipeline.",
    )
    return _enforce_comparability_locks(pipe, adapter)


def build_declarative_pipeline(
    adapter: RegistryToolAdapter,
    *,
    inputs: Sequence[str],
    explicit_pipeline: PipelineSpec | Mapping[str, Any] | None = None,
    template_name: str | None = None,
) -> PipelineSpec:
    """Build and validate a comparability-locked PipelineSpec from explicit spec, template, or inputs."""
    if explicit_pipeline is not None and template_name is not None:
        raise ValueError("cannot specify both explicit_pipeline and template_name")
    if explicit_pipeline is not None:
        spec = (
            explicit_pipeline
            if isinstance(explicit_pipeline, PipelineSpec)
            else PipelineSpec.from_dict(explicit_pipeline)
        )
        return _enforce_comparability_locks(spec, adapter)
    spectrum_exts = {
        Path(p).suffix.lower()
        for p in inputs
        if Path(p).suffix.lower() not in _FASTA_EXTS and Path(p).suffix.lower() not in _AUX_INPUT_EXTS
    }
    if template_name is not None:
        if not isinstance(template_name, str) or not template_name.strip():
            raise ValueError(f"template_name must be a non-empty string, got {template_name!r}")
        return _pipeline_from_template(adapter, template_name.strip(), spectrum_exts)
    if not spectrum_exts:
        raise CapabilityError("cannot derive declarative pipeline without spectrum input extensions")
    return _derive_pipeline_from_adapter(adapter, spectrum_exts)


def infer_metric_pair(adapter: RegistryToolAdapter, pipeline: PipelineSpec) -> tuple[str, str | None]:
    """Infer primary and secondary metric names from the pipeline's declared analyzers."""
    analyzers = {
        str(decl.analyzer)
        for step in pipeline.steps
        for decl in getattr(adapter.get_spec(adapter.resolve_step_tool(step)), "analyzers", ())
    }
    if "proteoform_table" in analyzers:
        return "proteoform_pass_count", "named_ptm_count"
    if "ic_identification_tables" in analyzers:
        return "prsm_pass_count", "unique_proteins_pass"
    return "primary", "secondary"


def _validate_path_param_value(
    pname: str,
    val: Any,
    file_map: Mapping[str, Any],
    label: str,
    validate_path_fn: Any,
) -> None:
    items = (val,) if isinstance(val, str) else tuple(val) if isinstance(val, (list, tuple)) else ()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            continue
        cand = item.split("=", 1)[1].strip() if (pname == "annotation_by_group" and "=" in item) else item
        if pname in file_map and not file_map[pname].names_a_file(cand):
            continue
        validate_path_fn(cand, field=f"{label}.{pname}")


def _validate_step_param_overrides(
    spec: Any,
    params: Mapping[str, Any],
    *,
    label: str,
    validate_path_fn: Any,
    allow_template_comparability: bool = False,
) -> None:
    escape_params = {eh.param for eh in getattr(spec, "escape_hatches", ())}
    resource_params = set((getattr(spec, "resource_params", None) or {}).keys())
    comp_base, comp_locked = comparability_locks_for_spec(spec)
    comp_set = set(comp_locked)
    file_map = {fp.param: fp for fp in getattr(spec, "file_params", ())}
    path_params = _spec_path_like_params(spec)
    for pname, val in params.items():
        if pname in escape_params:
            raise ValueError(f"{label} cannot set escape hatch parameter {pname!r}")
        if pname in resource_params or pname.lower().endswith(_EXEC_PARAM_SUFFIXES):
            raise ValueError(f"{label} cannot override resource/executable parameter {pname!r}")
        if (
            not allow_template_comparability
            and pname in comp_set
            and (pname not in comp_base or val != comp_base[pname])
        ):
            raise ValueError(f"{label} cannot override comparability-locked parameter {pname!r}")
        if pname in path_params:
            _validate_path_param_value(pname, val, file_map, label, validate_path_fn)


def _validate_pipeline_steps(
    adapter: RegistryToolAdapter,
    pipe: PipelineSpec,
    *,
    prefix: str,
    validate_path_fn: Any,
    allow_template_comparability: bool = False,
) -> None:
    for step in pipe.steps:
        for static_in in step.static_inputs:
            validate_path_fn(static_in, field=f"{prefix}.{step.step_id}.static_inputs")
        spec = adapter.get_spec(adapter.resolve_step_tool(step))
        _validate_step_param_overrides(
            spec,
            step.base_params,
            label=f"{prefix}.{step.step_id}",
            validate_path_fn=validate_path_fn,
            allow_template_comparability=allow_template_comparability,
        )


def validate_v2_pipeline_and_fixed(
    pipeline_doc: dict[str, Any] | None,
    fixed: Mapping[str, Mapping[str, Any]],
    inputs: Sequence[str],
    validate_path_fn: Any,
    *,
    template_name: str | None = None,
) -> None:
    """Fail-closed validation of explicit v2 pipeline/template specs and fixed_params before launch."""
    if pipeline_doc is not None and template_name is not None:
        raise ValueError("cannot specify both pipeline and template_name")
    adapter = RegistryToolAdapter()
    if pipeline_doc is not None:
        raw_pipe = PipelineSpec.from_dict(pipeline_doc)
        adapter.validate_pipeline(raw_pipe)
        _validate_pipeline_steps(adapter, raw_pipe, prefix="pipeline", validate_path_fn=validate_path_fn)
    tpl_pipe: PipelineSpec | None = None
    if template_name is not None:
        tpl_pipe = build_declarative_pipeline(adapter, inputs=inputs, template_name=template_name)
        _validate_pipeline_steps(
            adapter, tpl_pipe, prefix="template", validate_path_fn=validate_path_fn,
            allow_template_comparability=True,
        )
    if not fixed:
        return
    pipe = tpl_pipe or build_declarative_pipeline(
        adapter, inputs=inputs, explicit_pipeline=pipeline_doc, template_name=template_name,
    )
    by_target: dict[str, Any] = {}
    for step in pipe.steps:
        tname = adapter.resolve_step_tool(step)
        spec = adapter.get_spec(tname)
        by_target[step.step_id] = spec
        by_target[tname] = spec
    for target, step_params in fixed.items():
        if target not in by_target:
            raise ValueError(f"fixed_params targets unknown pipeline step/tool {target!r}")
        if not isinstance(step_params, Mapping):
            raise ValueError(f"fixed_params[{target!r}] must be a mapping")
        spec = by_target[target]
        adapter.validate_params(spec.name, step_params)
        _validate_step_param_overrides(
            spec, step_params, label=f"fixed_params.{target}", validate_path_fn=validate_path_fn,
        )


def apply_fixed_params(
    pipeline: PipelineSpec,
    adapter: RegistryToolAdapter,
    fixed_params: Mapping[str, Mapping[str, Any]],
    *,
    lock_search_when_deconv: bool = False,
) -> tuple[PipelineSpec, dict[str, tuple[str, ...]]]:
    """Merge user fixed_params into pipeline base_params and return step->locked_params map."""
    has_deconv = any(
        "deconvolution" in getattr(adapter.get_spec(adapter.resolve_step_tool(s)), "family", ())
        for s in pipeline.steps
    )
    updated_steps: list[PipelineStepSpec] = []
    locked_map: dict[str, tuple[str, ...]] = {}
    for step in pipeline.steps:
        tool_name = adapter.resolve_step_tool(step)
        spec = adapter.get_spec(tool_name)
        extra = fixed_params.get(step.step_id) or fixed_params.get(tool_name) or {}
        extra_locks = list(extra.keys())
        if lock_search_when_deconv and has_deconv and "search-engine" in getattr(spec, "family", ()):
            extra_locks.extend(spec.param_defs.keys())
        locked_keys = tuple(dict.fromkeys((*step.locked_params, *extra_locks)))
        updated_steps.append(
            PipelineStepSpec(
                step_id=step.step_id,
                required_capabilities=step.required_capabilities,
                required_families=step.required_families,
                tool_name=step.tool_name,
                base_params={**step.base_params, **dict(extra)},
                locked_params=locked_keys,
                input_from=step.input_from,
                static_inputs=step.static_inputs,
                analyzer_ids=step.analyzer_ids,
            )
        )
        if locked_keys:
            locked_map[step.step_id] = locked_keys
    return PipelineSpec(pipeline.pipeline_id, tuple(updated_steps), pipeline.description), locked_map


__all__ = [
    "apply_fixed_params",
    "build_declarative_pipeline",
    "infer_metric_pair",
    "validate_v2_pipeline_and_fixed",
]
