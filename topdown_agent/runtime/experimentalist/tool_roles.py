"""Registry-backed tool role discovery for AutoSearch v1.

Resolves the top-down search engine, deconvolution engine, and raw-format
converter lazily from builtin ``TOOL_SPECS`` by declared family, capability,
input/output types, suite membership, and ``tuning.knobs`` so platform code
contains no tool names and importing never fails on user-disabled tools.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any


def _is_builtin(spec: Any) -> bool:
    return getattr(spec, "origin", "builtin") == "builtin"


def _input_types(spec: Any) -> set[str]:
    return {getattr(inp, "type", "") for inp in getattr(spec, "inputs", ())}


def _output_types(spec: Any) -> set[str]:
    return {getattr(out, "type", "") for out in getattr(spec, "outputs", ())}


def _suite_id(spec: Any) -> str | None:
    pack = getattr(spec, "pack", None)
    return getattr(pack, "suite_id", None) if pack is not None else None


def _tuning_map(spec: Any) -> Mapping[str, Any] | None:
    pack = getattr(spec, "pack", None)
    tuning = getattr(pack, "tuning", None) if pack is not None else None
    return tuning if isinstance(tuning, Mapping) else None


def _has_tuning_knobs(spec: Any) -> bool:
    return bool((_tuning_map(spec) or {}).get("knobs"))


def _find_search_tool(tools: Mapping[str, Any]) -> tuple[str, Any]:
    candidates = [
        (tid, spec)
        for tid, spec in sorted(tools.items())
        if _is_builtin(spec)
        and _has_tuning_knobs(spec)
        and "top-down" in getattr(spec, "family", ())
        and "search-engine" in getattr(spec, "family", ())
        and "msalign.ms2" in _input_types(spec)
        and "proteoform_tsv" in _output_types(spec)
    ]
    if not candidates:
        raise LookupError("no builtin top-down proteoform search engine declares tuning.knobs for msalign.ms2")
    return candidates[0]


def _find_deconv_tool(tools: Mapping[str, Any], search_suite: str | None) -> tuple[str, Any]:
    candidates = [
        (tid, spec)
        for tid, spec in sorted(tools.items())
        if _is_builtin(spec)
        and _has_tuning_knobs(spec)
        and "deconvolution" in getattr(spec, "capabilities", ())
        and "top-down" in getattr(spec, "family", ())
        and {"msalign.ms2", "feature.ms2"}.issubset(_output_types(spec))
    ]
    if not candidates:
        raise LookupError("no builtin top-down deconvolution tool declares tuning.knobs for msalign.ms2/feature.ms2")
    candidates.sort(
        key=lambda item: (
            0 if search_suite is not None and _suite_id(item[1]) == search_suite else 1,
            item[0],
        )
    )
    return candidates[0]


def _find_converter_tool(tools: Mapping[str, Any]) -> tuple[str, Any]:
    candidates = [
        (tid, spec)
        for tid, spec in sorted(tools.items())
        if _is_builtin(spec)
        and "format_converter" in getattr(spec, "capabilities", ())
        and "mzml" in _output_types(spec)
    ]
    if not candidates:
        raise LookupError("no builtin format_converter tool produces mzml")
    return candidates[0]


@lru_cache(maxsize=1)
def _builtin_tools() -> Mapping[str, Any]:
    from topdown_agent.service.specs import TOOL_SPECS

    return {tid: spec for tid, spec in TOOL_SPECS.items() if _is_builtin(spec)}


@lru_cache(maxsize=1)
def _resolve_roles() -> Mapping[str, Any]:
    tools = _builtin_tools()
    search_tool, search_spec = _find_search_tool(tools)
    deconv_tool, deconv_spec = _find_deconv_tool(tools, _suite_id(search_spec))
    converter_tool, _converter_spec = _find_converter_tool(tools)
    return {
        "SEARCH_TOOL": search_tool,
        "DECONV_TOOL": deconv_tool,
        "CONVERTER_TOOL": converter_tool,
        "SEARCH_LABEL": str(getattr(search_spec, "label", "") or search_tool),
        "DECONV_LABEL": str(getattr(deconv_spec, "label", "") or deconv_tool),
        "SEARCH_PREFIX": f"{search_tool}.",
        "DECONV_PREFIX": f"{deconv_tool}.",
        "PIPELINE_ORDER": (deconv_tool, search_tool),
        "VISIT_ORDER": (search_tool, deconv_tool),
        "MODES": (search_tool, deconv_tool, "joint"),
        "TUNED_TOOLS": {
            search_tool: (search_tool,),
            deconv_tool: (deconv_tool,),
            "joint": (deconv_tool, search_tool),
        },
        "PIPELINE_TOOLS": {
            search_tool: (search_tool,),
            deconv_tool: (deconv_tool, search_tool),
            "joint": (deconv_tool, search_tool),
        },
    }


def __getattr__(name: str) -> Any:
    roles = _resolve_roles()
    if name in roles:
        return roles[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def spec_for(tool_id: str) -> Any:
    """Return the builtin ToolSpec for *tool_id*."""
    tools = _builtin_tools()
    if tool_id not in tools:
        raise KeyError(f"unknown builtin tool in registry: {tool_id!r}")
    return tools[tool_id]


def pack_tuning(tool_id: str) -> Mapping[str, Any]:
    """Return the validated ``tuning.yml`` mapping for *tool_id* (empty when absent)."""
    return _tuning_map(spec_for(tool_id)) or {}


def tuning_knob_specs() -> dict[str, tuple[Any, Mapping[str, Any]]]:
    """Return ``{tool_id: (spec, tuning)}`` for builtin tools declaring ``knobs``."""
    tools = _builtin_tools()
    pipeline_order = _resolve_roles()["PIPELINE_ORDER"]
    ordered_ids = [*pipeline_order, *(tid for tid in sorted(tools) if tid not in pipeline_order)]
    out: dict[str, tuple[Any, Mapping[str, Any]]] = {}
    for tid in ordered_ids:
        spec = tools.get(tid)
        if spec is None:
            continue
        tuning = _tuning_map(spec)
        if tuning and tuning.get("knobs"):
            out[tid] = (spec, tuning)
    return out


def disabled_pipeline_tools(
    tools: Iterable[str], *, workspace: Path | str | None = None,
) -> list[tuple[str, Any]]:
    """Return ``[(tool_id, disabled_spec_or_none)]`` for tools not enabled in the active registry."""
    from topdown_agent.service import registry

    view = registry.view(workspace)
    blocked: list[tuple[str, Any]] = []
    for tid in tools:
        if tid in view.disabled:
            blocked.append((tid, view.disabled[tid]))
        elif tid not in view.tools:
            blocked.append((tid, None))
    return blocked


def search_key(param: str) -> str:
    """Return ``<search_tool>.<param>``."""
    return f"{_resolve_roles()['SEARCH_TOOL']}.{param}"


def deconv_key(param: str) -> str:
    """Return ``<deconv_tool>.<param>``."""
    return f"{_resolve_roles()['DECONV_TOOL']}.{param}"


def __dir__() -> list[str]:
    return sorted([*__all__, *_resolve_roles()])


__all__ = [
    "deconv_key",
    "disabled_pipeline_tools",
    "pack_tuning",
    "search_key",
    "spec_for",
    "tuning_knob_specs",
]
