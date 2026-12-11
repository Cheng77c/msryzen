"""Pure service-layer tool display labels and suite aliases derived from builtin packs (D6)."""
from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_PACKS_DIR = Path(__file__).resolve().parents[2] / "packs"
_META_LABEL_RE = re.compile(r"""^label:\s*["']?([^"'\n#]+?)["']?\s*$""", re.MULTILINE)
_META_DIANN_LIB_RE = re.compile(r"^\s*file_format:\s*diann_library\b", re.MULTILINE)


def _builtin_specs() -> list[tuple[str, Any]]:
    from topdown_agent.service.specs import TOOL_SPECS

    return [
        (tid, spec)
        for tid, spec in sorted(TOOL_SPECS.items())
        if getattr(spec, "origin", "builtin") == "builtin"
    ]


def _input_types(spec: Any) -> set[str]:
    return {getattr(inp, "type", "") for inp in getattr(spec, "inputs", ())}


def _output_types(spec: Any) -> set[str]:
    return {getattr(out, "type", "") for out in getattr(spec, "outputs", ())}


def _suite_id(spec: Any) -> str | None:
    pack = getattr(spec, "pack", None)
    return getattr(pack, "suite_id", None) if pack is not None else None


def search_tool_and_label() -> tuple[str, str]:
    """Return ``(tool_id, display_label)`` of the builtin top-down proteoform search engine."""
    for tid, spec in _builtin_specs():
        fam = getattr(spec, "family", ())
        if (
            "top-down" in fam
            and "search-engine" in fam
            and "msalign.ms2" in _input_types(spec)
            and "proteoform_tsv" in _output_types(spec)
        ):
            return tid, str(getattr(spec, "label", "") or tid)
    raise LookupError("no builtin top-down proteoform search engine found in TOOL_SPECS")


def search_label() -> str:
    """Display label of the builtin top-down search engine."""
    return search_tool_and_label()[1]


def deconv_tool_and_label() -> tuple[str, str]:
    """Return ``(tool_id, display_label)`` of the primary builtin top-down deconvolution tool."""
    specs = _builtin_specs()
    search_suite = next(
        (_suite_id(spec) for tid, spec in specs if tid == search_tool_and_label()[0]),
        None,
    )
    candidates = [
        (tid, spec)
        for tid, spec in specs
        if "deconvolution" in getattr(spec, "capabilities", ())
        and "top-down" in getattr(spec, "family", ())
        and {"msalign.ms2", "feature.ms2"}.issubset(_output_types(spec))
    ]
    if not candidates:
        raise LookupError("no builtin top-down deconvolution tool found in TOOL_SPECS")
    candidates.sort(key=lambda item: (0 if search_suite and _suite_id(item[1]) == search_suite else 1, item[0]))
    tid, spec = candidates[0]
    return tid, str(getattr(spec, "label", "") or tid)


def deconv_label() -> str:
    """Display label of the primary builtin top-down deconvolution tool."""
    return deconv_tool_and_label()[1]


def converter_tool() -> str:
    """Tool id of the builtin raw-format converter producing mzML."""
    for tid, spec in _builtin_specs():
        if "format_converter" in getattr(spec, "capabilities", ()) and "mzml" in _output_types(spec):
            return tid
    raise LookupError("no builtin format_converter tool producing mzml found in TOOL_SPECS")


def stage_role_dirs() -> tuple[str, str, str]:
    """Return ``(search_dir, deconv_dir, convert_dir)`` stage folder names from builtin specs."""
    return search_tool_and_label()[0], deconv_tool_and_label()[0], converter_tool()


def umbrella_suite_label() -> str:
    """Display label of the builtin umbrella suite declared in ``packs/_detect/*.yml``."""
    from topdown_agent.service import tool_discovery

    return next(
        (p.label for p in tool_discovery.detect_probes() if p.companions and p.label),
        "Bottom-up",
    )


def prompt_route_labels() -> tuple[str, str, str, str, str]:
    """Return ``(deconv_primary, deconv_alt, search_label, search_tool, umbrella)`` for system prompts."""
    deconv_id, deconv_primary = deconv_tool_and_label()
    deconv_alt = next(
        (
            str(getattr(spec, "label", "") or tid)
            for tid, spec in _builtin_specs()
            if "deconvolution" in getattr(spec, "capabilities", ()) and tid != deconv_id
        ),
        deconv_primary,
    )
    search_id, search_lbl = search_tool_and_label()
    return deconv_primary, deconv_alt, search_lbl, search_id, umbrella_suite_label()


def rescorer_label() -> str:
    """Display label of the registered rescoring tool, or a generic fallback."""
    for tid, spec in _builtin_specs():
        if "percolator_tsv" in _output_types(spec):
            return str(getattr(spec, "label", "") or tid)
    return "The rescoring step"


def _dia_meta_in_tools_dir(tools_dir: Path) -> tuple[str, str] | None:
    if not os.path.isdir(tools_dir) or tools_dir.is_symlink():
        return None
    for tid in sorted(os.listdir(tools_dir)):
        meta = tools_dir / tid / "meta.yml"
        if not os.path.isfile(meta) or meta.is_symlink():
            continue
        raw = meta.read_text(encoding="utf-8", errors="replace")
        if _META_DIANN_LIB_RE.search(raw):
            m = _META_LABEL_RE.search(raw)
            return tid, (m.group(1).strip() if m else tid)
    return None


def _dia_engine_from_pack_files() -> tuple[str | None, str]:
    """Lightweight fallback reading builtin pack meta.yml without importing TOOL_SPECS."""
    if not os.path.isdir(_PACKS_DIR):
        return None, "DIA engine"
    for suite in sorted(os.listdir(_PACKS_DIR)):
        if suite.startswith(("_", ".")):
            continue
        suite_dir = _PACKS_DIR / suite
        if not os.path.isdir(suite_dir) or suite_dir.is_symlink():
            continue
        for ver in sorted(os.listdir(suite_dir)):
            hit = _dia_meta_in_tools_dir(suite_dir / ver / "tools")
            if hit is not None:
                return hit
    return None, "DIA engine"


def dia_engine_tool_and_label() -> tuple[str | None, str]:
    """Return ``(tool_id, display_label)`` for the registered DIA library engine."""
    if "topdown_agent.service.specs" not in sys.modules:
        return _dia_engine_from_pack_files()
    for tid, spec in _builtin_specs():
        if any(fp.format == "diann_library" for fp in getattr(spec, "file_params", ())):
            return tid, str(getattr(spec, "label", "") or tid)
    return None, "DIA engine"


def dia_engine_label() -> str:
    """Display label for the registered DIA library engine."""
    return dia_engine_tool_and_label()[1]


def visualize_labels() -> tuple[str, str, str, str, str]:
    """Return ``(converter, search, umbrella, dia, integrated)`` labels from builtin packs."""
    _, dia_label = dia_engine_tool_and_label()
    integrated = next(
        (
            str(getattr(spec, "label", "") or tid)
            for tid, spec in _builtin_specs()
            if {"bottom-up", "search-engine", "quant"} <= set(getattr(spec, "family", ()))
        ),
        "Integrated Search",
    )
    return converter_tool(), search_label(), umbrella_suite_label(), dia_label, integrated


def suite_family_aliases(static: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Derive suite-family viewer recipe aliases from builtin detect probes and capabilities."""
    from topdown_agent.service import tool_discovery

    out: dict[str, tuple[str, ...]] = dict(static)
    umbrellas = [p for p in tool_discovery.detect_probes() if p.companions]
    for probe in umbrellas:
        for comp in probe.companions:
            out.setdefault(comp, (comp, probe.id))
    umbrella_ids = tuple(p.id for p in umbrellas)
    tmt_tools = tuple(
        tid for tid, spec in _builtin_specs()
        if "isobaric_integration" in getattr(spec, "capabilities", ())
    )
    if tmt_tools or umbrella_ids:
        out["fp-tmt"] = ("fptmt", *tmt_tools, *umbrella_ids)
    return out
