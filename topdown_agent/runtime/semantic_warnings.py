"""Nonblocking graph hints from declared formats and the runtime's own binding.

Pure: no files, registry lookups or tool execution. Coarse type compatibility
does not establish a table's columns or a spectrum's processing state.
"""
from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any, Iterable

from topdown_agent.runtime.dag_plan import (
    _SPECTRA_TYPES, _field, _simulated_products, _simulated_workflow_inputs,
)
from topdown_agent.service.binding import SampleSelectionError, artifact_type, resolve
from topdown_agent.service.role_labels import deconv_label


def _lbl(specs: Any, tool: str) -> str:
    return getattr(specs.get(tool), "label", None) or tool
from topdown_agent.templates.loader import _parse_input_bindings
from topdown_agent.templates.models import Template, TemplateEdge, TemplateStep, TemplateValidationError


def semantic_warnings(steps: Iterable[Any], edges: Iterable[Any], specs: Any,
                      *, raw_paths: Iterable[str] = (), samples: Any = None) -> list[dict[str, str]]:
    """The same hints for a connection edit, complete preflight and run plan."""
    normalized = []
    for step in steps:
        params = _field(step, "params") or {}
        if not isinstance(params, Mapping):
            # Parameter validation belongs to preflight, never to a graph hint.
            return []
        try:
            inputs = (_parse_input_bindings(str(_field(step, "step_id")), _field(step, "inputs"))
                      if isinstance(step, dict) else (_field(step, "inputs") or ()))
        except TemplateValidationError:
            # Editing an invalid draft still succeeds; its preflight owns the
            # schema error. A hint must not turn the edit into a new refusal.
            return []
        normalized.append(TemplateStep(
            str(_field(step, "step_id")), _field(step, "tool"),
            params, tuple(inputs), _field(step, "map_over")))
    by_id = {s.step_id: s for s in normalized}
    pairs = dict.fromkeys(
        (_field(e, "from") or _field(e, "src"), _field(e, "to") or _field(e, "dst"))
        for e in edges)
    template = Template("semantic-hints", "", "", tuple(normalized), tuple(
        TemplateEdge(a, b) for a, b in pairs if a in by_id and b in by_id))
    products = _simulated_products(template, specs)
    raw_paths = tuple(samples.files.values()) if samples is not None else tuple(raw_paths)
    workflow = _simulated_workflow_inputs(template, raw_paths)
    if raw_paths:
        workflow["raw"] = list(raw_paths)
    try:
        bindings = {
            s.step_id: resolve(template, s, products, workflow, specs, samples=samples).bindings
            for s in template.steps if s.tool in specs and getattr(specs[s.tool], "inputs", ())
        }
    except SampleSelectionError:
        # The compiled plan reports invalid selections. A graph hint must not
        # replace that structured error or prevent editing an incomplete draft.
        return []
    found: list[dict[str, str]] = []

    def emit(code: str, src: str, dst: str, message: str, *, field: str | None = None) -> None:
        warning = {"severity": "warning", "code": code,
                   "field": field or f"edges.{src}>{dst}", "message": message}
        if warning not in found:
            found.append(warning)

    for dst in template.steps:
        dst_spec = specs.get(dst.tool)
        slots = getattr(dst_spec, "inputs", ())
        dst_types = {o.type for o in getattr(dst_spec, "outputs", ())}
        for binding in bindings.get(dst.step_id, ()):
            src = by_id.get(binding["source_step"])
            if src is None:
                continue
            outputs = getattr(specs.get(src.tool), "outputs", ())
            bound_types = {artifact_type(p, outputs) for p in binding["files"]}
            processed_mzml = any(o.pattern.lower().endswith("_deconv.mzml") for o in outputs)
            dia_derived = any(o.pattern.lower().endswith("_diatracer.mzml") for o in outputs)
            feature_param = (getattr(dst_spec, "param_defs", {}) or {}).get("no_topfd_feature")
            disabled = dst.params.get("no_topfd_feature", getattr(feature_param, "default", None))
            if (binding["role"] == "feature" and processed_mzml
                    and feature_param is not None and disabled is False):
                emit("FEATURE_FORMAT_RISK", src.step_id, dst.step_id,
                     f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）：feature 输入"
                     f"的列约定可能与 {deconv_label()} feature 不同；请核实格式及 no_topfd_feature 参数。"
                     "这是兼容性风险提示，不能据此断言运行失败。")
            if (binding["role"] == "psms" and any(s.role == "glyco_masses" for s in slots)
                    and any(t.startswith("psm_tsv.") and t != "psm_tsv.quant" for t in bound_types)):
                emit("PSM_TABLE_FORMAT_RISK", src.step_id, dst.step_id,
                     f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）：已解析的 psms 来源是 "
                     f"{_lbl(specs, src.tool)} 表，其列格式与 {_lbl(specs, dst.tool)} 通常读取的 "
                     "Philosopher psm.tsv 约定不同；请核实转换与字段兼容性，类型同为 psm_tsv 并不保证可用。")
            if (binding["role"].startswith("spectra") and "mzml" in bound_types
                    and processed_mzml and "pepxml" in dst_types):
                emit("PROCESSED_SPECTRA_RISK", src.step_id, dst.step_id,
                     f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）：这里绑定的是"
                     "解卷积/标注后的 mzML，处理状态可能不适合常规底层肽段搜索路线；"
                     "请核实是否应改用原始谱图。扩展名兼容不代表处理路线兼容。")
            if (binding["role"].startswith("spectra") and "mzml" in bound_types
                    and dia_derived and "msalign.ms2" in dst_types):
                emit("DIA_TOPDOWN_ROUTE_RISK", src.step_id, dst.step_id,
                     f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）：绑定的是由 DIA "
                     "派生的伪 DDA 谱图，而下游产生 top-down msalign/feature；采集与处理路线"
                     "可能不适配，请核实实验类型和解卷积输入，不能只凭 mzML 类型判断适用。")
            if ("tsv" in bound_types and "msalign.ms2" in {o.type for o in outputs}
                    and "percolator_tsv" in dst_types and any(s.type == "pin" for s in slots)):
                emit("PIN_TABLE_FORMAT_RISK", src.step_id, dst.step_id,
                     f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）：这里解析到的是"
                     f"解卷积通用 TSV，并非已声明的 PIN 特征表；请核实 {_lbl(specs, dst.tool)} 需要的"
                     "特征列和目标/诱饵标签，TSV 扩展名本身不能证明满足 PIN 合同。")
        if any(s.role == "glyco_masses" and s.type == "file" for s in slots):
            actual = ", ".join(dict.fromkeys(
                b["source_step"] or "workflow" for b in bindings.get(dst.step_id, ())
                if b["role"] == "glyco_masses")) or "未解析"
            for edge in template.edges:
                if edge.dst != dst.step_id:
                    continue
                src = by_id[edge.src]
                out_types = {o.type for o in getattr(specs.get(src.tool), "outputs", ())}
                if {"msalign.ms2", "feature.ms2", "file"} <= out_types:
                    emit("AUXILIARY_FILE_ROLE_RISK", src.step_id, dst.step_id,
                         f"{src.step_id}（{src.tool}）→ {dst.step_id}（{dst.tool}）这条边连接"
                         "了解卷积产物；通用 file 类型不能说明它适合 glyco_masses 的糖基质量表"
                         f"合同。当前该槽解析来源为 {actual}，并不代表来自这条边；请核实实际绑定与格式。")

    spectra_types = _SPECTRA_TYPES | {"msalign", "pbf"}
    result_types = {"pepxml", "pin", "psm_tsv", "percolator_tsv", "prsm_tsv",
                    "proteoform_tsv", "protein_tsv", "peptide_tsv", "combined_tsv"}

    def types_of(sid: str) -> set[str]:
        return {o.type for o in getattr(specs.get(by_id[sid].tool), "outputs", ())}

    searches = {s.step_id for s in template.steps
                if any(t in {"pepxml", "pin", "prsm_tsv"} or t.startswith("psm_tsv.") for t in types_of(s.step_id))
                and any(sl.type == "fasta" for sl in getattr(specs.get(s.tool), "inputs", ()))
                and any(sl.type.split(".")[0] in spectra_types
                        for sl in getattr(specs.get(s.tool), "inputs", ()))}

    def spectra_of(sid: str, visiting: frozenset[str] = frozenset()) -> set[tuple[str, str]]:
        if sid in visiting:
            return set()
        slots = {sl.role: sl.type for sl in getattr(specs.get(by_id[sid].tool), "inputs", ())}
        origins: set[tuple[str, str]] = set()
        for b in bindings.get(sid, ()):
            if slots.get(b["role"], "").split(".")[0] not in spectra_types:
                continue
            src = b["source_step"]
            # A container converter preserves the input spectra identity. Other
            # processing may split it: retain the selected artifact's identity,
            # so explicit Q1/Q2 bindings remain disjoint.
            if (src in by_id and "output_format" in
                    (getattr(specs.get(by_id[src].tool), "param_defs", {}) or {})
                    and types_of(src) & _SPECTRA_TYPES):
                origins.update(spectra_of(src, visiting | {sid}))
            else:
                origins.update((src or "workflow.raw", p) for p in b["files"])
        return origins

    def result_bindings(sid: str) -> list[dict[str, Any]]:
        return [b for b in bindings.get(sid, ()) if b["source_step"] in by_id
                and any(artifact_type(p, getattr(specs.get(by_id[b["source_step"]].tool), "outputs", ()))
                        .split(".")[0] in result_types for p in b["files"])]

    def result_origins(sid: str, visiting: frozenset[str] = frozenset()) -> set[str]:
        if sid in visiting:
            return set()
        if sid in searches:
            return {sid}
        return {origin for b in result_bindings(sid)
                for origin in result_origins(b["source_step"], visiting | {sid})}

    spectra = {sid: spectra_of(sid) for sid in searches}
    for dst in template.steps:
        if not any(t.split(".")[0] in result_types for t in types_of(dst.step_id)):
            continue
        for left, right in combinations(sorted(result_origins(dst.step_id)), 2):
            common = spectra[left] & spectra[right]
            if not common:
                continue
            # Say it at the first actual result merge, not again at each report
            # downstream. A mere graph dependency or shared FASTA never counts.
            if any({left, right} <= result_origins(b["source_step"])
                   for b in result_bindings(dst.step_id)):
                continue
            sources = ", ".join(sorted({origin for origin, _ in common}))
            emit("OVERLAPPING_SEARCH_RESULTS", left, dst.step_id,
                 f"{left}（{by_id[left].tool}）与 {right}（{by_id[right].tool}）的共同谱图来源为 "
                 f"{sources}，结果在 {dst.step_id}（{dst.tool}）合流，可能重复计数。"
                 "参数不同仍可能搜索到同一谱图；若要比较参数，请分别验证/报告或明确去重策略。",
                 field=f"steps.{dst.step_id}.inputs")
    return found
