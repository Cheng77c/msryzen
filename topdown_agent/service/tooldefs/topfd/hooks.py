"""Hooks of the builtin tool topfd (see tool.yaml `hooks:`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from topdown_agent.service.hookkit import require_file as _require_file
from topdown_agent.service.models import FieldError
from topdown_agent.service.tooldefs.graph import GraphView, Issue, StepView

# ---------------------------------------------------------------------------
# TopFD


def validate_inputs(inputs: tuple[Path, ...], params: dict[str, Any]) -> None:
    del params
    if len(inputs) != 1:
        raise ValueError("topfd requires exactly one input file")
    path = inputs[0]
    errors: list[FieldError] = []
    _require_file(path, "input_files[0]", errors)
    if path.suffix.lower() not in {".mzml", ".mzxml"}:
        errors.append(
            FieldError(
                field="input_files[0]",
                code="UNSUPPORTED_EXTENSION",
                message="topfd only accepts .mzML/.mzXML inputs",
            )
        )
    if errors:
        raise ValueError("topfd input validation failed: " + "; ".join(err.message for err in errors))


def _merge_param(converter: StepView) -> str | None:
    """The param through which a converter step merges its runs, if one is switched on: one
    of those that keep it from fanning out (its fanout.blocked_by_params)."""
    return next((p for p in converter.fanout_blocked_by
                 if str(converter.effective.get(p, False)).lower() in ("true", "1")), None)


def preflight(step: StepView, graph: GraphView) -> list[Issue]:
    """Not declarable: TopFD cannot read several raw files merged into one mzML by an
    upstream converter (the scan numbers restart in one file and deconvolution crashes)."""
    if step.reused:
        return []
    merged = [a for a in sorted(graph.ancestors(step.step_id))
              if graph.capable(a, "format_converter") and _merge_param(graph.steps[a])]
    if not merged or len(graph.spectra) < 2:
        return []
    return [Issue(
        "error", "TOPFD_MERGED_RUNS", f"steps.{merged[0]}.params.{_merge_param(graph.steps[merged[0]])}",
        f"步骤 {merged[0]} 开启了合并（merge），会把 {len(graph.spectra)} 个原始文件合成一个 mzML，"
        f"而 {step.step_id}（TopFD）不支持这样的输入，运行时会崩溃。"
        f"请关闭 {merged[0]} 的合并，让每个原始文件分别处理")]
