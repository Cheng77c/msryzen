"""Post-execution facts, analyzer execution, and completion reporting."""
from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from typing import Any

from ..facts import compute_facts
from ..models import ToolResult
from ..specs import ToolSpec
from . import results
from .context import RunContext, _emit_progress, _utcnow
from .judge import VerdictOutcome


def _run_analysis(
    spec: ToolSpec,
    output_files: tuple[str, ...],
    facts: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pass the products through the analyzers ``spec`` declares and return the serialized
    AnalysisResult (``None`` when the tool declares none or no product matches).

    Each analyzer emits axis-tagged metrics (``topdown_agent.analysis.schema``). A tool that
    declares several (TopFD's feature and msalign files) gets one merged result keyed by
    its name; a tool with one gets that analyzer's result as is.
    """
    import dataclasses

    from topdown_agent.analysis import AnalysisResult
    from topdown_agent.analysis.registry import ANALYZERS

    tool_name = spec.name

    def _serialize(result: AnalysisResult) -> dict[str, Any]:
        result.tool = tool_name
        return dataclasses.asdict(result)

    def _merge(*results: AnalysisResult) -> AnalysisResult:
        """Merge multiple per-file AnalysisResult into one tool-level result.

        Profiles are shallow-merged (later results override earlier on
        conflict); raw_params preserves per-file scoping by nesting the
        leaf file_type under its key. Errors short-circuit by surfacing
        the first non-None ``error`` encountered.
        """
        non_empty = [r for r in results if r is not None]
        if not non_empty:
            return AnalysisResult(tool=tool_name, file_type="", profile={})
        merged_profile: dict[str, Any] = {}
        merged_metrics = []
        merged_raw_params: dict[str, Any] = {}
        merged_file_types: list[str] = []
        merged_error: str | None = None
        for r in non_empty:
            if r.error and merged_error is None:
                merged_error = r.error
            merged_profile.update(r.profile or {})
            merged_metrics.extend(r.metrics or [])
            if r.raw_params:
                merged_raw_params[r.file_type] = r.raw_params
            merged_file_types.append(r.file_type)
        return AnalysisResult(
            tool=tool_name,
            file_type="+".join(merged_file_types),
            profile=merged_profile,
            metrics=merged_metrics,
            raw_params=merged_raw_params,
            error=merged_error,
        )

    if not spec.analyzers:
        return None
    # The spectrum count comes from the result facts alone.
    sources = {"facts": facts or {}}
    try:
        results: list[AnalysisResult] = []
        for decl in spec.analyzers:
            path = decl.pick(output_files)
            if path is not None:
                kwargs = {key: _dotted(sources, source) for key, source in decl.passes}
                results.append(ANALYZERS[decl.analyzer](path, **kwargs))
        if not results:
            return None
        if len(spec.analyzers) == 1:
            return _serialize(results[0])
        return _serialize(_merge(*results))
    except Exception as exc:  # pragma: no cover — defensive surface
        return {"tool": tool_name, "error": str(exc), "metrics": []}


def _dotted(sources: dict[str, Any], path: str) -> Any:
    """``facts.spectra.count`` looked up in ``sources``; ``None`` where a level is missing."""
    value: Any = sources
    for part in path.split("."):
        value = (value or {}).get(part) if isinstance(value, dict) else None
    return value


async def finalize_completed(ctx: RunContext, outcome: VerdictOutcome) -> ToolResult:
    """Compute facts, run analyzers, emit completion progress, and build ``ToolResult``."""
    cfg = ctx.cfg
    spec = cfg.spec
    # The analyzers need the spectrum count before the wrapper computes the facts.
    facts = await asyncio.to_thread(
        compute_facts, spec, output_files=outcome.output_files,
        input_paths=tuple(s.path for s in cfg.input_specs), params=ctx.runtime_params,
    )
    metadata = dict(outcome.metadata)
    analysis = await asyncio.to_thread(_run_analysis, spec, outcome.output_files, facts)
    if analysis is not None:
        metadata["analysis"] = analysis
    assert ctx.last_progress is not None
    completed = replace(
        ctx.last_progress,
        status="completed",
        message=f"{spec.name} completed",
        timestamp=_utcnow(),
        elapsed_seconds=round(time.monotonic() - ctx.started_monotonic, 3),
        last_log_line=list(ctx.log_tail)[-1] if ctx.log_tail else ctx.last_progress.last_log_line,
    )
    await _emit_progress(cfg.on_progress, completed)
    return results.from_ctx(
        ctx, "completed", exit_code=ctx.return_code, output_files=outcome.output_files,
        warnings=outcome.warnings, metadata=metadata,
    )
