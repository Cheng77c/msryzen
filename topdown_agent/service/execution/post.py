"""Post-execution facts, analyzer execution, and completion reporting."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from .. import beneath_io, claiming, toolsandbox_host
from .. import facts as facts_mod
from ..models import ToolResult
from ..result_checks import L1Input, checker_error_verification, evaluate_run_verification, l4
from ..specs import ToolSpec
from . import results
from .context import RunContext, _emit_progress, _utcnow
from .judge import VerdictOutcome

logger = logging.getLogger(__name__)


def _run_analysis(
    spec: ToolSpec,
    output_files: tuple[str, ...],
    facts: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Pass the products through the analyzers ``spec`` declares and return the serialized
    AnalysisResult (``None`` when the tool declares none or no product matches).

    Each analyzer emits axis-tagged metrics (``topdown_agent.analysis.schema``). A tool that
    declares several (e.g. feature and msalign files) gets one merged result keyed by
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


def _evaluate_verification(ctx: RunContext, outcome: VerdictOutcome) -> dict[str, Any]:
    try:
        spec = claiming.with_alt(ctx.cfg.spec, ctx.alt)
        ws_raw = ctx.runtime_params.get("_workspace_root")
        ws_root = Path(ws_raw) if ws_raw else None
        l1_input = L1Input(
            spec=spec,
            exit_code=ctx.return_code,
            claimed=outcome.judge_files or outcome.output_files,
            output_root=ctx.cfg.output_root,
            stale=outcome.stale,
            interrupted=ctx.interrupted,
            signal_as_exit_code=bool(ctx.want_sandbox or ctx.cfg.spec.java_launched),
            log_lines=tuple(ctx.log_tail),
            workspace_root=ws_root,
        )
        return evaluate_run_verification(l1_input, output_files=outcome.output_files)
    except Exception as exc:  # isolation point: post-run verification is fail-open and logged
        logger.exception("Post-run verification setup failed")
        return checker_error_verification(exc)


def _compute_facts_for_analysis(ctx: RunContext, outcome: VerdictOutcome) -> dict[str, Any]:
    spec = ctx.cfg.spec
    params = ctx.runtime_params
    ws_raw = params.get("_workspace_root")
    eff_params = {
        k: v for k, v in params.items()
        if k not in {"binary_path", "run_id"} and not k.startswith("_")
    }
    run_id = str(params.get("run_id") or "") or None
    has_l4 = l4.has_l4_checks(spec)
    precomputed = outcome.l4_outcome if outcome.l4_outcome is not None else l4.L4RunResult(results=(), facts={})
    with (
        beneath_io.anchor_scope(ws_raw),
        toolsandbox_host.host_read_scope(output_root=ctx.cfg.output_root, workspace_root=ws_raw),
        l4.precomputed_l4_scope(precomputed),
    ):
        facts_doc = facts_mod.compute_facts(
            spec,
            output_files=outcome.output_files,
            input_paths=tuple(s.path for s in ctx.cfg.input_specs),
            params=eff_params,
            run_id=run_id,
            log_file=ctx.log_file if has_l4 else None,
        )
    l4.publish_computed_facts(facts_doc, output_files=outcome.output_files, run_id=run_id)
    return facts_doc


async def finalize_completed(ctx: RunContext, outcome: VerdictOutcome) -> ToolResult:
    """Compute analyzer facts, run L1/L2 verification, emit progress, and build ``ToolResult``."""
    cfg = ctx.cfg
    spec = cfg.spec
    ctx.execution["verification"] = await asyncio.to_thread(_evaluate_verification, ctx, outcome)
    metadata = dict(outcome.metadata)
    if spec.analyzers:
        if ctx.log_fh is not None:
            await asyncio.to_thread(ctx.log_fh.flush)
        # Compute facts once here and publish them to the outer runner via l4_carry_scope.
        facts = await asyncio.to_thread(_compute_facts_for_analysis, ctx, outcome)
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
