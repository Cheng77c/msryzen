"""Input staging and cleanup stage for tool execution."""
from __future__ import annotations

from contextlib import suppress

from .. import beneath_io, staging
from ..models import ToolResult
from . import results
from .context import RunContext, _inventory_thread
from .staging_io import (
    StagedNameClash,
    StagingCancelled,
    _prepare_inputs,
    _staged_copies_changed,
)
from .staging_io import (
    _clean_staged as _clean_staged,
)


async def prepare_step_inputs(ctx: RunContext) -> ToolResult | None:
    """Stage declared inputs into the step directory."""
    cfg = ctx.cfg
    run_id = str(ctx.runtime_params.get("run_id") or "") or None
    ws_root = ctx.runtime_params.get("_workspace_root")
    try:
        ctx.prepared_inputs, ctx.staged_inputs = await _inventory_thread(
            lambda: beneath_io.call_with_anchor(
                ws_root, _prepare_inputs,
                cfg.spec, cfg.input_specs, cfg.output_root,
                cfg.cancel_requested, run_id=run_id, src_before=cfg.src_before,
                workspace_root=ws_root,
            )
        )
    except (StagedNameClash, staging.StagingNoSpace, OSError) as exc:
        return results.staging_error(ctx, exc)
    except StagingCancelled as exc:
        return await results.cancelled(ctx, during_staging=True, reason=str(exc) or None)
    return None


def _read_changed_copies(ctx: RunContext) -> list[str]:
    run_id = str(ctx.runtime_params.get("run_id") or "")
    ws_root = ctx.runtime_params.get("_workspace_root")
    return list(dict.fromkeys(_staged_copies_changed(ctx.cfg.output_root, run_id, workspace_root=ws_root)))


async def cleanup_staged(ctx: RunContext) -> None:
    """Record any rewritten staged copies and remove staged inputs."""
    cleanup_errors = ctx.execution.setdefault("staging_cleanup_errors", [])
    with suppress(Exception):
        ctx.execution["staged_copies_changed"] = await _inventory_thread(_read_changed_copies, ctx)
    if ctx.staged_inputs is not None:
        await _inventory_thread(_clean_staged, ctx.staged_inputs, cleanup_errors, keep=ctx.claimed_outputs)
