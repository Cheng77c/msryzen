"""Input resolution helpers extracted from ``plan_run``."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from topdown_agent.service import bounded_walk
from topdown_agent.service.toolsandbox_mounts import (
    ProgramLocationRefused,
    build_host_policy,
    validate_host_read_path,
)
from topdown_agent.workspace import (
    WorkspaceError,
    WorkspaceNotSelectedError,
    WorkspacePathNotFoundError,
)
from topdown_agent.workspace.paths import (
    PathContext,
    file_param_paths,
    registered_read_roots,
)


def input_code(exc: WorkspaceError) -> str:
    """Map a workspace resolution failure to the stable plan error code."""
    if isinstance(exc, WorkspaceNotSelectedError):
        return "WORKSPACE_NOT_SELECTED"
    return "INPUT_NOT_FOUND" if isinstance(exc, WorkspacePathNotFoundError) else "INPUT_REFUSED"


def uses_run_annotation(spec: Any, name: str, overrides: dict[str, Any]) -> bool:
    """Whether step parameter *name* binds the run-level annotation file unless overridden."""
    return name not in overrides and any(
        slot.type == "annotation_tsv" and slot.as_ == f"param:{name}"
        for slot in getattr(spec, "inputs", ())
    )


def _validate_candidate(raw: str, ctx: PathContext) -> None:
    policy = build_host_policy(ctx.root, registered_roots=registered_read_roots(ctx))
    validate_host_read_path(raw, policy, base_dir=ctx.root)


async def validate_input_path(raw: str, ctx: PathContext) -> None:
    """Validate an input path against workspace symlink escapes before resolution."""
    try:
        await bounded_walk.to_thread(_validate_candidate, raw, ctx)
    except ProgramLocationRefused as exc:
        raise WorkspaceError(str(exc)) from exc


async def resolve_request_inputs(
    read_input: Any,
    plan: Any,
    raw_paths: list[str],
    fasta_path: str | None,
    annotation_path: str | None,
    fail: Any,
) -> tuple[list[str], str | None] | None:
    """Resolve top-level spectrum, FASTA, and annotation inputs for a workflow plan."""
    try:
        abs_raws = [await read_input(path) for path in raw_paths]
        abs_fasta = await read_input(fasta_path) if fasta_path else None
    except WorkspaceError as exc:
        fail(exc, input_code(exc), field_="raw_paths")
        return None
    if annotation_path:
        try:
            plan.abs_annotation = await read_input(annotation_path)
        except WorkspaceError as exc:
            fail(exc, input_code(exc), field_="annotation_path")
            return None
        if not await asyncio.to_thread(Path(plan.abs_annotation).is_file):
            fail(
                WorkspacePathNotFoundError(f"annotation file not found: {annotation_path}"),
                "INPUT_NOT_FOUND",
                field_="annotation_path",
                message=f"注释文件不存在：{annotation_path}",
            )
            return None
    return abs_raws, abs_fasta


async def _resolve_one_step(
    read_input: Any,
    step: Any,
    effective: Any,
    plan: Any,
    spec: Any,
    refused: dict[str, WorkspaceError],
) -> dict[str, Any] | None:
    paths = file_param_paths(spec, effective.params)
    if not paths:
        return None
    explicit = dict(plan.overrides.get(step.step_id) or {})
    for name, raw in paths.items():
        if plan.abs_annotation and uses_run_annotation(spec, name, explicit):
            continue
        try:
            path = await read_input(raw)
        except WorkspaceError as exc:
            refused[f"{step.step_id}.params.{name}"] = exc
            # Semantic preflight also inspects file contents for format hints.
            effective.params.pop(name)
            continue
        target = explicit if name in explicit else step.params
        target[name] = effective.params[name] = path
    if explicit:
        plan.overrides[step.step_id] = explicit
    return step.params


async def resolve_step_paths(
    read_input: Any,
    template: Any,
    checked: Any,
    plan: Any,
    specs: dict[str, Any],
    reused: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, WorkspaceError]]:
    """Write canonical paths to the effective template and the layer that supplied them."""
    updated: dict[str, Any] = {}
    refused: dict[str, WorkspaceError] = {}
    for step, effective in zip(template.steps, checked.steps, strict=True):
        if step.step_id in reused:
            continue
        params = await _resolve_one_step(read_input, step, effective, plan, specs.get(step.tool), refused)
        if params is not None:
            updated[step.step_id] = params
    return updated, refused


async def draft_fasta_jobs(
    read_input: Any,
    active: list[dict[str, Any]],
    overrides: dict[str, Any],
    specs: dict[str, Any],
    abs_fasta: str | None,
) -> list[dict[str, Any]]:
    """Build the FASTA decoy job for draft preflight when a decoy adder reads an authorized FASTA."""
    from topdown_agent.service import resource_check

    adders, contams = resource_check.fasta_decoy_steps(active, overrides, specs) if abs_fasta else ([], [])
    if not abs_fasta or not adders:
        return []
    try:
        path = await read_input(abs_fasta)
    except WorkspaceError:
        return []
    return [{"kind": "fasta", "field": "fasta_path", "path": path, "decoys": {}, "adders": adders, "contams": contams}]
