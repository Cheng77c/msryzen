"""Production ToolService StepExecutor bridge, SplitProviders, and ActionDispatcher."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.service import beneath_io

from .contracts import Action, PhaseSpec, ProgramMetadata, SearchRequest, TuneParamsAction
from .protocols import (
    ActionContext,
    ActionHandler,
    ActionResolution,
    CascadeJudge,
    Policy,
    SearchProgram,
    StepExecutionOutcome,
    StepExecutionRequest,
)
from .tool_adapter import ParameterValidationError, RegistryToolAdapter, resolve_confined_output


class CompositeProgram:
    """Multi-phase SearchProgram that shares one WorldState and partitions budget by weight."""

    def __init__(
        self,
        name: str,
        phases: tuple[tuple[PhaseSpec, SearchProgram], ...],
        *,
        title: str = "",
        description: str = "",
    ) -> None:
        if not phases:
            raise ValueError("CompositeProgram requires at least one phase")
        self._phases = phases
        req_caps = sorted(
            {c for spec, prog in phases for c in (*spec.required_capabilities, *prog.metadata.required_capabilities)}
        )
        req_fams = sorted({f for _spec, prog in phases for f in prog.metadata.required_families})
        self._metadata = ProgramMetadata(
            name=name,
            title=title or name,
            description=description or f"Composite search program ({len(phases)} phases)",
            required_capabilities=tuple(req_caps),
            required_families=tuple(req_fams),
            phases=tuple(spec for spec, _ in phases),
        )

    @property
    def metadata(self) -> ProgramMetadata:
        return self._metadata

    @property
    def phases(self) -> tuple[tuple[PhaseSpec, SearchProgram], ...]:
        return self._phases

    def build_policy(self, adapter: RegistryToolAdapter, request: SearchRequest) -> Policy:
        return self._phases[0][1].build_policy(adapter, request)

    def build_fallback_policy(self, adapter: RegistryToolAdapter, request: SearchRequest) -> Policy:
        return self._phases[0][1].build_fallback_policy(adapter, request)

    def build_judge(self, request: SearchRequest) -> CascadeJudge:
        return self._phases[-1][1].build_judge(request)

    def elite_dimensions(self, request: SearchRequest) -> dict[str, str]:
        merged: dict[str, str] = {}
        for _spec, prog in self._phases:
            merged.update(prog.elite_dimensions(request))
        return merged


class UnsupportedActionError(ValueError):
    """Raised fail-closed when an Action kind has no registered ActionHandler."""


class TuneParamsActionHandler:
    """Built-in handler applying validated parameter overrides to a known pipeline step."""

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        if not isinstance(action, TuneParamsAction):
            raise UnsupportedActionError(f"TuneParamsActionHandler cannot handle {action.kind!r}")
        valid_steps = {step.step_id for step in context.pipeline.steps}
        if action.step_id not in valid_steps:
            raise ParameterValidationError(
                f"unknown step_id {action.step_id!r} in pipeline {context.pipeline.pipeline_id!r}"
            )
        merged = {step: dict(params) for step, params in context.base_config.items()}
        merged.setdefault(action.step_id, {}).update(action.params)
        return ActionResolution(config=merged, pipeline=context.pipeline)


class ActionDispatcher:
    """Extensible Action kind -> ActionHandler registry with fail-closed dispatch."""

    def __init__(self, handlers: Mapping[str, ActionHandler] | None = None) -> None:
        self._handlers: dict[str, ActionHandler] = {"tune_params": TuneParamsActionHandler()}
        if handlers:
            self._handlers.update(handlers)

    def register(self, kind: str, handler: ActionHandler) -> None:
        """Register or override an ActionHandler for *kind*."""
        self._handlers[kind] = handler

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        """Dispatch *action* to its handler, failing closed if unregistered."""
        handler = self._handlers.get(action.kind)
        if handler is None:
            raise UnsupportedActionError(f"no ActionHandler registered for action kind {action.kind!r}")
        return handler.resolve(action, context)


class IdentitySplitProvider:
    """Pass-through SplitProvider returning the original request inputs unchanged."""

    async def resolve_inputs(
        self,
        inputs: tuple[str, ...],
        split: str,
        work_dir: Path,
    ) -> tuple[str, ...]:
        return inputs


class StaticSplitProvider:
    """SplitProvider mapping explicit split names (selection/heldout/full) to isolated inputs."""

    def __init__(self, splits: Mapping[str, tuple[str, ...]]) -> None:
        self._splits = {str(k): tuple(v) for k, v in splits.items()}

    async def resolve_inputs(
        self,
        inputs: tuple[str, ...],
        split: str,
        work_dir: Path,
    ) -> tuple[str, ...]:
        if split not in self._splits:
            raise KeyError(f"unknown split {split!r}; configured splits: {sorted(self._splits)}")
        return self._splits[split]


class ToolServiceStepExecutor:
    """Production StepExecutor bridging declarative steps to ToolService.submit."""

    def __init__(
        self,
        *,
        tool_service: Any | None = None,
        workspace: Path | None = None,
        timeout_s: float | None = None,
        anchor: str | Path | None = None,
    ) -> None:
        self._tool_service = tool_service
        self._workspace = workspace
        self._timeout_s = timeout_s
        self._anchor = anchor

    def _get_service(self) -> Any:
        if self._tool_service is None:
            from topdown_agent.service.service import ToolService

            self._tool_service = ToolService()
        return self._tool_service

    async def execute_step(self, request: StepExecutionRequest) -> StepExecutionOutcome:
        """Execute one tool step via ToolService and verify output path confinement."""
        from topdown_agent.runtime.models import InputSpec, InputType

        effective_anchor = (
            request.anchor
            or (str(self._anchor) if self._anchor is not None else None)
            or (str(self._workspace) if self._workspace is not None else None)
        )
        await asyncio.to_thread(
            beneath_io.call_with_anchor, effective_anchor, beneath_io.ensure_root_dir, request.work_dir,
        )
        svc = await asyncio.to_thread(self._get_service)
        input_specs = [
            InputSpec(path=p, input_type=InputType.PRIMARY, name=Path(p).name)
            for p in request.inputs
        ]
        handle = await svc.submit(
            request.tool_name,
            input_specs,
            str(request.work_dir),
            params=dict(request.params),
            workspace=effective_anchor,
        )
        try:
            result = await handle.wait(timeout=self._timeout_s)
        except (TimeoutError, asyncio.CancelledError):
            await _cancel_handle(handle)
            raise
        confined_files: list[str] = []
        for raw_file in tuple(getattr(result, "output_files", ())):
            _safe_path, rel = await asyncio.to_thread(
                resolve_confined_output, request.work_dir, str(raw_file), anchor=effective_anchor,
            )
            confined_files.append(rel)
        status = "ok" if getattr(result, "status", "") == "completed" else "failed"
        return StepExecutionOutcome(
            step_id=request.step_id,
            tool_name=request.tool_name,
            status=status,
            output_files=tuple(confined_files),
            elapsed_s=float(getattr(result, "duration_seconds", 0.0)),
            error=getattr(result, "error_message", None),
        )


async def _cancel_handle(handle: Any) -> None:
    cancel_fn = getattr(handle, "cancel", None)
    if callable(cancel_fn):
        res = cancel_fn()
        if inspect.isawaitable(res):
            await res
