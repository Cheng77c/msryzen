"""Production ToolService StepExecutor bridge, SplitProviders, and ActionDispatcher."""
from __future__ import annotations

import asyncio
import inspect
from collections.abc import Mapping, Sequence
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
    ResultParser,
    SearchProgram,
    StepExecutionOutcome,
    StepExecutionRequest,
    ToolAdapter,
)
from .tool_adapter import (
    ParameterValidationError,
    RegistryToolAdapter,
    _spec_path_like_params,
    resolve_confined_output,
)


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
        actions = tuple(dict.fromkeys(a for _spec, prog in phases for a in prog.metadata.supported_actions))
        dims = tuple(dict.fromkeys(d for _spec, prog in phases for d in prog.metadata.metric_dimensions))
        objectives = tuple(dict.fromkeys(o for _spec, prog in phases for o in prog.metadata.supported_objectives))
        phase_specs = tuple(spec for spec, _ in phases)
        self._metadata = ProgramMetadata(
            name=name,
            title=title or name,
            description=description or f"Composite search program ({len(phases)} phases)",
            required_capabilities=tuple(req_caps),
            required_families=tuple(req_fams),
            supported_objectives=objectives or ("balanced", "depth", "annotation"),
            phases=phase_specs,
            supported_actions=actions or ("tune_params",),
            metric_dimensions=dims,
            phase_names=tuple(spec.phase_id for spec in phase_specs),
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

    def extra_parsers(self, request: SearchRequest | None = None) -> dict[str, tuple[ResultParser, ...]]:
        """Aggregate extra ResultParsers declared by all child phase programs."""
        merged: dict[str, list[ResultParser]] = {}
        for _spec, prog in self._phases:
            getter = getattr(prog, "extra_parsers", None)
            if not callable(getter):
                continue
            sig = inspect.signature(getter)
            pos = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            raw_map = getter(request) if pos and request is not None else getter()
            for analyzer_id, parser_or_seq in (raw_map or {}).items():
                items = parser_or_seq if isinstance(parser_or_seq, (list, tuple)) else (parser_or_seq,)
                bucket = merged.setdefault(str(analyzer_id), [])
                bucket.extend(p for p in items if all(type(e) is not type(p) for e in bucket))
        return {k: tuple(v) for k, v in merged.items()}


class UnsupportedActionError(ValueError):
    """Raised fail-closed when an Action kind has no registered ActionHandler."""


class TuneParamsActionHandler:
    """Built-in handler applying validated parameter overrides to a known pipeline step."""

    def __init__(self, adapter: ToolAdapter | None = None) -> None:
        self._adapter = adapter

    def resolve(self, action: Action, context: ActionContext) -> ActionResolution:
        if not isinstance(action, TuneParamsAction):
            raise UnsupportedActionError(f"TuneParamsActionHandler cannot handle {action.kind!r}")
        step = next((s for s in context.pipeline.steps if s.step_id == action.step_id), None)
        if step is None:
            raise ParameterValidationError(
                f"unknown step_id {action.step_id!r} in pipeline {context.pipeline.pipeline_id!r}"
            )
        if self._adapter is not None:
            spec = self._adapter.get_spec(self._adapter.resolve_step_tool(step))
            path_param_names = _spec_path_like_params(spec)
            step_base = context.base_config.get(action.step_id, {})
            for pname, val in action.params.items():
                if pname in path_param_names and val != step_base.get(pname):
                    raise ParameterValidationError(
                        f"TuneParamsAction cannot modify file_param {pname!r} on step {action.step_id!r}"
                    )
        merged = {s: dict(params) for s, params in context.base_config.items()}
        merged.setdefault(action.step_id, {}).update(action.params)
        return ActionResolution(config=merged, pipeline=context.pipeline)


class ActionDispatcher:
    """Extensible Action kind -> ActionHandler registry with fail-closed dispatch."""

    def __init__(
        self,
        handlers: Mapping[str, ActionHandler] | None = None,
        *,
        adapter: ToolAdapter | None = None,
    ) -> None:
        self._handlers: dict[str, ActionHandler] = {"tune_params": TuneParamsActionHandler(adapter=adapter)}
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


def ensure_holdout_splittable(inputs: Sequence[str]) -> None:
    """Fail closed when validation='holdout' is requested without a splittable .msalign input."""
    if not any(Path(p).suffix.lower() == ".msalign" for p in inputs):
        raise ValueError(
            "validation='holdout' requires a deconvoluted .msalign input for A/B spectrum splitting; "
            "use validation='none' or deconvolute spectra to .msalign before enabling validation='holdout'"
        )


class SpectrumSplitProvider:
    """Deterministic A/B spectrum split provider backed by experimentalist.splits.split_msalign."""

    def __init__(
        self,
        *,
        split_root: Path,
        salt: str,
        anchor: str | Path | None = None,
        feature_path: Path | None = None,
    ) -> None:
        self._split_root = Path(split_root)
        self._salt = salt
        self._anchor = anchor
        self._feature_path = feature_path

    def _split_sync(self, inputs: tuple[str, ...], half: str) -> tuple[str, ...]:
        from topdown_agent.runtime.experimentalist import splits as exp_splits

        ensure_holdout_splittable(inputs)
        ms_idx = next(i for i, p in enumerate(inputs) if Path(p).suffix.lower() == ".msalign")
        ms_path = Path(inputs[ms_idx])
        src_roots = (Path(self._anchor),) if self._anchor is not None else ()
        feat_arg = self._feature_path or next(
            (Path(p) for p in inputs if Path(p).suffix.lower() == ".feature"), None,
        )
        groups = beneath_io.call_with_anchor(
            self._anchor, exp_splits.group_map, ms_path, src_roots=src_roots,
        )
        res = beneath_io.call_with_anchor(
            self._anchor,
            exp_splits.split_msalign,
            ms_path,
            self._split_root,
            self._salt,
            groups,
            feature_path=feat_arg,
            src_roots=src_roots,
        )
        half_ms = res.paths[half]
        half_feat = half_ms.with_suffix(".feature") if res.feature_split else None
        out: list[str] = []
        replaced_feat = False
        for idx, raw in enumerate(inputs):
            if idx == ms_idx:
                out.append(str(half_ms))
            elif half_feat is not None and Path(raw).suffix.lower() == ".feature":
                out.append(str(half_feat))
                replaced_feat = True
            else:
                out.append(raw)
        if half_feat is not None and not replaced_feat:
            out.append(str(half_feat))
        return tuple(out)

    async def resolve_inputs(
        self,
        inputs: tuple[str, ...],
        split: str,
        work_dir: Path,
    ) -> tuple[str, ...]:
        del work_dir
        if split == "full" or split not in ("selection", "heldout"):
            return inputs
        half = "A" if split == "selection" else "B"
        return await asyncio.to_thread(self._split_sync, inputs, half)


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

            self._tool_service = ToolService.auto()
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
