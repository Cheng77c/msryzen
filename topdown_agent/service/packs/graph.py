"""Read-only graph projection evaluated by declarative preflight rules.

Rules judge a step against the rest of the graph through capabilities, parameters,
and edges without ever learning another step's tool name, so a user pack declaring
a capability receives the same treatment as a builtin pack.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Issue:
    """One preflight finding; ``late`` ones are reported after per-step checks."""

    severity: str
    code: str
    field: str
    message: str
    late: bool = False


@dataclass(frozen=True, slots=True)
class Binding:
    """One input binding attached to a graph step."""

    name: str
    source: str
    step_source: str | None


@dataclass(frozen=True, slots=True)
class StepView:
    """Capability and parameter snapshot of one step in a workflow graph."""

    step_id: str
    params: Mapping[str, Any]
    effective: Mapping[str, Any]
    capabilities: tuple[str, ...]
    inputs: tuple[Binding, ...]
    reused: bool
    fanout_blocked_by: tuple[str, ...] = ()
    resolved_params: Mapping[str, Any] = field(default_factory=dict)
    output_types: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphView:
    """Workflow graph snapshot passed to declarative graph rule evaluators."""

    steps: Mapping[str, StepView]
    edges: tuple[tuple[str, str], ...]
    raw_paths: tuple[str, ...] = ()
    spectra: tuple[str, ...] = ()
    annotation_path: str | None = None
    context: Mapping[str, Any] = field(default_factory=dict)
    submitting: bool = False

    def parents(self, step_id: str) -> list[str]:
        return [src for src, dst in self.edges if dst == step_id]

    def ancestors(self, step_id: str) -> set[str]:
        seen: set[str] = set()
        stack = self.parents(step_id)
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                stack.extend(self.parents(current))
        return seen

    def capable(self, step_id: str, capability: str) -> bool:
        step = self.steps.get(step_id)
        return step is not None and capability in step.capabilities

    def param_value(self, step_id: str, name: str, default: Any = None) -> Any:
        """Resolved value of ``name`` on ``step_id`` (defaults + derived + canvas params)."""
        step = self.steps.get(step_id)
        if step is None:
            return default
        if name in step.resolved_params:
            return step.resolved_params[name]
        if name in step.effective:
            return step.effective[name]
        return step.params.get(name, default)
