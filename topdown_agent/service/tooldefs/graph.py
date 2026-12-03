"""What a builtin tool's ``preflight`` hook sees of the graph it is checked in (L2b §3.4).

A hook judges its own step against the rest of the graph through capabilities, parameters and
edges; it never learns another step's tool name, so a user pack that declares a capability is
treated like the builtin tool it stands in for.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class Issue:
    """One preflight finding; ``late`` ones are reported after the per-step checks."""
    severity: str
    code: str
    field: str
    message: str
    late: bool = False


@dataclass(frozen=True, slots=True)
class Binding:
    name: str
    source: str
    step_source: str | None


@dataclass(frozen=True, slots=True)
class StepView:
    step_id: str
    params: Mapping[str, Any]                   # as written on the canvas
    effective: Mapping[str, Any]                # plus what the sample manifest derives
    capabilities: tuple[str, ...]
    inputs: tuple[Binding, ...]
    reused: bool
    fanout_blocked_by: tuple[str, ...] = ()     # params that merge its runs (fanout.blocked_by_params)


@dataclass(frozen=True)
class GraphView:
    steps: Mapping[str, StepView]
    edges: tuple[tuple[str, str], ...]
    raw_paths: tuple[str, ...] = ()
    spectra: tuple[str, ...] = ()               # the raw paths that are spectra files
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

    def with_capability(self, capability: str) -> list[str]:
        """Steps that declare ``capability``, in graph order."""
        return [sid for sid, s in self.steps.items() if capability in s.capabilities]
