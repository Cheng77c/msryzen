"""Template dataclasses — frozen, hashable, shared by loader + API.

Spec: docs/design/template-system-design.md §1.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from topdown_agent.service.models import ToolName


@dataclass(frozen=True, slots=True)
class InputBinding:
    """One named input of a step and where its files come from.

    `edges` say what runs before what; they cannot say *which* artifact a step
    is handed. Without that, a step can only ever read its direct predecessors'
    outputs — which is why a DIA engine whose predecessor is a pseudo-DDA
    converter could never be given the original DIA runs it is supposed to
    quantify.

    source is one of:
      ``workflow.raw``        the workflow's input spectra
      ``workflow.fasta``      the workflow's input FASTA
      ``<step_id>``           every output of that step
      ``<step_id>.<suffix>``  only that step's outputs whose name ends in
                              `.<suffix>` (e.g. `build_library.tsv`)
      ``<step_id>._<suffix>`` only outputs whose name ends in `_<suffix>`
                              (e.g. `deconv._ms2.msalign`)
    """
    name: str
    source: str
    # None preserves the historical whole-workflow binding. Keys are resolved
    # against the tab's manifest version, never interpreted as file paths.
    sample_keys: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.sample_keys is None:
            return
        keys = self.sample_keys
        if (self.source != "workflow.raw" or not isinstance(keys, (tuple, list))
                or not keys or any(not isinstance(k, str) or not k.strip() for k in keys)
                or len(set(keys)) != len(keys)):
            raise TemplateValidationError(
                "sample_keys must be a nonempty list of distinct sample keys on workflow.raw")
        object.__setattr__(self, "sample_keys", tuple(keys))

    def as_dict(self) -> dict[str, Any]:
        return {"from": self.source,
                **({"sample_keys": list(self.sample_keys)} if self.sample_keys is not None else {})}

    @property
    def step_source(self) -> str | None:
        """The producing step_id, or None for a workflow-level source."""
        if self.source.startswith("workflow."):
            return None
        return self.source.split(".", 1)[0]

    @property
    def suffix(self) -> str | None:
        """Artifact filter for step sources (`build_library.tsv` → `.tsv`)."""
        if self.source.startswith("workflow.") or "." not in self.source:
            return None
        suffix = self.source.split(".", 1)[1]
        return suffix if suffix.startswith("_") else "." + suffix


WORKFLOW_SOURCES = ("workflow.raw", "workflow.fasta")


@dataclass(frozen=True, slots=True)
class TemplateStep:
    step_id: str
    tool: ToolName
    params: dict[str, Any] = field(default_factory=dict)
    inputs: tuple[InputBinding, ...] = ()
    # Run this step once per artifact produced by the named upstream step,
    # instead of once over all of them. A pseudo-DDA deconvoluter splits one DIA
    # run into _Q1/_Q2/_Q3 files that must be searched and rescored separately;
    # folding them into a single execution silently dropped Q2 and Q3 (a
    # single-input rescorer takes one .pin and got only the first).
    # Shards are keyed by artifact stem and paired downstream by that key;
    # the first consumer that does NOT declare map_over gathers every shard.
    map_over: str | None = None
    kind: Literal["tool", "verify"] = "tool"
    checks: tuple[dict[str, Any], ...] = ()
    severity: Literal["block", "warn"] = "block"


@dataclass(frozen=True, slots=True)
class TemplateEdge:
    src: str   # source step_id (avoid Python builtin `from`)
    dst: str   # destination step_id


@dataclass(frozen=True, slots=True)
class TemplateMetadata:
    author: str | None = None
    source: str | None = None      # Upstream .workflow filename for migrated entries
    created_at: str | None = None
    raw_types: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Template:
    id: str
    label: str
    description: str
    steps: tuple[TemplateStep, ...]
    edges: tuple[TemplateEdge, ...]
    metadata: TemplateMetadata = field(default_factory=TemplateMetadata)
    schema_version: int = 1
    # "official" | "user" — derived from which subdirectory the YAML lived in.
    origin: str = "official"
    # "official" | "workspace" | "global" — preset storage scope when loaded from presets.
    scope: str = "official"


@dataclass(frozen=True, slots=True)
class LoadWarning:
    """Surfaced for malformed YAMLs so startup is non-blocking (N4)."""
    file: str
    message: str


class TemplateValidationError(ValueError):
    """Raised by validate() for schema violations; loader catches and converts
    to LoadWarning so a single broken file doesn't kill the index."""
