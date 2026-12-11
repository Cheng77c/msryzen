from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

# Tool names are validated at runtime against the TOOL_SPECS registry
# (service/service.py `_resolve_tool`, templates/loader.py, runtime/dag_runner.py),
# not by this alias. A Literal here was never authoritative: 14 of the 30
# registered tools were never listed in it yet run in production, and the
# toolpack channel registers tools at import time. See
# docs/design/tool-integration-channel.md.
ToolName = str

# Constrained taxonomy for DATASET uploads. Each kind declares the file set
# the user must provide and which tool (if any) produced those files. The
# UI shows one upload widget per slot; the backend validates extensions and
# stem consistency per :data:`DATASET_KIND_SPEC`. `producing_tool` drives
# `allowedChildTools` on the frontend — when set, the child picker is keyed
# off it directly instead of sniffing the file extension.
DatasetKind = Literal[
    "raw",             # .raw / .wiff / .d — fresh acquisition
    "converted",       # .mzML / .mzXML — output of any converter
    "deconv_result",   # *_ms2.msalign + *_ms2.feature pair — deconvolution output
    "pbfgen_result",   # .pbf — binary spectra container output
    "promex_result",   # .pbf + .ms1ft pair — MS1 feature output (with sibling pbf)
]


@dataclass(frozen=True)
class DatasetKindSlot:
    """One file slot inside a DATASET upload. ``required_suffixes`` lists
    filename-suffix patterns the basename must end with (case-insensitive).
    Use a bare extension (``.msalign``) for permissive slots, or include
    more of the stem (``_ms2.msalign``) when only one variant works
    downstream — ``_ms1.*`` outputs are valid files but downstream top-down
    search cannot consume them, so the deconv_result slots tighten
    here. ``label`` is the user-facing field name in the upload dialog.
    """
    label: str
    required_suffixes: tuple[str, ...]


@dataclass(frozen=True)
class DatasetKindSpec:
    slots: tuple[DatasetKindSlot, ...]
    producing_tool: ToolName | None
    # When True, all slots must share the same filename stem (e.g.
    # ``sample_ms2.msalign`` and ``sample_ms2.feature``). Single-slot kinds
    # set this False — stem matching is a no-op for one file.
    require_matching_stem: bool


def _producer_by_output_type(output_type: str, *, prefer_tuning: bool = False) -> str | None:
    """Resolve the canonical builtin producing tool for a dataset kind from TOOL_SPECS."""
    from topdown_agent.service.specs import TOOL_SPECS

    cands = [
        (tid, spec)
        for tid, spec in sorted(TOOL_SPECS.items())
        if getattr(spec, "origin", "builtin") == "builtin"
        and output_type in {o.type for o in getattr(spec, "outputs", ())}
    ]
    if not cands:
        return None
    if prefer_tuning:
        cands.sort(
            key=lambda item: (
                0 if bool((getattr(getattr(item[1], "pack", None), "tuning", None) or {}).get("knobs")) else 1,
                item[0],
            )
        )
    return cands[0][0]


def _build_dataset_kind_spec() -> dict[DatasetKind, DatasetKindSpec]:
    return {
        "raw": DatasetKindSpec(
            slots=(DatasetKindSlot("raw spectrum", (".raw", ".wiff", ".d")),),
            producing_tool=None,
            require_matching_stem=False,
        ),
        "converted": DatasetKindSpec(
            slots=(DatasetKindSlot("converted spectrum", (".mzml", ".mzxml")),),
            producing_tool=None,
            require_matching_stem=False,
        ),
        # Deconvolution emits both ``_ms1.*`` and ``_ms2.*`` outputs. Only the
        # MS2 pair feeds downstream top-down search; locking the slot suffix to
        # ``_ms2.*`` makes the wrong choice unselectable.
        "deconv_result": DatasetKindSpec(
            slots=(
                DatasetKindSlot("MS2 msalign", ("_ms2.msalign",)),
                DatasetKindSlot("MS2 feature", ("_ms2.feature",)),
            ),
            producing_tool=_producer_by_output_type("msalign.ms2", prefer_tuning=True),
            require_matching_stem=True,
        ),
        "pbfgen_result": DatasetKindSpec(
            slots=(DatasetKindSlot(".pbf file", (".pbf",)),),
            producing_tool=_producer_by_output_type("pbf"),
            require_matching_stem=False,
        ),
        "promex_result": DatasetKindSpec(
            slots=(
                DatasetKindSlot(".pbf file", (".pbf",)),
                DatasetKindSlot(".ms1ft feature", (".ms1ft",)),
            ),
            producing_tool=_producer_by_output_type("ms1ft"),
            require_matching_stem=True,
        ),
    }


DATASET_KIND_SPEC: dict[DatasetKind, DatasetKindSpec] = _build_dataset_kind_spec()


# `os.path.basename`, not `rsplit("/")`: a path recorded on Windows separates
# with backslashes, and on POSIX the two are the same operation.
def _path_stem(path: str) -> str:
    """Filename stem (last component, extension stripped, lowercase)."""
    base = os.path.basename(path)
    dot = base.rfind(".")
    return base[:dot].lower() if dot > 0 else base.lower()


def _path_ext(path: str) -> str:
    """Lowercase extension with leading dot (empty when none)."""
    base = os.path.basename(path)
    dot = base.rfind(".")
    return base[dot:].lower() if dot > 0 else ""


def _basename_lower(path: str) -> str:
    return os.path.basename(path).lower()


def _matches_slot(path: str, slot: DatasetKindSlot) -> bool:
    """Filename-suffix match against the slot's accepted suffixes.

    Bare extensions (``.mzml``) and longer stem-bearing suffixes
    (``_ms2.msalign``) both work — the slot decides how strict to be.
    """
    base = _basename_lower(path)
    return any(base.endswith(s.lower()) for s in slot.required_suffixes)


def validate_dataset_kind_paths(
    kind: str, paths: list[str],
) -> tuple[str, list[str]]:
    """Validate ``paths`` against ``DATASET_KIND_SPEC[kind]``.

    Returns ``(kind, ordered_paths)`` where ``ordered_paths`` is the same
    list reordered so slot 0's accepted suffix comes first, slot 1's
    second, etc. Raises ``ValueError`` on mismatch.
    """
    spec = DATASET_KIND_SPEC.get(kind)
    if spec is None:
        raise ValueError(f"unknown dataset_kind: {kind!r}")
    if len(paths) != len(spec.slots):
        raise ValueError(
            f"dataset_kind={kind!r} requires {len(spec.slots)} files, "
            f"got {len(paths)}"
        )

    # Greedy match: each path consumed by the first slot whose suffix
    # set accepts it. Order of slots is canonical; we reorder paths to match.
    remaining = list(paths)
    ordered: list[str] = []
    for slot in spec.slots:
        match_idx = next(
            (i for i, p in enumerate(remaining) if _matches_slot(p, slot)),
            None,
        )
        if match_idx is None:
            raise ValueError(
                f"missing file for slot {slot.label!r} "
                f"(accepted suffixes: {', '.join(slot.required_suffixes)})"
            )
        ordered.append(remaining.pop(match_idx))

    if spec.require_matching_stem and len(ordered) > 1:
        # Use the primary slot's stem as authoritative — secondary slots
        # may carry the same base name (e.g. _ms2 prefix shared between
        # msalign and feature pair).
        stems = {_path_stem(p) for p in ordered}
        if len(stems) != 1:
            raise ValueError(
                f"dataset_kind={kind!r} requires all files to share a stem, "
                f"got {sorted(stems)!r}"
            )
    return kind, ordered


def infer_dataset_kind_from_path(path: str) -> str:
    """Best-effort backfill mapping for legacy single-file DATASETs that
    pre-date the typed upload flow. Used by :meth:`JobStore.backfill_dataset_kinds`.

    Returns ``"raw"`` as a conservative fallback when the extension is
    unrecognised — combined with the new frontend tool-compat logic this
    yields an empty child-tool list, so the legacy fasta-DATASET bug is
    contained even when migration can't tell what kind it is.
    """
    ext = _path_ext(path)
    if ext in {".mzml", ".mzxml"}:
        return "converted"
    if ext in {".raw", ".wiff", ".d"}:
        return "raw"
    if ext == ".msalign":
        # Standalone .msalign without sibling .feature cannot run downstream
        # search yet, but tagging it as deconv_result lets the user pair the
        # feature file in a later upload. The frontend disables search submit
        # when feature is missing (input-derivation).
        return "deconv_result"
    if ext == ".pbf":
        return "pbfgen_result"
    if ext == ".ms1ft":
        return "promex_result"
    return "raw"
NodeStatus = Literal[
    "DRAFT",
    "PENDING",
    "RUNNING",
    "CANCEL_REQUESTED",
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "DATASET",
]

# Statuses that mark a node as immutable/finalised. DATASET nodes represent
# user-provided input files and are frozen at creation — they never execute,
# so they belong here alongside COMPLETED/FAILED/CANCELLED.
TERMINAL_STATES: frozenset[str] = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "DATASET"}
)

# Statuses that a child may legitimately reference as its parent. COMPLETED
# and DATASET parents have stable outputs that a child can consume now; DRAFT
# parents exist so users can author an entire pipeline offline before running
# any of it (the executor still blocks Run on DRAFT ancestors, see
# DraftManager.run_draft).
VALID_PARENT_STATES: frozenset[str] = frozenset({"COMPLETED", "DATASET", "DRAFT"})


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_params_fingerprint(params: dict[str, Any]) -> str:
    payload = json.dumps(params, sort_keys=True, ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


class InputType(str, Enum):
    PRIMARY = "primary"
    AUXILIARY = "auxiliary"
    EXTERNAL = "external"


@dataclass(frozen=True)
class InputSpec:
    path: str
    input_type: InputType
    name: str
    source_node_id: str | None = None
    source_output_name: str | None = None
    format: str | None = None
    is_required: bool = True
    # When set, the file is staged into output_dir under this name instead of
    # its original filename.  Used when the tool binary expects a specific name
    # convention (e.g. a search engine deriving the feature file name from the msalign stem).
    staged_as: str | None = None


@dataclass
class NodeFact:
    node_id: str
    root_id: str
    parent_node_id: str | None
    job_group_id: str | None
    tool: ToolName | None
    run_id: str | None = None
    inputs: list[InputSpec] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    params_fingerprint: str = field(default="", init=False)
    status: NodeStatus = "PENDING"
    submitted_at: str = field(default_factory=_utcnow)
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    output_dir: str | None = None
    output_files: list[str] = field(default_factory=list)
    log_file: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    cancel_reason: str | None = None
    exit_code: int | None = None
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    log_tail: str | None = None
    frozen_at: str | None = None
    agent_note: str | None = None
    user_tags: list[str] = field(default_factory=list)
    # Versioned-children fields. `parent_version` records which version of
    # `parent_node_id`'s NodeRun history this child was created against;
    # the frontend filters the canvas by `(parent_node_id, parent_version)`
    # so re-running a parent makes its existing children disappear from
    # the active view (they reappear when the user switches the parent
    # back to the matching version). DATASET parents always anchor at
    # version 1. `latest_run_id` points at the most recent row in
    # node_runs; the top-level fields above mirror that run for backward
    # compatibility.
    parent_version: int = 1
    latest_run_id: str | None = None
    # DAG upgrade (docs/design/dag-upgrade.md): a child may reference
    # multiple parents (merge nodes such as cross-sample quantification across N samples).
    # `parent_node_ids` / `parent_versions` are the canonical multi-parent
    # representation; the legacy `parent_node_id` / `parent_version`
    # fields above mirror the first entry for backward compatibility
    # during the migration window.
    parent_node_ids: list[str] = field(default_factory=list)
    parent_versions: list[int] = field(default_factory=list)
    # DAG-editor user-defined node positions (None = client auto-layout).
    position_x: float | None = None
    position_y: float | None = None

    def __post_init__(self) -> None:
        self.params_fingerprint = compute_params_fingerprint(self.params)
        self._sync_parent_fields()
        self._check_dag_invariants()

    def _sync_parent_fields(self) -> None:
        """Keep legacy single-parent and new multi-parent fields in sync.

        Callers using the legacy API pass ``parent_node_id`` (and optionally
        ``parent_version``); we lift them into the list form. Callers using
        the new API pass ``parent_node_ids``/``parent_versions`` and we
        backfill the legacy fields with the first entry.
        """
        if not self.parent_node_ids and self.parent_node_id is not None:
            self.parent_node_ids = [self.parent_node_id]
            self.parent_versions = [self.parent_version]
        elif self.parent_node_ids and self.parent_node_id is None:
            self.parent_node_id = self.parent_node_ids[0]
            if self.parent_versions:
                self.parent_version = self.parent_versions[0]

    def _check_dag_invariants(self) -> None:
        if len(self.parent_node_ids) != len(self.parent_versions):
            raise NodeLineageError(
                f"parent_node_ids/parent_versions length mismatch on {self.node_id}: "
                f"{len(self.parent_node_ids)} vs {len(self.parent_versions)}"
            )
        if any(v < 1 for v in self.parent_versions):
            raise NodeLineageError(
                f"parent_versions must be >= 1 on {self.node_id}: {self.parent_versions}"
            )
        if len(set(self.parent_node_ids)) != len(self.parent_node_ids):
            raise NodeLineageError(
                f"duplicate parents not allowed on {self.node_id}: {self.parent_node_ids}"
            )
        if (self.position_x is None) != (self.position_y is None):
            raise NodeLineageError(
                f"position_x and position_y must both be set or both be None on {self.node_id}"
            )

    def is_frozen(self) -> bool:
        return self.frozen_at is not None

    def assert_not_frozen(self) -> None:
        if self.frozen_at is not None:
            raise FrozenNodeError(f"node {self.node_id} is frozen since {self.frozen_at}")

    def to_summary(self) -> LineageNodeSummary:
        return LineageNodeSummary(
            node_id=self.node_id,
            parent_node_id=self.parent_node_id,
            parent_node_ids=list(self.parent_node_ids),
            parent_versions=list(self.parent_versions),
            tool=self.tool,
            status=self.status,
            output_files=list(self.output_files),
            params_fingerprint=self.params_fingerprint,
            submitted_at=self.submitted_at,
            finished_at=self.finished_at,
        )


@dataclass
class NodeRun:
    """One execution attempt for a node.

    Each Re-run creates a new row with ``version`` = previous + 1, keyed by
    ``(node_id, version)``. ``NodeFact`` top-level mutable fields (status,
    output_dir, output_files, error_*, warnings, …) always mirror the latest
    ``NodeRun`` so existing consumers (/trees response, AgentContextBundle)
    keep working without version-awareness. Older versions are preserved for
    diff and audit via the ``node_runs`` table.
    """
    run_id: str
    node_id: str
    version: int
    params: dict[str, Any]
    params_fingerprint: str = field(default="", init=False)
    status: NodeStatus = "PENDING"
    submitted_at: str = field(default_factory=_utcnow)
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    output_dir: str | None = None
    output_files: list[str] = field(default_factory=list)
    log_file: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    exit_code: int | None = None
    warnings: list[str] = field(default_factory=list)
    log_tail: str | None = None
    # Per-run facts; today {"execution": {...}} written at finalize.
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.params_fingerprint = compute_params_fingerprint(self.params)


class FrozenNodeError(RuntimeError):
    pass



class NodeLineageError(ValueError):
    pass


@dataclass(frozen=True)
class JobRef:
    job_id: str
    node_id: str
    root_id: str
    output_dir: str
    log_path: str | None
    mode: Literal["job", "pipeline"]


@dataclass(frozen=True)
class LineageNodeSummary:
    node_id: str
    parent_node_id: str | None
    tool: ToolName | None
    status: NodeStatus
    output_files: list[str]
    params_fingerprint: str
    submitted_at: str | None
    finished_at: str | None
    # DAG upgrade: multi-parent fields mirror NodeFact. `parent_node_id`
    # above stays as the first entry (or None) for backward-compat consumers.
    parent_node_ids: list[str] = field(default_factory=list)
    parent_versions: list[int] = field(default_factory=list)


@dataclass
class LineageTree:
    root_id: str
    root_input_path: str
    nodes: list[LineageNodeSummary] = field(default_factory=list)


@dataclass(frozen=True)
class AgentContextBundle:
    node: LineageNodeSummary
    ancestors: list[LineageNodeSummary]
    children: list[LineageNodeSummary]
    inputs: list[InputSpec]
    outputs: list[str]
    params: dict[str, Any]
    params_fingerprint: str
    failure_summary: dict[str, Any] | None
    cancel_summary: dict[str, Any] | None
    metadata: dict[str, Any] = field(default_factory=dict)
    output_dir: str | None = None
    log_file: str | None = None
    warnings: list[str] = field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    exit_code: int | None = None
    duration_seconds: float | None = None
    log_tail: str | None = None
    agent_note: str | None = None


@dataclass
class RecoveryReport:
    force_failed: list[str] = field(default_factory=list)
    # Orphaned nodes whose outputs were verified complete on disk and so were
    # reconciled to COMPLETED instead of being marked LOST (the tool
    # process finished after the watcher died, e.g. across a hot reload).
    recovered_completed: list[str] = field(default_factory=list)
    # Nodes finished as LOST: supervision gone, no result record.
    lost: list[str] = field(default_factory=list)
