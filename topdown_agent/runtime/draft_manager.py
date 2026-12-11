"""Draft DAG authoring + run orchestration (BE-2).

DraftManager is the single entrypoint for user-driven tree editing. It sits
on top of JobStore (draft persistence — BE-1) and JobManager v2 (submission
+ rerun — BE-4) and enforces the state-machine rules laid out in
``docs/design/tree-panel-redesign.md`` §4.2.

Key invariants guarded here (not at the store layer):
  * Parent-state validation happens on create, not persist — callers should
    never reach persist with an invalid parent.
  * Param validation is JSON-Schema-driven from the live tool registry via
    ``specs.build_json_schema`` (plus escape-hatch conflict checks). Failures
    surface as ``ParamValidationError`` with a structured ``field_errors`` list
    so the REST handler can return a 400 with precise field highlighting.
  * Run-to-target and batch flows have prefix-commit semantics: once we
    submit N nodes successfully, they start executing; a failure at N+1 is
    reported but does *not* roll back earlier submissions.
"""

from __future__ import annotations

import asyncio
import logging
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jsonschema import Draft202012Validator

from topdown_agent.runtime import deletion_gate
from topdown_agent.workspace import layout
from topdown_agent.runtime.models import (
    InputSpec,
    InputType,
    JobRef,
    NodeFact,
    NodeLineageError,
    ToolName,
    VALID_PARENT_STATES,
)

if TYPE_CHECKING:
    from topdown_agent.runtime.job_manager import JobManager
    from topdown_agent.runtime.store import JobStore

logger = logging.getLogger(__name__)


# Validator cache for immutable builtin tool specs keyed by ToolName.
_validator_cache: dict[str, Draft202012Validator] = {}


class ParamValidationError(Exception):
    """Params failed JSON-Schema validation.

    ``field_errors`` is a list of ``{"field": str, "message": str}`` dicts.
    The top-level message is a summary; the structured detail is what the
    REST / frontend layer will consume.
    """

    def __init__(self, message: str, field_errors: list[dict[str, str]]) -> None:
        super().__init__(message)
        self.field_errors = field_errors


@dataclass
class DeleteReport:
    deleted: list[str] = field(default_factory=list)
    removed_paths: list[str] = field(default_factory=list)


@dataclass
class RunToTargetReport:
    committed: list[dict[str, str]] = field(default_factory=list)
    blocked_at: dict[str, Any] | None = None


@dataclass
class BatchDeleteReport:
    deleted: list[str] = field(default_factory=list)
    rejected: list[dict[str, str]] = field(default_factory=list)
    removed_paths: list[str] = field(default_factory=list)


@dataclass
class BatchRunReport:
    committed: list[dict[str, str]] = field(default_factory=list)
    blocked: list[dict[str, Any]] = field(default_factory=list)


def _resolve_spec(tool: str, spec: Any = None) -> Any:
    if spec is not None:
        return spec
    from topdown_agent.service.specs import TOOL_SPECS

    found = TOOL_SPECS.get(tool)
    if found is not None:
        return found
    from topdown_agent.service import registry

    return registry.view(None).tools.get(tool)


def _get_validator(tool: str, spec: Any = None) -> Draft202012Validator:
    """Build a Draft 2020-12 validator from the tool's live registry ParamDefs."""
    from topdown_agent.service.specs import build_json_schema

    resolved = _resolve_spec(tool, spec)
    if getattr(resolved, "origin", None) == "builtin" and tool in _validator_cache:
        return _validator_cache[tool]
    param_defs = getattr(resolved, "param_defs", None)
    if not param_defs:
        raise ParamValidationError(
            f"no schema registered for tool: {tool}",
            [{"field": "$tool", "message": f"schema missing: {tool}"}],
        )
    schema = build_json_schema(param_defs)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    if getattr(resolved, "origin", None) == "builtin":
        _validator_cache[tool] = validator
    return validator


def _validate_params(tool: str, params: dict[str, Any], spec: Any = None, *, submitting: bool = False) -> Any:
    from topdown_agent.runtime import extra_keys
    from topdown_agent.service import checks

    resolved = _resolve_spec(tool, spec)
    validator = _get_validator(tool, resolved)
    errors = sorted(validator.iter_errors(params), key=lambda e: list(e.absolute_path))
    field_errors = [
        {"field": ".".join(str(p) for p in err.absolute_path) or "$", "message": err.message}
        for err in errors
    ]
    hatch_errs, _ = extra_keys.preflight_hatches(resolved, params)
    field_errors.extend({"field": h["field"], "message": h["message"]} for h in hatch_errs)
    defaulted, rule_errs = checks.preflight_pack_params(resolved, params, validator, submitting=submitting)
    field_errors.extend(rule_errs)
    if field_errors:
        raise ParamValidationError(f"params validation failed for {tool}: {len(field_errors)} error(s)", field_errors)
    return defaulted


class DraftManager:
    """User-driven draft lifecycle: create → edit → run/delete."""

    def __init__(self, store: "JobStore", job_manager: "JobManager") -> None:
        self._store = store
        self._job_manager = job_manager

    # ── Create ───────────────────────────────────────────────────────────

    async def create_draft(
        self,
        parent_node_id: str,
        tool: ToolName,
        input_specs: list[InputSpec],
        params: dict[str, Any],
        output_dir: str | None = None,
        thread_id: str = "",
        parent_version: int | None = None,
        metadata: dict[str, Any] | None = None,
        parent_node_ids: list[str] | None = None,
        parent_versions: list[int] | None = None,
        dataset_path: str | None = None,
    ) -> NodeFact:
        """Create a DRAFT NodeFact.

        Fresh-file bootstrap: when no parent is given (``parent_node_id`` and
        ``parent_node_ids`` both empty) but ``dataset_path`` is set, anchor a
        DATASET node for that raw file (same ``ensure_dataset_node`` primitive
        as ``JobManager.submit_pipeline``'s Step 0) and use it as the parent.
        This lets the agent start a pipeline from a bare raw file without first
        hunting for an existing parent node.

        Single-parent (legacy): pass ``parent_node_id`` and optional
        ``parent_version``. ``parent_node_ids`` is None / empty.

        Multi-parent: pass ``parent_node_ids`` with 2+ entries (and
        ``parent_versions`` aligned 1:1, or None to default each entry
        to its parent's latest). ``parent_node_id`` must be either
        absent or equal ``parent_node_ids[0]`` — the first entry
        anchors lineage (root_id, job_group_id). All parents must
        share root_id (parents from different lineage roots = no);
        diamond merges within one lineage are the supported case.

        Either way, the resulting NodeFact's ``parent_node_ids`` /
        ``parent_versions`` lists hold the canonical view; the legacy
        singular fields mirror the first entry via _sync_parent_fields.

        Spec: docs/design/dag-upgrade.md §2.5
        """
        deletion_gate.ensure_not_deleting(thread_id)
        # Fresh-file bootstrap: no parent + a raw file → anchor a DATASET node
        # and use it as the parent. Mirrors submit_pipeline's Step 0 so the
        # lineage renders as "dataset → tool …" and frontend dataset-grouping
        # stays consistent across re-submissions of the same file.
        if not parent_node_id and not parent_node_ids and dataset_path:
            parent_node_id = await self._store.ensure_dataset_node(
                dataset_path, thread_id or None,
            )

        # Normalize the multi vs singular surface to one canonical list.
        if parent_node_ids and len(parent_node_ids) > 0:
            if (
                parent_node_id is not None
                and parent_node_id != ""
                and parent_node_id != parent_node_ids[0]
            ):
                raise NodeLineageError(
                    f"parent_node_id ({parent_node_id!r}) must match "
                    f"parent_node_ids[0] ({parent_node_ids[0]!r}) when both are set"
                )
            canon_ids: list[str] = list(parent_node_ids)
        else:
            canon_ids = [parent_node_id]

        if len(set(canon_ids)) != len(canon_ids):
            raise NodeLineageError(
                f"duplicate parents not allowed: {canon_ids}"
            )

        # Validate each parent and align the versions list.
        canon_versions_in: list[int | None]
        if parent_node_ids and len(parent_node_ids) > 0:
            if parent_versions is None:
                canon_versions_in = [None] * len(canon_ids)
            else:
                if len(parent_versions) != len(canon_ids):
                    raise NodeLineageError(
                        f"parent_versions length must match parent_node_ids "
                        f"({len(parent_versions)} vs {len(canon_ids)})"
                    )
                canon_versions_in = list(parent_versions)
        else:
            canon_versions_in = [parent_version]

        parents: list[NodeFact] = []
        resolved_versions: list[int] = []
        for pid, pv in zip(canon_ids, canon_versions_in, strict=True):
            p = await self._store.get_node(pid)
            if p is None:
                raise NodeLineageError(
                    f"parent node not found: {pid} —— '{pid}' 不是当前树里的节点。"
                    f"若你是想从某个文件起步（如 {layout.PRODUCT_RUNS_DIR}/<hash>/xxx.mzML 这类中间产物），"
                    f"请勿把文件路径片段当 parent_node_id，改用 raw_path=<完整文件路径> 并留空 parent_node_id 重试。")
            if p.status not in VALID_PARENT_STATES:
                raise NodeLineageError(
                    f"parent {pid} must be in {sorted(VALID_PARENT_STATES)}, "
                    f"got: {p.status}"
                )
            parents.append(p)
            resolved_versions.append(await self._resolve_parent_version(p, pv))

        # All parents must share the same lineage root. Diamond merges
        # within one lineage are the supported case; cross-lineage merges
        # are out of scope until a clear use-case lands.
        first_root = parents[0].root_id
        for p in parents[1:]:
            if p.root_id != first_root:
                raise NodeLineageError(
                    f"all parents must share root_id; got "
                    f"{parents[0].node_id}.root={first_root} vs "
                    f"{p.node_id}.root={p.root_id}"
                )

        _validate_params(tool, params)

        node_id = str(uuid.uuid4())
        node = NodeFact(
            node_id=node_id,
            root_id=first_root,
            # Mirror first entry into the legacy singular fields; the
            # NodeFact __post_init__ keeps the two views consistent.
            parent_node_id=canon_ids[0],
            parent_version=resolved_versions[0],
            parent_node_ids=list(canon_ids),
            parent_versions=list(resolved_versions),
            job_group_id=parents[0].job_group_id,
            tool=tool,
            inputs=list(input_specs),
            params=dict(params),
            status="DRAFT",
            output_dir=output_dir,
            metadata=dict(metadata) if metadata else {},
        )
        await self._store.insert_draft_node(node)
        created = await self._store.get_node(node_id)
        assert created is not None
        return created

    async def _resolve_parent_version(
        self, parent: NodeFact, requested: int | None,
    ) -> int:
        """Pick the parent_version for a new child.

        DATASET parents have no NodeRun history; only version 1 is valid
        (and it's the only thing the frontend renders for them).

        Tool-node parents accept any version that exists in node_runs.
        When the caller omits `requested`, we resolve to the parent's
        current latest run's version.
        """
        if parent.tool is None:
            # DATASET / lineage-root: no versions to look up.
            if requested is not None and requested != 1:
                raise NodeLineageError(
                    f"DATASET parent {parent.node_id} accepts only "
                    f"parent_version=1 (got {requested})",
                )
            return 1

        runs = await self._store.list_node_runs(parent.node_id)
        if not runs:
            # DRAFT parent — never run. Treat as version 1 for both
            # default and explicit cases (the only "version" that exists).
            if requested is not None and requested != 1:
                raise NodeLineageError(
                    f"parent {parent.node_id} has no runs yet; "
                    f"only parent_version=1 is valid (got {requested})",
                )
            return 1

        if requested is None:
            # Default: latest version present in node_runs.
            return max(r.version for r in runs)

        valid = {r.version for r in runs}
        if requested not in valid:
            raise NodeLineageError(
                f"parent_version {requested} not found for parent "
                f"{parent.node_id}; valid versions: {sorted(valid)}",
            )
        return requested

    # ── Edit ─────────────────────────────────────────────────────────────

    async def edit_draft_params(
        self, node_id: str, params: dict[str, Any],
    ) -> NodeFact:
        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")
        if node.status not in ("DRAFT", "FAILED"):
            raise NodeLineageError(
                f"params editable only in DRAFT/FAILED, got: {node.status}"
            )
        if node.tool is None:
            raise NodeLineageError(
                f"node {node_id} has no tool; params cannot be validated"
            )
        _validate_params(node.tool, params)
        return await self._store.update_draft_params(node_id, params)

    async def edit_draft_parents(
        self,
        node_id: str,
        *,
        add: list[str] | None = None,
        remove: list[str] | None = None,
    ) -> NodeFact:
        """Add/remove parents on a DRAFT node.

        Mutations on a non-DRAFT node are rejected — its lineage is already
        baked into NodeRuns and downstream consumers. New parents must:
          - exist in the store
          - be in VALID_PARENT_STATES
          - share root_id with the node's existing lineage
          - not already be in the node's parent_node_ids (no-op duplicate)

        After the mutation the node must have ≥ 1 parent remaining (a
        DRAFT with zero parents would have no valid place in any lineage).

        Spec: docs/design/dag-upgrade.md §2.5.
        """
        add = add or []
        remove = remove or []
        if not add and not remove:
            # No-op; just return current state.
            node = await self._store.get_node(node_id)
            if node is None:
                raise NodeLineageError(f"node not found: {node_id}")
            return node

        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")
        if node.status != "DRAFT":
            raise NodeLineageError(
                f"parents editable only in DRAFT, got: {node.status}"
            )

        # Build the new list. Maintain order; appends go at the end.
        current_ids = list(node.parent_node_ids)
        current_vers = list(node.parent_versions)

        # Removes first so a single add+remove for the same id can swap
        # without tripping the duplicate guard.
        new_ids: list[str] = []
        new_vers: list[int] = []
        remove_set = set(remove)
        for pid, pv in zip(current_ids, current_vers, strict=True):
            if pid in remove_set:
                continue
            new_ids.append(pid)
            new_vers.append(pv)

        # Validate and append new parents.
        for pid in add:
            if pid in new_ids:
                raise NodeLineageError(
                    f"parent {pid} is already a parent of {node_id}"
                )
            p = await self._store.get_node(pid)
            if p is None:
                raise NodeLineageError(
                    f"parent node not found: {pid} —— '{pid}' 不是当前树里的节点。"
                    f"若你是想从某个文件起步（如 {layout.PRODUCT_RUNS_DIR}/<hash>/xxx.mzML 这类中间产物），"
                    f"请勿把文件路径片段当 parent_node_id，改用 raw_path=<完整文件路径> 并留空 parent_node_id 重试。")
            if p.status not in VALID_PARENT_STATES:
                raise NodeLineageError(
                    f"parent {pid} must be in {sorted(VALID_PARENT_STATES)}, "
                    f"got: {p.status}"
                )
            if p.root_id != node.root_id:
                raise NodeLineageError(
                    f"parent {pid} has root_id {p.root_id}, expected {node.root_id}"
                )
            new_ids.append(pid)
            new_vers.append(await self._resolve_parent_version(p, None))

        if not new_ids:
            raise NodeLineageError(
                f"cannot remove all parents from {node_id}; "
                f"at least one parent is required"
            )

        return await self._store.update_node_parents(
            node_id, new_ids, new_vers,
        )

    # ── Fork ─────────────────────────────────────────────────────────────

    async def fork_node(
        self, source_node_id: str, new_params: dict[str, Any] | None = None,
    ) -> NodeFact:
        """Fork a node into a fresh DRAFT (replaces in-place re-run/versioning).

        Instead of appending a new NodeRun version onto an existing node,
        "change params and re-run" creates a brand-new DRAFT that copies the
        source's lineage (same parents), tool and inputs. The source node is
        left untouched and immutable. Comparing parameter choices is then
        expressed as sibling nodes on the canvas rather than hidden versions
        on a single node.

        ``new_params`` overrides the copied params when supplied; otherwise
        the source params carry over verbatim. The fork gets a fresh
        ``output_dir`` (None until it runs) so it never overwrites the
        source's outputs.
        """
        source = await self._store.get_node(source_node_id)
        if source is None:
            raise NodeLineageError(f"node not found: {source_node_id}")
        if source.tool is None:
            raise NodeLineageError(
                f"node {source_node_id} has no tool; cannot fork"
            )
        if not source.parent_node_ids:
            raise NodeLineageError(
                f"node {source_node_id} has no parents; a root node cannot be forked"
            )
        params = dict(source.params if new_params is None else new_params)
        metadata = dict(source.metadata)
        metadata["forked_from"] = source_node_id
        # Carry the source's parents verbatim; versions default to each
        # parent's latest run (parent_versions=None) since the unified model
        # no longer pins children to a specific parent version.
        return await self.create_draft(
            parent_node_id=source.parent_node_ids[0],
            tool=source.tool,
            input_specs=list(source.inputs),
            params=params,
            output_dir=None,
            thread_id=source.metadata.get("thread_id", "") if source.metadata else "",
            metadata=metadata,
            parent_node_ids=list(source.parent_node_ids),
            parent_versions=None,
        )

    # ── Build chain ──────────────────────────────────────────────────────

    async def build_pipeline_chain(
        self,
        parent_node_id: str,
        steps: list[dict[str, Any]],
        thread_id: str = "",
        output_dir_base: str | None = None,
        dataset_path: str | None = None,
    ) -> list[NodeFact]:
        """Create a chain of linked DRAFT nodes in one call (agent path).

        ``steps`` is an ordered list of ``{"tool", "params"?, "external"?}``.
        Each step becomes a DRAFT whose parent is the previous step (the
        first step's parent is ``parent_node_id``). PRIMARY inputs are left
        empty — they're derived from the upstream node's actual outputs at
        submit time (see JobManager._derive_effective_inputs). Truly-external
        files the parent can't supply (e.g. ``{"external": {"fasta": path}}``
        for a search step) are stored as EXTERNAL InputSpecs so they survive that
        derivation.

        Returns the created NodeFacts (root-first). The caller then runs the
        whole chain with ``run_to_target`` on the last node.
        """
        if not steps:
            raise NodeLineageError("build_pipeline_chain requires at least one step")

        created: list[NodeFact] = []
        current_parent = parent_node_id
        for i, step in enumerate(steps):
            tool = step.get("tool")
            if not tool:
                raise NodeLineageError(f"step {i} is missing 'tool'")
            params = dict(step.get("params") or {})
            external = step.get("external") or {}
            if not isinstance(external, dict):
                raise NodeLineageError(f"step {i} 'external' must be an object")
            input_specs = [
                InputSpec(
                    path=str(path),
                    input_type=InputType.EXTERNAL,
                    name=str(key),
                    source_node_id=None,
                )
                for key, path in external.items()
                if path
            ]
            # Co-locate each step under one job dir: <base>/<tool> (mirrors
            # JobManager.submit_pipeline). A non-empty output_dir keeps the tool
            # from running in the langgraph cwd (project root) and lets the
            # frontend log poller stream its logs.
            step_output_dir = (
                str(Path(output_dir_base) / str(tool)) if output_dir_base else None
            )
            node = await self.create_draft(
                parent_node_id=current_parent,
                tool=tool,  # type: ignore[arg-type]
                input_specs=input_specs,
                params=params,
                thread_id=thread_id,
                output_dir=step_output_dir,
                # Only the first step can bootstrap a DATASET parent; later
                # steps chain off the previous step's node_id.
                dataset_path=dataset_path if i == 0 else None,
            )
            created.append(node)
            current_parent = node.node_id
        return created

    # ── Delete ───────────────────────────────────────────────────────────

    async def delete_node(
        self, node_id: str, cascade: bool = False,
    ) -> DeleteReport:
        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")
        if node.status in ("RUNNING", "PENDING", "CANCEL_REQUESTED"):
            raise NodeLineageError(
                f"cannot delete node in {node.status} state; cancel first"
            )

        children = await self._store.list_children(node_id)
        if children and not cascade:
            raise NodeLineageError("has_children")

        # Gather filesystem roots to clean before DB delete so we can still
        # read output_dir off each row.
        to_clean: list[str] = []
        # Collect (recursively via BFS) all nodes we're about to delete and
        # their per-version directories.
        frontier = [node]
        visited: list[NodeFact] = []
        while frontier:
            current = frontier.pop(0)
            visited.append(current)
            kids = await self._store.list_children(current.node_id)
            frontier.extend(kids)
        for n in visited:
            if n.output_dir:
                to_clean.append(n.output_dir)
            runs = await self._store.list_node_runs(n.node_id)
            for r in runs:
                if r.output_dir:
                    to_clean.append(r.output_dir)

        deleted = await self._store.delete_node_cascade(node_id)

        removed: list[str] = []
        for path in to_clean:
            try:
                p = Path(path)
                if p.exists():
                    await asyncio.to_thread(shutil.rmtree, p, ignore_errors=True)
                    removed.append(str(p))
            except Exception:
                logger.exception("failed to clean output dir: %s", path)
        return DeleteReport(deleted=deleted, removed_paths=removed)

    async def batch_delete(
        self, node_ids: list[str], cascade: bool = False,
    ) -> BatchDeleteReport:
        # Pre-validate the whole batch before touching anything.
        rejected: list[dict[str, str]] = []
        to_delete: list[str] = []
        for nid in node_ids:
            node = await self._store.get_node(nid)
            if node is None:
                rejected.append({"node_id": nid, "reason": "not_found"})
                continue
            if node.status in ("RUNNING", "PENDING", "CANCEL_REQUESTED"):
                rejected.append(
                    {"node_id": nid, "reason": f"in-flight:{node.status}"}
                )
                continue
            if not cascade:
                kids = await self._store.list_children(nid)
                if kids:
                    rejected.append({"node_id": nid, "reason": "has_children"})
                    continue
            to_delete.append(nid)

        if rejected:
            return BatchDeleteReport(deleted=[], rejected=rejected)

        all_deleted: list[str] = []
        all_removed: list[str] = []
        for nid in to_delete:
            # Skip nodes that were already removed as a descendant of an
            # earlier iteration.
            if nid in all_deleted:
                continue
            try:
                report = await self.delete_node(nid, cascade=cascade)
                all_deleted.extend(report.deleted)
                all_removed.extend(report.removed_paths)
            except NodeLineageError as exc:
                rejected.append({"node_id": nid, "reason": str(exc)})
        return BatchDeleteReport(
            deleted=all_deleted, rejected=rejected, removed_paths=all_removed
        )

    # ── Run ──────────────────────────────────────────────────────────────

    async def run_draft(self, node_id: str) -> JobRef:
        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")
        if node.status != "DRAFT":
            raise NodeLineageError(
                f"run_draft requires DRAFT status, got: {node.status}"
            )

        # Walk ancestors; block if any is still DRAFT.
        ancestors = await self._store.list_ancestors(node_id)
        for anc in ancestors:
            if anc.status == "DRAFT":
                raise NodeLineageError(
                    f"ancestor {anc.node_id} is {anc.status}; cannot run descendant"
                )
        if node.tool is not None:
            from topdown_agent.service import checks

            spec = _resolve_spec(node.tool)
            if spec is not None and checks.has_param_rules(spec):
                _validate_params(node.tool, node.params, spec, submitting=True)
        return await self._job_manager.submit_from_draft(node_id)

    async def run_to_target(self, node_id: str) -> RunToTargetReport:
        target = await self._store.get_node(node_id)
        if target is None:
            raise NodeLineageError(f"node not found: {node_id}")

        chain = await self._collect_draft_chain(node_id)
        if not chain:
            return RunToTargetReport(
                committed=[],
                blocked_at={
                    "node_id": node_id,
                    "errors": [{
                        "field": "$chain",
                        "message": "no DRAFT steps to submit",
                    }],
                },
            )
        return await self._submit_chain(chain)

    async def batch_run(self, node_ids: list[str]) -> BatchRunReport:
        # Build the union of draft chains, deduped by first-appearance order
        # (topological: roots first).
        ordered: list[str] = []
        seen: set[str] = set()
        for nid in node_ids:
            chain = await self._collect_draft_chain(nid)
            for link in chain:
                if link not in seen:
                    ordered.append(link)
                    seen.add(link)

        report = await self._submit_chain(ordered)
        blocked = [report.blocked_at] if report.blocked_at is not None else []
        return BatchRunReport(committed=report.committed, blocked=blocked)

    async def preview_run(self, node_id: str, mode: str) -> list[dict[str, Any]]:
        """Read-only: the steps ``run_draft(node_id, mode)`` would execute.

        Mirrors run selection without submitting, so the approval UI can show
        the user what is about to run:
          * ``mode == "to_target"``: the DRAFT chain (DRAFT ancestors root-first
            plus self) — same set ``run_to_target`` commits.
          * otherwise (``single``): ``[node_id]`` if it is DRAFT, else ``[]``.

        Each step is validated like ``_submit_chain`` does, so a step that would
        block surfaces as ``valid=False`` with ``errors``. Returns, per step:
        ``{node_id, tool, display_params, valid, errors}`` in execution order.
        """
        if mode == "to_target":
            chain = await self._collect_draft_chain(node_id)
        else:
            node = await self._store.get_node(node_id)
            chain = [node_id] if node is not None and node.status == "DRAFT" else []

        steps: list[dict[str, Any]] = []
        for nid in chain:
            node = await self._store.get_node(nid)
            if node is None:
                continue
            valid, errors, display_params = True, [], dict(node.params)
            if node.tool is None:
                valid = False
                errors = [{"field": "$tool", "message": "missing tool"}]
            else:
                try:
                    display_params = _validate_params(node.tool, node.params, submitting=True).params
                except ParamValidationError as exc:
                    valid = False
                    errors = exc.field_errors
            steps.append({
                "node_id": nid,
                "tool": node.tool,
                "display_params": display_params,
                "valid": valid,
                "errors": errors,
            })
        return steps

    # ── Internals ────────────────────────────────────────────────────────

    async def _collect_draft_chain(self, node_id: str) -> list[str]:
        """Return DRAFT ancestors of *node_id* (plus self if DRAFT), root-first.

        Non-DRAFT ancestors are skipped (they don't need re-submission).
        """
        node = await self._store.get_node(node_id)
        if node is None:
            raise NodeLineageError(f"node not found: {node_id}")

        ancestors = await self._store.list_ancestors(node_id)
        chain: list[str] = []
        for anc in ancestors:
            if anc.status == "DRAFT":
                chain.append(anc.node_id)
        if node.status == "DRAFT":
            chain.append(node_id)
        return chain

    async def _submit_chain(self, chain: list[str]) -> RunToTargetReport:
        """Submit only the *first* DRAFT in the chain and record the rest as
        pending descendants. Downstream drafts auto-advance via
        ``_advance_draft_children`` when their parent finalizes COMPLETED —
        submitting them up-front would race the still-running parent and
        fail validate_inputs on outputs that don't exist yet.

        The returned ``committed`` list still covers the whole chain so the
        client's toast count matches the user's intent — the pending tail
        is marked alongside ``committed[0]`` with status="PENDING_CHAIN".
        """
        committed: list[dict[str, str]] = []
        blocked_at: dict[str, Any] | None = None

        # Validate every step up-front so a broken downstream draft still
        # fails fast (don't submit the head just to fail at step 2). This
        # keeps the same prefix-commit UX — earlier steps get committed,
        # later ones stay DRAFT with a clear blocked_at reason.
        pre_validated: list[str] = []
        for nid in chain:
            node = await self._store.get_node(nid)
            if node is None:
                blocked_at = {
                    "node_id": nid,
                    "errors": [{"field": "$node", "message": "not_found"}],
                }
                break
            if node.tool is None:
                blocked_at = {
                    "node_id": nid,
                    "errors": [{"field": "$tool", "message": "missing tool"}],
                }
                break
            try:
                _validate_params(node.tool, node.params, submitting=True)
            except ParamValidationError as exc:
                blocked_at = {"node_id": nid, "errors": exc.field_errors}
                break
            pre_validated.append(nid)

        if not pre_validated:
            return RunToTargetReport(committed=[], blocked_at=blocked_at)

        # Submit the first DRAFT. Watchers in JobManager will call
        # _finalize_node when it completes; our auto-advance hook picks
        # DRAFT descendants whose ancestors are all non-DRAFT and keeps
        # the chain rolling.
        head = pre_validated[0]
        try:
            ref = await self._job_manager.submit_from_draft(head)
        except Exception as exc:
            _detail = str(exc)
            _errs = getattr(exc, "errors", None)
            if _errs:
                _detail += " :: " + "; ".join(
                    f"{getattr(e, 'field', '?')}={getattr(e, 'message', e)}" for e in _errs)
            blocked_at = {
                "node_id": head,
                "errors": [{"field": "$submit", "message": _detail}],
            }
            return RunToTargetReport(committed=[], blocked_at=blocked_at)
        committed.append({"node_id": ref.node_id, "run_id": ref.job_id})
        # Record the remaining steps so the client sees the whole chain; the
        # run_id is blank because they haven't submitted yet — the poller
        # will pick them up when the previous step completes and the
        # auto-advance kicks in.
        for nid in pre_validated[1:]:
            committed.append({"node_id": nid, "run_id": "pending_chain"})
        return RunToTargetReport(committed=committed, blocked_at=blocked_at)


__all__ = [
    "DraftManager",
    "DeleteReport",
    "RunToTargetReport",
    "BatchDeleteReport",
    "BatchRunReport",
    "ParamValidationError",
]
