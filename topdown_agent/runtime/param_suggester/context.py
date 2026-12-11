"""Build the ``PromptContext`` for the param-suggester subagent.

Pruning rules (so the prompt stays small and focused):

* Walk ``parent_node_id`` upward, capped at ``ANCESTOR_CAP`` and guarded
  against cycles.
* Siblings = same-parent children other than the target. Prefer entries
  with the same tool as the target.
* Prior runs = COMPLETED nodes of the same tool elsewhere in the thread.
* Combined sibling+prior list is deduped by node_id, sorted by
  ``finished_at`` desc, capped at ``SIBLING_PLUS_PRIOR_CAP``.

Pure async function — easy to unit-test against a synthetic JobStore.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from topdown_agent.runtime.knowledge_loader import load_card
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.presets import evidence as presets_evidence
from topdown_agent.runtime.presets import store as presets_store
from topdown_agent.runtime.store import JobStore

from .schema import NodeBrief, PresetBrief, PreviousRun, PromptContext

# Cap log_tail at this many chars so the prompt stays bounded even when
# the tool produced megabytes of stderr. The LLM only needs the tail
# pattern, not every line.
_LOG_TAIL_MAX = 1500
_FINISHED_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})

ANCESTOR_CAP = 8
SIBLING_PLUS_PRIOR_CAP = 10
VERIFIED_PRESET_CAP = 3


class _SchemaMissing(Exception):
    """Raised when the tool has no parameter schema registered."""


_SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"
_SCHEMA_ID_BASE = "https://topdown-agent.local/schemas/tool-params"


def load_tool_schema(tool: str) -> dict[str, Any]:
    from topdown_agent.service import registry
    from topdown_agent.service.specs import TOOL_SPECS, build_json_schema

    spec = TOOL_SPECS.get(tool) or registry.view(None).tools.get(tool)
    param_defs = getattr(spec, "param_defs", None)
    if not param_defs:
        raise _SchemaMissing(f"no JSON schema for tool {tool!r}")
    body = build_json_schema(param_defs)
    schema = {
        "$schema": _SCHEMA_URI,
        "$id": f"{_SCHEMA_ID_BASE}/{tool}.json",
        "title": f"{tool} parameters",
        "description": (
            f"Parameter schema for the '{tool}' tool. "
            "Generated from topdown_agent/service/specs.py — do not edit by hand."
        ),
        **body,
    }
    return json.loads(json.dumps(schema, ensure_ascii=False))


def _to_brief(node: NodeFact) -> NodeBrief:
    return NodeBrief(
        node_id_short=node.node_id[:8],
        tool=node.tool,
        status=node.status,
        params=dict(node.params or {}),
        output_files=list(node.output_files or []),
        finished_at=node.finished_at,
    )


def _to_previous_run(node: NodeFact) -> PreviousRun:
    """Extract the diagnostic bundle for a finished target node."""
    tail = node.log_tail or ""
    if len(tail) > _LOG_TAIL_MAX:
        tail = tail[-_LOG_TAIL_MAX:]
    return PreviousRun(
        status=node.status,
        params_used=dict(node.params or {}),
        output_files=list(node.output_files or []),
        error_code=node.error_code,
        error_message=node.error_message,
        cancel_reason=node.cancel_reason,
        exit_code=node.exit_code,
        warnings=list(node.warnings or []),
        log_tail=tail or None,
    )


async def _walk_ancestors(
    store: JobStore, start_parent_id: str | None, exclude: set[str],
) -> list[NodeFact]:
    out: list[NodeFact] = []
    seen = set(exclude)
    cur = start_parent_id
    while cur and cur not in seen and len(out) < ANCESTOR_CAP:
        node = await store.get_node(cur)
        if node is None:
            break
        out.append(node)
        seen.add(cur)
        cur = node.parent_node_id
    return out


async def _siblings(
    store: JobStore, parent_id: str | None, exclude_node_id: str,
) -> list[NodeFact]:
    """Siblings = other children of the same parent, across all roots in
    case the parent has descendants reparented across roots. We approximate
    by scanning the target node's root only — sibling discovery rarely needs
    cross-root coverage."""
    if parent_id is None:
        return []
    parent = await store.get_node(parent_id)
    if parent is None:
        return []
    roots = await store.list_nodes_by_root(parent.root_id)
    return [
        n for n in roots
        if n.parent_node_id == parent_id and n.node_id != exclude_node_id
    ]


async def _prior_runs_same_tool(
    store: JobStore, tool: str, thread_id: str | None, exclude_node_id: str,
) -> list[NodeFact]:
    if not thread_id:
        return []
    try:
        roots = await store.list_roots_by_thread(thread_id)
    except Exception:
        return []
    out: list[NodeFact] = []
    for root_id, _ in roots:
        nodes = await store.list_nodes_by_root(root_id)
        for n in nodes:
            if n.node_id == exclude_node_id:
                continue
            if n.tool != tool or n.status != "COMPLETED":
                continue
            out.append(n)
    return out


def _merge_and_cap(
    siblings: list[NodeFact],
    prior_runs: list[NodeFact],
    target_tool: str,
) -> tuple[list[NodeFact], list[NodeFact]]:
    """Dedupe siblings vs prior_runs by node_id (siblings win), sort each
    group by finished_at desc, and cap the *combined* size at
    SIBLING_PLUS_PRIOR_CAP. Same-tool siblings are preferred over
    cross-tool ones when trimming.
    """
    seen_ids = {n.node_id for n in siblings}
    prior_unique = [n for n in prior_runs if n.node_id not in seen_ids]

    def _sort_key(n: NodeFact) -> str:
        return n.finished_at or ""

    siblings.sort(key=_sort_key, reverse=True)
    prior_unique.sort(key=_sort_key, reverse=True)

    same_tool_sibs = [n for n in siblings if n.tool == target_tool]
    other_sibs = [n for n in siblings if n.tool != target_tool]
    ordered_sibs = same_tool_sibs + other_sibs

    budget = SIBLING_PLUS_PRIOR_CAP
    sib_take = min(len(ordered_sibs), budget)
    budget -= sib_take
    pri_take = min(len(prior_unique), budget)
    return ordered_sibs[:sib_take], prior_unique[:pri_take]


async def _resolve_thread_workspace(store: Any, thread_id: str | None) -> Path | None:
    if not thread_id or not hasattr(store, "read"):
        return None
    from topdown_agent.repos import threads

    async with store.read() as db:
        record = await threads.get_thread(db, thread_id)
    raw = record.workspace_root if record is not None else None
    return Path(raw) if raw else None


def _load_verified_presets(tool: str, workspace_root: Path | None) -> list[PresetBrief]:
    records = presets_store.list_presets(
        kind="param_preset", tool=tool, workspace_root=workspace_root, active_only=True,
    )[:VERIFIED_PRESET_CAP]
    briefs: list[PresetBrief] = []
    for rec in records:
        metrics = [f"{m.id}={m.value}@{m.format_constraint()}" for m in rec.evidence.metrics]
        unconstrained = not rec.evidence.metrics or all(m.constraint is None for m in rec.evidence.metrics)
        briefs.append(PresetBrief(
            id=rec.id,
            scope=rec.scope,
            run_id=rec.evidence.run_id,
            params=dict(rec.tool_configs.get(tool, {})),
            metrics=metrics or [presets_evidence.NO_CONSTRAINT_LABEL],
            unconstrained=unconstrained,
        ))
    return briefs


async def build_prompt_context(
    store: JobStore,
    target: NodeFact,
    *,
    thread_id: str | None,
    current_params: dict | None,
    target_field: str | None,
) -> PromptContext:
    if not target.tool:
        raise ValueError(
            f"node {target.node_id} has no tool — cannot suggest params",
        )

    schema = load_tool_schema(target.tool)

    parent_outputs: list[str] = []
    if target.parent_node_id:
        parent = await store.get_node(target.parent_node_id)
        if parent is not None:
            parent_outputs = list(parent.output_files or [])

    ancestors = await _walk_ancestors(
        store, target.parent_node_id, exclude={target.node_id},
    )
    siblings = await _siblings(store, target.parent_node_id, target.node_id)
    prior_runs = await _prior_runs_same_tool(
        store, target.tool, thread_id, target.node_id,
    )
    capped_sibs, capped_prior = _merge_and_cap(siblings, prior_runs, target.tool)

    # When the target node itself has a finished run, surface its
    # outputs / error / log_tail so the LLM can react to what actually
    # happened rather than just the surrounding tree.
    previous_run = (
        _to_previous_run(target)
        if target.status in _FINISHED_STATUSES
        else None
    )
    ws_root = await _resolve_thread_workspace(store, thread_id)
    verified_presets = await asyncio.to_thread(_load_verified_presets, target.tool, ws_root)

    return PromptContext(
        target_node_id_short=target.node_id[:8],
        target_tool=target.tool,
        target_schema=schema,
        parent_outputs=parent_outputs,
        ancestors=[_to_brief(n) for n in ancestors],
        siblings=[_to_brief(n) for n in capped_sibs],
        prior_runs_same_tool=[_to_brief(n) for n in capped_prior],
        current_params=dict(current_params) if current_params else None,
        target_field=target_field,
        previous_run=previous_run,
        tool_knowledge=load_card(target.tool) or load_card(f"tool:{target.tool}"),
        verified_presets=verified_presets,
    )


__all__ = [
    "ANCESTOR_CAP",
    "SIBLING_PLUS_PRIOR_CAP",
    "build_prompt_context",
    "load_tool_schema",
]
