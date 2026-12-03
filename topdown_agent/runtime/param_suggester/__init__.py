"""LLM-driven parameter-suggestion subagent.

Public surface:

* :func:`suggest_params` — async entry called when editing an *existing*
  node. Returns a validated :class:`Suggestion`.
* :func:`preflight_suggest_params` — async entry for create dialogs:
  the target node doesn't exist yet, only ``(parent_node_id, tool)`` is
  known. Same context-building + LLM as the edit path.
* :class:`SuggestError` — base for all suggestion errors.
* :class:`NodeNotEligible` — raised when the target node cannot have
  parameters suggested (DATASET, RUNNING, COMPLETED, missing tool, …).
  REST layer maps to HTTP 409.
* :class:`SubagentFailed` — re-exported from :mod:`subagent`. REST
  layer maps to HTTP 502.

In-process dedupe: identical concurrent requests share an asyncio.Task
and the result is held for ``_TTL_SECONDS`` so accidental rapid clicks
don't stack LLM calls. We do **not** cache across longer windows
because the run tree may change and stale suggestions would mislead.
"""
from __future__ import annotations

import asyncio
import time
from typing import Literal

from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore

from .context import build_prompt_context
from .schema import Suggestion
from .subagent import SubagentFailed
from .subagent import run as _run_subagent

_TTL_SECONDS = 5.0
# Statuses where suggestion is meaningless or unsafe:
#   - DATASET: no tool / non-runnable root input
#   - PENDING / RUNNING / CANCEL_REQUESTED: in flight, results not stable
# DRAFT, FAILED, COMPLETED, CANCELLED are all valid suggest targets:
#   - DRAFT: pre-run param tweaking
#   - FAILED: fix-and-retry — previous_run carries the error context
#   - COMPLETED / CANCELLED: rerun with tweaks — previous_run carries
#     the prior outputs/params so the LLM can propose a meaningful delta
_INELIGIBLE_STATUSES = frozenset({
    "DATASET", "PENDING", "RUNNING", "CANCEL_REQUESTED",
})

# Parents we accept for preflight suggestions. DRAFT and DATASET are
# both valid: DATASET parents have stable user-supplied output files;
# DRAFT parents exist when the user is composing a chain offline.
_PREFLIGHT_PARENT_OK = frozenset({"COMPLETED", "DATASET", "DRAFT"})


class SuggestError(Exception):
    """Base class for suggestion errors. Concrete subclasses below."""


class NodeNotEligible(SuggestError):
    """Target node cannot have parameters suggested in its current state."""


_DedupKey = tuple[str, str, str, str | None]
_inflight: dict[_DedupKey, tuple[float, "asyncio.Task[Suggestion]"]] = {}
_inflight_lock = asyncio.Lock()


async def _resolve_existing_target(store: JobStore, node_id: str) -> NodeFact:
    node = await store.get_node(node_id)
    if node is None:
        raise SuggestError(f"node {node_id} not found")
    if not node.tool:
        raise NodeNotEligible(
            f"node {node_id} is tool-less (DATASET or root) — "
            "parameter suggestion requires a tool node",
        )
    if node.status in _INELIGIBLE_STATUSES:
        raise NodeNotEligible(
            f"node {node_id} is in status {node.status}; "
            "only finished nodes (DRAFT, FAILED, COMPLETED, CANCELLED) "
            "accept parameter suggestions",
        )
    return node


async def _resolve_preflight_target(
    store: JobStore, parent_node_id: str, tool: str,
) -> NodeFact:
    """Synthesize a 'virtual' target NodeFact for a yet-to-exist child.

    The context builder consumes a NodeFact: it reads the target's
    ``tool``, ``parent_node_id``, ``node_id``, and ``root_id``. We give
    it a placeholder NodeFact whose parent points at the real parent
    in the store. The synthetic node_id is unique enough to keep dedupe
    keys distinct across simultaneous preflight calls.
    """
    parent = await store.get_node(parent_node_id)
    if parent is None:
        raise SuggestError(f"parent node {parent_node_id} not found")
    if parent.status not in _PREFLIGHT_PARENT_OK:
        raise NodeNotEligible(
            f"parent {parent_node_id} is in status {parent.status}; "
            "preflight suggestion requires a COMPLETED, DATASET, or DRAFT parent",
        )
    return NodeFact(
        node_id=f"preflight:{parent_node_id}:{tool}",
        root_id=parent.root_id,
        parent_node_id=parent_node_id,
        job_group_id=None,
        tool=tool,  # type: ignore[arg-type]
        status="DRAFT",
    )


async def _do_suggest(
    store: JobStore,
    target: NodeFact,
    scope: Literal["all", "field"],
    field: str | None,
    current_params: dict | None,
    thread_id: str | None,
) -> Suggestion:
    ctx = await build_prompt_context(
        store, target,
        thread_id=thread_id,
        current_params=current_params,
        target_field=field if scope == "field" else None,
    )
    return await _run_subagent(ctx)


async def _coalesced_suggest(
    store: JobStore,
    target: NodeFact,
    scope: Literal["all", "field"],
    field: str | None,
    current_params: dict | None,
    thread_id: str | None,
) -> Suggestion:
    """Shared dedupe + execution wrapper for both edit and preflight paths."""
    if scope not in ("all", "field"):
        raise SuggestError(f"invalid scope: {scope!r}")
    if scope == "field" and not field:
        raise SuggestError("scope='field' requires a field name")

    key: _DedupKey = (
        target.node_id, target.tool or "?",
        scope, field if scope == "field" else None,
    )

    async with _inflight_lock:
        cached = _inflight.get(key)
        now = time.monotonic()
        join_task: "asyncio.Task[Suggestion] | None"
        if cached is not None:
            ts, task = cached
            if now - ts <= _TTL_SECONDS and not task.done():
                # In-flight identical request → join it.
                join_task = task
            elif now - ts <= _TTL_SECONDS and task.done() and task.exception() is None:
                # Recent successful result → replay without re-calling LLM.
                return task.result()
            else:
                join_task = None
        else:
            join_task = None

        if join_task is None:
            join_task = asyncio.create_task(
                _do_suggest(store, target, scope, field, current_params, thread_id),
            )
            _inflight[key] = (now, join_task)
            # Best-effort sweep of expired entries while we hold the lock.
            stale = [
                k for k, (ts2, t2) in _inflight.items()
                if now - ts2 > _TTL_SECONDS and t2.done()
            ]
            for k in stale:
                _inflight.pop(k, None)

    return await join_task


async def suggest_params(
    store: JobStore,
    node_id: str,
    *,
    scope: Literal["all", "field"],
    field: str | None = None,
    current_params: dict | None = None,
    thread_id: str | None = None,
) -> Suggestion:
    """Produce a parameter suggestion for an *existing* DRAFT/FAILED node."""
    target = await _resolve_existing_target(store, node_id)
    return await _coalesced_suggest(
        store, target, scope, field, current_params, thread_id,
    )


async def preflight_suggest_params(
    store: JobStore,
    parent_node_id: str,
    tool: str,
    *,
    scope: Literal["all", "field"],
    field: str | None = None,
    current_params: dict | None = None,
    thread_id: str | None = None,
) -> Suggestion:
    """Produce a parameter suggestion for a yet-to-be-created child.

    Used by Create draft / Create pipeline dialogs where no node_id
    exists yet but the user has chosen a parent + tool.
    """
    target = await _resolve_preflight_target(store, parent_node_id, tool)
    return await _coalesced_suggest(
        store, target, scope, field, current_params, thread_id,
    )


def reset_inflight_for_tests() -> None:
    """Test helper: clear the dedupe cache between tests."""
    _inflight.clear()


__all__ = [
    "NodeNotEligible",
    "SubagentFailed",
    "SuggestError",
    "Suggestion",
    "preflight_suggest_params",
    "reset_inflight_for_tests",
    "suggest_params",
]
