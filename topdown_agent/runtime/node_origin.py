"""Which node actually holds a node's products.

A step that reused an earlier one is recorded as an alias node: COMPLETED, no
``output_dir`` of its own, ``metadata.reused_from`` naming the node that made the
files (``JobManager.record_reused`` flattens chains to one hop). Readers of
products (viewers, previews) must go through the origin, not the alias.

One function for every reader: the viewer backend (P4-C1) and the three places
that read a step's result facts (``/nodes``, ``/dag-tab-runs/steps``, the run
report's ``_read_group_facts``, P4-A2). Read-only; it changes neither
``record_reused`` nor any identity. The third case of design 2.7 (a step a scoped run
reused, recorded only in run.json with a ``node_id`` and no node of its own) is resolved
by the batch summary (``facts_batch``), which reads that ``node_id`` and then goes through
``resolve_origin`` like any node: the three readers above start from nodes, so they never
meet it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Origin:
    node: Any  # NodeFact | None  (None: an alias whose origin row is gone)
    via: str   # "own" | "alias"


async def resolve_origin(store: Any, node: Any) -> Origin:
    reused_from = (getattr(node, "metadata", None) or {}).get("reused_from")
    if getattr(node, "output_dir", None) or not reused_from:
        return Origin(node, "own")
    # Only a finished step stands for its origin's products. A DRAFT forked from an
    # alias carries the alias fields but has produced nothing: it must not show them.
    if getattr(node, "status", None) != "COMPLETED":
        return Origin(None, "alias")
    return Origin(await store.get_node(str(reused_from)), "alias")


def execution_facts(node: Any) -> dict | None:
    """The result facts a node's execution record carries, or None."""
    execution = ((getattr(node, "metadata", None) or {}).get("execution"))
    facts = execution.get("facts") if isinstance(execution, dict) else None
    return facts if isinstance(facts, dict) else None


async def resolve_origin_safe(store: Any, node: Any) -> Origin:
    """``resolve_origin`` for a reader that must not fail on one bad node: a store error
    leaves the alias without an origin, as a vanished origin row does."""
    try:
        return await resolve_origin(store, node)
    except Exception:  # noqa: BLE001 - one unreadable origin must not take its readers down
        return Origin(None, "alias")
