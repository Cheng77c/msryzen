"""Template → DRAFT NodeFact chain.

Turns a loaded Template into a list of draft nodes wired by parent_node_id
according to the template's edges. Input-spec wiring is intentionally left
to the caller (frontend's deriveInputs handles the per-tool details — the
backend would just duplicate that logic).

Audit: each created NodeFact stashes ``{from_template, template_step_id}``
in its ``metadata`` (spec F3.3 — only audit, not a relation).

Scope:
- Multi-parent steps supported as of PR-MP1: when a template step has
  N incoming edges, the instantiator passes the N upstream nodes via
  DraftManager.create_draft(parent_node_ids=...). All in-template
  parents naturally share the same root_id (the external dataset
  anchor), so the cross-lineage check is satisfied automatically.
  ``MultiParentNotSupported`` is preserved for callers that would
  rather opt out (e.g. a UI flow that doesn't yet render merge nodes).
- All drafts are created with ``input_specs=[]``; the frontend's
  pipeline-create-dialog path runs deriveInputs over the returned chain.

Spec: docs/design/template-system-design.md §5 (PR-T2).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .models import Template

if TYPE_CHECKING:
    from topdown_agent.runtime.draft_manager import DraftManager
    from topdown_agent.runtime.models import NodeFact


class MultiParentNotSupported(NotImplementedError):
    """Template has a step with >1 incoming edge — needs follow-up PR."""


@dataclass(frozen=True, slots=True)
class InstantiatedStep:
    """Pairs a template-local step_id with the real NodeFact it became."""
    step_id: str
    node: "NodeFact"


def _topo_order(template: Template) -> list[str]:
    """Kahn's algorithm — returns step_ids in DAG topological order."""
    indeg: dict[str, int] = {s.step_id: 0 for s in template.steps}
    adj: dict[str, list[str]] = {s.step_id: [] for s in template.steps}
    for e in template.edges:
        adj[e.src].append(e.dst)
        indeg[e.dst] += 1
    q: deque[str] = deque(sid for sid, d in indeg.items() if d == 0)
    order: list[str] = []
    while q:
        cur = q.popleft()
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    # Loader's validate() already rejects cycles, so this is defensive.
    if len(order) != len(template.steps):
        raise ValueError(f"template '{template.id}' has a cycle")
    return order


def _incoming(template: Template) -> dict[str, list[str]]:
    incoming: dict[str, list[str]] = {s.step_id: [] for s in template.steps}
    for e in template.edges:
        incoming[e.dst].append(e.src)
    return incoming


async def instantiate(
    template: Template,
    *,
    parent_node_id: str,
    draft_manager: "DraftManager",
    thread_id: str = "",
    allow_multi_parent: bool = True,
) -> list[InstantiatedStep]:
    """Create one DRAFT node per template step.

    The first step (no incoming edges) attaches to ``parent_node_id``
    (typically a DATASET). Subsequent steps attach to the node(s)
    created for their upstream template steps — single edge → single
    parent; multiple edges → multi-parent draft.

    Pass ``allow_multi_parent=False`` to refuse diamond templates and
    raise ``MultiParentNotSupported`` instead — useful when the caller's
    downstream UI can't yet display merge nodes.
    """
    order = _topo_order(template)
    incoming = _incoming(template)
    step_by_id = {s.step_id: s for s in template.steps}

    node_map: dict[str, str] = {}  # template step_id → created node_id
    created: list[InstantiatedStep] = []

    for step_id in order:
        srcs = incoming[step_id]
        step = step_by_id[step_id]
        metadata = {
            "from_template": template.id,
            "template_step_id": step_id,
        }
        if not srcs:
            # Source step — attaches to the caller-supplied external parent.
            node = await draft_manager.create_draft(
                parent_node_id=parent_node_id,
                tool=step.tool,
                input_specs=[],
                params=dict(step.params),
                thread_id=thread_id,
                metadata=metadata,
            )
        elif len(srcs) == 1:
            node = await draft_manager.create_draft(
                parent_node_id=node_map[srcs[0]],
                tool=step.tool,
                input_specs=[],
                params=dict(step.params),
                thread_id=thread_id,
                metadata=metadata,
            )
        else:
            if not allow_multi_parent:
                raise MultiParentNotSupported(
                    f"step '{step_id}' in template '{template.id}' has "
                    f"{len(srcs)} parents; caller set allow_multi_parent=False"
                )
            parent_ids = [node_map[s] for s in srcs]
            node = await draft_manager.create_draft(
                parent_node_id="",
                tool=step.tool,
                input_specs=[],
                params=dict(step.params),
                thread_id=thread_id,
                metadata=metadata,
                parent_node_ids=parent_ids,
            )
        node_map[step_id] = node.node_id
        created.append(InstantiatedStep(step_id=step_id, node=node))

    return created
