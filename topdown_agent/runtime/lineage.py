from __future__ import annotations

from collections import deque

from topdown_agent.runtime.models import LineageNodeSummary, LineageTree, NodeFact


class LineageStore:
    def build_tree(
        self,
        root_id: str,
        root_input_path: str,
        nodes: list[NodeFact],
    ) -> LineageTree:
        summaries = [n.to_summary() for n in nodes if n.root_id == root_id]
        return LineageTree(root_id=root_id, root_input_path=root_input_path, nodes=summaries)

    def get_ancestors(self, node_id: str, nodes: list[NodeFact]) -> list[LineageNodeSummary]:
        """Return all DAG ancestors of ``node_id`` in topological order (roots first).

        Multi-parent (merge) nodes are supported: each ancestor appears exactly
        once even if reachable through multiple paths. For a single-parent chain
        the result matches the legacy walk (root → ... → immediate parent).
        """
        node_map = {n.node_id: n for n in nodes}
        current = node_map.get(node_id)
        if current is None:
            return []
        seen: set[str] = {node_id}
        order: list[LineageNodeSummary] = []
        queue: deque[str] = deque(current.parent_node_ids)
        while queue:
            pid = queue.popleft()
            if pid in seen:
                continue
            parent = node_map.get(pid)
            if parent is None:
                continue
            seen.add(pid)
            order.append(parent.to_summary())
            queue.extend(parent.parent_node_ids)
        # Reverse so consumers see roots first (matches legacy single-chain contract).
        return list(reversed(order))

    def get_children(self, node_id: str, nodes: list[NodeFact]) -> list[LineageNodeSummary]:
        """Return immediate children of ``node_id`` (DAG-aware: matches any
        of a child's ``parent_node_ids``)."""
        return [n.to_summary() for n in nodes if node_id in n.parent_node_ids]
