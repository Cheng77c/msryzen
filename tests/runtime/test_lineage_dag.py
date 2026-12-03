"""DAG-aware lineage tests for LineageStore.get_ancestors / get_children.

Companion to docs/design/dag-upgrade.md §3.3. Covers:
- Linear chain (legacy behavior preserved): root → ... → immediate parent
- 0 parents (DATASET / root): empty ancestors
- N parents (merge node): all DAG ancestors deduped
- Diamond DAG: shared ancestor appears once
- get_children: child reachable via multi-parent
"""

from __future__ import annotations

from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact


def _node(node_id: str, parents: list[str] | None = None, root_id: str = "r0") -> NodeFact:
    return NodeFact(
        node_id=node_id,
        root_id=root_id,
        parent_node_id=None,
        parent_node_ids=parents or [],
        parent_versions=[1] * len(parents or []),
        job_group_id=None,
        tool=None,
    )


class TestGetAncestorsLinear:
    """Legacy single-parent chain semantics preserved."""

    def test_empty_for_missing_node(self) -> None:
        assert LineageStore().get_ancestors("nope", []) == []

    def test_empty_for_root(self) -> None:
        root = _node("root")
        assert LineageStore().get_ancestors("root", [root]) == []

    def test_single_parent(self) -> None:
        p = _node("p")
        c = _node("c", parents=["p"])
        result = LineageStore().get_ancestors("c", [p, c])
        assert [a.node_id for a in result] == ["p"]

    def test_three_level_chain_root_first(self) -> None:
        # gp → p → c   →   ancestors of c are [gp, p] (root-first)
        gp = _node("gp")
        p = _node("p", parents=["gp"])
        c = _node("c", parents=["p"])
        result = LineageStore().get_ancestors("c", [gp, p, c])
        assert [a.node_id for a in result] == ["gp", "p"]


class TestGetAncestorsDAG:
    """Multi-parent merge nodes return all unique DAG ancestors."""

    def test_two_parents_no_shared_ancestor(self) -> None:
        # p1, p2 both have no parents themselves.
        # m (merge) has parents [p1, p2].
        p1 = _node("p1")
        p2 = _node("p2")
        m = _node("m", parents=["p1", "p2"])
        result = LineageStore().get_ancestors("m", [p1, p2, m])
        assert {a.node_id for a in result} == {"p1", "p2"}
        assert len(result) == 2  # No duplicates.

    def test_diamond_shared_ancestor_dedup(self) -> None:
        # Diamond:    root
        #             /  \
        #            a    b
        #             \  /
        #              m
        # Ancestors of m should be {root, a, b} (root appears once, not twice).
        root = _node("root")
        a = _node("a", parents=["root"])
        b = _node("b", parents=["root"])
        m = _node("m", parents=["a", "b"])
        result = LineageStore().get_ancestors("m", [root, a, b, m])
        ids = [x.node_id for x in result]
        assert set(ids) == {"root", "a", "b"}
        assert ids.count("root") == 1  # Dedup verified.
        # Topological correctness: root must come before a and b.
        assert ids.index("root") < ids.index("a")
        assert ids.index("root") < ids.index("b")

    def test_deep_dag_with_shared_grandparent(self) -> None:
        # gp → {p1, p2} → m  (gp shared between p1 and p2)
        gp = _node("gp")
        p1 = _node("p1", parents=["gp"])
        p2 = _node("p2", parents=["gp"])
        m = _node("m", parents=["p1", "p2"])
        result = LineageStore().get_ancestors("m", [gp, p1, p2, m])
        ids = [x.node_id for x in result]
        assert set(ids) == {"gp", "p1", "p2"}
        assert ids.count("gp") == 1
        assert ids.index("gp") < ids.index("p1")
        assert ids.index("gp") < ids.index("p2")

    def test_orphan_parent_ref_skipped(self) -> None:
        # Child references a parent that isn't in the node list (DETACHED case).
        c = _node("c", parents=["missing"])
        result = LineageStore().get_ancestors("c", [c])
        assert result == []  # Missing parent ignored, no crash.


class TestGetChildren:
    """get_children finds nodes that include node_id in their parent_node_ids."""

    def test_single_parent_child(self) -> None:
        p = _node("p")
        c1 = _node("c1", parents=["p"])
        c2 = _node("c2", parents=["p"])
        result = LineageStore().get_children("p", [p, c1, c2])
        assert {x.node_id for x in result} == {"c1", "c2"}

    def test_merge_node_found_via_either_parent(self) -> None:
        # m has two parents p1, p2. get_children(p1) and get_children(p2) both find m.
        p1 = _node("p1")
        p2 = _node("p2")
        m = _node("m", parents=["p1", "p2"])
        assert [x.node_id for x in LineageStore().get_children("p1", [p1, p2, m])] == ["m"]
        assert [x.node_id for x in LineageStore().get_children("p2", [p1, p2, m])] == ["m"]

    def test_no_children(self) -> None:
        leaf = _node("leaf")
        assert LineageStore().get_children("leaf", [leaf]) == []
