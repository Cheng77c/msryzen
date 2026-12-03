"""DAG upgrade — NodeFact multi-parent invariants + legacy↔new sync.

Companion to docs/design/dag-upgrade.md §2.1 (data model). Verifies that
NodeFact can express:
- 0 parents (DATASET/root)
- 1 parent via legacy API (parent_node_id=...)
- 1 parent via new API (parent_node_ids=[...])
- N parents (merge node) via new API
and that the legacy and new field views stay in sync.
"""

from __future__ import annotations

import pytest

from topdown_agent.runtime.models import NodeFact, NodeLineageError


def _make_node(**kwargs) -> NodeFact:
    """Construct a NodeFact with only the multi-parent fields varied."""
    defaults = dict(
        node_id="node-1",
        root_id="root-1",
        parent_node_id=None,
        job_group_id=None,
        tool=None,
    )
    defaults.update(kwargs)
    return NodeFact(**defaults)


class TestZeroParent:
    """DATASET / root nodes — no parents."""

    def test_legacy_default(self) -> None:
        node = _make_node()
        assert node.parent_node_id is None
        assert node.parent_node_ids == []
        assert node.parent_versions == []

    def test_explicit_empty_lists(self) -> None:
        node = _make_node(parent_node_ids=[], parent_versions=[])
        assert node.parent_node_id is None
        assert node.parent_node_ids == []
        assert node.parent_versions == []


class TestSingleParent:
    """Tree nodes — exactly one parent."""

    def test_legacy_api_lifts_to_list(self) -> None:
        node = _make_node(parent_node_id="parent-1", parent_version=3)
        assert node.parent_node_ids == ["parent-1"]
        assert node.parent_versions == [3]
        # Legacy fields preserved.
        assert node.parent_node_id == "parent-1"
        assert node.parent_version == 3

    def test_new_api_backfills_legacy(self) -> None:
        node = _make_node(parent_node_ids=["parent-1"], parent_versions=[2])
        assert node.parent_node_id == "parent-1"
        assert node.parent_version == 2
        # New fields preserved.
        assert node.parent_node_ids == ["parent-1"]
        assert node.parent_versions == [2]

    def test_legacy_default_parent_version_is_one(self) -> None:
        node = _make_node(parent_node_id="parent-1")
        assert node.parent_versions == [1]


class TestMultiParent:
    """Merge nodes — N ≥ 2 parents."""

    def test_two_parents(self) -> None:
        node = _make_node(
            parent_node_ids=["p1", "p2"], parent_versions=[1, 1]
        )
        assert node.parent_node_ids == ["p1", "p2"]
        assert node.parent_versions == [1, 1]
        # Legacy field mirrors the first entry.
        assert node.parent_node_id == "p1"
        assert node.parent_version == 1

    def test_three_parents_different_versions(self) -> None:
        node = _make_node(
            parent_node_ids=["a", "b", "c"], parent_versions=[1, 2, 3]
        )
        assert node.parent_node_ids == ["a", "b", "c"]
        assert node.parent_versions == [1, 2, 3]
        assert node.parent_node_id == "a"
        assert node.parent_version == 1


class TestInvariants:
    """__post_init__ enforces DAG invariants."""

    def test_length_mismatch_raises(self) -> None:
        with pytest.raises(NodeLineageError, match="length mismatch"):
            _make_node(parent_node_ids=["a", "b"], parent_versions=[1])

    def test_version_zero_raises(self) -> None:
        with pytest.raises(NodeLineageError, match="must be >= 1"):
            _make_node(parent_node_ids=["a"], parent_versions=[0])

    def test_negative_version_raises(self) -> None:
        with pytest.raises(NodeLineageError, match="must be >= 1"):
            _make_node(parent_node_ids=["a"], parent_versions=[-1])

    def test_duplicate_parents_raise(self) -> None:
        with pytest.raises(NodeLineageError, match="duplicate parents"):
            _make_node(parent_node_ids=["a", "a"], parent_versions=[1, 2])

    def test_position_x_without_y_raises(self) -> None:
        with pytest.raises(NodeLineageError, match="position"):
            _make_node(position_x=10.0, position_y=None)

    def test_position_y_without_x_raises(self) -> None:
        with pytest.raises(NodeLineageError, match="position"):
            _make_node(position_x=None, position_y=10.0)

    def test_position_both_set_ok(self) -> None:
        node = _make_node(position_x=10.0, position_y=20.0)
        assert node.position_x == 10.0
        assert node.position_y == 20.0

    def test_position_both_none_ok(self) -> None:
        node = _make_node()
        assert node.position_x is None
        assert node.position_y is None


class TestToSummary:
    """LineageNodeSummary carries the same multi-parent shape as NodeFact."""

    def test_single_parent_summary(self) -> None:
        node = _make_node(parent_node_id="parent-1", parent_version=2)
        s = node.to_summary()
        assert s.parent_node_id == "parent-1"
        assert s.parent_node_ids == ["parent-1"]
        assert s.parent_versions == [2]

    def test_multi_parent_summary(self) -> None:
        node = _make_node(
            parent_node_ids=["p1", "p2", "p3"], parent_versions=[1, 1, 2]
        )
        s = node.to_summary()
        assert s.parent_node_id == "p1"  # backward-compat: first entry
        assert s.parent_node_ids == ["p1", "p2", "p3"]
        assert s.parent_versions == [1, 1, 2]

    def test_dataset_summary(self) -> None:
        node = _make_node()
        s = node.to_summary()
        assert s.parent_node_id is None
        assert s.parent_node_ids == []
        assert s.parent_versions == []
