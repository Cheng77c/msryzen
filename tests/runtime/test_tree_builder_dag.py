"""DAG-aware tree_builder tests — merge node rendering with visited dedup.

Companion to docs/design/dag-upgrade.md §3.3 (T2). Covers:
- _build_yaml_tree: merge node renders fully once + emits merge_ref stubs
  under non-canonical parents
- _build_tree_dto: parent_node_ids / parent_versions populated on DTOs
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.tree_builder import TreeBuilder


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def builder(store: JobStore) -> TreeBuilder:
    return TreeBuilder(store)


async def _seed_merge_tree(store: JobStore, thread_id: str = "t-merge") -> None:
    """Seed a merge DAG:

        raw → p1 ─┐
              └── p2 ─┐
                      └── m  (merge: parent_node_ids=[p1, p2])
    """
    await seed_thread(store, thread_id)
    await store.ensure_lineage_root("r-merge", "/data/sample.raw", thread_id=thread_id)
    await store.insert_node(NodeFact(
        node_id="p1", root_id="r-merge", parent_node_id=None,
        job_group_id=None, tool="msconvert", status="COMPLETED",
    ))
    await store.insert_node(NodeFact(
        node_id="p2", root_id="r-merge", parent_node_id=None,
        job_group_id=None, tool="msconvert", status="COMPLETED",
    ))
    await store.insert_node(NodeFact(
        node_id="m", root_id="r-merge",
        parent_node_id=None,
        parent_node_ids=["p1", "p2"],
        parent_versions=[1, 1],
        job_group_id=None, tool="ionquant", status="PENDING",
    ))


@pytest.mark.asyncio
async def test_yaml_tree_renders_merge_node_once(
    builder: TreeBuilder, store: JobStore
) -> None:
    await _seed_merge_tree(store)
    yaml_text = await builder.build_agent_context_for_roots(["r-merge"])

    # Merge node "m" should be rendered fully exactly once. The merge_ref
    # stub also carries `id: m`, so we use the tool tag (only present in full
    # render, not in stubs) as the canonical signal.
    tool_count = yaml_text.count("tool: ionquant")
    assert tool_count == 1, (
        f"merge node should be rendered fully once, got {tool_count}\n"
        f"YAML:\n{yaml_text}"
    )


@pytest.mark.asyncio
async def test_yaml_tree_emits_merge_ref_under_second_parent(
    builder: TreeBuilder, store: JobStore
) -> None:
    await _seed_merge_tree(store)
    yaml_text = await builder.build_agent_context_for_roots(["r-merge"])

    # The merge_ref stub indicates: "this branch also reaches node m".
    # It appears under the non-canonical parent (p2 in this case, since p1
    # is encountered first during DFS).
    assert "merge_ref: true" in yaml_text, (
        f"Expected merge_ref stub under non-canonical parent\nYAML:\n{yaml_text}"
    )


@pytest.mark.asyncio
async def test_yaml_tree_shows_parents_list_on_merge_node(
    builder: TreeBuilder, store: JobStore
) -> None:
    await _seed_merge_tree(store)
    yaml_text = await builder.build_agent_context_for_roots(["r-merge"])

    # The full render of the merge node should declare its parents explicitly
    # so the LLM sees the DAG shape, not just a tree.
    assert "parents:" in yaml_text
    assert "- p1" in yaml_text
    assert "- p2" in yaml_text


@pytest.mark.asyncio
async def test_frontend_dto_carries_multi_parent_fields(
    builder: TreeBuilder, store: JobStore
) -> None:
    await _seed_merge_tree(store)
    trees = await builder.build_frontend_trees_for_roots(["r-merge"])
    assert len(trees) == 1
    nodes = {n.node_id: n for n in trees[0].nodes}

    # Single-parent nodes: parent_node_ids == [] (no parents), legacy field None.
    assert nodes["p1"].parent_node_ids == []
    assert nodes["p1"].parent_versions == []
    assert nodes["p1"].parent_node_id is None

    # Merge node: full multi-parent list visible to the frontend.
    assert nodes["m"].parent_node_ids == ["p1", "p2"]
    assert nodes["m"].parent_versions == [1, 1]
    # Legacy field mirrors the first entry for back-compat.
    assert nodes["m"].parent_node_id == "p1"


@pytest.mark.asyncio
async def test_yaml_tree_single_parent_unchanged_shape(
    builder: TreeBuilder, store: JobStore
) -> None:
    """Backward-compat: a pure-tree dataset produces no `parents:` / `merge_ref` keys."""
    await seed_thread(store, "t-tree")
    await store.ensure_lineage_root("r-tree", "/data/tree.raw", thread_id="t-tree")
    await store.insert_node(NodeFact(
        node_id="t1", root_id="r-tree", parent_node_id=None,
        job_group_id=None, tool="msconvert", status="COMPLETED",
    ))
    await store.insert_node(NodeFact(
        node_id="t2", root_id="r-tree", parent_node_id="t1",
        job_group_id=None, tool="topfd", status="COMPLETED",
    ))
    yaml_text = await builder.build_agent_context_for_roots(["r-tree"])
    assert "parents:" not in yaml_text
    assert "merge_ref" not in yaml_text
