"""BE-1: Draft persistence + NodeRun tests.

The legacy ``update_node_stale`` bulk-update tests are retired alongside
the StaleTracker removal in the versioned-children migration; visibility
is now derived from ``parent_version`` matching the parent's active
version on the frontend, not a backend-propagated stale flag."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import (
    NodeFact,
    NodeLineageError,
    NodeRun,
    _utcnow,
)
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult

TH = "t-test"


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


async def _seed_parent_completed(store: JobStore, node_id: str = "p1") -> NodeFact:
    """Create a COMPLETED parent suitable for hosting DRAFT children."""
    await store.ensure_lineage_root(node_id, "/data/f.raw", thread_id=TH)
    parent = NodeFact(
        node_id=node_id,
        root_id=node_id,
        parent_node_id=None,
        job_group_id=None,
        tool="msconvert",
        params={},
        status="PENDING",
    )
    await store.insert_node(parent)
    await store.update_node_running(node_id, "run-parent")
    result = ToolResult(
        tool="msconvert",
        run_id="run-parent",
        status="completed",
        output_dir="/out/parent",
        output_files=("/out/parent/f.mzML",),
        params_used={},
        exit_code=0,
        started_at=_utcnow(),
        finished_at=_utcnow(),
        duration_seconds=0.1,
    )
    await store.finalize_node(node_id, result)
    refreshed = await store.get_node(node_id)
    assert refreshed is not None
    return refreshed


def _draft(node_id: str, parent_id: str, root_id: str, tool: str = "topfd") -> NodeFact:
    return NodeFact(
        node_id=node_id,
        root_id=root_id,
        parent_node_id=parent_id,
        job_group_id=None,
        tool=tool,
        params={"threads": 4},
        status="DRAFT",
    )


# ── insert_draft_node ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_insert_draft_rejects_wrong_status(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    bad = NodeFact(
        node_id="bad",
        root_id=parent.root_id,
        parent_node_id=parent.node_id,
        job_group_id=None,
        tool="topfd",
        params={},
        status="PENDING",
    )
    with pytest.raises(NodeLineageError):
        await store.insert_draft_node(bad)


@pytest.mark.asyncio
async def test_insert_draft_requires_parent(store: JobStore) -> None:
    orphan = NodeFact(
        node_id="orphan",
        root_id="no-root",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={},
        status="DRAFT",
    )
    with pytest.raises(NodeLineageError):
        await store.insert_draft_node(orphan)


@pytest.mark.asyncio
async def test_insert_draft_happy_path(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    d = _draft("d1", parent.node_id, parent.root_id)
    await store.insert_draft_node(d)

    fetched = await store.get_node("d1")
    assert fetched is not None
    assert fetched.status == "DRAFT"
    assert fetched.parent_node_id == parent.node_id


# ── update_draft_params ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_update_draft_params_on_draft(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))

    updated = await store.update_draft_params("d1", {"threads": 16})
    assert updated.params == {"threads": 16}
    assert updated.params_fingerprint != ""


@pytest.mark.asyncio
async def test_update_draft_params_on_failed(store: JobStore) -> None:
    """FAILED is editable (re-run flow allows fixing params in place)."""
    parent = await _seed_parent_completed(store)
    # Simulate a FAILED node directly at insert time (bypassing normal flow).
    failed = NodeFact(
        node_id="f1",
        root_id=parent.root_id,
        parent_node_id=parent.node_id,
        job_group_id=None,
        tool="topfd",
        params={"threads": 4},
        status="PENDING",
    )
    await store.insert_node(failed)
    await store.update_node_running("f1", "run-fail")
    await store.finalize_node(
        "f1",
        ToolResult(
            tool="topfd",
            run_id="run-fail",
            status="failed",
            output_dir="/out",
            output_files=(),
            params_used={},
            exit_code=1,
            started_at=_utcnow(),
            finished_at=_utcnow(),
            duration_seconds=0.1,
        ),
    )
    # Even though frozen, update_draft_params should bypass freeze and edit
    # params — FAILED is explicitly allowed.
    updated = await store.update_draft_params("f1", {"threads": 8})
    assert updated.params == {"threads": 8}


@pytest.mark.asyncio
async def test_update_draft_params_rejects_completed(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    with pytest.raises(NodeLineageError):
        await store.update_draft_params(parent.node_id, {"x": 1})


# ── delete_node_cascade ──────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_delete_node_cascade_children_first(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))
    await store.insert_draft_node(_draft("d2", "d1", parent.root_id))
    await store.insert_draft_node(_draft("d3", "d2", parent.root_id))

    deleted = await store.delete_node_cascade("d1")
    # Children come first in the returned order.
    assert deleted[-1] == "d1"
    assert set(deleted) == {"d1", "d2", "d3"}
    assert deleted.index("d3") < deleted.index("d2") < deleted.index("d1")

    assert await store.get_node("d1") is None
    assert await store.get_node("d2") is None
    assert await store.get_node("d3") is None


@pytest.mark.asyncio
async def test_delete_node_cascade_removes_runs(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))
    run = NodeRun(
        run_id="r1", node_id="d1", version=1,
        params={"threads": 4}, status="PENDING",
    )
    await store.insert_node_run(run)

    await store.delete_node_cascade("d1")
    assert await store.list_node_runs("d1") == []


# ── insert_node_run / list / get ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_insert_node_run_sets_latest_run_id(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))

    run = NodeRun(
        run_id="r1", node_id="d1", version=1,
        params={"threads": 4}, status="PENDING",
    )
    await store.insert_node_run(run)

    node = await store.get_node("d1")
    assert node is not None
    assert node.latest_run_id == "r1"


@pytest.mark.asyncio
async def test_list_node_runs_ordered_by_version(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))

    for v in [3, 1, 2]:
        run = NodeRun(
            run_id=f"r{v}", node_id="d1", version=v,
            params={"x": v}, status="PENDING",
        )
        await store.insert_node_run(run)

    runs = await store.list_node_runs("d1")
    assert [r.version for r in runs] == [1, 2, 3]


@pytest.mark.asyncio
async def test_get_node_run_by_version(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))
    await store.insert_node_run(NodeRun(
        run_id="r1", node_id="d1", version=1,
        params={}, status="PENDING",
    ))
    got = await store.get_node_run("d1", 1)
    assert got is not None
    assert got.run_id == "r1"
    assert await store.get_node_run("d1", 99) is None


@pytest.mark.asyncio
async def test_update_node_run_overwrites(store: JobStore) -> None:
    parent = await _seed_parent_completed(store)
    await store.insert_draft_node(_draft("d1", parent.node_id, parent.root_id))
    run = NodeRun(
        run_id="r1", node_id="d1", version=1,
        params={"x": 1}, status="PENDING",
    )
    await store.insert_node_run(run)
    run.status = "COMPLETED"
    run.output_files = ["/out/a.txt"]
    await store.update_node_run(run)

    got = await store.get_node_run("d1", 1)
    assert got is not None
    assert got.status == "COMPLETED"
    assert got.output_files == ["/out/a.txt"]
