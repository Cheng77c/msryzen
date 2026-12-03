"""DraftManager.edit_draft_parents — add/remove parents on a DRAFT.

Spec: docs/design/dag-upgrade.md §2.5
"""
from __future__ import annotations

import pytest
import pytest_asyncio

from pathlib import Path

from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact, NodeLineageError, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


class _StubService:
    def list_tools(self) -> list[str]:
        return ["msconvert", "topfd", "toppic"]


@pytest_asyncio.fixture
async def env(tmp_path: Path):
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    jm = JobManager(
        service=_StubService(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )
    dm = DraftManager(store=store, job_manager=jm)
    yield store, dm
    await store.close()


async def _seed_completed(store: JobStore, node_id: str, root_id: str | None = None) -> NodeFact:
    root = root_id or node_id
    if root == node_id:
        await store.ensure_lineage_root(root, f"/data/{node_id}.raw", thread_id=TH)
    parent = NodeFact(
        node_id=node_id, root_id=root, parent_node_id=None,
        job_group_id=None, tool="msconvert", params={}, status="PENDING",
    )
    await store.insert_node(parent)
    await store.update_node_running(node_id, f"r-{node_id}")
    await store.finalize_node(
        node_id,
        ToolResult(
            tool="msconvert", run_id=f"r-{node_id}", status="completed",
            output_dir=f"/out/{node_id}", output_files=(),
            params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ),
    )
    got = await store.get_node(node_id)
    assert got is not None
    return got


async def test_add_parent_to_draft(env) -> None:
    store, dm = env
    # Two completed siblings in one lineage.
    await store.ensure_lineage_root("root", "/data/x.raw", thread_id=TH)
    for nid in ("pa", "pb"):
        node = NodeFact(
            node_id=nid, root_id="root", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(node)
        await store.update_node_running(nid, f"r-{nid}")
        await store.finalize_node(
            nid,
            ToolResult(
                tool="msconvert", run_id=f"r-{nid}", status="completed",
                output_dir=f"/out/{nid}", output_files=(),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
    draft = await dm.create_draft(
        parent_node_id="pa", tool="topfd", input_specs=[], params={},
    )
    # Add pb as second parent.
    updated = await dm.edit_draft_parents(draft.node_id, add=["pb"])
    assert set(updated.parent_node_ids) == {"pa", "pb"}


async def test_remove_parent_from_draft(env) -> None:
    store, dm = env
    await store.ensure_lineage_root("root", "/data/x.raw", thread_id=TH)
    for nid in ("pa", "pb"):
        node = NodeFact(
            node_id=nid, root_id="root", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(node)
        await store.update_node_running(nid, f"r-{nid}")
        await store.finalize_node(
            nid,
            ToolResult(
                tool="msconvert", run_id=f"r-{nid}", status="completed",
                output_dir=f"/out/{nid}", output_files=(),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
    draft = await dm.create_draft(
        parent_node_id="", tool="topfd", input_specs=[], params={},
        parent_node_ids=["pa", "pb"],
    )
    updated = await dm.edit_draft_parents(draft.node_id, remove=["pb"])
    assert updated.parent_node_ids == ["pa"]


async def test_cannot_remove_all_parents(env) -> None:
    store, dm = env
    p = await _seed_completed(store, "pa")
    draft = await dm.create_draft(
        parent_node_id=p.node_id, tool="topfd", input_specs=[], params={},
    )
    with pytest.raises(NodeLineageError, match="at least one parent"):
        await dm.edit_draft_parents(draft.node_id, remove=[p.node_id])


async def test_rejects_non_draft(env) -> None:
    store, dm = env
    completed = await _seed_completed(store, "pa")
    with pytest.raises(NodeLineageError, match="DRAFT"):
        await dm.edit_draft_parents(completed.node_id, add=["other"])


async def test_rejects_cross_lineage_add(env) -> None:
    store, dm = env
    p_main = await _seed_completed(store, "pa")
    # Manually seed a node in a different lineage root.
    await store.ensure_lineage_root("other-root", "/data/o.raw", thread_id=TH)
    other = NodeFact(
        node_id="pz", root_id="other-root", parent_node_id=None,
        job_group_id=None, tool="msconvert", params={}, status="PENDING",
    )
    await store.insert_node(other)
    await store.update_node_running("pz", "r-pz")
    await store.finalize_node(
        "pz",
        ToolResult(
            tool="msconvert", run_id="r-pz", status="completed",
            output_dir="/out/pz", output_files=(),
            params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ),
    )
    draft = await dm.create_draft(
        parent_node_id=p_main.node_id, tool="topfd",
        input_specs=[], params={},
    )
    with pytest.raises(NodeLineageError, match="root_id"):
        await dm.edit_draft_parents(draft.node_id, add=["pz"])


async def test_rejects_duplicate_add(env) -> None:
    store, dm = env
    p = await _seed_completed(store, "pa")
    draft = await dm.create_draft(
        parent_node_id=p.node_id, tool="topfd", input_specs=[], params={},
    )
    with pytest.raises(NodeLineageError, match="already a parent"):
        await dm.edit_draft_parents(draft.node_id, add=[p.node_id])


async def test_noop_when_empty_args(env) -> None:
    store, dm = env
    p = await _seed_completed(store, "pa")
    draft = await dm.create_draft(
        parent_node_id=p.node_id, tool="topfd", input_specs=[], params={},
    )
    result = await dm.edit_draft_parents(draft.node_id)
    assert result.parent_node_ids == [p.node_id]


async def test_add_and_remove_in_one_call(env) -> None:
    """Combined add+remove: drop pa, add pb in one transaction."""
    store, dm = env
    await store.ensure_lineage_root("root", "/data/x.raw", thread_id=TH)
    for nid in ("pa", "pb"):
        node = NodeFact(
            node_id=nid, root_id="root", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(node)
        await store.update_node_running(nid, f"r-{nid}")
        await store.finalize_node(
            nid,
            ToolResult(
                tool="msconvert", run_id=f"r-{nid}", status="completed",
                output_dir=f"/out/{nid}", output_files=(),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
    draft = await dm.create_draft(
        parent_node_id="pa", tool="topfd", input_specs=[], params={},
    )
    updated = await dm.edit_draft_parents(
        draft.node_id, add=["pb"], remove=["pa"],
    )
    assert updated.parent_node_ids == ["pb"]
