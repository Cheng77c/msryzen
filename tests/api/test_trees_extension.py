"""/trees response exposes parent_version, available_versions, run_count, latest_run."""
from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult


def _seed_parent_completed(api_client: TestClient, node_id: str = "p1") -> NodeFact:
    store = get_job_store()

    async def _go() -> NodeFact:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(
            node_id, f"/data/{node_id}.raw", thread_id="t1",
        )
        parent = NodeFact(
            node_id=node_id, root_id=node_id, parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(parent)
        await store.update_node_running(node_id, f"run-{node_id}")
        await store.finalize_node(
            node_id,
            ToolResult(
                tool="msconvert", run_id=f"run-{node_id}", status="completed",
                output_dir=f"/out/{node_id}",
                output_files=(),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
        got = await store.get_node(node_id)
        assert got is not None
        return got

    return api_client.portal.call(_go)


def test_trees_response_has_new_fields(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "t-ext")

    # Create a draft child so there's a node with run_count=0.
    api_client.post("/drafts", json={
        "parent_node_id": "t-ext", "tool": "topfd",
        "params": {"max_charge": 30},
    })

    r = api_client.get("/trees?thread_id=t1")
    assert r.status_code == 200
    trees = r.json()["trees"]
    assert trees
    nodes = trees[0]["nodes"]
    for n in nodes:
        # The legacy `stale` field is gone; versioned children replace it.
        assert "stale" not in n
        assert "run_count" in n
        assert "latest_run" in n
        # Versioned-children fields surface uniformly.
        assert "parent_version" in n and isinstance(n["parent_version"], int)
        assert (
            "available_versions" in n
            and isinstance(n["available_versions"], list)
        )
        # DATASET / DRAFT nodes without executed runs: run_count == 0
        # (parent msconvert here has no NodeRun rows either; only a run
        # creates them).
        if n["status"] == "DRAFT":
            assert n["run_count"] == 0
            assert n["latest_run"] is None
            # Draft hasn't run yet → only the implicit version 1 exists.
            assert n["available_versions"] == [1]


def test_trees_run_count_after_single_run(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "t-rc")

    r = api_client.post("/drafts", json={
        "parent_node_id": "t-rc", "tool": "topfd",
        "params": {"max_charge": 30},
    })
    draft_id = r.json()["node_id"]
    api_client.post(f"/drafts/{draft_id}/run", json={})

    # Wait for completion before asserting run_count shows the run.
    store = get_job_store()

    async def _wait() -> None:
        for _ in range(500):
            node = await store.get_node(draft_id)
            if node is not None and node.status in (
                "COMPLETED", "FAILED", "CANCELLED",
            ):
                return
            await asyncio.sleep(0.01)

    api_client.portal.call(_wait)

    r = api_client.get("/trees?thread_id=t1")
    nodes = r.json()["trees"][0]["nodes"]
    target = next(n for n in nodes if n["node_id"] == draft_id)
    assert target["run_count"] == 1
    assert target["latest_run"] is not None
    assert target["latest_run"]["version"] == 1
