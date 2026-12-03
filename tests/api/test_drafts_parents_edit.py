"""PATCH /drafts/{id}/parents — multi-parent edit endpoint."""
from __future__ import annotations


from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult


def _seed_two_completed(store, root: str = "rmp") -> None:
    async def _go():
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(root, f"/data/{root}.raw", thread_id="t1")
        for nid in ("pa", "pb"):
            node = NodeFact(
                node_id=nid, root_id=root, parent_node_id=None,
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
    portal_run(_go)


def test_add_parent_via_api(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_two_completed(_deps.get_job_store())
    # Create draft anchored to pa.
    r = api_client.post(
        "/drafts",
        json={"parent_node_id": "pa", "tool": "topfd"},
    )
    assert r.status_code == 201
    nid = r.json()["node_id"]
    # Add pb.
    r2 = api_client.patch(
        f"/drafts/{nid}/parents", json={"add": ["pb"]},
    )
    assert r2.status_code == 200
    body = r2.json()
    assert set(body["parent_node_ids"]) == {"pa", "pb"}


def test_remove_parent_via_api(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_two_completed(_deps.get_job_store(), root="rmp2")
    # Create draft with both parents.
    r = api_client.post(
        "/drafts",
        json={"parent_node_ids": ["pa", "pb"], "tool": "topfd"},
    )
    nid = r.json()["node_id"]
    r2 = api_client.patch(
        f"/drafts/{nid}/parents", json={"remove": ["pa"]},
    )
    assert r2.status_code == 200
    assert r2.json()["parent_node_ids"] == ["pb"]


def test_400_on_bad_add_type(api_client) -> None:
    r = api_client.patch(
        "/drafts/whatever/parents", json={"add": "not-a-list"},
    )
    assert r.status_code == 400


def test_400_on_bad_remove_type(api_client) -> None:
    r = api_client.patch(
        "/drafts/whatever/parents", json={"remove": [123]},
    )
    assert r.status_code == 400


def test_lineage_error_surfaces(api_client) -> None:
    """Cross-lineage add returns a 4xx with the NodeLineageError message."""
    from topdown_agent.api import deps as _deps
    store = _deps.get_job_store()
    _seed_two_completed(store, root="rmp3")
    async def _seed_other():
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("rmp3-other", "/data/o.raw", thread_id="t1")
        other = NodeFact(
            node_id="px", root_id="rmp3-other", parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(other)
        await store.update_node_running("px", "rpx")
        await store.finalize_node(
            "px",
            ToolResult(
                tool="msconvert", run_id="rpx", status="completed",
                output_dir="/out/px", output_files=(),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
    portal_run(_seed_other)
    r = api_client.post(
        "/drafts", json={"parent_node_id": "pa", "tool": "topfd"},
    )
    nid = r.json()["node_id"]
    r2 = api_client.patch(
        f"/drafts/{nid}/parents", json={"add": ["px"]},
    )
    # The lineage error response helper maps to 4xx (typically 409 or 400).
    assert r2.status_code >= 400 and r2.status_code < 500
