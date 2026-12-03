"""PATCH /nodes/{id}/position — DAG-editor position persistence.

Spec: docs/design/dag-upgrade.md §2.5
"""
from __future__ import annotations


import pytest

from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.runtime.models import NodeFact


def _seed_node(store, node_id: str = "n1") -> None:
    async def _go():
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(node_id, f"/data/{node_id}.raw", thread_id="t1")
        await store.insert_node(NodeFact(
            node_id=node_id, root_id=node_id, parent_node_id=None,
            job_group_id=None, tool=None, status="DATASET", params={},
        ))
    portal_run(_go)


def test_set_position(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-1")
    r = api_client.patch("/nodes/n-pos-1/position", json={"x": 120.5, "y": 200.0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["position_x"] == 120.5
    assert body["position_y"] == 200.0


def test_clear_position_with_null(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-2")
    # First set...
    api_client.patch("/nodes/n-pos-2/position", json={"x": 10, "y": 20})
    # ...then clear.
    r = api_client.patch("/nodes/n-pos-2/position", json={"x": None, "y": None})
    assert r.status_code == 200
    body = r.json()
    assert body["position_x"] is None
    assert body["position_y"] is None


def test_position_round_trips_through_trees_api(api_client) -> None:
    """Set via PATCH, read back via GET /trees — confirm the field is plumbed
    all the way out to the frontend's contract."""
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-3")
    api_client.patch("/nodes/n-pos-3/position", json={"x": 42.0, "y": 84.0})
    r = api_client.get("/trees?root_ids=n-pos-3")
    assert r.status_code == 200
    nodes = [
        n
        for t in r.json()["trees"]
        for n in t["nodes"]
        if n["node_id"] == "n-pos-3"
    ]
    assert len(nodes) == 1
    assert nodes[0]["position_x"] == 42.0
    assert nodes[0]["position_y"] == 84.0


def test_partial_position_rejected(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-4")
    r = api_client.patch("/nodes/n-pos-4/position", json={"x": 10, "y": None})
    assert r.status_code == 400


def test_non_numeric_position_rejected(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-5")
    r = api_client.patch(
        "/nodes/n-pos-5/position", json={"x": "left", "y": "top"},
    )
    assert r.status_code == 400


def test_missing_fields_rejected(api_client) -> None:
    from topdown_agent.api import deps as _deps
    _seed_node(_deps.get_job_store(), "n-pos-6")
    r = api_client.patch("/nodes/n-pos-6/position", json={})
    assert r.status_code == 400


def test_404_on_unknown_node(api_client) -> None:
    r = api_client.patch("/nodes/ghost-node/position", json={"x": 1, "y": 1})
    assert r.status_code == 404
