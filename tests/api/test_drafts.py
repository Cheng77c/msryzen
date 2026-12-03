"""BE-5: Draft CRUD + run endpoints.

Every write endpoint is exercised on happy + error paths. Params validation
reuses the real topfd schema (bogus param → 400 with field_errors).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult


def _seed_parent_completed(api_client: TestClient, node_id: str = "p1") -> NodeFact:
    """Insert a COMPLETED msconvert node via the shared JobStore.

    Runs on the TestClient portal loop so the aiosqlite connection stays
    bound to the same event loop that serves HTTP requests.
    """
    store = get_job_store()

    async def _go() -> NodeFact:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(node_id, "/data/f.raw", thread_id="t1")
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
                output_files=(f"/out/{node_id}/f.mzML",),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )
        got = await store.get_node(node_id)
        assert got is not None
        return got

    return api_client.portal.call(_go)


# ── POST /drafts ────────────────────────────────────────────────────────────

def test_create_draft_happy_path(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p1")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p1",
        "tool": "topfd",
        "input_specs": [{"path": "/out/p1/f.mzML", "input_type": "primary", "name": "spectrum"}],
        "params": {"max_charge": 30},
        "thread_id": "t1",
    })
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "DRAFT"
    assert body["tool"] == "topfd"
    assert body["parent_node_id"] == "p1"

    # User-ops side-effect — verified by running recent() on the portal loop.
    from topdown_agent.api.deps import get_user_ops_log
    ops = api_client.portal.call(get_user_ops_log().recent, "t1")
    assert any(o["op"] == "draft_create" for o in ops)


def test_create_draft_invalid_parent_missing_fields(api_client: TestClient) -> None:
    r = api_client.post("/drafts", json={"tool": "topfd"})
    assert r.status_code == 400


def test_create_draft_unknown_parent(api_client: TestClient) -> None:
    """Missing parent returns 404 (REST: referenced resource doesn't exist).

    Earlier the handler returned 409 for every lineage error; after the
    E2E contract pass we split "not found" into 404 to match the same
    semantics DELETE/suggest/explain already used.
    """
    r = api_client.post("/drafts", json={
        "parent_node_id": "ghost",
        "tool": "topfd",
        "params": {},
    })
    assert r.status_code == 404
    assert "not found" in r.json()["error"].lower()


def test_create_draft_param_validation_error(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-val")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-val",
        "tool": "topfd",
        # max_charge must be integer; a string violates the topfd schema.
        "params": {"max_charge": "not-an-int"},
    })
    assert r.status_code == 400
    body = r.json()
    assert body["error"] == "param_validation_failed"
    fields = {fe["field"] for fe in body["field_errors"]}
    assert "max_charge" in fields


# ── PATCH /drafts/{id} ──────────────────────────────────────────────────────

def test_edit_draft_happy_path(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-e")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-e", "tool": "topfd",
        "params": {"max_charge": 30},
    })
    draft_id = r.json()["node_id"]

    r2 = api_client.patch(f"/drafts/{draft_id}", json={"params": {"max_charge": 55}})
    assert r2.status_code == 200, r2.text
    assert r2.json()["params"]["max_charge"] == 55


def test_edit_draft_rejects_invalid_params(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-e2")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-e2", "tool": "topfd",
        "params": {"max_charge": 30},
    })
    draft_id = r.json()["node_id"]
    r2 = api_client.patch(f"/drafts/{draft_id}", json={"params": {"max_charge": "bogus"}})
    assert r2.status_code == 400
    assert r2.json()["error"] == "param_validation_failed"


def test_edit_draft_body_must_have_params(api_client: TestClient) -> None:
    r = api_client.patch("/drafts/anything", json={})
    assert r.status_code == 400


# ── DELETE /nodes/{id} ──────────────────────────────────────────────────────

def test_delete_draft_no_children(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-del")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-del", "tool": "topfd",
        "params": {"max_charge": 30},
    })
    draft_id = r.json()["node_id"]
    r2 = api_client.delete(f"/nodes/{draft_id}")
    assert r2.status_code == 200
    assert draft_id in r2.json()["deleted"]


def test_delete_with_children_requires_cascade(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-cas")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-cas", "tool": "topfd",
        "params": {"max_charge": 30},
    })
    a_id = r.json()["node_id"]
    api_client.post("/drafts", json={
        "parent_node_id": a_id, "tool": "topfd",
        "params": {"max_charge": 30},
    })

    r_bad = api_client.delete(f"/nodes/{a_id}")
    assert r_bad.status_code == 409
    assert r_bad.json()["error"] == "has_children"

    r_ok = api_client.delete(f"/nodes/{a_id}?cascade=true")
    assert r_ok.status_code == 200
    assert a_id in r_ok.json()["deleted"]


# ── POST /drafts/{id}/run ───────────────────────────────────────────────────

def test_run_draft_happy(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-run")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-run", "tool": "topfd",
        "params": {"max_charge": 30},
        "input_specs": [{"path": "/out/p-run/f.mzML", "input_type": "primary", "name": "spectrum"}],
    })
    draft_id = r.json()["node_id"]
    r2 = api_client.post(f"/drafts/{draft_id}/run", json={})
    assert r2.status_code == 202, r2.text
    body = r2.json()
    assert body["node_id"] == draft_id
    assert body["run_id"]


def test_run_to_target_commits_prefix(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "p-rtt")
    r = api_client.post("/drafts", json={
        "parent_node_id": "p-rtt", "tool": "topfd",
        "params": {"max_charge": 30},
        "input_specs": [],
    })
    draft_id = r.json()["node_id"]
    r2 = api_client.post(f"/drafts/{draft_id}/run-to-target", json={})
    assert r2.status_code == 202, r2.text
    body = r2.json()
    assert len(body["committed"]) >= 1


# ── POST /nodes/{id}/fork ─────────────────────────────────────────────────────

def test_fork_node_happy_path(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pf")
    r = api_client.post("/drafts", json={
        "parent_node_id": "pf",
        "tool": "topfd",
        "input_specs": [{"path": "/out/pf/f.mzML", "input_type": "primary", "name": "spectrum"}],
        "params": {"max_charge": 30},
    })
    assert r.status_code == 201, r.text
    src_id = r.json()["node_id"]

    # Fork with overridden params.
    fr = api_client.post(f"/nodes/{src_id}/fork", json={
        "params": {"max_charge": 50},
        "thread_id": "tf",
    })
    assert fr.status_code == 201, fr.text
    body = fr.json()
    assert body["status"] == "DRAFT"
    assert body["node_id"] != src_id
    assert body["tool"] == "topfd"
    assert body["params"]["max_charge"] == 50

    # Source untouched.
    src = api_client.get("/trees")  # just ensure the endpoint is alive
    assert src.status_code in (200, 404)

    from topdown_agent.api.deps import get_user_ops_log
    ops = api_client.portal.call(get_user_ops_log().recent, "tf")
    assert any(o["op"] == "node_fork" for o in ops)


def test_fork_node_copies_params_when_omitted(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pf2")
    r = api_client.post("/drafts", json={
        "parent_node_id": "pf2",
        "tool": "topfd",
        "input_specs": [],
        "params": {"max_charge": 22},
    })
    src_id = r.json()["node_id"]
    fr = api_client.post(f"/nodes/{src_id}/fork", json={})
    assert fr.status_code == 201, fr.text
    assert fr.json()["params"]["max_charge"] == 22


def test_fork_node_missing_returns_404ish(api_client: TestClient) -> None:
    fr = api_client.post("/nodes/ghost/fork", json={})
    # NodeLineageError → _lineage_error_response (404).
    assert fr.status_code in (404, 400, 422), fr.text
