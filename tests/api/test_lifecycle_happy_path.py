"""Phase 4 INT-2: full user-story lifecycle against the real API surface.

Covers US-1 from the requirements spec by driving the HTTP handlers that the
frontend would call, using the in-process api_client fixture with a
FakeService so tools complete instantly.

Flow:
    ensure dataset
    → create DRAFT
    → PATCH params
    → DELETE cascade cleans the tree

US-2 (run-to-target) and US-3 (fork) were dropped with the old tree panel:
nothing calls /drafts/{id}/run-to-target or /nodes/{id}/fork any more — the
workbench forks by editing the graph document (workbench/lib/forkStep.ts).
"""
from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store


def _ensure_dataset(c: TestClient, path: str, thread_id: str) -> str:
    c.portal.call(seed_thread, get_job_store(), thread_id)
    r = c.post("/datasets/ensure", json={"path": path, "thread_id": thread_id})
    assert r.status_code == 200, r.text
    return r.json()["node_id"]


def _create_draft(c: TestClient, parent: str, tool: str, params: dict, thread_id: str) -> str:
    r = c.post("/drafts", json={
        "parent_node_id": parent, "tool": tool,
        "params": params, "thread_id": thread_id,
    })
    assert r.status_code in (200, 201), r.text
    return r.json()["node_id"]


# ---------------------------------------------------------------------------
# US-1: create draft, save, visible in tree
# ---------------------------------------------------------------------------

def test_us1_create_draft_then_visible_in_tree(api_client: TestClient) -> None:
    """User creates a topfd draft under a dataset; the tree reflects it."""
    ds = _ensure_dataset(api_client, "/data/us1.raw", "us1")
    draft = _create_draft(
        api_client, ds, "topfd", {"max_charge": 30}, "us1",
    )
    r = api_client.get("/trees?thread_id=us1")
    assert r.status_code == 200
    # Find the draft in any returned tree
    draft_node: dict[str, Any] | None = None
    for tree in r.json().get("trees", []):
        for n in tree.get("nodes", []):
            if n["node_id"] == draft:
                draft_node = n
                break
    assert draft_node is not None, "draft not surfaced in /trees"
    assert draft_node["status"] == "DRAFT"
    assert draft_node["run_count"] == 0
    assert draft_node["latest_run"] is None
    # Versioned-children fields surfaced for every node.
    assert draft_node["parent_version"] == 1  # DATASET parent → always 1
    assert draft_node["available_versions"] == [1]  # no NodeRun yet


# ---------------------------------------------------------------------------
# Tree cleanup: cascade delete removes all descendants
# ---------------------------------------------------------------------------

def test_cascade_delete_cleans_descendants(api_client: TestClient) -> None:
    ds = _ensure_dataset(api_client, "/data/cleanup.raw", "cleanup")
    topfd = _create_draft(api_client, ds, "topfd", {}, "cleanup")
    toppic = _create_draft(api_client, topfd, "toppic", {}, "cleanup")

    r = api_client.delete(f"/nodes/{topfd}?cascade=true")
    assert r.status_code == 200, r.text
    deleted = set(r.json()["deleted"])
    assert topfd in deleted
    assert toppic in deleted

    # Both gone
    r = api_client.get(f"/nodes?node_ids={topfd},{toppic}")
    assert r.status_code == 200
    assert r.json()["nodes"] == []


# ---------------------------------------------------------------------------
# Agent-driven suggestion lifecycle is covered by tests/api/test_suggest.py
# (subagent stubbed). The legacy deterministic "thread-history overlay" path
# this section used to exercise was removed in the param-suggester redesign.
# ---------------------------------------------------------------------------
