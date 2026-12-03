"""POST /dag-snapshots/v2 — full v2 snapshot writes (Phase B backend support).
Dropping a tab from a write must NOT delete its dag_tab_runs rows (P0-6a).
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

V2_MIN = {
    "schema_version": 2,
    "active_tab_id": "tab-1",
    "tabs": [
        {
            "tab_id": "tab-1",
            "title": "Untitled-1",
            "origin": "user",
            "steps": [{"step_id": "a", "tool": "msconvert"}],
            "edges": [],
            "positions": {"a": {"x": 10, "y": 20}},
            "runs": [],
            "selection": [],
        }
    ],
    "source": "user",
}


def test_v2_post_then_v2_get(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-v2", "panel": "bottom-up", "snapshot": V2_MIN,
    })
    assert r.status_code == 200, r.text

    r2 = api_client.get("/dag-snapshots?thread_id=t-v2&panel=bottom-up&schema=v2")
    snap = r2.json()["snapshot"]
    assert snap["schema_version"] == 2
    assert snap["active_tab_id"] == "tab-1"
    assert snap["tabs"][0]["positions"]["a"] == {"x": 10, "y": 20}


def test_v2_post_rejects_v1_body(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-x", "panel": "bottom-up",
        "snapshot": {"steps": [], "edges": []},  # missing schema_version
    })
    assert r.status_code == 400


def test_v2_post_rejects_empty_tabs(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-x", "panel": "bottom-up",
        "snapshot": {"schema_version": 2, "active_tab_id": "tab-1", "tabs": []},
    })
    assert r.status_code == 400


def test_v2_post_invalid_panel(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-x", "panel": "middle", "snapshot": V2_MIN,
    })
    assert r.status_code == 400


def test_closing_tab_keeps_its_runs(api_client: TestClient) -> None:
    """FLIPPED by P0-6a (DEC-027 §1, D10): this used to assert that POSTing a v2
    snapshot without tab-2 deleted tab-2's dag_tab_runs rows. Closing a tab only
    marks it now; run records go only when the session is deleted."""
    # Seed two tabs.
    snap = {
        **V2_MIN,
        "tabs": [
            V2_MIN["tabs"][0],
            {
                "tab_id": "tab-2",
                "title": "Other",
                "origin": "user",
                "steps": [],
                "edges": [],
                "positions": {},
                "runs": [],
                "selection": [],
            },
        ],
    }
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-cleanup", "panel": "bottom-up", "snapshot": snap,
    })
    assert r.status_code == 200

    workspace = Path(os.environ["STUDIO_WORKSPACE"]) / "t-cleanup"
    workspace.mkdir(parents=True, exist_ok=True)
    raw = workspace / "x.raw"
    raw.write_bytes(b"raw")
    r = api_client.put(
        "/threads/t-cleanup/workspace", json={"path": str(workspace)},
    )
    assert r.status_code == 200, r.text

    # Submit a run on tab-2 via the existing submit endpoint.
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-cleanup",
        "steps": [{"step_id": "a", "tool": "msconvert"}],
        "edges": [], "raw_paths": [str(raw)],
        "tab_id": "tab-2",
    })
    assert r.status_code == 200, r.text

    runs_before = api_client.get(
        "/dag-tab-runs?thread_id=t-cleanup&tab_id=tab-2&panel=bottom-up",
    ).json()["runs"]
    assert len(runs_before) == 1

    # Now POST a snapshot that drops tab-2.
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-cleanup", "panel": "bottom-up",
        "snapshot": V2_MIN,  # only tab-1
    })
    assert r.status_code == 200

    runs_after = api_client.get(
        "/dag-tab-runs?thread_id=t-cleanup&tab_id=tab-2&panel=bottom-up",
    ).json()["runs"]
    assert runs_after == runs_before
