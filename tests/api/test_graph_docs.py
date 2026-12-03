"""GET / PUT /graph-docs — v3 graph document endpoints (track A5, Task 4)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import record_tab_run

V2 = {
    "schema_version": 2,
    "active_tab_id": "tab-1",
    "tabs": [{
        "tab_id": "tab-1", "title": "Untitled-1", "origin": "user",
        "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "positions": {"a": {"x": 10, "y": 20}}, "runs": [], "selection": [],
    }],
    "source": "user",
}


def test_get_missing_returns_null(api_client: TestClient) -> None:
    r = api_client.get("/graph-docs?thread_id=t-none")
    assert r.status_code == 200
    assert r.json() == {"doc": None, "version": 0}


def test_v2_snapshot_write_shows_up_in_the_graph_doc(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-gd", "panel": "bottom-up", "snapshot": V2,
    })
    assert r.status_code == 200, r.text
    doc = api_client.get("/graph-docs?thread_id=t-gd").json()["doc"]
    assert doc["schema_version"] == 3
    [tab] = doc["tabs"]
    assert tab["tab_id"] == "tab-1"
    assert tab["panel"] == "bottom-up"


def test_put_invalid_doc_is_400(api_client: TestClient) -> None:
    bad = {"schema_version": 3, "tabs": [{"tab_id": "t", "panel": "middle"}]}
    r = api_client.put("/graph-docs", json={"thread_id": "t-bad", "doc": bad, "base_version": 0})
    assert r.status_code == 400
    assert "panel" in r.json()["detail"]
    assert api_client.get("/graph-docs?thread_id=t-bad").json() == {
        "doc": None, "version": 0,
    }


def test_put_valid_doc_is_readable_as_a_panel_snapshot(api_client: TestClient) -> None:
    doc = {
        "schema_version": 3,
        "active_tab_id": None,
        "panel_active": {"top-down": None, "bottom-up": "tab-9"},
        "tabs": [{**V2["tabs"][0], "tab_id": "tab-9", "panel": "bottom-up", "source": "agent"}],
        "updated_at": "2026-09-11T00:00:00Z",
    }
    r = api_client.put("/graph-docs", json={"thread_id": "t-put", "doc": doc, "base_version": 0})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["updated_at"]

    snap = api_client.get(
        "/dag-snapshots?thread_id=t-put&panel=bottom-up&schema=v2",
    ).json()["snapshot"]
    assert snap["schema_version"] == 2
    assert snap["active_tab_id"] == "tab-9"
    assert snap["source"] == "agent"
    assert snap["updated_at"] == body["updated_at"]
    assert snap["tabs"][0]["positions"]["a"] == {"x": 10, "y": 20}
    assert "panel" not in snap["tabs"][0]
    # top-down has no tab in the doc → no snapshot for it
    assert api_client.get(
        "/dag-snapshots?thread_id=t-put&panel=top-down",
    ).json() == {"snapshot": None}


# ── optimistic concurrency (migration 015, design §6.3/§6.6) ────────────────


def _doc(*tab_ids: str) -> dict:
    return {
        "schema_version": 3,
        "active_tab_id": tab_ids[0] if tab_ids else None,
        "panel_active": {"top-down": None, "bottom-up": tab_ids[0] if tab_ids else None},
        "tabs": [
            {**V2["tabs"][0], "tab_id": t, "panel": "bottom-up"} for t in tab_ids
        ],
    }


def test_get_returns_version(api_client: TestClient) -> None:
    r = api_client.get("/graph-docs?thread_id=t-ver")
    assert r.json() == {"doc": None, "version": 0}
    assert r.headers["etag"] == '"0"'

    api_client.put("/graph-docs", json={"thread_id": "t-ver", "doc": _doc("tab-1"), "base_version": 0})
    r = api_client.get("/graph-docs?thread_id=t-ver")
    assert r.json()["version"] == 1
    assert r.headers["etag"] == '"1"'


def test_put_with_current_base_version_bumps_version(api_client: TestClient) -> None:
    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-ok", "doc": _doc("tab-1"), "base_version": 0},
    )
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 1

    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-ok", "doc": _doc("tab-1", "tab-2"), "base_version": 1},
    )
    assert r.status_code == 200, r.text
    assert r.json()["version"] == 2
    assert api_client.get("/graph-docs?thread_id=t-ok").json()["version"] == 2


def test_put_with_stale_base_version_is_409(api_client: TestClient) -> None:
    api_client.put("/graph-docs", json={"thread_id": "t-409", "doc": _doc("agent-tab"), "base_version": 0})
    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-409", "doc": _doc("mine"), "base_version": 0},
    )
    assert r.status_code == 409
    body = r.json()
    assert body["ok"] is False and body["error"] == "conflict"
    assert body["version"] == 1
    # The server's current document comes back with the 409 — that is what
    # saves the client a second GET (design §6.3).
    assert [t["tab_id"] for t in body["doc"]["tabs"]] == ["agent-tab"]
    # …and nothing was written.
    stored = api_client.get("/graph-docs?thread_id=t-409").json()
    assert stored["version"] == 1
    assert [t["tab_id"] for t in stored["doc"]["tabs"]] == ["agent-tab"]


def test_put_without_base_version_returns_428(api_client: TestClient) -> None:
    """Unversioned PUT /graph-docs is refused with 428 and points callers to PATCH /graph-docs."""
    from topdown_agent.runtime import graph_doc

    graph_doc.LEGACY_WRITES.clear()
    r = api_client.put("/graph-docs", json={"thread_id": "t-lww", "doc": _doc("first")})
    assert r.status_code == 428, r.text
    assert "PATCH /graph-docs" in r.json()["detail"]
    assert graph_doc.LEGACY_WRITES["put_unversioned"] == 0
    assert api_client.get("/graph-docs?thread_id=t-lww").json() == {"doc": None, "version": 0}


def test_if_match_header_is_accepted_and_must_agree(api_client: TestClient) -> None:
    api_client.put("/graph-docs", json={"thread_id": "t-etag", "doc": _doc("tab-1"), "base_version": 0})
    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-etag", "doc": _doc("tab-2")},
        headers={"If-Match": '"0"'},
    )
    assert r.status_code == 409

    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-etag", "doc": _doc("tab-2")},
        headers={"If-Match": '"1"'},
    )
    assert r.status_code == 200 and r.json()["version"] == 2

    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-etag", "doc": _doc("tab-3"), "base_version": 2},
        headers={"If-Match": '"1"'},
    )
    assert r.status_code == 400
    assert "disagree" in r.json()["detail"]


def test_conflict_does_not_delete_dag_tab_runs(api_client: TestClient) -> None:
    """A 409 rolls the whole transaction back — including the tab cleanup a
    whole-document write does for the tabs it omits."""
    from topdown_agent.api.deps import get_job_store

    async def _seed_run() -> None:
        await record_tab_run(get_job_store(), 
            run_id="r-1", thread_id="t-runs", panel="bottom-up", tab_id="tab-1",
            job_group_id="jg-1", dag_snapshot={"steps": []},
            submitted_at="2026-09-15T10:00:00Z",
        )

    # On the TestClient's own loop, so the JobStore's lock binds to the loop
    # the API calls below run on.
    api_client.portal.call(_seed_run)
    api_client.put("/graph-docs", json={"thread_id": "t-runs", "doc": _doc("tab-1"), "base_version": 0})

    r = api_client.put(
        "/graph-docs",
        json={"thread_id": "t-runs", "doc": _doc("tab-2"), "base_version": 0},
    )
    assert r.status_code == 409
    runs = api_client.get(
        "/dag-tab-runs?thread_id=t-runs&tab_id=tab-1&panel=bottom-up",
    ).json()["runs"]
    assert [x["run_id"] for x in runs] == ["r-1"]
