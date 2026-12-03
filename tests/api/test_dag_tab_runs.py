"""API tests for /dag-tab-runs endpoints: a tab's run history, read from its runs rows.

Covers list/get/delete via the FastAPI TestClient. The store-level tests live in
tests/runtime/test_store_dag_tab_runs.py.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import record_tab_run
from topdown_agent.api.deps import get_job_store


def _seed(client: TestClient, **kwargs) -> None:
    """Insert a run via the store on the TestClient's own event loop.

    Through the portal, not ``asyncio.get_event_loop().run_until_complete``:
    that borrowed whatever loop happened to be current in the main thread.
    Run alone the file passed; after ``tests/service`` (something there leaves
    no current loop) all four seeding tests failed with ``There is no current
    event loop`` — D127, red in every full regression. The portal is the loop
    the API calls themselves run on, so the store's lock binds to it too.
    """
    from functools import partial
    store = get_job_store()
    client.portal.call(partial(record_tab_run, store, **kwargs))


class TestListTabRuns:
    def test_list_empty(self, api_client: TestClient) -> None:
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up",
        )
        assert r.status_code == 200
        assert r.json() == {"runs": []}

    def test_list_returns_runs(self, api_client: TestClient) -> None:
        _seed(
            api_client,
            run_id="r-1",
            thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id="jg-1", dag_snapshot={"steps": []},
            submitted_at="2026-05-18T10:00:00Z", ended="COMPLETED",
        )
        _seed(
            api_client,
            run_id="r-2",
            thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id="jg-2", dag_snapshot={"steps": []},
            submitted_at="2026-05-18T11:00:00Z", ended="COMPLETED",
        )
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up",
        )
        runs = r.json()["runs"]
        assert [x["run_id"] for x in runs] == ["r-2", "r-1"]

    def test_pagination(self, api_client: TestClient) -> None:
        for i in range(5):
            _seed(
                api_client,
                run_id=f"p-{i}",
                thread_id="t-1", panel="bottom-up", tab_id="tab-1",
                job_group_id=f"jg-{i}", dag_snapshot={},
                submitted_at=f"2026-05-{10+i:02d}T10:00:00Z", ended="COMPLETED",
            )
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up&limit=2&offset=2",
        )
        runs = r.json()["runs"]
        assert [x["run_id"] for x in runs] == ["p-2", "p-1"]

    def test_invalid_panel_rejected(self, api_client: TestClient) -> None:
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=middle",
        )
        assert r.status_code == 400

    def test_invalid_limit_rejected(self, api_client: TestClient) -> None:
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up&limit=0",
        )
        assert r.status_code == 400
        r = api_client.get(
            "/dag-tab-runs?thread_id=t-1&tab_id=tab-1&panel=bottom-up&limit=200",
        )
        assert r.status_code == 400


class TestGetTabRun:
    def test_get_returns_full_row(self, api_client: TestClient) -> None:
        _seed(
            api_client,
            run_id="g-1",
            thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id="jg-1",
            dag_snapshot={"steps": [{"step_id": "a"}], "edges": []},
        )
        r = api_client.get("/dag-tab-runs/g-1")
        assert r.status_code == 200
        run = r.json()["run"]
        assert run["run_id"] == "g-1"
        assert run["dag_snapshot"]["steps"][0]["step_id"] == "a"

    def test_get_missing_404(self, api_client: TestClient) -> None:
        r = api_client.get("/dag-tab-runs/nope")
        assert r.status_code == 404


class TestDeleteTabRun:
    def test_delete_existing(self, api_client: TestClient) -> None:
        _seed(
            api_client,
            run_id="d-1",
            thread_id="t-1", panel="bottom-up", tab_id="tab-1",
            job_group_id="jg", dag_snapshot={},
        )
        # FLIPPED by P0-6a fix 1 (DEC-043 s1, D10): the endpoint is gone (410) and
        # deletes nothing; run records go only with their session.
        r = api_client.delete("/dag-tab-runs/d-1")
        assert r.status_code == 410
        assert api_client.get("/dag-tab-runs/d-1").status_code == 200
