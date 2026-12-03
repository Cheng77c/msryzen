"""API tests for /dag-snapshots (dual-panel canvas drafts).

Covers GET / POST / DELETE through the FastAPI TestClient (api_client
fixture wires a fresh JobStore + fake JobManager per test).
"""
from __future__ import annotations

from fastapi.testclient import TestClient


def _post(client: TestClient, **body):
    return client.post("/dag-snapshots", json=body)


class TestSnapshotEndpoints:
    def test_get_missing_returns_null(self, api_client: TestClient) -> None:
        r = api_client.get("/dag-snapshots?thread_id=t-1&panel=top-down")
        assert r.status_code == 200
        assert r.json() == {"snapshot": None}

    def test_upsert_then_get(self, api_client: TestClient) -> None:
        r = _post(
            api_client,
            thread_id="t-1",
            panel="bottom-up",
            steps=[{"step_id": "a", "tool": "msfragger-closed"}],
            edges=[],
            selection=["a"],
            source="user",
        )
        assert r.status_code == 200
        assert r.json()["ok"] is True
        assert "updated_at" in r.json()

        r2 = api_client.get("/dag-snapshots?thread_id=t-1&panel=bottom-up")
        snap = r2.json()["snapshot"]
        assert snap is not None
        assert snap["panel"] == "bottom-up"
        assert snap["source"] == "user"
        assert snap["steps"][0]["tool"] == "msfragger-closed"
        assert snap["selection"] == ["a"]

    def test_upsert_overwrites(self, api_client: TestClient) -> None:
        _post(api_client, thread_id="t-1", panel="top-down",
              steps=[{"step_id": "a", "tool": "msconvert"}],
              edges=[], selection=[], source="user")
        _post(api_client, thread_id="t-1", panel="top-down",
              steps=[{"step_id": "a", "tool": "msconvert"},
                     {"step_id": "b", "tool": "topfd"}],
              edges=[{"from": "a", "to": "b"}], selection=[], source="agent")
        r = api_client.get("/dag-snapshots?thread_id=t-1&panel=top-down")
        snap = r.json()["snapshot"]
        assert len(snap["steps"]) == 2
        assert snap["source"] == "agent"

    def test_delete(self, api_client: TestClient) -> None:
        _post(api_client, thread_id="t-1", panel="top-down",
              steps=[], edges=[], selection=[], source="user")
        r = api_client.delete("/dag-snapshots?thread_id=t-1&panel=top-down")
        assert r.status_code == 200
        assert r.json()["deleted"] is True
        # second delete = no-op
        r2 = api_client.delete("/dag-snapshots?thread_id=t-1&panel=top-down")
        assert r2.json()["deleted"] is False

    def test_invalid_panel_rejected_on_get(self, api_client: TestClient) -> None:
        r = api_client.get("/dag-snapshots?thread_id=t-1&panel=middle")
        assert r.status_code == 400

    def test_invalid_panel_rejected_on_post(self, api_client: TestClient) -> None:
        r = _post(api_client, thread_id="t-1", panel="middle",
                  steps=[], edges=[], selection=[], source="user")
        assert r.status_code == 400

    def test_invalid_source_rejected(self, api_client: TestClient) -> None:
        r = _post(api_client, thread_id="t-1", panel="top-down",
                  steps=[], edges=[], selection=[], source="hacker")
        assert r.status_code == 400

    def test_get_v2_returns_normalised_shape(
        self, api_client: TestClient,
    ) -> None:
        """Writing v1 then reading with ?schema=v2 returns wrapped tabs[]."""
        _post(api_client, thread_id="t-2", panel="bottom-up",
              steps=[{"step_id": "a", "tool": "msconvert"}],
              edges=[], selection=["a"], source="user")
        r = api_client.get(
            "/dag-snapshots?thread_id=t-2&panel=bottom-up&schema=v2",
        )
        snap = r.json()["snapshot"]
        assert snap is not None
        assert snap["schema_version"] == 2
        assert len(snap["tabs"]) == 1
        assert snap["tabs"][0]["steps"][0]["tool"] == "msconvert"
        assert snap["active_tab_id"] == snap["tabs"][0]["tab_id"]

    def test_get_v2_missing_returns_null(self, api_client: TestClient) -> None:
        r = api_client.get(
            "/dag-snapshots?thread_id=t-none&panel=top-down&schema=v2",
        )
        assert r.json() == {"snapshot": None}


# ── #7 /dag/submit (POST /dag/save was removed with templates/user) ─────────


class TestDagSaveRemoved:
    def test_dag_save_is_gone(self, api_client: TestClient) -> None:
        r = api_client.post("/dag/save", json={
            "id": "x", "label": "L", "description": "d",
            "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        })
        assert r.status_code in (404, 405), r.text


class TestDagSubmitEndpoint:
    def test_submit_invalid_dag_returns_400(self, api_client: TestClient) -> None:
        r = api_client.post("/dag/submit", json={
            "thread_id": "t-1",
            "steps": [{"step_id": "a", "tool": "not-a-real-tool"}],
            "edges": [], "raw_paths": ["/data/x.raw"],
        })
        assert r.status_code == 400
        assert r.json()["error_code"] == "INVALID_DAG"

    def test_submit_invalid_panel_returns_400(self, api_client: TestClient) -> None:
        r = api_client.post("/dag/submit", json={
            "thread_id": "t-1",
            "steps": [{"step_id": "a", "tool": "msconvert"}],
            "edges": [], "raw_paths": ["/data/x.raw"],
            "panel": "middle",
        })
        assert r.status_code == 400


class TestDagPreflightEndpoint:
    def test_reports_implicit_database_dependency(
        self, api_client: TestClient,
    ) -> None:
        r = api_client.post("/dag/preflight", json={
            "thread_id": "t-preflight",
            "steps": [
                {"step_id": "database", "tool": "philosopher-database"},
                {"step_id": "search", "tool": "msfragger-closed"},
            ],
            "edges": [],
            # mzML, not .raw: MSFragger reads no Thermo raw, and a graph with no
            # converter in front of it is now refused (P0-7 A12, the run's real input type).
            "raw_paths": ["/data/sample.mzML"],
            "fasta_path": "/data/proteins.fasta",
            # a draft: the files named here do not exist, and judged as a run the preflight
            # now says so (plan_run, P2-M1)
            "submitting": False,
        })
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["valid"] is True
        assert body["execution_plan"]["requires_confirmation"] is True
        assert {
            (item["from"], item["to"], item["wiring"])
            for item in body["execution_plan"]["implicit_dependencies"]
        } == {("database", "search", "database_injection")}

    def test_rejects_semantically_wrong_binding(
        self, api_client: TestClient,
    ) -> None:
        r = api_client.post("/dag/preflight", json={
            "thread_id": "t-preflight-invalid",
            "steps": [{
                "step_id": "convert",
                "tool": "msconvert",
                "inputs": {"spectra": {"from": "workflow.fasta"}},
            }],
            "edges": [],
            "raw_paths": ["/data/sample.raw"],
            "submitting": False,    # a draft: see the test above
        })
        assert r.status_code == 400
        assert r.json()["errors"][0]["code"] == "INCOMPATIBLE_WORKFLOW_SOURCE"
