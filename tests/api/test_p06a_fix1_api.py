"""P0-6a fix round 1: DELETE /dag-tab-runs/{run_id} is gone (D10, DEC-043 s1)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import record_tab_run


def test_delete_dag_tab_run_is_gone_and_keeps_the_row(api_client: TestClient) -> None:
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-gone", "panel": "bottom-up",
        "snapshot": {"schema_version": 2, "active_tab_id": "tab-1", "tabs": [
            {"tab_id": "tab-1", "title": "x", "origin": "user", "steps": [], "edges": [],
             "positions": {}, "runs": [], "selection": []}], "source": "user"}})
    assert r.status_code == 200
    from topdown_agent.api.deps import get_job_store
    store = get_job_store()
    async def seed():
        await record_tab_run(store, run_id="run-keep", thread_id="t-gone", panel="bottom-up",
                                       tab_id="tab-1", job_group_id="jg", dag_snapshot={})
    api_client.portal.call(seed)

    resp = api_client.delete("/dag-tab-runs/run-keep")

    assert resp.status_code == 410, resp.text
    assert "session" in resp.text.lower() or "会话" in resp.text
    assert api_client.get("/dag-tab-runs/run-keep").status_code == 200
