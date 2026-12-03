"""R8 (P0-5): /dag/submit refuses a stale reuse with 400 REUSE_MISMATCH."""
from __future__ import annotations

from tests.agent.test_scope_reuse_compare import EDGES, TAB, TID, canvas, seed
from tests.api.test_dag_submit_tabs import _prepare_thread



def test_r8_submit_returns_400_reuse_mismatch(api_client):
    from topdown_agent.api.deps import get_job_store

    async def _seed():
        await seed(get_job_store(), b_params={"mz_error": 0.02})

    api_client.portal.call(_seed)
    _prepare_thread(api_client, TID)
    r = api_client.post("/dag/submit", json={
        "thread_id": TID, "tab_id": TAB, "steps": canvas(b={"mz_error": 0.01}),
        "edges": EDGES, "target_step_id": "C", "scope": "forward",
    })
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["error_code"] == "REUSE_MISMATCH" and "mz_error" in body["message"]
