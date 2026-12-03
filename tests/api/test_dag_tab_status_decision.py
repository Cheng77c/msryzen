"""P3-A4: ``/dag-tab-status`` says a run waits for a decision (summary only), and a shard that
was run again shows the newer node, not the failed one it replaced (design 5.5)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact


def test_the_run_layer_carries_the_decision_summary_and_a_retried_shard_shows_its_newer_node(
    api_client: TestClient,
) -> None:
    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-d")
        await store.ensure_lineage_root("r-d", "/data/d.raw", thread_id="t-d")
        for nid, status, at in (("n-bad", "FAILED", "2026-10-05T00:00:01+00:00"),
                                ("n-good", "COMPLETED", "2026-10-05T00:00:09+00:00")):
            await store.insert_node(NodeFact(
                node_id=nid, root_id="r-d", parent_node_id=None, job_group_id="g-d", tool="msconvert",
                status=status, submitted_at=at, output_files=[], inputs=[],
                metadata={"tab_id": "tab-d", "workflow_step_id": "convert[B]"}))
        await store.create_run(run_id="run-d", thread_id="t-d", panel="bottom-up", tab_id="tab-d",
                               job_group_id="g-d", plan={})
        await store.transition_run(run_id="run-d", to="RUNNING")
        await store.enter_decision("run-d", {"failed": [{"step_id": "convert", "sample_key": "B"}],
                                             "skipped_steps": [], "options": ["retry_failed"]})

    api_client.portal.call(_seed)
    body = api_client.get("/dag-tab-status", params={
        "thread_id": "t-d", "tab_id": "tab-d", "panel": "bottom-up", "job_group_id": "g-d"}).json()
    assert {k: body["run"][k] for k in ("job_group_id", "state", "decision")} == {"job_group_id": "g-d", "state": "NEEDS_DECISION",
                           "decision": {"pass": 1, "failed_count": 1}}
    assert body["steps"]["convert[B]"]["node_id"] == "n-good"
    live = api_client.get("/dag-tab-status", params={
        "thread_id": "t-d", "tab_id": "tab-d", "panel": "bottom-up"}).json()
    assert live["run"]["decision"] == {"pass": 1, "failed_count": 1}
