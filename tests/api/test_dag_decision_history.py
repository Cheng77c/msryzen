"""P3-D2: ``GET /dag/runs/{id}/decision`` names, in the history, which shards failed in each pass
(no messages), so the screen can tell a shard that failed again from one that failed once."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store


def test_the_history_of_an_offer_names_the_failed_shards(api_client: TestClient) -> None:
    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-h")
        await store.create_run(run_id="run-h", thread_id="t-h", panel="bottom-up", tab_id="tab-h",
                               job_group_id="g-h", plan={})
        await store.transition_run(run_id="run-h", to="RUNNING")
        await store.enter_decision("run-h", {
            "failed": [{"step_id": "convert", "sample_key": "B", "error_message": "cannot read"},
                       {"step_id": "convert", "sample_key": "E", "error_message": "cannot read"}],
            "skipped_steps": ["search"], "options": ["retry_failed", "exclude_and_continue"]})

    api_client.portal.call(_seed)
    body = api_client.get("/dag/runs/g-h/decision")
    assert body.status_code == 200, body.text
    offered = [h for h in body.json()["history"] if h["kind"] == "offered"]
    assert offered[0]["detail"]["failed_count"] == 2
    assert offered[0]["detail"]["failed"] == [{"step_id": "convert", "sample_key": "B"},
                                              {"step_id": "convert", "sample_key": "E"}]


def test_the_answer_names_the_manifest_version_the_run_was_made_from(api_client: TestClient) -> None:
    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-s")
        await store.create_run(run_id="run-s", thread_id="t-s", panel="bottom-up", tab_id="tab-s",
                               job_group_id="g-s", plan={"samples": {"manifest_id": "m1", "version": 3,
                                                                    "enabled": ["A"]}})
        await store.create_run(run_id="run-n", thread_id="t-s", panel="bottom-up", tab_id="tab-n",
                               job_group_id="g-n", plan={})

    api_client.portal.call(_seed)
    assert api_client.get("/dag/runs/g-s/decision").json()["samples"] == {"manifest_id": "m1", "version": 3}
    assert api_client.get("/dag/runs/g-n/decision").json()["samples"] is None
