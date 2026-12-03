"""PF-3: a step that never got a node (SUBMIT_FAILED, SKIPPED) used to be recorded
only in run.json, so /job-group and /dag-tab-status could not say why it did not
run. The reason now rides on the run's history row."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import record_tab_run, seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact

_WHY = "map_over 'umpire' produced no shardable artifacts"


def _seed(api_client: TestClient, *, group: str, thread: str, submitted: str = "2026-05-22T00:00:01+00:00"):
    async def go() -> None:
        store = get_job_store()
        await seed_thread(store, thread)
        await store.ensure_lineage_root(f"r-{group}", "/data/x.raw", thread_id=thread)
        await store.insert_node(NodeFact(
            node_id=f"n-{group}", root_id=f"r-{group}", parent_node_id=None, job_group_id=group,
            tool="msconvert", status="COMPLETED", submitted_at=submitted, output_files=["/o/a.mzML"],
            inputs=[], metadata={"workflow_step_id": "s1"}))
        await record_tab_run(store, run_id=f"run-{group}", thread_id=thread, panel="bottom-up", tab_id="tab",
            job_group_id=group, dag_snapshot={"steps": [], "edges": []})
        await store.finish_run(
            f"run-{group}", aggregate_status="FAILED",
            step_errors={"s2": {"tool": "rescore", "status": "SUBMIT_FAILED", "error": _WHY},
                         "s3": {"tool": "report", "status": "SKIPPED", "error": "not run: upstream step s2 did not complete"}})
    api_client.portal.call(go)


def test_job_group_names_the_steps_that_never_got_a_node(api_client: TestClient) -> None:
    _seed(api_client, group="jg-pf3", thread="t-pf3")
    body = api_client.get("/job-group", params={"job_group_id": "jg-pf3"}).json()
    assert [n["node_id"] for n in body["nodes"]] == ["n-jg-pf3"]
    by_step = {s["step_id"]: s for s in body["steps_without_node"]}
    assert by_step["s2"]["status"] == "SUBMIT_FAILED" and by_step["s2"]["error_message"] == _WHY
    assert by_step["s3"]["status"] == "SKIPPED"


def test_dag_tab_status_carries_the_reason_for_both_views(api_client: TestClient) -> None:
    _seed(api_client, group="jg-pf3b", thread="t-pf3b")
    for params in ({"job_group_id": "jg-pf3b"}, {}):
        body = api_client.get("/dag-tab-status", params={
            "thread_id": "t-pf3b", "tab_id": "tab", "panel": "bottom-up", **params}).json()
        steps = body["steps"]
        assert steps["s1"]["status"] == "COMPLETED"
        assert steps["s2"]["node_id"] is None
        assert steps["s2"]["status"] == "SUBMIT_FAILED" and steps["s2"]["error_message"] == _WHY, params


def test_a_group_without_such_steps_is_unchanged(api_client: TestClient) -> None:
    async def go() -> None:
        store = get_job_store()
        await seed_thread(store, "t-plain")
        await store.ensure_lineage_root("r-plain", "/data/x.raw", thread_id="t-plain")
        await store.insert_node(NodeFact(
            node_id="n-plain", root_id="r-plain", parent_node_id=None, job_group_id="jg-plain",
            tool="msconvert", status="COMPLETED", inputs=[], metadata={"workflow_step_id": "s1"}))
    api_client.portal.call(go)
    body = api_client.get("/job-group", params={"job_group_id": "jg-plain"}).json()
    assert body["steps_without_node"] == []
