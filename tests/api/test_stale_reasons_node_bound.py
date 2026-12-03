"""P2-M2 DEC-083: a reuse-drift reason is a mark on the reused node; /dag-tab-status reads the
mark of the node it shows, never the run history."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact

R = {"code": "params_changed", "message": "A was made with other values", "param": "mz_error",
     "run_id": "run-x"}


def _seed(client: TestClient, marks: dict[str, list | None], extra_runs: int = 0) -> None:
    async def go() -> None:
        s = get_job_store()
        await seed_thread(s, "t-sr")
        await s.ensure_lineage_root("r-sr", "/data/sr.raw", thread_id="t-sr")
        for nid, step, ts in (("nA1", "A", "00:00:01"), ("nA2", "A", "00:00:09"), ("nB", "B", "00:00:02")):
            meta = {"tab_id": "tab-sr", "workflow_step_id": step}
            if marks.get(nid):
                meta["stale_reasons"] = marks[nid]
            await s.insert_node(NodeFact(
                node_id=nid, root_id="r-sr", parent_node_id=None, job_group_id="g-" + nid,
                tool="msconvert", status="COMPLETED", submitted_at=f"2026-10-04T{ts}+00:00",
                inputs=[], metadata=meta))
        for i in range(extra_runs):
            await s.create_run(run_id=f"u{i}", thread_id="t-sr", panel="bottom-up", tab_id="tab-sr",
                               job_group_id=f"gu{i}", plan={"steps": []})
            await s.transition_run(run_id=f"u{i}", to="RUNNING")
            await s.transition_run(run_id=f"u{i}", to="COMPLETED")
    client.portal.call(go)


def _steps(client: TestClient, **extra) -> dict:
    return client.get("/dag-tab-status", params={
        "thread_id": "t-sr", "tab_id": "tab-sr", "panel": "bottom-up", **extra}).json()["steps"]


def test_the_mark_of_the_shown_node_is_its_stale_reason(api_client: TestClient) -> None:
    _seed(api_client, {"nA2": [R]})
    steps = _steps(api_client)
    assert steps["A"]["stale_reasons"] == [R]
    assert "stale_reasons" not in steps["B"]


def test_a_mark_on_another_version_of_the_step_is_not_shown(api_client: TestClient) -> None:
    _seed(api_client, {"nA1": [R]})                  # nA2 is the node shown for A
    assert "stale_reasons" not in _steps(api_client)["A"]


def test_the_reason_outlives_fifty_one_unrelated_runs(api_client: TestClient) -> None:
    _seed(api_client, {"nA2": [R]}, extra_runs=51)
    assert _steps(api_client)["A"]["stale_reasons"] == [R]


def test_no_mark_no_stale_reasons(api_client: TestClient) -> None:
    _seed(api_client, {})
    assert all("stale_reasons" not in s for s in _steps(api_client).values())
