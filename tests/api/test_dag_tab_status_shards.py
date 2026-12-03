from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact


def test_dag_tab_status_keys_fanned_out_steps_by_shard(api_client: TestClient) -> None:
    """A fanned-out step is recorded as one node per input under `step[shard]`.
    The workbench folds them back into one step (lib/shards.ts), so the key
    shape is a contract: it must come back verbatim, one entry per shard."""

    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-shard")
        await store.ensure_lineage_root("r-shard", "/data/s.raw", thread_id="t-shard")
        for shard, status in (("a", "COMPLETED"), ("b", "FAILED")):
            await store.insert_node(NodeFact(
                node_id=f"n-{shard}", root_id="r-shard", parent_node_id=None,
                job_group_id=None, tool="percolator", status=status,
                submitted_at="2026-05-22T00:00:01+00:00", inputs=[],
                error_message="boom" if status == "FAILED" else None,
                metadata={"tab_id": "tab-s", "workflow_step_id": f"rescore[{shard}]"},
            ))

    api_client.portal.call(_seed)
    body = api_client.get("/dag-tab-status", params={
        "thread_id": "t-shard", "tab_id": "tab-s", "panel": "bottom-up",
    }).json()
    assert sorted(body["steps"]) == ["rescore[a]", "rescore[b]"]
    assert body["steps"]["rescore[b]"]["error_message"] == "boom"
