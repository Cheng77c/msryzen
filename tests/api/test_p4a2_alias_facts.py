"""P4-A2: /nodes and /dag-tab-runs/steps read an alias node's facts from its origin."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_manager, get_job_store
from topdown_agent.runtime.models import NodeFact

FACTS = {"identifications": {"count": 7}}


def _seed(api_client: TestClient) -> str:
    store = get_job_store()
    jm = get_job_manager()

    async def _go() -> str:
        await seed_thread(store, "t-a2")
        await store.ensure_lineage_root("r-a2", "/data/a.mzML", thread_id="t-a2")
        orig = NodeFact(node_id="n-orig", root_id="r-a2", parent_node_id=None, job_group_id="g-old",
                        tool="toppic", status="COMPLETED", submitted_at="2026-09-01T00:00:00Z",
                        output_dir="/out/orig", output_files=["/out/orig/a.tsv"],
                        metadata={"workflow_step_id": "B", "tab_id": "tab-1", "execution": {"facts": FACTS}})
        await store.insert_node(orig)
        alias_id = await jm.record_reused(
            orig, tool="toppic", input_specs=[], params={}, parent_node_id=None, thread_id="t-a2",
            job_group_id="g-new", metadata={"workflow_step_id": "B", "tab_id": "tab-1"})
        # a draft forked from the alias carries its fields but has produced nothing
        await store.insert_node(NodeFact(
            node_id="n-draft", root_id="r-a2", parent_node_id=None, job_group_id=None, tool="toppic",
            status="PENDING", submitted_at="2026-09-03T00:00:00Z",
            metadata={"workflow_step_id": "B", "tab_id": "tab-1", "reused_from": "n-orig"}))
        return alias_id

    return api_client.portal.call(_go)


def test_nodes_gives_an_alias_its_origins_facts_and_says_so(api_client: TestClient) -> None:
    alias_id = _seed(api_client)
    r = api_client.get("/nodes", params={"node_ids": f"{alias_id},n-orig,n-draft"})
    by = {n["node_id"]: n for n in r.json()["nodes"]}
    a = by[alias_id]
    assert a["via"] == "alias" and a["origin_node_id"] == "n-orig" and a["facts"] == FACTS
    assert by["n-orig"]["via"] == "own" and by["n-orig"]["origin_node_id"] == "n-orig"
    assert "facts" not in by["n-orig"]                    # existing keys stay as they were
    d = by["n-draft"]
    assert d["via"] == "alias" and d["origin_node_id"] is None and "facts" not in d


def test_step_history_reads_an_alias_from_its_origin(api_client: TestClient) -> None:
    alias_id = _seed(api_client)
    r = api_client.get("/dag-tab-runs/steps/B?thread_id=t-a2&tab_id=tab-1&panel=bottom-up")
    runs = {x["node_id"]: x for x in r.json()["runs"]}
    assert runs[alias_id]["facts"] == FACTS and runs[alias_id]["via"] == "alias"
    assert runs["n-orig"]["facts"] == FACTS
    assert "facts" not in runs["n-draft"]
