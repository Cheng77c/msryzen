"""Tests for exposing verification status via /dag-tab-status, /nodes, and /nodes/{id}/runs."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact, NodeRun

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "topdown_agent" / "schemas" / "contracts" / "dag-tab-status.json"
_FV = {"status": "format_valid", "reasons": []}
_UV = {
    "status": "unverified",
    "reasons": [
        {
            "code": "format_invalid",
            "file": "broken.mzML",
            "message": "missing closing </mzML> tag",
        },
    ],
}


def _verified_node(
    node_id: str,
    step_id: str,
    submitted_at: str,
    *,
    tool: str,
    output_dir: str | None,
    output_file: str,
    extra_meta: dict[str, object],
) -> NodeFact:
    return NodeFact(
        node_id=node_id,
        root_id="r-ver",
        parent_node_id=None,
        job_group_id="grp-1",
        tool=tool,
        status="COMPLETED",
        submitted_at=submitted_at,
        output_dir=output_dir,
        output_files=[output_file],
        inputs=[],
        metadata={"tab_id": "tab-v", "workflow_step_id": step_id, **extra_meta},
    )


async def _seed_verified_tab() -> None:
    store = get_job_store()
    await seed_thread(store, "t-ver")
    await store.ensure_lineage_root("r-ver", "/data/sample.raw", thread_id="t-ver")
    await store.insert_node(
        _verified_node(
            "n-orig", "step_a", "2026-06-01T00:00:01+00:00",
            tool="demo-a", output_dir="/out/orig", output_file="/out/orig/sample.mzML",
            extra_meta={"execution": {"verification": _FV}},
        )
    )
    await store.insert_node(
        _verified_node(
            "n-alias", "step_reused", "2026-06-01T00:00:02+00:00",
            tool="demo-a", output_dir=None, output_file="/out/orig/sample.mzML",
            extra_meta={"reused_from": "n-orig"},
        )
    )
    await store.insert_node(
        _verified_node(
            "n-unver", "step_b", "2026-06-01T00:00:03+00:00",
            tool="demo-b", output_dir="/out/unver", output_file="/out/unver/broken.mzML",
            extra_meta={"execution": {"verification": _UV}},
        )
    )
    await store.insert_node_run(
        NodeRun(
            run_id="nr-1",
            node_id="n-orig",
            version=1,
            params={},
            status="COMPLETED",
            submitted_at="2026-06-01T00:00:01+00:00",
            output_dir="/out/orig",
            metadata={"execution": {"verification": _FV}},
        )
    )


def test_dag_tab_status_exposes_verification_and_matches_contract_schema(api_client: TestClient) -> None:
    api_client.portal.call(_seed_verified_tab)

    resp = api_client.get(
        "/dag-tab-status",
        params={"thread_id": "t-ver", "tab_id": "tab-v", "panel": "bottom-up"},
    )
    assert resp.status_code == 200
    body = resp.json()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(body)) == []
    assert body["steps"]["step_a"]["verification"] == _FV
    assert body["steps"]["step_reused"]["verification"] == _FV
    assert body["steps"]["step_b"]["verification"] == _UV

    nodes_resp = api_client.get("/nodes", params={"node_ids": "n-orig,n-alias"})
    assert nodes_resp.status_code == 200
    by_id = {n["node_id"]: n for n in nodes_resp.json()["nodes"]}
    assert by_id["n-orig"]["verification"] == _FV
    assert by_id["n-alias"]["verification"] == _FV

    runs_resp = api_client.get("/nodes/n-orig/runs")
    assert runs_resp.status_code == 200
    assert runs_resp.json()["runs"][0]["verification"] == _FV


def test_dag_tab_status_aggregates_shard_verifications_on_backend(api_client: TestClient) -> None:
    async def _seed_shards() -> None:
        store = get_job_store()
        await seed_thread(store, "t-sh")
        await store.ensure_lineage_root("r-ver", "/data/sample.raw", thread_id="t-sh")
        await store.insert_node(
            _verified_node(
                "n-sh-a", "step_s[A]", "2026-06-01T00:00:01+00:00",
                tool="demo-a", output_dir="/out/a", output_file="/out/a/a.mzML",
                extra_meta={"execution": {"verification": _FV}},
            )
        )
        await store.insert_node(
            _verified_node(
                "n-sh-b", "step_s[B]", "2026-06-01T00:00:02+00:00",
                tool="demo-a", output_dir="/out/b", output_file="/out/b/broken.mzML",
                extra_meta={"execution": {"verification": _UV}},
            )
        )

    api_client.portal.call(_seed_shards)

    resp = api_client.get(
        "/dag-tab-status",
        params={"thread_id": "t-sh", "tab_id": "tab-v", "panel": "bottom-up"},
    )
    assert resp.status_code == 200
    body = resp.json()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert list(Draft202012Validator(schema).iter_errors(body)) == []
    assert body["steps"]["step_s[A]"]["verification"]["status"] == "unverified"
    assert body["steps"]["step_s[B]"]["verification"]["status"] == "unverified"
    assert body["steps"]["step_s[A]"]["verification"] == body["steps"]["step_s[B]"]["verification"]
