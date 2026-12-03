"""GET /api/runs/{job_group_id}/crate — a workflow's RO-Crate (design §10.5)."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from tests.runtime.test_provenance import make_two_step_run
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime import provenance
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult

GROUP = "abcd1234ffff"  # the job_group_id make_two_step_run writes into run.json


def _seed_group_node(api_client: TestClient, output_dir: Path) -> None:
    store = get_job_store()

    async def _go() -> None:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root("n1", "/data/n1.raw", thread_id="t1")
        await store.insert_node(NodeFact(
            node_id="n1", root_id="n1", parent_node_id=None, job_group_id=GROUP,
            tool="alpha", params={}, status="PENDING",
        ))
        await store.update_node_running("n1", "run-n1")
        await store.finalize_node("n1", ToolResult(
            tool="alpha", run_id="run-n1", status="completed", output_dir=str(output_dir),
            output_files=(), params_used={}, exit_code=0,
            started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
        ))

    api_client.portal.call(_go)


def test_the_written_crate_is_returned(api_client: TestClient, tmp_path: Path) -> None:
    base = make_two_step_run(tmp_path / "wf")
    path = provenance.write_crate(base)
    _seed_group_node(api_client, base / "s1")
    r = api_client.get(f"/api/runs/{GROUP}/crate")
    assert r.status_code == 200, r.text
    assert r.json() == json.loads(path.read_text())


def test_a_crate_not_yet_written_is_built_on_the_spot(api_client: TestClient, tmp_path: Path) -> None:
    base = make_two_step_run(tmp_path / "wf")
    _seed_group_node(api_client, base / "s1")
    r = api_client.get(f"/api/runs/{GROUP}/crate")
    assert r.status_code == 200, r.text
    assert len([e for e in r.json()["@graph"] if e["@type"] == "CreateAction"]) == 2
    assert not (base / "ro-crate-metadata.json").exists()


def test_an_unknown_group_is_404(api_client: TestClient) -> None:
    r = api_client.get("/api/runs/no-such-group/crate")
    assert r.status_code == 404
    assert r.json()["detail"]
