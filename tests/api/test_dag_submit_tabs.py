"""Phase A test: POST /dag/submit with tab_id writes a dag_tab_runs row;
without tab_id, no row is written (legacy behaviour preserved).
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from fastapi.testclient import TestClient


def _list_runs(client: TestClient, thread_id: str, tab_id: str) -> list[dict]:
    """List via the REST endpoint so we share the TestClient event loop."""
    r = client.get(
        f"/dag-tab-runs?thread_id={thread_id}&tab_id={tab_id}&panel=bottom-up",
    )
    assert r.status_code == 200, r.text
    return r.json()["runs"]


SIMPLE_DAG = {
    "steps": [{"step_id": "a", "tool": "msconvert"}],
    "edges": [],
}


def _prepare_thread(
    client: TestClient, thread_id: str, *, raw_count: int = 1,
) -> tuple[list[str], str]:
    workspace = Path(os.environ["STUDIO_WORKSPACE"]) / thread_id
    workspace.mkdir(parents=True, exist_ok=True)
    raws: list[str] = []
    for index in range(raw_count):
        raw = workspace / f"sample-{index}.raw"
        raw.write_bytes(b"raw")
        raws.append(str(raw))
    fasta = workspace / "protein.fasta"
    fasta.write_text(">p\nPEPTIDE\n")
    response = client.put(
        f"/threads/{thread_id}/workspace", json={"path": str(workspace)},
    )
    assert response.status_code == 200, response.text
    return raws, str(fasta)


def test_rest_adapter_uses_thread_workspace_resolver(api_client: TestClient) -> None:
    from topdown_agent.api.dag import _get_adapter

    adapter = _get_adapter()
    assert adapter._resolver is not None


def test_submit_with_tab_id_writes_run_row(api_client: TestClient) -> None:
    raws, _ = _prepare_thread(api_client, "t-tab")
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-tab",
        **SIMPLE_DAG,
        "raw_paths": raws,
        "tab_id": "tab-A",
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    jg = body["pre_ref"]["job_group_id"]

    runs = _list_runs(api_client, "t-tab", "tab-A")
    assert len(runs) == 1
    assert runs[0]["job_group_id"] == jg
    assert runs[0]["tab_id"] == "tab-A"

    nodes: list[dict] = []
    for _ in range(100):
        group = api_client.get(f"/job-group?job_group_id={jg}")
        assert group.status_code == 200, group.text
        nodes = group.json()["nodes"]
        if nodes and nodes[0]["status"] == "COMPLETED":
            break
        time.sleep(0.01)
    assert nodes and nodes[0]["status"] == "COMPLETED"
    workspace = Path(os.environ["STUDIO_WORKSPACE"]) / "t-tab"
    assert Path(nodes[0]["output_dir"]).is_relative_to(workspace)

    for _ in range(100):
        runs = _list_runs(api_client, "t-tab", "tab-A")
        if runs[0]["aggregate_status"] == "COMPLETED":
            break
        time.sleep(0.01)
    assert runs[0]["aggregate_status"] == "COMPLETED"
    assert runs[0]["finished_at"] is not None


def test_submit_without_tab_id_skips_run_row(api_client: TestClient) -> None:
    raws, _ = _prepare_thread(api_client, "t-legacy")
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-legacy",
        **SIMPLE_DAG,
        "raw_paths": raws,
    })
    assert r.status_code == 200, r.text
    # No row should have been written for any tab_id under this thread.
    for tab in ("tab-A", "tab-default"):
        assert _list_runs(api_client, "t-legacy", tab) == []


def test_submit_without_tab_id_auto_links_active_tab(api_client: TestClient) -> None:
    # When a bottom-up canvas exists, an omitted tab_id must resolve to the
    # snapshot's active_tab_id so the run still surfaces on the canvas the user
    # is viewing (regression: agent dropped tab_id → run only showed top-down).
    snap = {
        "schema_version": 2,
        "active_tab_id": "tab-active",
        "tabs": [
            {"tab_id": "tab-other", "title": "Other", "origin": "user",
             "steps": [], "edges": [], "positions": {}, "runs": [], "selection": []},
            {"tab_id": "tab-active", "title": "Erwinia", "origin": "agent",
             "steps": SIMPLE_DAG["steps"], "edges": [], "positions": {},
             "runs": [], "selection": []},
        ],
        "source": "agent",
    }
    r = api_client.post("/dag-snapshots/v2", json={
        "thread_id": "t-auto", "panel": "bottom-up", "snapshot": snap,
    })
    assert r.status_code == 200, r.text

    raws, _ = _prepare_thread(api_client, "t-auto")
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-auto", **SIMPLE_DAG, "raw_paths": raws,
    })
    assert r.status_code == 200, r.text
    jg = r.json()["pre_ref"]["job_group_id"]

    # Linked to the active tab, not the other one.
    runs = _list_runs(api_client, "t-auto", "tab-active")
    assert len(runs) == 1 and runs[0]["job_group_id"] == jg
    assert _list_runs(api_client, "t-auto", "tab-other") == []


def test_submit_records_run_metadata(api_client: TestClient) -> None:
    raws, fasta = _prepare_thread(api_client, "t-meta", raw_count=2)
    r = api_client.post("/dag/submit", json={
        "thread_id": "t-meta",
        "steps": SIMPLE_DAG["steps"],
        "edges": SIMPLE_DAG["edges"],
        "raw_paths": raws,
        "fasta_path": fasta,
        "tab_id": "tab-meta",
    })
    assert r.status_code == 200

    runs = _list_runs(api_client, "t-meta", "tab-meta")
    assert len(runs) == 1
    assert runs[0]["metadata"]["raw_paths"] == raws
    assert runs[0]["metadata"]["fasta_path"] == fasta
