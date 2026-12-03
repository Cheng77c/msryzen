"""recent_user_ops coverage for every user-ops mutation endpoint.

Mirrors the side-effect assertions in test_drafts.py: each user-initiated
state mutation should leave a row in UserOpsLog so the agent context
injection can surface it. This file is the per-op coverage half of the L2
contract — ``test_user_ops_contract.py`` enforces that *every* op recorded
under ``topdown_agent/api/`` is exercised by at least one test here, so a new
``op="..."`` cannot land without a coverage test.

Op vocabulary covered (14 total):
  runs.py     : node_cancel, batch_delete, batch_run
  trees.py    : dataset_import, node_tag
  dag.py      : dag_submit
  drafts.py   : draft_create, draft_edit, node_fork, node_delete,
                draft_run, draft_run_to_target
  templates.py: template_instantiate, template_save

(draft_create / node_fork already have dedicated assertions in test_drafts.py;
 re-asserting them here keeps the contract's coverage map self-contained.)
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.api.deps import get_job_store, get_user_ops_log
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult


def _ops(api_client: TestClient, thread_id: str) -> list[dict]:
    return api_client.portal.call(get_user_ops_log().recent, thread_id)


def _seed_parent_completed(api_client: TestClient, node_id: str) -> None:
    """Insert a COMPLETED msconvert node so drafts can hang off it.

    Mirrors test_drafts._seed_parent_completed; runs on the portal loop so the
    aiosqlite connection stays bound to the request-serving event loop.
    """
    store = get_job_store()

    async def _go() -> None:
        await seed_thread(store, "t1")
        await store.ensure_lineage_root(node_id, "/data/f.raw", thread_id="t1")
        parent = NodeFact(
            node_id=node_id, root_id=node_id, parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="PENDING",
        )
        await store.insert_node(parent)
        await store.update_node_running(node_id, f"run-{node_id}")
        await store.finalize_node(
            node_id,
            ToolResult(
                tool="msconvert", run_id=f"run-{node_id}", status="completed",
                output_dir=f"/out/{node_id}",
                output_files=(f"/out/{node_id}/f.mzML",),
                params_used={}, exit_code=0,
                started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1,
            ),
        )

    api_client.portal.call(_go)


def _make_draft(api_client: TestClient, parent_id: str, thread_id: str) -> str:
    """Create a topfd DRAFT off *parent_id* and return its node_id."""
    r = api_client.post("/drafts", json={
        "parent_node_id": parent_id,
        "tool": "topfd",
        "input_specs": [
            {"path": f"/out/{parent_id}/f.mzML",
             "input_type": "primary", "name": "spectrum"},
        ],
        "params": {"max_charge": 30},
        "thread_id": thread_id,
    })
    assert r.status_code == 201, r.text
    return r.json()["node_id"]


def _seed_dataset(api_client: TestClient, node_id: str, thread_id: str) -> None:
    store = get_job_store()

    async def _go() -> None:
        await seed_thread(store, thread_id)
        await store.ensure_lineage_root(
            node_id, f"/data/{node_id}.mzML", thread_id=thread_id,
        )
        await store.insert_node(NodeFact(
            node_id=node_id, root_id=node_id, parent_node_id=None,
            job_group_id=None, tool=None, status="DATASET", params={},
        ))

    api_client.portal.call(_go)


# ── /datasets/ensure → dataset_import ───────────────────────────────────────

def test_datasets_ensure_records_dataset_import(api_client: TestClient) -> None:
    api_client.portal.call(seed_thread, get_job_store(), "tdi")
    r = api_client.post("/datasets/ensure", json={
        "path": "/data/import-me.mzML",
        "thread_id": "tdi",
    })
    assert r.status_code == 200, r.text
    assert r.json()["created"] is True

    ops = _ops(api_client, "tdi")
    rec = next(o for o in ops if o["op"] == "dataset_import")
    assert rec["detail"]["path"] == "/data/import-me.mzML"


def test_datasets_ensure_idempotent_no_duplicate_op(api_client: TestClient) -> None:
    """Re-registering an existing DATASET is idempotent → no second log row."""
    api_client.portal.call(seed_thread, get_job_store(), "tdup")
    body = {"path": "/data/dup.mzML", "thread_id": "tdup"}
    assert api_client.post("/datasets/ensure", json=body).json()["created"] is True
    assert api_client.post("/datasets/ensure", json=body).json()["created"] is False

    imports = [o for o in _ops(api_client, "tdup") if o["op"] == "dataset_import"]
    assert len(imports) == 1


# ── PATCH /nodes/{id}/tags → node_tag ───────────────────────────────────────

def test_update_tags_records_node_tag(api_client: TestClient) -> None:
    _seed_dataset(api_client, "ds-tag", "ttag")
    r = api_client.patch("/nodes/ds-tag/tags", json={
        "tags": ["keep", "best"],
        "thread_id": "ttag",
    })
    assert r.status_code == 200, r.text

    rec = next(o for o in _ops(api_client, "ttag") if o["op"] == "node_tag")
    assert rec["node_id"] == "ds-tag"
    assert rec["detail"]["tags"] == ["keep", "best"]


# ── POST /api/templates/{id}/instantiate → template_instantiate ─────────────

def test_instantiate_records_template_instantiate(api_client: TestClient) -> None:
    _seed_dataset(api_client, "ds-tpl-ops", "ttpl")
    r = api_client.post(
        "/api/templates/topdown-topfd/instantiate",
        json={"parent_node_id": "ds-tpl-ops", "thread_id": "ttpl"},
    )
    assert r.status_code == 200, r.text

    rec = next(
        o for o in _ops(api_client, "ttpl") if o["op"] == "template_instantiate"
    )
    assert rec["node_id"] == "ds-tpl-ops"
    assert rec["detail"]["template_id"] == "topdown-topfd"
    assert rec["detail"]["node_count"] == 3


# ── POST /api/templates/{id} → template_save ────────────────────────────────

def test_save_from_tab_records_template_save(
    api_client: TestClient, monkeypatch,
) -> None:
    """Saving a canvas as a template is a user-initiated write like any other."""
    monkeypatch.setenv(
        "TOPDOWN_TEMPLATES_DIR", str(Path(os.environ["STUDIO_WORKSPACE"]) / "tpl"),
    )
    doc = {
        "schema_version": 3, "active_tab_id": "tab-ops",
        "panel_active": {"top-down": None, "bottom-up": "tab-ops"},
        "tabs": [{
            "tab_id": "tab-ops", "panel": "bottom-up", "title": "链", "origin": "user",
            "steps": [{"step_id": "convert", "tool": "msconvert", "params": {}}],
            "edges": [], "positions": {}, "runs": [], "selection": [], "raw_paths": [],
        }],
    }
    api_client.portal.call(seed_thread, get_job_store(), "ttplsave")
    assert api_client.put(
        "/graph-docs", json={"thread_id": "ttplsave", "doc": doc, "base_version": 0},
    ).status_code == 200
    from topdown_agent.runtime.presets import evidence as pe

    ev = pe.PresetEvidence(
        source="workflow_run", run_id="wf-1", thread_id="ttplsave", verified_at="2026-11-26T10:00:00Z",
        validation="workflow_completed",
        metrics=(pe.PresetMetric(id="psm", value=8, constraint={"scope": "fdr_filtered", "fdr": 0.01}),),
    )
    monkeypatch.setattr(pe, "extract_workflow_evidence", lambda *a, **k: ev)
    r = api_client.post("/api/templates/ops-chain", json={"thread_id": "ttplsave", "scope": "workspace"})
    assert r.status_code == 200, r.text

    rec = next(o for o in _ops(api_client, "ttplsave") if o["op"] == "template_save")
    assert rec["node_id"] == "tab-ops"
    assert rec["detail"]["template_id"] == "ops-chain"
    assert rec["detail"]["scope"] == "workspace"
    assert rec["detail"]["run_id"] == "wf-1"


# ── POST /dag/submit → dag_submit ───────────────────────────────────────────

def test_dag_submit_records_dag_submit(api_client: TestClient) -> None:
    workspace = Path(os.environ["STUDIO_WORKSPACE"]) / "tdag"
    workspace.mkdir(parents=True, exist_ok=True)
    raw = workspace / "x.raw"
    raw.write_bytes(b"raw")
    r = api_client.put(
        "/threads/tdag/workspace", json={"path": str(workspace)},
    )
    assert r.status_code == 200, r.text

    r = api_client.post("/dag/submit", json={
        "thread_id": "tdag",
        "panel": "bottom-up",
        "steps": [{"step_id": "a", "tool": "msconvert"}],
        "edges": [],
        "raw_paths": [str(raw)],
        "tab_id": "tab-A",
    })
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True

    rec = next(o for o in _ops(api_client, "tdag") if o["op"] == "dag_submit")
    assert rec["node_id"] is None
    assert rec["detail"]["panel"] == "bottom-up"
    assert rec["detail"]["step_count"] == 1
    assert rec["detail"]["tab_id"] == "tab-A"


# ── POST /drafts → draft_create ─────────────────────────────────────────────

def test_create_draft_records_draft_create(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pc")
    _make_draft(api_client, "pc", "tcreate")

    rec = next(o for o in _ops(api_client, "tcreate") if o["op"] == "draft_create")
    assert rec["detail"]["tool"] == "topfd"
    assert rec["detail"]["parent_node_id"] == "pc"


# ── PATCH /drafts/{id} → draft_edit ─────────────────────────────────────────

def test_edit_draft_records_draft_edit(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pe")
    draft_id = _make_draft(api_client, "pe", "tedit")
    r = api_client.patch(f"/drafts/{draft_id}", json={
        "params": {"max_charge": 42},
        "thread_id": "tedit",
    })
    assert r.status_code == 200, r.text

    rec = next(o for o in _ops(api_client, "tedit") if o["op"] == "draft_edit")
    assert rec["node_id"] == draft_id
    assert "params_fingerprint" in rec["detail"]


# ── POST /nodes/{id}/fork → node_fork ───────────────────────────────────────

def test_fork_node_records_node_fork(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pfk")
    draft_id = _make_draft(api_client, "pfk", "tfork")
    r = api_client.post(f"/nodes/{draft_id}/fork", json={
        "params": {"max_charge": 50},
        "thread_id": "tfork",
    })
    assert r.status_code == 201, r.text
    fork_id = r.json()["node_id"]

    rec = next(o for o in _ops(api_client, "tfork") if o["op"] == "node_fork")
    assert rec["node_id"] == draft_id
    assert rec["detail"]["fork_node_id"] == fork_id


# ── DELETE /nodes/{id} → node_delete ────────────────────────────────────────

def test_delete_node_records_node_delete(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pd")
    draft_id = _make_draft(api_client, "pd", "tdel")
    r = api_client.delete(f"/nodes/{draft_id}", params={"thread_id": "tdel"})
    assert r.status_code == 200, r.text

    rec = next(o for o in _ops(api_client, "tdel") if o["op"] == "node_delete")
    assert rec["node_id"] == draft_id
    assert rec["detail"]["cascade"] is False
    assert rec["detail"]["deleted_count"] >= 1


# ── POST /drafts/{id}/run → draft_run ───────────────────────────────────────

def test_run_draft_records_draft_run(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pr")
    draft_id = _make_draft(api_client, "pr", "trun")
    r = api_client.post(f"/drafts/{draft_id}/run", json={"thread_id": "trun"})
    assert r.status_code == 202, r.text

    rec = next(o for o in _ops(api_client, "trun") if o["op"] == "draft_run")
    assert rec["node_id"] == draft_id
    assert rec["detail"]["run_id"]


# ── POST /drafts/{id}/run-to-target → draft_run_to_target ───────────────────

def test_run_to_target_records_draft_run_to_target(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "prt")
    draft_id = _make_draft(api_client, "prt", "trtt")
    r = api_client.post(f"/drafts/{draft_id}/run-to-target", json={"thread_id": "trtt"})
    assert r.status_code == 202, r.text

    rec = next(
        o for o in _ops(api_client, "trtt") if o["op"] == "draft_run_to_target"
    )
    assert rec["node_id"] == draft_id
    assert rec["detail"]["committed_count"] >= 1


# ── POST /nodes/{id}/cancel → node_cancel ───────────────────────────────────

def test_cancel_node_records_node_cancel(api_client: TestClient) -> None:
    """Cancel records an op even when the node isn't cancellable (accepted=False).

    The endpoint records *before* the accepted/409 branch, so an idle DRAFT
    that rejects cancellation still surfaces the user's intent to the agent.
    """
    _seed_parent_completed(api_client, "pcan")
    draft_id = _make_draft(api_client, "pcan", "tcan")
    r = api_client.post(f"/nodes/{draft_id}/cancel", json={
        "reason": "user changed mind",
        "thread_id": "tcan",
    })
    assert r.status_code in (202, 409), r.text

    rec = next(o for o in _ops(api_client, "tcan") if o["op"] == "node_cancel")
    assert rec["node_id"] == draft_id
    assert rec["detail"]["reason"] == "user changed mind"
    assert "accepted" in rec["detail"]


# ── POST /nodes/batch/delete → batch_delete ─────────────────────────────────

def test_batch_delete_records_batch_delete(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pbd")
    d1 = _make_draft(api_client, "pbd", "tbd")
    d2 = _make_draft(api_client, "pbd", "tbd")
    r = api_client.post("/nodes/batch/delete", json={
        "node_ids": [d1, d2],
        "cascade": False,
        "thread_id": "tbd",
    })
    assert r.status_code in (200, 409), r.text

    rec = next(o for o in _ops(api_client, "tbd") if o["op"] == "batch_delete")
    assert rec["node_id"] is None
    assert rec["detail"]["count"] == 2
    assert rec["detail"]["cascade"] is False


# ── POST /nodes/batch/run → batch_run ───────────────────────────────────────

def test_batch_run_records_batch_run(api_client: TestClient) -> None:
    _seed_parent_completed(api_client, "pbr")
    d1 = _make_draft(api_client, "pbr", "tbr")
    r = api_client.post("/nodes/batch/run", json={
        "node_ids": [d1],
        "thread_id": "tbr",
    })
    assert r.status_code == 202, r.text

    rec = next(o for o in _ops(api_client, "tbr") if o["op"] == "batch_run")
    assert rec["node_id"] is None
    assert rec["detail"]["count"] == 1
