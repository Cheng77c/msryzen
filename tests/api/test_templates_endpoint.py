"""/api/templates endpoint smoke test — lists known templates, returns full
detail on hit, 404 on miss. Loaders are exercised in
tests/templates/test_loader.py.
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient


def _make_client() -> TestClient:
    # Reload-free wiring: include the router in a throwaway app to avoid
    # depending on api_client's full ToolService stack.
    from topdown_agent.api import templates as _templates
    app = FastAPI()
    app.include_router(_templates.router)
    return TestClient(app)


def test_list_includes_official_samples() -> None:
    client = _make_client()
    r = client.get("/api/templates")
    assert r.status_code == 200
    body = r.json()
    ids = {t["id"] for t in body["templates"]}
    assert "topdown-topfd" in ids
    assert "topdown-informed" in ids
    assert "bottomup-closed" in ids
    assert body["warnings"] == []


def test_list_lite_view_fields() -> None:
    client = _make_client()
    r = client.get("/api/templates")
    body = r.json()
    sample = next(t for t in body["templates"] if t["id"] == "topdown-topfd")
    # Lite view: id/label/description/origin/step_count/source/raw_types
    for key in ("id", "label", "description", "origin", "step_count", "raw_types"):
        assert key in sample
    assert sample["origin"] == "official"
    assert sample["step_count"] == 3


def test_upstream_broken_fragpipe_templates_are_not_listed() -> None:
    client = _make_client()
    body = client.get("/api/templates").json()
    ids = {t["id"] for t in body["templates"]}
    assert {
        "fp-glyco-n-dia",
        "fp-tmt10-ubiquitination-k-tmt-plus-ubiq",
    }.isdisjoint(ids)


def test_the_tmt16_plus_ubiq_template_with_its_localization_step_is_listed() -> None:
    """WINFIX-G3B: with ptmprophet added it ran end to end on Linux (all 9 steps)."""
    ids = {t["id"] for t in _make_client().get("/api/templates").json()["templates"]}
    assert "fp-tmt16-ubiquitination-k-tmt-plus-ubiq" in ids


def test_glyco_o_dia_templates_are_marked_unsupported_without_a_runtime_promise() -> None:
    """DEC-044: the two templates exceed the 8 h wall clock even on 128 cores, so they
    are not runnable; a hint of "about 8-13 hours" contradicts that."""
    from topdown_agent.templates.policy import TEMPLATE_RUNTIME_HINTS, unsupported_reason

    client = _make_client()
    body = client.get("/api/templates").json()
    ids = {t["id"] for t in body["templates"]}
    for template_id in ("fp-glyco-o-dia-hcd", "fp-glyco-o-dia-opair"):
        assert unsupported_reason(template_id), template_id
        assert "桌面机" in unsupported_reason(template_id)
        assert template_id not in ids
        assert "8–13" not in str(TEMPLATE_RUNTIME_HINTS.get(template_id, ""))
        r = client.post(f"/api/templates/{template_id}/instantiate", json={"parent_node_id": "x"})
        assert r.status_code == 409


def test_data_boundary_templates_expose_dataset_requirements() -> None:
    client = _make_client()
    body = client.get("/api/templates").json()
    by_id = {item["id"]: item for item in body["templates"]}
    pal = by_id["fp-chemprot-pal"]["data_requirements"]
    assert pal["high_resolution_ms2"] is True
    assert pal["ms2_analyzer"] == "Orbitrap"
    hla = by_id["fp-nonspecific-hla-tmt10"]["data_requirements"]
    assert hla["labeling_prefixes"] == ["tmt"]


def test_get_returns_full_template() -> None:
    client = _make_client()
    r = client.get("/api/templates/bottomup-closed")
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == "bottomup-closed"
    assert len(body["steps"]) == 3
    assert len(body["edges"]) == 2
    tools = [s["tool"] for s in body["steps"]]
    assert tools == ["msconvert", "msfragger-closed", "percolator"]
    # Edges use the public from/to keys.
    assert body["edges"][0] == {"from": "convert", "to": "search"}


def test_get_404_on_unknown() -> None:
    client = _make_client()
    r = client.get("/api/templates/no-such-id")
    assert r.status_code == 404


def test_instantiate_creates_draft_chain(api_client) -> None:
    """End-to-end smoke: seed a DATASET parent in the api_client's JobStore,
    POST instantiate, expect 3 DRAFT nodes wired in topo order."""
    from topdown_agent.api import deps as _deps
    store = _deps.get_job_store()

    async def _seed():
        from tests.helpers.state import seed_thread
        await seed_thread(store, "t-tpl")
        await store.ensure_lineage_root("ds-tpl-test", "/data/sample.mzML", thread_id="t-tpl")
        from topdown_agent.runtime.models import NodeFact
        await store.insert_node(NodeFact(
            node_id="ds-tpl-test",
            root_id="ds-tpl-test",
            parent_node_id=None,
            job_group_id=None,
            tool=None,
            status="DATASET",
            params={},
        ))

    assert api_client.portal is not None
    api_client.portal.call(_seed)

    r = api_client.post(
        "/api/templates/topdown-topfd/instantiate",
        json={"parent_node_id": "ds-tpl-test"},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["template_id"] == "topdown-topfd"
    tools = [n["tool"] for n in body["nodes"]]
    assert tools == ["msconvert", "topfd", "toppic"]


def test_instantiate_404_on_unknown_template(api_client) -> None:
    r = api_client.post(
        "/api/templates/no-such/instantiate",
        json={"parent_node_id": "irrelevant"},
    )
    assert r.status_code == 404


def test_instantiate_rejects_upstream_broken_template(api_client) -> None:
    r = api_client.post(
        "/api/templates/fp-glyco-n-dia/instantiate",
        json={"parent_node_id": "irrelevant"},
    )
    assert r.status_code == 409
    assert "upstream fragpipe workflow contradiction" in r.json()["detail"].lower()


def test_instantiate_400_on_missing_parent(api_client) -> None:
    r = api_client.post(
        "/api/templates/topdown-topfd/instantiate",
        json={"parent_node_id": "ghost-node"},
    )
    assert r.status_code == 400


# ── saving a canvas tab as a user template (M7 7c) ──────────────────────────

DOC = {
    "schema_version": 3,
    "active_tab_id": "tab-1",
    "panel_active": {"top-down": None, "bottom-up": "tab-1"},
    "tabs": [{
        "tab_id": "tab-1", "panel": "bottom-up", "title": "去卷积链",
        "origin": "user",
        "steps": [
            {"step_id": "convert", "tool": "msconvert", "params": {}},
            {"step_id": "deconv", "tool": "topfd",
             "params": {"binary_path": "/opt/topfd/topfd", "max_charge": 25}},
        ],
        "edges": [{"from": "convert", "to": "deconv"}],
        "positions": {}, "runs": [], "selection": [],
        "raw_paths": ["/share/data/sample.mzML"],
    }],
}


def _seed_tab(api_client, thread_id: str = "t-tpl") -> None:
    from tests.helpers.state import seed_thread
    from topdown_agent.api.deps import get_job_store

    api_client.portal.call(seed_thread, get_job_store(), thread_id)
    r = api_client.put("/graph-docs", json={"thread_id": thread_id, "doc": DOC, "base_version": 0})
    assert r.status_code == 200, r.text


def _green_run(monkeypatch, thread_id: str = "t-tpl") -> None:
    """Stand in for a finished run: the evidence gate sees every step COMPLETED with facts."""
    from topdown_agent.runtime.presets import evidence as pe

    ev = pe.PresetEvidence(
        source="workflow_run", run_id="wf-1", thread_id=thread_id, verified_at="2026-11-26T10:00:00Z",
        validation="workflow_completed",
        metrics=(pe.PresetMetric(id="psm", value=8, constraint={"scope": "fdr_filtered", "fdr": 0.01}),),
    )
    monkeypatch.setattr(pe, "extract_workflow_evidence", lambda *a, **k: ev)


def test_save_from_tab_writes_a_parametrised_user_template(
    api_client, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    _seed_tab(api_client)
    _green_run(monkeypatch)
    r = api_client.post("/api/templates/my-run",
                        json={"thread_id": "t-tpl", "scope": "workspace", "label": "我的去卷积链"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True and body["scope"] == "workspace"
    from topdown_agent.runtime.presets import store as ps

    assert [r.id for r in ps.list_presets(workspace_root=tmp_path)] == ["my-run"]
    assert {s["name"] for s in body["slots"] if s["kind"] == "param"} == {"binary_path"}

    listed = {t["id"]: t for t in api_client.get("/api/templates?thread_id=t-tpl").json()["templates"]}
    assert listed["my-run"]["origin"] == "user"
    assert listed["my-run"]["label"] == "我的去卷积链"
    assert listed["my-run"]["provenance"]["thread_id"] == "t-tpl"
    assert listed["my-run"]["raw_types"] == [".mzML"]

    detail = api_client.get("/api/templates/my-run?thread_id=t-tpl&scope=workspace").json()
    assert [s["step_id"] for s in detail["steps"]] == ["convert", "deconv"]
    assert "binary_path" not in detail["steps"][1]["params"]


def test_save_from_tab_is_refused_without_a_green_run(api_client, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    _seed_tab(api_client)
    r = api_client.post("/api/templates/my-run", json={"thread_id": "t-tpl", "scope": "workspace"})
    assert r.status_code == 422
    from topdown_agent.runtime.presets import store as ps

    assert ps.list_presets(workspace_root=tmp_path) == []


def test_save_from_tab_refuses_a_duplicate_unless_asked(
    api_client, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    _seed_tab(api_client)
    _green_run(monkeypatch)
    body = {"thread_id": "t-tpl", "scope": "workspace"}
    assert api_client.post("/api/templates/my-run", json=body).status_code == 200
    assert api_client.post("/api/templates/my-run", json=body).status_code == 409
    again = api_client.post("/api/templates/my-run", json={**body, "overwrite": True})
    assert again.status_code == 200


def test_save_from_tab_404_when_the_thread_has_no_such_tab(
    api_client, tmp_path, monkeypatch,
) -> None:
    from tests.helpers.state import seed_thread
    from topdown_agent.api.deps import get_job_store

    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    api_client.portal.call(seed_thread, get_job_store(), "t-empty")
    r = api_client.post("/api/templates/my-run", json={"thread_id": "t-empty", "scope": "workspace"})
    assert r.status_code == 404
    assert "t-empty" in r.json()["detail"]


def test_save_from_tab_refuses_an_id_that_is_not_a_file_name(
    api_client, tmp_path, monkeypatch,
) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    _seed_tab(api_client)
    r = api_client.post("/api/templates/NotAnId", json={"thread_id": "t-tpl", "scope": "workspace"})
    assert r.status_code == 400
    assert not (tmp_path / "tpl").exists()


def test_delete_removes_a_user_template(api_client, tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    _seed_tab(api_client)
    _green_run(monkeypatch)
    assert api_client.post("/api/templates/my-run",
                           json={"thread_id": "t-tpl", "scope": "workspace"}).status_code == 200
    url = "/api/templates/my-run?thread_id=t-tpl"
    assert api_client.delete(url).status_code == 400
    assert api_client.delete(url + "&scope=workspace").status_code == 200
    rows = api_client.get("/api/templates?thread_id=t-tpl").json()["templates"]
    assert all(t["origin"] == "official" for t in rows)
    assert api_client.delete(url + "&scope=workspace").status_code == 404


def test_official_templates_cannot_be_deleted(api_client) -> None:
    r = api_client.delete("/api/templates/topdown-topfd?scope=global")
    assert r.status_code == 409
    assert "cannot be deleted" in r.json()["detail"]
