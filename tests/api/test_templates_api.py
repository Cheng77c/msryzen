"""``/api/templates``: official plus active user templates, scope pass-through, evidence-gated save."""
from __future__ import annotations

import pytest

from tests.api import test_presets_api as base
from tests.api.test_presets_api import TAB, WORKFLOW_EVIDENCE, FakeJobStore, issue
from topdown_agent.api import presets as presets_api
from topdown_agent.runtime.presets import evidence as pe
from topdown_agent.runtime.presets import store as ps

workspace, client = base.workspace, base.client
SAVE = {"thread_id": "t-main", "scope": "workspace", "tab_id": "tab-1", "label": "My run", "description": "d"}


def test_list_merges_official_with_active_user_templates(client, workspace) -> None:
    issue("workspace", "my-wf", workspace, kind="workflow_template")
    issue("global", "my-wf", workspace, kind="workflow_template")
    issue("global", "a-param-preset", workspace)
    rows = client.get("/api/templates?thread_id=t-main").json()["templates"]
    mine = sorted((t["scope"], t["provenance"]["run_id"]) for t in rows if t["id"] == "my-wf")
    assert mine == [("global", "wf-1"), ("workspace", "wf-1")]
    assert {t["origin"] for t in rows if t["id"] == "my-wf"} == {"user"}
    assert any(t["origin"] == "official" and "scope" not in t for t in rows)
    assert not any(t["id"] == "a-param-preset" for t in rows)
    only = client.get("/api/templates?thread_id=t-main&scope=global").json()["templates"]
    assert [t["scope"] for t in only if t["id"] == "my-wf"] == ["global"]


def test_a_disabled_or_stale_user_template_is_not_listed(client, workspace) -> None:
    issue("workspace", "off-wf", workspace, kind="workflow_template")
    ps.set_enabled("workspace", "off-wf", False, workspace_root=workspace)
    rows = client.get("/api/templates?thread_id=t-main").json()["templates"]
    assert not any(t["id"] == "off-wf" for t in rows)


def test_get_returns_the_user_template_by_scope(client, workspace) -> None:
    issue("global", "my-wf", workspace, kind="workflow_template")
    body = client.get("/api/templates/my-wf?thread_id=t-main&scope=global").json()
    assert [s["step_id"] for s in body["steps"]] == ["deconv", "search"]
    assert body["origin"] == "user" and body["scope"] == "global"
    assert client.get("/api/templates/my-wf?thread_id=t-main&scope=workspace").status_code == 404
    assert client.get("/api/templates/topdown-topfd?thread_id=t-main").json()["origin"] == "official"


def test_post_requires_the_evidence_gate(client, workspace, monkeypatch) -> None:
    monkeypatch.setattr(presets_api, "get_job_store", lambda: FakeJobStore({"tabs": [TAB]}))
    r = client.post("/api/templates/my-wf", json=SAVE)
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == "EVIDENCE_NOT_ELIGIBLE"
    assert ps.list_presets(workspace_root=workspace) == []


def test_post_saves_into_presets_not_templates_user(client, workspace, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    monkeypatch.setattr(presets_api, "get_job_store", lambda: FakeJobStore({"tabs": [TAB]}))
    monkeypatch.setattr(pe, "extract_workflow_evidence", lambda *a, **k: WORKFLOW_EVIDENCE)
    r = client.post("/api/templates/my-wf", json=SAVE)
    assert r.status_code == 200, r.text
    assert r.json()["ok"] is True and r.json()["scope"] == "workspace"
    assert (workspace / ".msryzen" / "presets" / "my-wf.yaml").is_file()
    assert not (tmp_path / "tpl" / "user").exists()
    assert client.post("/api/templates/my-wf", json=SAVE).status_code == 409
    assert client.post("/api/templates/NotAnId", json=SAVE).status_code == 400


def test_delete_requires_a_scope_and_touches_only_that_scope(client, workspace) -> None:
    issue("workspace", "my-wf", workspace, kind="workflow_template")
    issue("global", "my-wf", workspace, kind="workflow_template")
    r = client.delete("/api/templates/my-wf?thread_id=t-main")
    assert r.status_code == 400 and r.json()["detail"]["code"] == "SCOPE_REQUIRED"
    assert client.delete("/api/templates/my-wf?thread_id=t-main&scope=workspace").status_code == 200
    left = ps.list_presets(workspace_root=workspace)
    assert [(r.scope, r.id) for r in left] == [("global", "my-wf")]
    assert client.delete("/api/templates/my-wf?thread_id=t-main&scope=workspace").status_code == 404
    assert client.delete("/api/templates/my-wf?thread_id=t-main&scope=nope").status_code == 400


def test_official_templates_cannot_be_deleted(client) -> None:
    r = client.delete("/api/templates/topdown-topfd?thread_id=t-main&scope=global")
    assert r.status_code == 409
    assert "cannot be deleted" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/dag/save"])
def test_the_old_save_route_is_gone(path) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.api.app import app
    assert TestClient(app).post(path, json={"id": "x"}).status_code in (404, 405)
    assert not [r for r in app.routes if getattr(r, "path", "") == path]


def _official():
    from pathlib import Path as P

    from topdown_agent.templates import load_all
    return load_all(P(__file__).resolve().parents[2] / "templates")[0]


def test_source_template_resolves_by_scope_and_a_colliding_id_goes_to_the_user_template(workspace) -> None:
    from topdown_agent.agent.adapter import source_template

    official = _official()
    issue("workspace", "topdown-topfd", workspace, kind="workflow_template")
    mine = source_template(official, "topdown-topfd", "workspace", workspace, None)
    assert mine.origin == "user" and [s.step_id for s in mine.steps] == ["deconv", "search"]
    assert source_template(official, "topdown-topfd", "official", workspace, None).origin == "official"
    assert source_template(official, "topdown-topfd", None, workspace, None).origin == "official"
    assert source_template(official, "topdown-topfd", "global", workspace, None) is None
    assert source_template(official, "no-such", "workspace", workspace, None) is None


def test_a_tab_from_a_user_template_keeps_template_attribution(workspace, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from topdown_agent.api import dag as dag_api
    from topdown_agent.runtime import param_record
    from topdown_agent.service.specs import TOOL_SPECS

    official = _official()
    monkeypatch.setattr(dag_api, "_get_adapter", lambda: SimpleNamespace(_get_workflow_templates=lambda: official))
    issue("workspace", "topdown-topfd", workspace, kind="workflow_template")
    tab = {"tab_id": "tab-1", "panel": "bottom-up", "source_template_id": "topdown-topfd",
           "source_template_scope": "workspace",
           "steps": [{"step_id": "search", "tool": "toppic", "params": {"mass_error_tolerance": 10}}]}
    templates = asyncio.run(dag_api._templates_for(tab, "t-main"))
    assert templates["topdown-topfd"].origin == "user"
    doc = {"tabs": [tab]}
    param_record.tag_user_doc(None, doc, templates)
    assert tab["steps"][0]["param_by"] == {"mass_error_tolerance": param_record.BY_TEMPLATE}
    plan = param_record.plan_params(tab["steps"], overrides={}, templates=templates,
                                    template_id="topdown-topfd", specs=TOOL_SPECS, total=1)
    entry = plan["steps"]["search"]
    assert entry["source"]["mass_error_tolerance"] == param_record.BY_TEMPLATE
    assert not [d for d in entry["diff_tg"] if d["k"] == "mass_error_tolerance"]
    official_tab = {**tab, "source_template_scope": "official"}
    off = asyncio.run(dag_api._templates_for(official_tab, "t-main"))
    assert off["topdown-topfd"].origin == "official"
    assert asyncio.run(dag_api._templates_for({"tab_id": "t"}, "t-main")) is None


def _tab_ref(scope: str, template_id: str = "my-wf") -> dict:
    return {"tab_id": "tab-1", "panel": "bottom-up", "source_template_id": template_id,
            "source_template_scope": scope, "steps": []}


def test_a_global_user_template_resolves_for_a_tab(workspace, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from topdown_agent.api import dag as dag_api

    monkeypatch.setattr(dag_api, "_get_adapter", lambda: SimpleNamespace(_get_workflow_templates=_official))
    issue("global", "my-wf", workspace, kind="workflow_template")
    got = asyncio.run(dag_api._templates_for(_tab_ref("global"), "t-main"))
    assert got["my-wf"].origin == "user" and got["my-wf"].id == "my-wf"


def test_a_disabled_or_deleted_user_template_gives_no_attribution(workspace, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    from topdown_agent.api import dag as dag_api

    monkeypatch.setattr(dag_api, "_get_adapter", lambda: SimpleNamespace(_get_workflow_templates=_official))
    issue("workspace", "my-wf", workspace, kind="workflow_template")
    ps.set_enabled("workspace", "my-wf", False, workspace_root=workspace)
    assert asyncio.run(dag_api._templates_for(_tab_ref("workspace"), "t-main")) is None
    ps.delete_preset("workspace", "my-wf", workspace_root=workspace)
    assert asyncio.run(dag_api._templates_for(_tab_ref("workspace"), "t-main")) is None


def test_a_stale_user_template_is_not_active_for_attribution(workspace, monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    import yaml

    from topdown_agent.api import dag as dag_api

    monkeypatch.setattr(dag_api, "_get_adapter", lambda: SimpleNamespace(_get_workflow_templates=_official))
    issue("workspace", "my-wf", workspace, kind="workflow_template")
    path = workspace / ".msryzen" / "presets" / "my-wf.yaml"
    doc = yaml.safe_load(path.read_text())
    doc["tool_schema_fingerprints"] = {tool: "0" * 16 for tool in doc["tool_schema_fingerprints"]}
    path.write_text(yaml.safe_dump(doc))
    assert ps.read_preset("my-wf", scope="workspace", workspace_root=workspace).stale
    assert asyncio.run(dag_api._templates_for(_tab_ref("workspace"), "t-main")) is None


def test_a_corrupt_user_template_gives_no_attribution_and_no_crash(workspace, monkeypatch) -> None:
    from topdown_agent.agent import adapter as adapter_mod
    from topdown_agent.runtime.presets import store as presets_store
    from topdown_agent.templates import loader
    from topdown_agent.templates.models import TemplateValidationError

    official = _official()
    issue("workspace", "my-wf", workspace, kind="workflow_template")
    (workspace / ".msryzen" / "presets" / "broken.yaml").write_text("id: [unclosed\n")
    assert adapter_mod.source_template(official, "broken", "workspace", workspace, None) is None

    def invalid(*_a, **_k):
        raise TemplateValidationError("bad steps")

    monkeypatch.setattr(loader, "template_from_preset", invalid)
    assert adapter_mod.source_template(official, "my-wf", "workspace", workspace, None) is None

    def unreadable(*_a, **_k):
        raise OSError("disk")

    monkeypatch.setattr(presets_store, "read_active_template", unreadable)
    assert adapter_mod.source_template(official, "my-wf", "workspace", workspace, None) is None
