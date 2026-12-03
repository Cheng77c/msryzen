"""``/api/presets`` CRUD: evidence gate, scope addressing, id bounds and demo read-only."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread, state_env
from topdown_agent.api import presets as presets_api
from topdown_agent.api import sweeps as sweeps_api
from topdown_agent.api import templates as templates_api
from topdown_agent.api.thread_gate import ThreadWriteGate
from topdown_agent.runtime import state_db
from topdown_agent.runtime.presets import evidence as pe
from topdown_agent.runtime.presets import store as ps

TAB = {
    "tab_id": "tab-1", "panel": "bottom-up", "title": "chain", "raw_paths": ["/data/s.mzML"],
    "steps": [
        {"step_id": "deconv", "tool": "topfd", "params": {"ms_one_sn_ratio": 2.5},
         "inputs": {"spectra": {"from": "workflow.raw"}}},
        {"step_id": "search", "tool": "toppic", "params": {"mass_error_tolerance": 10},
         "inputs": {"msalign": {"from": "deconv"}, "database": {"from": "workflow.fasta"}}},
    ],
    "edges": [{"from": "deconv", "to": "search"}],
}
WORKFLOW_EVIDENCE = pe.PresetEvidence(
    source="workflow_run", run_id="wf-1", thread_id="t-main", verified_at="2026-11-26T10:00:00Z",
    validation="workflow_completed",
    metrics=(pe.PresetMetric(id="psm", value=8, constraint={"scope": "fdr_filtered", "fdr": 0.01, "level": "psm"}),),
)
GOOD_ROW = {"run_id": "sw-1", "state": "COMPLETED", "thread_id": "t-main", "finished_at": "2026-11-26T10:00:00Z",
            "comparability_uncertain": False}
GOOD_RESULTS = {
    "run_id": "sw-1", "adopted_config": {"toppic": {"mass_error_tolerance": 10}},
    "final": {"pfm": 12},
    "verification": {"decision": "tuned", "validation": "holdout", "heldout_resolvable": True, "suspect": False,
                     "heldout_paired": {"gained": 4, "lost": 1, "p_gain": 0.01}},
}


class FakeJobStore:
    def __init__(self, doc: dict | None) -> None:
        self.doc = doc

    async def get_graph_doc(self, thread_id: str) -> dict | None:
        return self.doc

    async def list_latest_nodes_by_tab(self, **_: Any) -> list:
        return []


def fake_sweeps(row: dict | None, results: dict | None) -> Any:
    async def get_run(_: str) -> dict | None:
        return row

    async def get_results(_: str, **__: Any) -> dict | None:
        return results

    async def manager() -> Any:
        return SimpleNamespace(_store=SimpleNamespace(get_run=get_run), get_results=get_results)

    return manager


def use_good_run(monkeypatch: pytest.MonkeyPatch, workspace: Path) -> None:
    row = {**GOOD_ROW, "ws_abs": str(workspace)}
    monkeypatch.setattr(presets_api, "get_sweep_manager", fake_sweeps(row, GOOD_RESULTS))


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    ws = tmp_path / "ws"
    ws.mkdir()
    asyncio.run(seed_thread(state_db.get_thread_store(), "t-main", ws))
    yield ws
    asyncio.run(state_db.aclose_stores())


@pytest.fixture
def client(workspace: Path) -> TestClient:
    app = FastAPI()
    app.add_middleware(ThreadWriteGate)
    app.include_router(presets_api.router)
    app.include_router(templates_api.router)
    return TestClient(app)


def issue(scope: str, preset_id: str, ws: Path, *, kind: str = "param_preset") -> None:
    if kind == "param_preset":
        ev = pe.PresetEvidence(
            source="autosearch", run_id="sw-1", thread_id="t-main", verified_at="2026-11-26T10:00:00Z",
            validation="holdout", metrics=(pe.PresetMetric(
                id="proteoform_pass_count", value=12, constraint={"fdr": 0.01, "level": "proteoform"}),),
            heldout_paired={"gained": 4, "lost": 1, "p_gain": 0.01})
        spec = ps.PresetIssueInput(kind=kind, preset_id=preset_id, scope=scope, label="l", description="d",
                                   evidence=ev, tool_configs={"toppic": {"mass_error_tolerance": 10}})
    else:
        spec = ps.PresetIssueInput(kind=kind, preset_id=preset_id, scope=scope, label="l", description="d",
                                   evidence=WORKFLOW_EVIDENCE, tab=TAB)
    ps.issue_preset(spec, workspace_root=ws)


def autosearch_body(**over: Any) -> dict:
    return {"thread_id": "t-main", "scope": "global", "source": "autosearch", "run_id": "sw-1",
            "id": "tuned-1", "label": "Tuned", "description": "holdout tuned", **over}


def test_post_without_the_evidence_gate_is_422(client, workspace, monkeypatch) -> None:
    bad = {**GOOD_ROW, "state": "RUNNING", "ws_abs": str(workspace)}
    monkeypatch.setattr(presets_api, "get_sweep_manager", fake_sweeps(bad, GOOD_RESULTS))
    r = client.post("/api/presets", json=autosearch_body())
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == "EVIDENCE_NOT_ELIGIBLE"
    monkeypatch.setattr(presets_api, "get_job_store", lambda: FakeJobStore({"tabs": [TAB]}))
    r = client.post("/api/presets", json={"thread_id": "t-main", "scope": "workspace", "source": "workflow_run",
                                          "id": "wf-1", "label": "W", "description": "d", "tab_id": "tab-1"})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == "EVIDENCE_NOT_ELIGIBLE"
    assert ps.list_presets(workspace_root=workspace) == []


def test_post_issues_a_param_preset_then_list_toggle_delete(client, workspace, monkeypatch) -> None:
    use_good_run(monkeypatch, workspace)
    r = client.post("/api/presets", json=autosearch_body())
    assert r.status_code == 200, r.text
    assert r.json()["kind"] == "param_preset" and r.json()["scope"] == "global"
    assert r.json()["tool_configs"] == {"toppic": {"mass_error_tolerance": 10}}
    assert client.post("/api/presets", json=autosearch_body()).status_code == 409
    listed = client.get("/api/presets?thread_id=t-main").json()["presets"]
    assert [(p["id"], p["scope"]) for p in listed] == [("tuned-1", "global")]
    r = client.patch("/api/presets/global/tuned-1?thread_id=t-main", json={"enabled": False})
    assert r.status_code == 200 and r.json()["enabled"] is False
    assert client.delete("/api/presets/global/tuned-1?thread_id=t-main").status_code == 200
    assert client.get("/api/presets?thread_id=t-main").json()["presets"] == []
    assert client.delete("/api/presets/global/tuned-1?thread_id=t-main").status_code == 404


def test_post_issues_a_workflow_template_from_the_thread_tab(client, workspace, monkeypatch) -> None:
    monkeypatch.setattr(presets_api, "get_job_store", lambda: FakeJobStore({"tabs": [TAB]}))
    monkeypatch.setattr(pe, "extract_workflow_evidence", lambda *a, **k: WORKFLOW_EVIDENCE)
    r = client.post("/api/presets", json={"thread_id": "t-main", "scope": "workspace", "source": "workflow_run",
                                          "id": "wf-1", "label": "W", "description": "d", "tab_id": "tab-1"})
    assert r.status_code == 200, r.text
    assert (workspace / ".msryzen" / "presets" / "wf-1.yaml").is_file()
    assert r.json()["kind"] == "workflow_template"


@pytest.mark.parametrize("bad", ["../x", "..x", "Up", "a b", "x" * 65])
def test_a_path_traversal_id_is_400(client, workspace, monkeypatch, bad) -> None:
    use_good_run(monkeypatch, workspace)
    r = client.post("/api/presets", json=autosearch_body(id=bad))
    assert r.status_code == 400, r.text
    assert r.json()["detail"]["code"] == "PRESET_BAD_ID"
    if "/" not in bad:
        assert client.delete(f"/api/presets/global/{bad}").status_code == 400
        assert client.patch(f"/api/presets/global/{bad}", json={"enabled": True}).status_code == 400
    assert not (workspace.parent / "global-presets").exists()
    assert not any(workspace.parent.rglob("x.yaml"))


def test_a_bad_scope_is_400(client) -> None:
    assert client.delete("/api/presets/team/some-id").status_code == 400
    assert client.post("/api/presets", json=autosearch_body(scope="team")).status_code == 400


@pytest.mark.parametrize("method,path,body", [
    ("POST", "/api/presets", None),
    ("PATCH", "/api/presets/global/some-id", {"enabled": False}),
    ("DELETE", "/api/presets/global/some-id", None),
])
def test_demo_mode_refuses_every_preset_write(client, monkeypatch, method, path, body) -> None:
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", "1")
    r = client.request(method, path, json=body if body is not None else autosearch_body())
    assert r.status_code == 403, r.text
    assert r.json()["code"] == "DEMO_SETTINGS_READ_ONLY"
    assert client.get("/api/presets").status_code == 200


def test_the_same_id_in_both_scopes_is_addressed_by_scope(client, workspace) -> None:
    issue("workspace", "shared-id", workspace)
    issue("global", "shared-id", workspace)
    listed = client.get("/api/presets?thread_id=t-main").json()["presets"]
    assert sorted((p["scope"], p["id"]) for p in listed) == [("global", "shared-id"), ("workspace", "shared-id")]
    assert client.delete("/api/presets/workspace/shared-id?thread_id=t-main").status_code == 200
    left = client.get("/api/presets?thread_id=t-main").json()["presets"]
    assert [(p["scope"], p["id"]) for p in left] == [("global", "shared-id")]
    assert client.delete("/api/presets/workspace/shared-id?thread_id=t-main").status_code == 404
    assert client.get("/api/presets?thread_id=t-main&scope=global").json()["presets"][0]["scope"] == "global"


@pytest.mark.parametrize("belongs", [True, False])
def test_post_and_the_results_view_agree_on_a_workspace_dependent_run(
    client, workspace, monkeypatch, tmp_path, belongs,
) -> None:
    """The eligibility the UI reads from the results is the one POST enforces, for the same workspace."""
    row = {**GOOD_ROW, "ws_abs": str(workspace if belongs else tmp_path / "elsewhere")}
    seen: list[Any] = []

    async def get_run(_: str) -> dict:
        return row

    async def get_results(_: str, *, workspace_root: Any = None) -> dict:
        seen.append(workspace_root)
        return pe.attach_autosearch_eligibility(row, dict(GOOD_RESULTS), workspace_root=workspace_root)

    async def manager() -> Any:
        return SimpleNamespace(_store=SimpleNamespace(get_run=get_run), get_results=get_results)

    monkeypatch.setattr(presets_api, "get_sweep_manager", manager)
    r = client.post("/api/presets", json=autosearch_body())
    assert seen and seen[-1] == str(workspace), seen
    shown = asyncio.run(get_results("sw-1", workspace_root=str(workspace)))
    assert shown["preset_eligible"] is belongs
    assert r.status_code == (200 if belongs else 422), r.text


@pytest.mark.parametrize("belongs", [True, False])
def test_the_ui_results_route_and_post_agree_for_a_stored_run_row(workspace, monkeypatch, tmp_path, belongs) -> None:
    """A stored sweep row has no ws_abs; the results route must still say what POST will enforce."""
    out = (workspace if belongs else tmp_path / "elsewhere") / ".msryzen" / "runs" / "sw-1"
    row = {k: v for k, v in GOOD_ROW.items()} | {"outputs_dir": str(out)}
    assert "ws_abs" not in row
    seen: list[Any] = []

    async def get_run(_: str) -> dict:
        return row

    async def get_results(_: str, *, workspace_root: Any = None) -> dict:
        seen.append(workspace_root)
        return pe.attach_autosearch_eligibility(row, dict(GOOD_RESULTS), workspace_root=workspace_root)

    async def manager() -> Any:
        return SimpleNamespace(_store=SimpleNamespace(get_run=get_run), get_results=get_results)

    monkeypatch.setattr(presets_api, "get_sweep_manager", manager)
    monkeypatch.setattr(sweeps_api, "get_sweep_manager", manager)
    app = FastAPI()
    app.add_middleware(ThreadWriteGate)
    app.include_router(presets_api.router)
    app.include_router(sweeps_api.router)
    c = TestClient(app)
    shown = c.get("/autosearch/sw-1/results", params={"thread_id": "t-main"}).json()
    posted = c.post("/api/presets", json=autosearch_body())
    assert seen == [str(workspace), str(workspace)], seen
    assert shown["preset_eligible"] is belongs
    assert posted.status_code == (200 if belongs else 422), posted.text


@pytest.mark.asyncio
async def test_the_agent_report_view_reads_results_for_the_threads_workspace(workspace, monkeypatch, tmp_path) -> None:
    from unittest.mock import AsyncMock

    from topdown_agent.agent.tools import sweep as sweep_tools
    from topdown_agent.runtime.experimentalist import agent_bridge

    seen: list[Any] = []

    class FakeManager:
        def __init__(self, **_: Any) -> None: ...

        async def get_status(self, run_id: str) -> dict:
            return {"state": "RUNNING", "outputs_dir": str(tmp_path / "out")}

        async def get_results(self, run_id: str, *, workspace_root: Any = None) -> None:
            seen.append(workspace_root)

    monkeypatch.setattr(agent_bridge, "SweepManager", FakeManager)
    adapter = SimpleNamespace(
        _jm=SimpleNamespace(_store=SimpleNamespace(_db_path=tmp_path / "s.db")), _workspace_root=tmp_path,
        get_workspace_for_thread=AsyncMock(return_value=SimpleNamespace(root=workspace)))
    tool = next(t for t in sweep_tools.build_sweep_tools(adapter) if t.name == "inspect_autosearch")
    await tool.ainvoke({"run_id": "sw-1", "view": "report"}, {"configurable": {"thread_id": "t-main"}})
    assert seen == [str(workspace)], seen


def _run_nodes(search_inputs: dict) -> list[dict]:
    """The completed run behind TAB, whose search step recorded `search_inputs` as its explicit bindings."""
    facts = {"execution": {"facts": {"features": {"count": 9}}}}
    return [
        {"node_id": "n-deconv", "tool": "topfd", "status": "COMPLETED", "params": {"ms_one_sn_ratio": 2.5},
         "parent_node_ids": [], "finished_at": "2026-11-26T10:00:00Z",
         "metadata": {"workflow_step_id": "deconv", "input_bindings": {"spectra": {"from": "workflow.raw"}}, **facts}},
        {"node_id": "n-search", "tool": "toppic", "status": "COMPLETED", "params": {"mass_error_tolerance": 10},
         "parent_node_ids": ["n-deconv"], "finished_at": "2026-11-26T10:01:00Z",
         "metadata": {"workflow_step_id": "search", "input_bindings": search_inputs, **facts}},
    ]


class _RunJobStore(FakeJobStore):
    def __init__(self, nodes: list[dict]) -> None:
        super().__init__({"tabs": [TAB]})
        self.nodes = nodes

    async def list_latest_nodes_by_tab(self, **_: Any) -> list:
        return self.nodes


_TAB_BINDINGS = TAB["steps"][1]["inputs"]
_ISSUE = ("/api/presets", {"thread_id": "t-main", "scope": "workspace", "source": "workflow_run", "id": "wf-1",
                           "label": "W", "description": "d", "tab_id": "tab-1"})
_SAVE = ("/api/templates/wf-1", {"thread_id": "t-main", "scope": "workspace", "tab_id": "tab-1"})


@pytest.mark.parametrize("url, body", [_ISSUE, _SAVE], ids=["post-presets", "post-templates"])
def test_a_run_with_other_bindings_than_the_canvas_is_refused_and_writes_nothing(
        client, workspace, monkeypatch, url, body) -> None:
    other = {**_TAB_BINDINGS, "msalign": {"from": "deconv.msalign"}}
    monkeypatch.setattr(presets_api, "get_job_store", lambda: _RunJobStore(_run_nodes(other)))
    r = client.post(url, json=body)
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == "EVIDENCE_NOT_ELIGIBLE"
    assert ps.list_presets(workspace_root=workspace) == []


@pytest.mark.parametrize("url, body", [_ISSUE, _SAVE], ids=["post-presets", "post-templates"])
def test_a_run_with_the_canvas_bindings_is_issued(client, workspace, monkeypatch, url, body) -> None:
    monkeypatch.setattr(presets_api, "get_job_store", lambda: _RunJobStore(_run_nodes(_TAB_BINDINGS)))
    r = client.post(url, json=body)
    assert r.status_code == 200, r.text
    assert [p.id for p in ps.list_presets(workspace_root=workspace)] == ["wf-1"]


def test_a_thread_without_a_workspace_is_not_eligible_in_results_and_refused_by_post(
    workspace, monkeypatch, tmp_path,
) -> None:
    row = {**GOOD_ROW, "thread_id": "t-none", "outputs_dir": str(workspace / ".msryzen" / "runs" / "sw-1")}

    async def get_run(_: str) -> dict:
        return row

    async def get_results(_: str, *, workspace_root: Any = None) -> dict:
        return pe.attach_autosearch_eligibility(row, dict(GOOD_RESULTS), workspace_root=workspace_root)

    async def manager() -> Any:
        return SimpleNamespace(_store=SimpleNamespace(get_run=get_run), get_results=get_results)

    monkeypatch.setattr(presets_api, "get_sweep_manager", manager)
    monkeypatch.setattr(sweeps_api, "get_sweep_manager", manager)
    app = FastAPI()
    app.add_middleware(ThreadWriteGate)
    app.include_router(presets_api.router)
    app.include_router(sweeps_api.router)
    c = TestClient(app)
    shown = c.get("/autosearch/sw-1/results").json()
    assert shown["preset_eligible"] is False and "no workspace selected" in shown["preset_ineligible_reason"]
    posted = c.post("/api/presets", json=autosearch_body(thread_id="t-none"))
    assert 400 <= posted.status_code < 500, posted.text
