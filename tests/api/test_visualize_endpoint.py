"""POST /visualize — the button's half.

The endpoint is plumbing: what it must get right is that it refuses what it
cannot do (unknown node, unfinished node, a tool with no viewer) without ever
calling the viewer, and that when it does call it, it hands over the same plan
the agent's tool would. So the viewer client is stubbed and the assertions are
about *what was asked of it*.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.api.conftest import portal_run
from topdown_agent.service import viewer_client as vc
from topdown_agent.workspace import layout


@pytest.fixture
def viewer(monkeypatch):
    asked: list[dict] = []

    def prepare(*, candidates, slug, name, **kw):
        asked.append({"candidates": list(candidates), "slug": slug, "name": name})
        return {"slug": slug, "url": f"https://viewer.example.org:443/datasets/{slug}",
                "views": [{"id": "td.prsms", "title": "Top-Down PrSMs",
                           "url": f"https://viewer.example.org:443/datasets/{slug}/prsm/prsms"}],
                "counts": {"prsms": 131}}

    monkeypatch.setattr(vc, "prepare", prepare)
    return asked


def save_node(tmp_path, **kw) -> str:
    """Put one node in the store the way a settled run leaves it."""
    from topdown_agent.api.deps import get_job_store, get_thread_store
    from topdown_agent.runtime.models import NodeFact

    store = get_job_store()
    node = NodeFact(root_id=kw["node_id"], parent_node_id=None, **kw)

    async def _go():
        threads = get_thread_store()
        await threads.initialize()
        await threads.set_workspace("t1", str(tmp_path))
        await store.ensure_lineage_root(node.root_id, str(tmp_path), thread_id="t1")
        await store.insert_node(node)
    portal_run(_go)
    return node.node_id


def test_an_unknown_node_is_a_404_and_never_reaches_the_viewer(api_client, viewer):
    r = api_client.post("/visualize", json={"node_id": "does-not-exist"})
    assert r.status_code == 404
    assert viewer == []


def test_a_node_that_has_not_finished_is_refused(api_client, viewer, tmp_path):
    save_node(tmp_path, node_id="n-running", job_group_id=None, tool="toppic",
              status="RUNNING", output_dir=str(tmp_path))
    r = api_client.post("/visualize", json={"node_id": "n-running"})
    assert r.status_code == 400
    assert viewer == []


def test_a_tool_with_no_viewer_answers_with_a_reason_not_an_error(
        api_client, viewer, tmp_path):
    save_node(tmp_path, node_id="n-fragger", job_group_id="grp",
              tool="msfragger-closed", status="COMPLETED",
              output_dir=str(tmp_path / "grp" / "msfragger"))
    r = api_client.post("/visualize", json={"node_id": "n-fragger"})
    assert r.status_code == 200
    assert r.json()["viewable"] is False
    assert r.json()["reason"]
    assert viewer == []


def test_a_finished_toppic_step_comes_back_as_a_link(api_client, viewer, tmp_path):
    from topdown_agent.runtime.models import InputSpec, InputType

    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run" / "td__99" / "toppic"
    mzml = out.parent / "msconvert" / "s1.mzML"
    mzml.parent.mkdir(parents=True)
    mzml.write_bytes(b"<mzML/>")
    (out.parent / "topfd").mkdir()  # the run layout the viewer ingests as-is
    save_node(tmp_path, node_id="n-toppic", job_group_id="99", tool="toppic",
              status="COMPLETED", output_dir=str(out),
              inputs=[InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="s1")])
    r = api_client.post("/visualize", json={"node_id": "n-toppic"})
    assert r.status_code == 200
    body = r.json()
    assert body["viewable"] is True
    assert body["url"] == "https://viewer.example.org:443/datasets/node-n-toppic"
    assert body["views"][0]["id"] == "td.prsms"

    # Same plan the agent's tool builds: run directory first, then the step's own.
    (call,) = viewer
    assert call["slug"] == "node-n-toppic"
    assert Path(call["candidates"][0][0]).name == "td__99"
    assert any(Path(p).name == "toppic" for p, _ in call["candidates"])


def test_a_viewer_that_cannot_be_reached_is_a_502_with_its_code(
        api_client, monkeypatch, tmp_path):
    def unreachable(**kw):
        raise vc.ViewerError("连不上可视化服务", code="VIEWER_UNREACHABLE", retryable=True)
    monkeypatch.setattr(vc, "prepare", unreachable)

    save_node(tmp_path, node_id="n-mz", job_group_id=None, tool="msconvert",
              status="COMPLETED", output_dir=str(tmp_path / "msconvert"))
    r = api_client.post("/visualize", json={"node_id": "n-mz"})
    assert r.status_code == 502
    assert r.json()["code"] == "VIEWER_UNREACHABLE"


# ── TopPIC: the viewer must get the mzML the run actually used ───────────────

def _toppic_chain(tmp_path, *, mzml_name, mzml_in_group):
    """msconvert(optional) -> topfd -> toppic as a settled run leaves it.

    The spectra are the raw input of topfd; where they live is the point.
    """
    from topdown_agent.runtime.models import InputSpec, InputType

    group = tmp_path / layout.PRODUCT_RUNS_DIR / "run" / "td__7"
    spectra = (group / "msconvert" if mzml_in_group else tmp_path / "ws") / mzml_name
    spectra.parent.mkdir(parents=True)
    spectra.write_bytes(b"<mzML/>")
    topfd_out = group / "topfd"
    topfd_out.mkdir(parents=True)
    msalign = topfd_out / "s1_ms2.msalign"
    msalign.write_text("BEGIN IONS\nEND IONS\n")
    toppic_out = group / "toppic"
    toppic_out.mkdir(parents=True)
    prsm = toppic_out / "s1_ms2_toppic_prsm.tsv"
    prsm.write_text("a\tb\n")

    def spec(path, src=None):
        return InputSpec(path=str(path), input_type=InputType.PRIMARY,
                         name=Path(path).stem, source_node_id=src)

    save_node(tmp_path, node_id="n-topfd", job_group_id="7", tool="topfd",
              status="COMPLETED", output_dir=str(topfd_out),
              output_files=[str(msalign)], inputs=[spec(spectra)])
    save_node(tmp_path, node_id="n-toppic2", job_group_id="7", tool="toppic",
              status="COMPLETED", output_dir=str(toppic_out),
              output_files=[str(prsm)], inputs=[spec(msalign, "n-topfd")])
    return group, spectra


def test_toppic_gets_the_recorded_mzml_even_when_it_is_not_in_the_group_dir(
        api_client, viewer, tmp_path):
    group, spectra = _toppic_chain(tmp_path, mzml_name="s1.mzML", mzml_in_group=False)
    r = api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert r.status_code == 200 and r.json()["viewable"] is True
    (call,) = viewer
    offered = Path(call["candidates"][0][0])
    assert offered != group
    assert (offered / "msconvert" / "s1.mzML").is_file()
    assert (offered / "topfd" / "s1_ms2.msalign").is_file()
    assert (offered / "toppic" / "s1_ms2_toppic_prsm.tsv").is_file()


def test_toppic_staging_is_reused_not_rebuilt(api_client, viewer, tmp_path):
    _toppic_chain(tmp_path, mzml_name="s1.mzML", mzml_in_group=False)
    api_client.post("/visualize", json={"node_id": "n-toppic2"})
    staged = Path(viewer[0]["candidates"][0][0])
    marker = staged / "toppic" / "marker"
    marker.write_text("x")
    api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert marker.exists()


def test_toppic_with_the_mzml_already_in_the_group_dir_is_offered_the_group_dir(
        api_client, viewer, tmp_path):
    group, _ = _toppic_chain(tmp_path, mzml_name="s1.mzML", mzml_in_group=True)
    r = api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert r.status_code == 200
    (call,) = viewer
    assert Path(call["candidates"][0][0]) == group


def test_toppic_whose_records_hold_no_mzml_gets_a_written_reason_not_a_502(
        api_client, viewer, tmp_path):
    _toppic_chain(tmp_path, mzml_name="s1.mzXML", mzml_in_group=False)
    r = api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert r.status_code == 200
    body = r.json()
    assert body["viewable"] is False
    assert "mzML" in body["reason"]
    assert viewer == []


def test_toppic_whose_recorded_mzml_is_gone_gets_a_written_reason(
        api_client, viewer, tmp_path):
    _, spectra = _toppic_chain(tmp_path, mzml_name="s1.mzML", mzml_in_group=False)
    spectra.unlink()
    r = api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert r.status_code == 200 and r.json()["viewable"] is False
    assert viewer == []


def test_toppic_outside_the_viewer_root_returns_a_path_refusal(
        api_client, monkeypatch, tmp_path):
    from tests.service.test_viewer_client import FakeViewer

    _toppic_chain(tmp_path, mzml_name="s1.mzML", mzml_in_group=False)
    viewer = FakeViewer()
    raw_error = (r"'D:\work\.msryzen\runs\r1\.viewer-stage\n-toppic2' is not in the subpath of "
                 r"'C:\Users\user\project'")

    def outside_root(method, url, payload=None, timeout=30.0):
        status, body = viewer(method, url, payload, timeout)
        if method == "POST" and url.endswith("/imports"):
            assert ".viewer-stage" in payload["source_path"]
            viewer.jobs[body["job_id"]] = {"status": "failed", "error": raw_error}
        return status, body

    monkeypatch.setattr(vc, "_request", outside_root)
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://127.0.0.1:7004")
    response = api_client.post("/visualize", json={"node_id": "n-toppic2"})
    assert response.status_code == 403, response.text
    assert response.json()["code"] == "IMPORT_PATH_OUTSIDE_ROOT"
    assert "表格" in response.json()["error"]
    assert "C:\\Users" not in response.text and "subpath" not in response.text
    assert viewer.job_seq == 1


# ── Hub, saved recipe fallback & format adaptation endpoints ─────────────────

def test_visualize_hub_endpoint_returns_viewer_hub_status(api_client, monkeypatch):
    monkeypatch.setattr(
        vc,
        "viewer_hub_info",
        lambda: {
            "available": True,
            "base_url": "https://viewer.example.org:443",
            "datasets_url": "https://viewer.example.org:443/datasets",
            "agent_cases_url": "https://viewer.example.org:443/agent-import-cases",
            "agent_import_enabled": True,
            "recipe_count": 2,
        },
    )
    r = api_client.get("/visualize/hub")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["datasets_url"] == "https://viewer.example.org:443/datasets"
    assert body["recipe_count"] == 2


def test_visualize_falls_back_to_saved_recipe_or_reports_can_adapt(api_client, monkeypatch, tmp_path):
    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "bu__2" / "diann"
    out.mkdir(parents=True)
    report = out / "report.tsv"
    report.write_text("Protein.Group\nP1\n")
    save_node(
        tmp_path,
        node_id="n-diann",
        job_group_id="2",
        tool="diann",
        status="COMPLETED",
        output_dir=str(out),
        output_files=[str(report)],
    )
    monkeypatch.setenv("VIEWER_TD_URL", "http://127.0.0.1:7004")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")

    # Case 1: No recipe yet, but agent import is enabled -> viewable=False, can_adapt=True
    monkeypatch.setattr(vc, "probe_node_recipe_and_adapt", lambda _node: (None, True))
    r1 = api_client.post("/visualize", json={"node_id": "n-diann"})
    assert r1.status_code == 200
    assert r1.json()["viewable"] is False and r1.json()["can_adapt"] is True

    # Case 2: Saved recipe exists -> deterministically imports via prepare_with_recipe
    recipe = {"recipe_id": "diann-tsv", "name": "DIA-NN TSV", "version": 1}
    monkeypatch.setattr(vc, "probe_node_recipe_and_adapt", lambda _node: (recipe, False))
    monkeypatch.setattr(
        vc,
        "prepare_with_recipe",
        lambda *, recipe, source_path, name, **kw: {
            "slug": "bu-diann",
            "url": "https://viewer.example.org:443/datasets/bu-diann",
            "name": name,
            "views": [{"id": "bu.proteins", "title": "Proteins", "url": "https://viewer.example.org:443/datasets/bu-diann/proteins"}],
            "counts": {"proteins": 42},
            "via_recipe": {"recipe_id": recipe["recipe_id"], "name": recipe["name"], "version": 1},
        },
    )
    r2 = api_client.post("/visualize", json={"node_id": "n-diann"})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["viewable"] is True
    assert body2["url"] == "https://viewer.example.org:443/datasets/bu-diann"
    assert body2["via_recipe"]["recipe_id"] == "diann-tsv"


def test_visualize_adapt_endpoint_creates_case_and_enforces_validation(api_client, monkeypatch, tmp_path):
    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "bu__3" / "msfragger"
    out.mkdir(parents=True)
    psm = out / "psm.tsv"
    psm.write_text("Peptide\nPEPTIDER\n")
    save_node(
        tmp_path,
        node_id="n-frag-adapt",
        job_group_id="3",
        tool="msfragger-closed",
        status="COMPLETED",
        output_dir=str(out),
        output_files=[str(psm)],
    )

    captured: list[dict] = []

    def fake_start(**kw):
        captured.append(kw)
        return {
            "case_id": "case-77",
            "status": "CREATED",
            "version": 1,
            "format_name": kw["format_name"],
            "data_type": kw["data_type"],
            "url": "https://viewer.example.org:443/agent-import-cases/case-77",
            "cases_url": "https://viewer.example.org:443/agent-import-cases",
        }

    monkeypatch.setattr(vc, "start_format_adaptation", fake_start)

    # Validation: must provide exactly one of node_id or source_path
    assert api_client.post("/visualize/adapt", json={}).status_code == 400
    assert api_client.post("/visualize/adapt", json={"node_id": "n-frag-adapt", "source_path": str(out)}).status_code == 400

    # Success via node_id
    r = api_client.post("/visualize/adapt", json={"node_id": "n-frag-adapt"})
    assert r.status_code == 201
    body = r.json()
    assert body["ok"] is True
    assert body["case_id"] == "case-77"
    assert body["url"] == "https://viewer.example.org:443/agent-import-cases/case-77"
    assert captured[0]["format_name"] == "msfragger-closed"
    assert captured[0]["data_type"] == "BOTTOM_UP"


def test_visualize_and_adapt_endpoints_map_stage_timeout_to_504(api_client, monkeypatch, tmp_path):
    from topdown_agent.service import viewer_stage as vs

    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "td__88" / "toppic"
    out.mkdir(parents=True)
    mzml = out.parent / "msconvert" / "s1.mzML"
    mzml.parent.mkdir(parents=True)
    mzml.write_bytes(b"<mzML/>")
    save_node(
        tmp_path,
        node_id="n-timeout",
        job_group_id="88",
        tool="toppic",
        status="COMPLETED",
        output_dir=str(out),
    )

    async def fake_stage_adapt_timeout(*args, **kwargs):
        return None, vs.STAGE_TIMEOUT_REASON

    async def fake_plan_import_timeout(*args, **kwargs):
        return [], vs.STAGE_TIMEOUT_REASON

    monkeypatch.setattr(vs, "stage_for_adaptation", fake_stage_adapt_timeout)
    monkeypatch.setattr(vs, "plan_import", fake_plan_import_timeout)

    r1 = api_client.post("/visualize/adapt", json={"node_id": "n-timeout"})
    assert r1.status_code == 504
    assert r1.json()["code"] == "STAGE_TIMEOUT"

    r2 = api_client.post("/visualize", json={"node_id": "n-timeout"})
    assert r2.status_code == 504
    assert r2.json()["code"] == "STAGE_TIMEOUT"

    def fake_validate_timeout(*args, **kwargs):
        raise vs.StageTimeoutError(vs.STAGE_TIMEOUT_REASON)

    monkeypatch.setattr(vs, "validate_source_directory", fake_validate_timeout)
    r3 = api_client.post(
        "/visualize/adapt",
        json={"source_path": str(out), "thread_id": "t1"},
    )
    assert r3.status_code == 504
    assert r3.json()["code"] == "STAGE_TIMEOUT"


def test_visualize_adapt_refuses_a_path_with_a_nul_byte_as_invalid_input(api_client):
    r = api_client.post("/visualize/adapt", json={"source_path": "data\x00/results", "thread_id": "t1"})
    assert r.status_code == 400
    assert r.json()["code"] == "INVALID_ARGUMENT"


def _stub_start(monkeypatch, captured: list[dict]) -> None:
    def fake_start(**kw):
        captured.append(kw)
        return {"case_id": "case-88", "status": "CREATED", "version": 1,
                "format_name": kw["format_name"], "data_type": kw["data_type"],
                "url": "https://viewer.example.org:443/agent-import-cases/case-88",
                "cases_url": "https://viewer.example.org:443/agent-import-cases"}

    monkeypatch.setattr(vc, "start_format_adaptation", fake_start)


def _registered_cases(tmp_path, thread_id: str = "t1") -> list[str]:
    import json

    path = tmp_path / layout.THREADS_DIR / thread_id / "adaptation-cases.json"
    return json.loads(path.read_text())["case_ids"] if path.exists() else []


def test_a_case_made_by_the_button_from_a_node_is_recorded_for_the_session(api_client, monkeypatch, tmp_path):
    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "bu__3" / "msfragger"
    out.mkdir(parents=True)
    psm = out / "psm.tsv"
    psm.write_text("Peptide\nPEPTIDER\n")
    save_node(tmp_path, node_id="n-case-node", job_group_id="3", tool="msfragger-closed",
              status="COMPLETED", output_dir=str(out), output_files=[str(psm)])
    _stub_start(monkeypatch, [])

    r = api_client.post("/visualize/adapt", json={"node_id": "n-case-node"})

    assert r.status_code == 201
    assert _registered_cases(tmp_path) == ["case-88"]


def test_a_case_made_by_the_button_from_a_path_is_staged_first_and_recorded(api_client, monkeypatch, tmp_path):
    from topdown_agent.service import viewer_stage as vs

    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "bu__3" / "msfragger"
    out.mkdir(parents=True)
    (out / "psm.tsv").write_text("Peptide\nPEPTIDER\n")
    save_node(tmp_path, node_id="n-case-path", job_group_id="3", tool="msfragger-closed",
              status="COMPLETED", output_dir=str(out))
    captured: list[dict] = []
    _stub_start(monkeypatch, captured)
    staged_calls: list[str] = []
    linkfree = str(tmp_path / "stage" / "source")

    async def fake_stage_path(path, scope=None):
        staged_calls.append(path)
        return linkfree, None

    monkeypatch.setattr(vs, "validate_source_directory", lambda path, scope: str(out))
    monkeypatch.setattr(vs, "stage_path_for_adaptation", fake_stage_path)

    r = api_client.post("/visualize/adapt", json={"source_path": str(out), "thread_id": "t1"})

    assert r.status_code == 201
    assert staged_calls == [str(out)]
    assert captured[0]["source_path"] == linkfree
    assert _registered_cases(tmp_path) == ["case-88"]


def test_a_path_that_cannot_be_staged_never_reaches_the_viewer(api_client, monkeypatch, tmp_path):
    from topdown_agent.service import viewer_stage as vs

    out = tmp_path / layout.PRODUCT_RUNS_DIR / "run1" / "bu__3" / "msfragger"
    out.mkdir(parents=True)
    save_node(tmp_path, node_id="n-case-nostage", job_group_id="3", tool="msfragger-closed",
              status="COMPLETED", output_dir=str(out))
    captured: list[dict] = []
    _stub_start(monkeypatch, captured)

    async def fake_stage_path(path, scope=None):
        return None, vs.STAGE_TIMEOUT_REASON

    monkeypatch.setattr(vs, "validate_source_directory", lambda path, scope: str(out))
    monkeypatch.setattr(vs, "stage_path_for_adaptation", fake_stage_path)

    r = api_client.post("/visualize/adapt", json={"source_path": str(out), "thread_id": "t1"})

    assert r.status_code == 504
    assert captured == []
