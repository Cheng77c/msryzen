"""P4-C1: GET /node-artifacts and /node-output paging."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.service import viewer_client as vc  # noqa: F401  (import side: none)


def save_node(tmp_path: Path, **kw) -> str:
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact

    store = get_job_store()
    node = NodeFact(root_id=kw.get("root_id", kw["node_id"]), parent_node_id=None, **{
        k: v for k, v in kw.items() if k != "root_id"})

    async def _go():
        await seed_thread(store, "t-1")
        await store.ensure_lineage_root(node.root_id, str(tmp_path), thread_id="t-1")
        await store.insert_node(node)
    portal_run(_go)
    return node.node_id


def _toppic(tmp_path: Path, node_id="n-top", **kw) -> tuple[str, Path, Path]:
    out = tmp_path / "jobs" / "td__1" / "toppic"
    out.mkdir(parents=True, exist_ok=True)
    prsm = out / "s_toppic_prsm.tsv"
    prsm.write_text("a\tb\n1\t2\n")
    other = out / "notes.xyz"
    other.write_text("x")
    save_node(tmp_path, node_id=node_id, job_group_id="1", tool="toppic",
              status="COMPLETED", output_dir=str(out),
              output_files=[str(prsm), str(other)], **kw)
    return node_id, prsm, other


def _viewers(art: dict) -> dict[str, dict]:
    return {v["id"]: v for v in art["viewers"]}


def test_artifacts_lists_type_size_and_declared_viewers(api_client, tmp_path):
    nid, prsm, other = _toppic(tmp_path)
    r = api_client.get(f"/node-artifacts?node_id={nid}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["via"] == "own" and body["origin_node_id"] == nid
    by_path = {a["path"]: a for a in body["artifacts"]}
    a = by_path[str(prsm)]
    assert a["type"] == "prsm_tsv" and a["kind"] == "file" and a["size"] == prsm.stat().st_size
    assert [v["id"] for v in a["viewers"]] == ["viewer-td", "facts_table", "table"]
    assert _viewers(a)["viewer-td"]["available"] is True
    # an undeclared file: no type, the plain table only
    o = by_path[str(other)]
    assert o["type"] is None and [v["id"] for v in o["viewers"]] == ["table"]


def test_viewer_td_is_unavailable_with_a_reason_for_a_tool_without_a_view(api_client, tmp_path):
    out = tmp_path / "frag"
    out.mkdir()
    f = out / "x.pepXML"
    f.write_text("<x/>")
    save_node(tmp_path, node_id="n-frag", job_group_id="g", tool="msfragger-closed",
              status="COMPLETED", output_dir=str(out), output_files=[str(f)])
    body = api_client.get("/node-artifacts?node_id=n-frag").json()
    td = [v for a in body["artifacts"] for v in a["viewers"] if v["id"] == "viewer-td"]
    assert all(v["available"] is False and v["reason"] for v in td)


def test_a_missing_file_is_reported_not_viewable(api_client, tmp_path):
    nid, prsm, _ = _toppic(tmp_path, node_id="n-gone")
    prsm.unlink()
    body = api_client.get(f"/node-artifacts?node_id={nid}").json()
    a = next(a for a in body["artifacts"] if a["path"] == str(prsm))
    assert a["kind"] == "missing" and a["size"] is None
    assert _viewers(a)["table"]["available"] is False


def test_unknown_node_is_404(api_client):
    assert api_client.get("/node-artifacts?node_id=ghost").status_code == 404


def test_an_alias_node_is_answered_from_its_origin(api_client, tmp_path):
    nid, prsm, _ = _toppic(tmp_path, node_id="n-orig")
    save_node(tmp_path, node_id="n-alias", job_group_id="1", tool="toppic",
              status="COMPLETED", output_dir=None, output_files=[str(prsm)],
              metadata={"reused_from": nid, "reused_output_dir": str(prsm.parent)})
    body = api_client.get("/node-artifacts?node_id=n-alias").json()
    assert body["via"] == "alias" and body["origin_node_id"] == nid
    a = body["artifacts"][0]
    assert a["type"] == "prsm_tsv" and _viewers(a)["viewer-td"]["available"] is True


def test_an_alias_whose_origin_is_gone_is_empty_not_an_error(api_client, tmp_path):
    save_node(tmp_path, node_id="n-orphan", job_group_id="1", tool="toppic",
              status="COMPLETED", output_dir=None, output_files=[],
              metadata={"reused_from": "vanished"})
    body = api_client.get("/node-artifacts?node_id=n-orphan").json()
    assert body["via"] == "alias" and body["origin_node_id"] is None and body["artifacts"] == []


def test_visualize_follows_an_alias_to_its_origin(api_client, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(vc, "prepare", lambda **kw: asked.append(kw) or {"url": "u", "views": []})
    from topdown_agent.runtime.models import InputSpec, InputType

    mzml = tmp_path / "jobs" / "td__1" / "msconvert" / "s.mzML"
    mzml.parent.mkdir(parents=True)
    mzml.write_bytes(b"<mzML/>")
    (mzml.parent.parent / "topfd").mkdir()  # the run layout the viewer ingests as-is
    nid, prsm, _ = _toppic(tmp_path, node_id="n-o2", inputs=[
        InputSpec(path=str(mzml), input_type=InputType.PRIMARY, name="s")])
    save_node(tmp_path, node_id="n-a2", job_group_id="1", tool="toppic", status="COMPLETED",
              output_dir=None, output_files=[str(prsm)], metadata={"reused_from": nid})
    from topdown_agent.api.deps import get_thread_store
    async def select_workspace():
        threads = get_thread_store()
        await threads.initialize()
        await threads.set_workspace("t-1", str(tmp_path))
    portal_run(select_workspace)
    r = api_client.post("/visualize", json={"node_id": "n-a2"})
    assert r.json()["viewable"] is True
    assert asked[0]["slug"] == "node-n-o2"


# ── /node-output paging ──────────────────────────────────────────────────────

def _table_node(tmp_path: Path, nrows: int, *, crlf=False, node_id="n-tab") -> tuple[str, Path]:
    nl = "\r\n" if crlf else "\n"
    f = tmp_path / f"{node_id}.tsv"
    f.write_bytes((nl.join(["h1\th2"] + [f"r{i}\t{i}" for i in range(nrows)]) + nl).encode())
    save_node(tmp_path, node_id=node_id, job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[str(f)])
    return node_id, f


def _get(c, nid, f, **q):
    qs = "&".join(f"{k}={v}" for k, v in q.items())
    r = c.get(f"/node-output?node_id={nid}&path={f}&{qs}")
    assert r.status_code == 200, r.text
    return r.json()


def test_default_page_is_the_old_head_and_adds_paging_keys(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 10)
    b = _get(api_client, nid, f, lines=3)
    assert b["preview"] == "h1\th2\nr0\t0\nr1\t1"
    assert b["lines_returned"] == 3 and b["offset"] == 0 and b["next_offset"] == 2
    assert b["rows_total"] == 10 and b["rows_total_complete"] is True
    assert b["header_row"] == "h1\th2"


def test_pages_walk_the_table_with_the_header_each_time(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 5)
    seen, off = [], 0
    while off is not None:
        b = _get(api_client, nid, f, lines=3, offset=off)
        assert b["preview"].split("\n")[0] == "h1\th2"
        seen += b["preview"].split("\n")[1:]
        off = b["next_offset"]
    assert seen == [f"r{i}\t{i}" for i in range(5)]


def test_crlf_files_page_the_same_as_lf(api_client, tmp_path):
    n1, f1 = _table_node(tmp_path, 7, crlf=False, node_id="n-lf")
    n2, f2 = _table_node(tmp_path, 7, crlf=True, node_id="n-crlf")
    a = _get(api_client, n1, f1, lines=4, offset=3)
    b = _get(api_client, n2, f2, lines=4, offset=3)
    assert a["preview"] == b["preview"] == "h1\th2\nr3\t3\nr4\t4\nr5\t5"
    assert a["next_offset"] == b["next_offset"] == 6 and a["rows_total"] == b["rows_total"] == 7


def test_the_last_page_has_no_next_and_past_the_end_is_empty(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 4)
    assert _get(api_client, nid, f, lines=3, offset=2)["next_offset"] is None
    b = _get(api_client, nid, f, lines=3, offset=50)
    assert b["next_offset"] is None and b["preview"] == "h1\th2"


def test_header_false_pages_by_raw_line(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 4)
    b = _get(api_client, nid, f, lines=2, offset=1, header="false")
    assert b["preview"] == "r0\t0\nr1\t1" and b["header_row"] is None


def test_a_page_cut_by_the_byte_cap_continues_where_it_stopped(api_client, tmp_path):
    f = tmp_path / "big.tsv"
    row = "x" * 1000
    f.write_text("h\n" + "\n".join(f"{i}{row}" for i in range(500)) + "\n")
    save_node(tmp_path, node_id="n-big", job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[str(f)])
    b = _get(api_client, "n-big", f, lines=500)
    assert b["truncated_bytes"] is True and 0 < b["next_offset"] < 499
    b2 = _get(api_client, "n-big", f, lines=500, offset=b["next_offset"])
    assert b2["preview"].split("\n")[1].startswith(str(b["next_offset"]))


def test_negative_offset_is_400(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 2)
    assert api_client.get(f"/node-output?node_id={nid}&path={f}&offset=-1").status_code == 400


def test_an_alias_node_reads_from_its_origin_directory(api_client, tmp_path, monkeypatch):
    out = tmp_path.parent / (tmp_path.name + "-orig")
    out.mkdir()
    f = out / "r.tsv"
    f.write_text("h\n1\n2\n")
    # tmp_path is STUDIO_WORKSPACE; `out` is outside it, reachable only via reused_output_dir
    save_node(tmp_path, node_id="n-al", job_group_id=None, tool="topfd", status="COMPLETED",
              output_dir=None, output_files=[str(f)],
              metadata={"reused_from": "x", "reused_output_dir": str(out)})
    b = _get(api_client, "n-al", f, lines=3)
    assert b["preview"] == "h\n1\n2"


def test_the_read_runs_off_the_event_loop(api_client, tmp_path, monkeypatch):
    """Guard for blockbuster: the file is opened in a worker thread, not the loop."""
    from topdown_agent.api import node_output as m
    seen = {}
    real = m._read_page

    def spy(*a, **k):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False
        return real(*a, **k)
    monkeypatch.setattr(m, "_read_page", spy)
    nid, f = _table_node(tmp_path, 2)
    _get(api_client, nid, f)
    assert seen["on_loop"] is False


# ── fix1: review follow-ups ──────────────────────────────────────────────────

def test_a_draft_forked_from_an_alias_lists_nothing(api_client, tmp_path):
    nid, prsm, _ = _toppic(tmp_path, node_id="n-o3")
    save_node(tmp_path, node_id="n-draft", job_group_id="1", tool="toppic", status="DRAFT",
              output_dir=None, output_files=[str(prsm)], metadata={"reused_from": nid})
    body = api_client.get("/node-artifacts?node_id=n-draft").json()
    assert body["artifacts"] == [] and body["origin_node_id"] is None


def _one_file_node(tmp_path, name, data: bytes, node_id):
    f = tmp_path / name
    f.write_bytes(data)
    save_node(tmp_path, node_id=node_id, job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[str(f)])
    return f


def test_a_table_with_header_and_one_line_is_a_400_not_a_loop(api_client, tmp_path):
    nid, f = _table_node(tmp_path, 3, node_id="n-l1")
    assert api_client.get(f"/node-output?node_id={nid}&path={f}&lines=1").status_code == 400
    b = _get(api_client, nid, f, lines=1, header="false")
    assert b["preview"] == "h1\th2" and b["next_offset"] == 1  # advances


def test_an_empty_table_has_no_header_and_no_lines(api_client, tmp_path):
    f = _one_file_node(tmp_path, "e.tsv", b"", "n-empty")
    b = _get(api_client, "n-empty", f)
    assert b["header_row"] is None and b["lines_returned"] == 0 and b["next_offset"] is None


def test_a_huge_header_is_an_explicit_error_not_an_empty_page(api_client, tmp_path):
    f = _one_file_node(tmp_path, "h.tsv", b"x" * 300_000 + b"\n1\n", "n-hh")
    r = api_client.get(f"/node-output?node_id=n-hh&path={f}")
    assert r.status_code == 413 and "header" in r.json()["error"]


def test_an_alias_root_cannot_be_escaped_by_dotdot_or_symlink(api_client, tmp_path):
    import os
    base = tmp_path.parent / (tmp_path.name + "-al")
    root = base / "root"
    root.mkdir(parents=True)
    secret = base / "secret.tsv"
    secret.write_text("h\nsecret\n")
    link = root / "link.tsv"
    os.symlink(secret, link)
    dotdot = str(root / ".." / "secret.tsv")
    for i, p in enumerate((str(link), dotdot)):
        save_node(tmp_path, node_id=f"n-esc{i}", job_group_id=None, tool="topfd",
                  status="COMPLETED", output_dir=None, output_files=[p],
                  metadata={"reused_from": "x", "reused_output_dir": str(root)})
        r = api_client.get(f"/node-output?node_id=n-esc{i}&path={p}")
        assert r.status_code == 403, (p, r.text)


def test_a_listed_path_with_a_nul_byte_does_not_500_either_route(api_client, tmp_path):
    bad = str(tmp_path / "x\x00.tsv")
    save_node(tmp_path, node_id="n-nul", job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[bad])
    r = api_client.get("/node-artifacts", params={"node_id": "n-nul"})
    assert r.status_code == 200 and r.json()["artifacts"][0]["kind"] == "missing"
    r = api_client.get("/node-output", params={"node_id": "n-nul", "path": bad})
    assert 400 <= r.status_code < 500, r.text


def test_g4fix1_diann_products_advertise_no_viewer_td(api_client, tmp_path):
    """DIA-NN 1.8 writes report.tsv / report.pg_matrix.tsv, no all_report.parquet, which is
    what the viewer's importer needs: opening them ended in UNSUPPORTED_LAYOUT. What the
    endpoint declares must be what opens."""
    out = tmp_path / "jobs" / "g__1" / "diann"
    out.mkdir(parents=True)
    files = [out / "report.tsv", out / "report.pg_matrix.tsv"]
    for f in files:
        f.write_text("a\tb\n1\t2\n")
    save_node(tmp_path, node_id="n-dia", job_group_id="1", tool="diann", status="COMPLETED",
              output_dir=str(out), output_files=[str(f) for f in files])
    body = api_client.get("/node-artifacts?node_id=n-dia").json()
    assert {a["type"] for a in body["artifacts"]} >= {"diann_pg_matrix"}
    for a in body["artifacts"]:
        assert "viewer-td" not in [v["id"] for v in a["viewers"]], a
        assert "table" in [v["id"] for v in a["viewers"]]
    from topdown_agent.service import viewer_client as vc
    node = type("N", (), {"tool": "diann"})()
    assert vc.no_view_hint(node) != vc._NO_VIEW_DEFAULT          # a specific reason, not the generic one


@pytest.mark.parametrize("path_form", ["short", "path", "extended"])
def test_win32_node_artifacts_long_path_io_seam(tmp_path, monkeypatch, path_form):
    from tests.api.test_workspace_file import _win32_api_seam
    seam = _win32_api_seam(tmp_path, monkeypatch)
    path = getattr(seam, path_form)
    seam.node.output_files = [path]
    with seam.client as client:
        response = client.get("/node-artifacts", params={"node_id": "n-win32"})
    assert response.status_code == 200, response.text
    artifact = response.json()["artifacts"][0]
    assert artifact["path"] == path
    assert artifact["kind"] == "file" and artifact["size"] == 8, (artifact, seam.trace)
    assert _viewers(artifact)["table"]["available"] is True


def test_win32_node_artifacts_final_handle_stays_authorized(tmp_path, monkeypatch):
    from tests.api.test_workspace_file import _win32_api_seam
    seam = _win32_api_seam(tmp_path, monkeypatch)
    seam.node.output_files = [seam.short]
    seam.handle_path = r"C:\other\result.tsv"
    with seam.client as client:
        response = client.get("/node-artifacts", params={"node_id": "n-win32"})
    artifact = response.json()["artifacts"][0]
    assert artifact["kind"] == "missing" and artifact["size"] is None
    assert _viewers(artifact)["table"]["available"] is False


def test_a_directory_is_listed_as_a_directory_and_has_no_body_preview(api_client, tmp_path):
    directory = tmp_path / "directory-artifact"
    directory.mkdir()
    save_node(tmp_path, node_id="n-dir", job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[str(directory)])
    artifact = api_client.get("/node-artifacts", params={"node_id": "n-dir"}).json()["artifacts"][0]
    assert artifact["kind"] == "dir"
    assert _viewers(artifact)["table"]["available"] is False
    response = api_client.get("/node-output", params={"node_id": "n-dir", "path": str(directory)})
    assert response.status_code == 400


def test_a_listed_store_file_outside_all_roots_is_not_stat_authorized(api_client, tmp_path):
    managed = tmp_path.parent / (tmp_path.name + "-managed")
    managed.mkdir()
    target = managed / "jobs.db"
    target.write_text("owned synthetic store file\n")
    save_node(tmp_path, node_id="n-store", job_group_id=None, tool="topfd", status="COMPLETED",
              output_files=[str(target)])
    artifact = api_client.get("/node-artifacts", params={"node_id": "n-store"}).json()["artifacts"][0]
    assert artifact["kind"] == "missing" and artifact["size"] is None
    response = api_client.get("/node-output", params={"node_id": "n-store", "path": str(target)})
    assert response.status_code == 403
