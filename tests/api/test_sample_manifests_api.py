"""P3-A1 through the real routes: import, versions, confirmation, export, the tab reference and what
``plan_run`` does with it."""
from __future__ import annotations

import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _jobs, _thread
from topdown_agent.runtime import sample_manifest_io as sio

TSV = ("file\tsample_key\texperiment\tbio_rep\tdata_type\n"
       "S1.mzML\t样本.一\te1\t1\tDDA\n"
       "S2.mzML\tB2\te1\t2\tDDA\n")


def _make(client: TestClient, ws: Path, names=("S1.mzML", "S2.mzML")) -> list[Path]:
    return [_good(ws, n) for n in names]


def _import(client: TestClient, ws: Path, text: str = TSV, *, commit=True, name="exp1", **kw):
    return client.post("/sample-manifests/import", json={
        "project": str(ws), "text": text, "commit": commit, "name": name, **kw})


def _tab(client: TestClient, tid: str, ref: dict | None, raw_paths=None) -> None:
    tab = {"tab_id": "tab-1", "panel": "bottom-up", "title": "t", "origin": "user",
           "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [], "positions": {}, "runs": [],
           "selection": [], **({"samples": ref} if ref else {}),
           **({"raw_paths": raw_paths} if raw_paths else {})}
    doc = {"schema_version": 3, "active_tab_id": "tab-1", "panel_active": {"top-down": None, "bottom-up": "tab-1"},
           "tabs": [tab], "updated_at": "2026-10-05T00:00:00Z"}
    cur = client.get(f"/graph-docs?thread_id={tid}").json()
    r = client.put("/graph-docs", json={"thread_id": tid, "doc": doc, "base_version": cur["version"]})
    assert r.status_code == 200, r.text


def _ask(client: TestClient, tid: str, path: str, **extra):
    return client.post(path, json={"thread_id": tid, "tab_id": "tab-1", "panel": "bottom-up", **extra})


def test_import_preview_writes_nothing_and_commit_stores_a_confirmed_version(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm1")
    prev = _import(api_client, ws, commit=False).json()
    assert prev["valid"] and prev["format"] == "samples.tsv" and prev["rows"][0]["sample_key"] == "样本.一"
    assert api_client.get("/sample-manifests", params={"project": str(ws)}).json()["manifests"] == []
    r = _import(api_client, ws).json()
    assert r["version"] == 1 and r["status"] == "confirmed" and r["created"]
    [m] = api_client.get("/sample-manifests", params={"project": str(ws)}).json()["manifests"]
    assert m["name"] == "exp1" and m["latest"]["n_rows"] == 2 and m["latest_confirmed_version"] == 1


def test_a_bad_import_is_refused_with_every_row_and_stores_nothing(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm2")
    bad = "file\tsample_key\na.raw\tX\nb.raw\tx\n"
    prev = _import(api_client, ws, bad, commit=False).json()
    assert not prev["valid"] and prev["errors"][0]["code"] == "SAMPLE_KEY_DUPLICATE" and prev["errors"][0]["row"] == 3  # file line (the header is line 1)
    r = _import(api_client, ws, bad)
    assert r.status_code == 400 and r.json()["code"] == "SAMPLE_KEY_DUPLICATE" and r.json()["errors"]
    assert api_client.get("/sample-manifests", params={"project": str(ws)}).json()["manifests"] == []


def test_import_export_agree_field_for_field_in_both_formats(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm3")
    m = _import(api_client, ws).json()
    url = f"/sample-manifests/{m['manifest_id']}/versions/1/export"
    tsv = api_client.get(url, params={"format": "samples.tsv"}).text
    assert sio.parse(tsv)[0] == [{k: (v or "") for k, v in r.items()} for r in
                                 api_client.get(f"/sample-manifests/{m['manifest_id']}/versions/1").json()["rows"]]
    again = _import(api_client, ws, tsv, name="again").json()
    assert again["content_hash"] == m["content_hash"]
    fp = api_client.get(url, params={"format": "fragpipe"})
    assert fp.headers["x-dropped-fields"].startswith("sample_key")
    assert fp.text.split("\n")[0].split("\t")[1:] == ["e1", "1", "DDA"] and not fp.text.endswith("\n")
    back = _import(api_client, ws, fp.text, name="from-fp").json()          # a FragPipe manifest goes back in
    assert back["format"] == "fragpipe" and back["status"] == "confirmed"


def test_decoding_reaches_the_route(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm4")
    for enc in ("gbk", "utf-8-sig"):
        r = api_client.post("/sample-manifests/import", json={
            "project": str(ws), "content_b64": base64.b64encode(TSV.encode(enc)).decode(),
            "commit": False})
        assert r.status_code == 200 and r.json()["rows"][0]["sample_key"] == "样本.一", enc
    cut = TSV.encode("gbk")[:TSV.encode("gbk").index("一".encode("gbk")) + 1]
    r = api_client.post("/sample-manifests/import", json={
        "project": str(ws), "content_b64": base64.b64encode(cut).decode(), "commit": False})
    assert r.status_code == 400 and r.json()["code"] == "SAMPLES_DECODE"


def test_new_versions_conflicts_and_the_agents_proposal_needs_the_user(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm5")
    rows = [{"file": "S1.mzML"}, {"file": "S2.mzML"}]
    m = api_client.post("/sample-manifests", json={"project": str(ws), "name": "inferred", "rows": rows,
                                                   "origin": "agent", "thread_id": "t-sm5"}).json()
    assert m["status"] == "proposed" and m["version"] == 1
    v = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions",
                        json={"base_version": 0, "rows": rows})
    assert v.status_code == 409 and v.json()["code"] == "MANIFEST_VERSION_CONFLICT"
    c = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions/1/confirm",
                        json={"actor": "ui:li", "thread_id": "t-sm5"})
    assert c.status_code == 200 and c.json()["decided_by"] == "ui:li"
    again = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions/1/confirm", json={})
    assert again.status_code == 409 and again.json()["code"] == "MANIFEST_STATE_ILLEGAL"
    # the decision is on the conversation's operation log with its actor
    from topdown_agent.api.deps import get_user_ops_log
    ops = api_client.portal.call(get_user_ops_log().recent, "t-sm5")
    assert [o["op"] for o in ops][:2] == ["sample_manifest_confirmed", "sample_manifest_create"]
    assert ops[0]["detail"]["actor"] == "ui:li"


def test_a_tab_cannot_point_at_a_version_that_is_not_there(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm6")
    doc = {"schema_version": 3, "active_tab_id": "tab-1", "tabs": [
        {"tab_id": "tab-1", "panel": "bottom-up", "steps": [], "edges": [],
         "samples": {"manifest_id": "sm-gone", "version": 1, "excluded": []}}]}
    r = api_client.put("/graph-docs", json={"thread_id": "t-sm6", "doc": doc, "base_version": 0})
    assert r.status_code == 400 and r.json()["code"] == "SAMPLES_REF_INVALID"
    assert api_client.get("/graph-docs?thread_id=t-sm6").json()["doc"] is None


def test_a_run_of_a_tab_takes_its_spectra_from_the_manifest(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm7")
    _make(api_client, ws)
    m = _import(api_client, ws).json()
    _tab(api_client, "t-sm7", {"manifest_id": m["manifest_id"], "version": 1, "excluded": []})
    pre = _ask(api_client, "t-sm7", "/dag/preflight")
    assert pre.status_code == 200 and pre.json()["valid"], pre.text
    sub = _ask(api_client, "t-sm7", "/dag/submit")
    assert sub.status_code == 200, sub.text
    snap = api_client.get(f"/dag/runs/{sub.json()['pre_ref']['job_group_id']}/params")  # the run exists
    assert snap.status_code == 200


def test_an_unconfirmed_version_is_refused_at_submit_and_a_warning_at_preflight(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm8")
    _make(api_client, ws)
    m = api_client.post("/sample-manifests", json={
        "project": str(ws), "name": "inferred", "origin": "agent",
        "rows": [{"file": "S1.mzML"}, {"file": "S2.mzML"}]}).json()
    _tab(api_client, "t-sm8", {"manifest_id": m["manifest_id"], "version": 1})
    pre = _ask(api_client, "t-sm8", "/dag/preflight", submitting=False).json()
    assert pre["valid"] and "SAMPLES_UNCONFIRMED" in [w["code"] for w in pre["warnings"]]
    sub = _ask(api_client, "t-sm8", "/dag/submit")
    assert sub.status_code == 400 and "SAMPLES_UNCONFIRMED" in sub.json()["codes"], sub.text
    assert _jobs(ws) == []                                                  # nothing was started
    jobs_before = len(api_client.get("/dag-tab-runs", params={"thread_id": "t-sm8", "tab_id": "tab-1",
                                                              "panel": "bottom-up"}).json()["runs"])
    api_client.post(f"/sample-manifests/{m['manifest_id']}/versions/1/confirm", json={})
    ok = _ask(api_client, "t-sm8", "/dag/submit")
    assert ok.status_code == 200 and jobs_before == 0, ok.text


def test_exclusions_conflicts_and_an_empty_selection(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm9")
    s1, s2 = _make(api_client, ws)
    m = _import(api_client, ws).json()
    ref = {"manifest_id": m["manifest_id"], "version": 1}
    _tab(api_client, "t-sm9", {**ref, "excluded": ["b2"]})
    assert _ask(api_client, "t-sm9", "/dag/preflight", raw_paths=[str(s1)]).json()["valid"]    # the enabled one
    clash = _ask(api_client, "t-sm9", "/dag/preflight", raw_paths=[str(s2)]).json()
    assert not clash["valid"] and "SAMPLES_RAW_CONFLICT" in [e["code"] for e in clash["errors"]]
    _tab(api_client, "t-sm9", {**ref, "excluded": ["样本.一", "B2", "ghost"]})
    none = _ask(api_client, "t-sm9", "/dag/preflight").json()
    assert "SAMPLES_EMPTY" in [e["code"] for e in none["errors"]]


def test_the_tabs_own_raw_paths_are_not_read_when_it_has_a_manifest(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-sm10")
    _make(api_client, ws)
    other = _good(ws, "other.mzML")
    m = _import(api_client, ws).json()
    _tab(api_client, "t-sm10", {"manifest_id": m["manifest_id"], "version": 1, "excluded": []},
         raw_paths=[str(other)])
    sub = _ask(api_client, "t-sm10", "/dag/submit")
    assert sub.status_code == 200, sub.text
    plan = api_client.portal.call(_plan_of, sub.json()["pre_ref"]["job_group_id"])
    assert sorted(Path(p).name for p in plan["abs_raws"]) == ["S1.mzML", "S2.mzML"]
    assert plan["samples"]["enabled"] == ["样本.一", "B2"] and plan["samples"]["version"] == 1


async def _plan_of(job_group_id: str) -> dict:
    from topdown_agent.api.deps import get_job_store
    store = get_job_store()
    row = await store.get_run(job_group_id=job_group_id)
    return await store.get_run_plan(row["run_id"])


def test_a_manifest_of_another_project_is_refused_not_resolved_against_this_workspace(api_client: TestClient) -> None:
    ws_a = _thread(api_client, "t-sm-xa")
    ws_b = _thread(api_client, "t-sm-xb")
    _make(api_client, ws_a)
    _make(api_client, ws_b)                       # the same relative names exist here too: must not be used
    m = _import(api_client, ws_a).json()
    _tab(api_client, "t-sm-xb", {"manifest_id": m["manifest_id"], "version": 1, "excluded": []})
    pre = _ask(api_client, "t-sm-xb", "/dag/preflight").json()
    assert not pre["valid"] and "SAMPLES_PROJECT_MISMATCH" in [e["code"] for e in pre["errors"]], pre
    sub = _ask(api_client, "t-sm-xb", "/dag/submit")
    assert sub.status_code == 400 and "SAMPLES_PROJECT_MISMATCH" in sub.json()["codes"], sub.text
    assert _jobs(ws_b) == []


def test_the_new_write_routes_are_classified_in_the_write_gate(api_client: TestClient) -> None:
    from topdown_agent.api.thread_gate import ROUTES
    assert {k for k in ROUTES if "sample-manifests" in k} == {
        "POST /sample-manifests", "POST /sample-manifests/import",
        "POST /sample-manifests/{manifest_id}/versions",
        "POST /sample-manifests/{manifest_id}/versions/{version}/confirm",
        "POST /sample-manifests/{manifest_id}/versions/{version}/discard"}


def test_row_numbers_of_problems_are_physical_file_lines(api_client: TestClient) -> None:
    """A comment, a blank line and the header precede the data: validation counts data rows, the
    person looks at file lines, so a duplicate on the file's line 6 is reported as line 6 (it is data row 2) (CX-1)."""
    ws = _thread(api_client, "t-sm-lines")
    text = "# note\n\nfile\tsample_key\na.raw\tX\n\nb.raw\tx\n"
    prev = _import(api_client, ws, text, commit=False).json()
    [err] = [e for e in prev["errors"] if e["code"] == "SAMPLE_KEY_DUPLICATE"]
    assert err["row"] == 6, err
    assert "第 6 行" in err["message"] and "第 4 行" in err["message"] and "第 2 行" not in err["message"], err
    frag = "a.raw\te\t1\tDDA\n\n# c\na.raw\te\t1\tDDA\n"
    prev = _import(api_client, ws, frag, commit=False).json()
    [dup] = [e for e in prev["errors"] if e["code"] == "FILE_DUPLICATE"]
    assert dup["row"] == 4 and "第 4 行" in dup["message"] and "第 1 行" in dup["message"], dup


def test_multi_row_messages_are_also_turned_into_file_lines(api_client: TestClient) -> None:
    """EXPERIMENT_PARTIAL lists several data rows ("第 2, 3 行"); each one becomes its file line."""
    ws = _thread(api_client, "t-sm-multi")
    text = "# note\n\nfile\tsample_key\texperiment\na.raw\tA\tE1\n\nb.raw\tB\t\n# c\nc.raw\tC\t\n"
    prev = _import(api_client, ws, text, commit=False).json()
    [err] = [e for e in prev["errors"] if e["code"] == "EXPERIMENT_PARTIAL"]
    assert err["row"] == 6, err
    assert "第 6, 8 行" in err["message"] and "第 2, 3 行" not in err["message"], err


@pytest.mark.parametrize("action", ["confirm", "discard"])
def test_manifest_decision_auto_resumes_waiting_sample_manifest_goal(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch, action: str,
) -> None:
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import wake_delivery

    tid = f"t-sm-resume-{action}"
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    m = api_client.post(
        "/sample-manifests",
        json={"project": str(ws), "name": "auto-batch", "rows": [{"file": "S1.mzML"}],
              "origin": "agent", "thread_id": tid},
    ).json()
    goal_mode.create(tid, "Analyze proposed samples")
    goal_mode.update(tid, lambda g: g.update({
        "status": "waiting_user",
        "wait_kind": "sample_manifest",
        "wait_params": {"names": ["auto-batch"]},
        "awaiting_manifest": True,
    }))
    armed: list[str | None] = []
    monkeypatch.setattr(wake_delivery, "kick", lambda thread_id=None: armed.append(thread_id))

    resp = api_client.post(
        f"/sample-manifests/{m['manifest_id']}/versions/1/{action}",
        json={"thread_id": tid},
    )
    assert resp.status_code == 200, resp.text
    goal = goal_mode.load(tid)
    assert goal is not None and goal["status"] == "active"
    assert goal.get("wait_kind") is None and goal.get("wait_params") is None
    assert goal.get("active_since") is not None
    assert tid in armed

    # Other wait_kind values (e.g. no_progress) are not auto-resumed by manifest decisions.
    tid_other = f"t-sm-other-{action}"
    ws2 = _thread(api_client, tid_other)
    _make(api_client, ws2)
    m2 = api_client.post(
        "/sample-manifests",
        json={"project": str(ws2), "name": "other-batch", "rows": [{"file": "S1.mzML"}],
              "origin": "agent", "thread_id": tid_other},
    ).json()
    goal_mode.create(tid_other, "Analyze other wait")
    goal_mode.update(tid_other, lambda g: g.update({
        "status": "waiting_user",
        "wait_kind": "no_progress",
    }))
    armed.clear()
    resp2 = api_client.post(
        f"/sample-manifests/{m2['manifest_id']}/versions/1/{action}",
        json={"thread_id": tid_other},
    )
    assert resp2.status_code == 200, resp2.text
    other_goal = goal_mode.load(tid_other)
    assert other_goal is not None and other_goal["status"] == "waiting_user"
    assert other_goal["wait_kind"] == "no_progress"
    assert armed == []


def test_discard_from_mismatching_thread_is_rejected(api_client: TestClient) -> None:
    from topdown_agent.agent import goal as goal_mode

    ws1 = _thread(api_client, "t-sm-own-1")
    ws2 = _thread(api_client, "t-sm-own-2")
    _make(api_client, ws1)
    _make(api_client, ws2)
    m1 = api_client.post(
        "/sample-manifests",
        json={"project": str(ws1), "name": "own-batch", "rows": [{"file": "S1.mzML"}],
              "origin": "agent", "thread_id": "t-sm-own-1"},
    ).json()
    goal_mode.create("t-sm-own-1", "Analyze project 1")
    goal_mode.update("t-sm-own-1", lambda g: g.update({
        "status": "waiting_user",
        "wait_kind": "sample_manifest",
        "wait_params": {"names": ["own-batch"]},
    }))
    resp = api_client.post(
        f"/sample-manifests/{m1['manifest_id']}/versions/1/discard",
        json={"thread_id": "t-sm-own-2"},
    )
    assert resp.status_code == 403, resp.text
    assert resp.json()["code"] == "MANIFEST_THREAD_MISMATCH"
    still_waiting = goal_mode.load("t-sm-own-1")
    assert still_waiting is not None and still_waiting["status"] == "waiting_user"


def test_multi_pending_manifests_resume_only_once_after_all_decided(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import wake_delivery

    tid = "t-sm-multi-pending"
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    m1 = api_client.post(
        "/sample-manifests",
        json={"project": str(ws), "name": "batch-1", "rows": [{"file": "S1.mzML"}],
              "origin": "agent", "thread_id": tid},
    ).json()
    m2 = api_client.post(
        "/sample-manifests",
        json={"project": str(ws), "name": "batch-2", "rows": [{"file": "S2.mzML"}],
              "origin": "agent", "thread_id": tid},
    ).json()
    goal_mode.create(tid, "Analyze multiple batches")
    goal_mode.update(tid, lambda g: g.update({
        "status": "waiting_user",
        "wait_kind": "sample_manifest",
        "wait_params": {"names": ["batch-1", "batch-2"]},
        "awaiting_manifest": True,
    }))
    armed: list[str | None] = []
    monkeypatch.setattr(wake_delivery, "kick", lambda thread_id=None: armed.append(thread_id))

    r1 = api_client.post(
        f"/sample-manifests/{m1['manifest_id']}/versions/1/confirm",
        json={"thread_id": tid},
    )
    assert r1.status_code == 200, r1.text
    mid_goal = goal_mode.load(tid)
    assert mid_goal is not None and mid_goal["status"] == "waiting_user"
    assert armed == []

    r2 = api_client.post(
        f"/sample-manifests/{m2['manifest_id']}/versions/1/discard",
        json={"thread_id": tid},
    )
    assert r2.status_code == 200, r2.text
    resumed = goal_mode.load(tid)
    assert resumed is not None and resumed["status"] == "active"
    assert "wrapup" not in resumed
    assert tid in armed
