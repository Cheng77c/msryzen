"""P3-A2 through the real routes: a submitted run of a tab with a manifest leaves the tab's own
list of spectra alone (design appendix B), and hands the runner the manifest's rows."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _thread
from tests.api.test_sample_manifests_api import _ask, _import, _make, _tab


def _tab_of(client: TestClient, tid: str) -> dict:
    doc = client.get(f"/graph-docs?thread_id={tid}").json()["doc"]
    return next(t for t in doc["tabs"] if t["tab_id"] == "tab-1")


def test_a_submit_does_not_write_the_run_spectra_back_into_a_tab_with_a_manifest(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-a2-1")
    s1, s2 = _make(api_client, ws)
    m = _import(api_client, ws).json()
    _tab(api_client, "t-a2-1", {"manifest_id": m["manifest_id"], "version": 1, "excluded": []})
    sub = _ask(api_client, "t-a2-1", "/dag/submit", raw_paths=[str(s1), str(s2)])
    assert sub.status_code == 200, sub.text
    tab = _tab_of(api_client, "t-a2-1")
    assert not tab.get("raw_paths"), tab.get("raw_paths")
    assert tab["samples"]["manifest_id"] == m["manifest_id"]


def test_a_tab_without_a_manifest_still_keeps_the_spectra_of_its_run(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-a2-2")
    s1, _ = _make(api_client, ws)
    _tab(api_client, "t-a2-2", None)
    sub = _ask(api_client, "t-a2-2", "/dag/submit", raw_paths=[str(s1)])
    assert sub.status_code == 200, sub.text
    assert [p.split("/")[-1] for p in _tab_of(api_client, "t-a2-2")["raw_paths"]] == ["S1.mzML"]


def test_a_dotted_run_name_pair_is_one_run_each_when_the_tab_has_a_manifest(api_client: TestClient) -> None:
    """The first-dot rule refuses HeLa.rep1 / HeLa.rep2 (SHARD_KEY_CLASH); with a manifest the
    same two files are two samples and a sample-sharded step is accepted."""
    ws = _thread(api_client, "t-a2-3")
    _good(ws, "HeLa.rep1.mzML"), _good(ws, "HeLa.rep2.mzML")
    tsv = "file\nHeLa.rep1.mzML\nHeLa.rep2.mzML\n"
    m = _import(api_client, ws, tsv).json()
    step = {"step_id": "a", "tool": "msconvert", "map_over": "samples"}
    _tab(api_client, "t-a2-3", {"manifest_id": m["manifest_id"], "version": 1, "excluded": []})
    pre = _ask(api_client, "t-a2-3", "/dag/preflight", steps=[step], edges=[])
    assert pre.status_code == 200 and pre.json()["valid"], pre.text
    codes = [e["code"] for e in pre.json()["errors"]]
    assert "SHARD_KEY_CLASH" not in codes and "SAMPLES_REQUIRED" not in codes
