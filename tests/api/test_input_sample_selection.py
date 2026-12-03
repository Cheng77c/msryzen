"""The API preflight and submission resolve selections against the tab's manifest."""
from __future__ import annotations

import pytest

from tests.api.test_p07_submit_refusals import _jobs, _thread
from tests.api.test_sample_manifests_api import _ask, _import, _make, _tab


def _step(keys):
    return {"step_id": "a", "tool": "msconvert", "inputs": {
        "spectra_mzml": {"from": "workflow.raw", "sample_keys": keys}}}


def test_preflight_and_submit_keep_actual_selection_and_manifest_version(api_client):
    tid = "t-sel-api"
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    m = _import(api_client, ws).json()
    _tab(api_client, tid, {"manifest_id": m["manifest_id"], "version": 1})
    pre = _ask(api_client, tid, "/dag/preflight", steps=[_step(["B2"])], edges=[])
    assert pre.status_code == 200 and pre.json()["valid"], pre.text
    binding, = pre.json()["execution_plan"]["sample_bindings"]
    assert (binding["sample_keys"], binding["file_count"], binding["manifest_id"],
            binding["manifest_version"]) == (["B2"], 1, m["manifest_id"], 1)
    sub = _ask(api_client, tid, "/dag/submit", steps=[_step(["B2"])], edges=[])
    assert sub.status_code == 200 and sub.json()["ok"], sub.text


@pytest.mark.parametrize("keys,excluded", [([], []), (["missing"], []), (["B2"], ["B2"]),
                                         (["../../escape.mzML"], [])])
def test_invalid_selection_refuses_both_entries_without_starting(api_client, keys, excluded):
    tid = "t-sel-refuse"
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    m = _import(api_client, ws).json()
    _tab(api_client, tid, {"manifest_id": m["manifest_id"], "version": 1, "excluded": excluded})
    pre = _ask(api_client, tid, "/dag/preflight", steps=[_step(keys)], edges=[])
    sub = _ask(api_client, tid, "/dag/submit", steps=[_step(keys)], edges=[])
    assert pre.status_code == sub.status_code == 400, (pre.text, sub.text)
    assert "sample" in pre.text.lower() and "sample" in sub.text.lower()
    assert not _jobs(ws)


def test_a_selection_without_this_tabs_list_is_refused_even_if_the_list_exists(api_client):
    tid = "t-sel-no-ref"
    ws = _thread(api_client, tid)
    a, b = _make(api_client, ws)
    _import(api_client, ws)
    _tab(api_client, tid, None)
    for route in ("/dag/preflight", "/dag/submit"):
        reply = _ask(api_client, tid, route, steps=[_step(["B2"])], edges=[], raw_paths=[str(a), str(b)])
        assert reply.status_code == 400 and "INVALID_SAMPLE_SELECTION" in reply.text, reply.text


def test_new_manifest_version_is_resolved_instead_of_reusing_old_key_mapping(api_client):
    tid = "t-sel-new-version"
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    m = _import(api_client, ws).json()
    v2 = api_client.post(f"/sample-manifests/{m['manifest_id']}/versions", json={
        "base_version": 1, "rows": [{"sample_key": "new", "file": "S2.mzML"}], "origin": "user"})
    assert v2.status_code == 200, v2.text
    _tab(api_client, tid, {"manifest_id": m["manifest_id"], "version": 2})
    for route in ("/dag/preflight", "/dag/submit"):
        reply = _ask(api_client, tid, route, steps=[_step(["B2"])], edges=[])
        assert reply.status_code == 400 and "INVALID_SAMPLE_SELECTION" in reply.text, reply.text
    pre = _ask(api_client, tid, "/dag/preflight", steps=[_step(["new"])], edges=[])
    assert pre.status_code == 200, pre.text
    assert pre.json()["execution_plan"]["sample_bindings"][0]["manifest_version"] == 2
