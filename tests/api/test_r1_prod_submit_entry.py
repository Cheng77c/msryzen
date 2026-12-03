"""R1-PROD PD-2 through the real submit entry (REST /dag/submit, no stubbed adapter)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import HEAD, TAIL, _good, _submit, _thread

NOTE = "其余文件已通过检查，去掉上面列出的文件后可以重新提交"


def test_a_refused_file_among_good_ones_names_it_and_says_the_rest_can_be_resubmitted(
        api_client: TestClient) -> None:
    ws = _thread(api_client, "t-r1p")
    a, b = _good(ws, "A.mzML"), _good(ws, "B.mzML")
    c = ws / "C.mzML"
    c.write_bytes(HEAD)                                  # cut off
    r = _submit(api_client, "t-r1p", [a, b, c])
    assert r.status_code == 400, r.text
    msg = r.json()["message"]
    assert "INPUT_TRUNCATED" in msg and str(c) in msg and NOTE in msg


def test_a_single_refused_file_has_no_resubmit_sentence(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-r1p2")
    c = ws / "C.mzML"
    c.write_bytes(HEAD)
    r = _submit(api_client, "t-r1p2", [c])
    assert r.status_code == 400 and NOTE not in r.json()["message"]


def test_plan_run_refusal_carries_the_file_lists_on_submit_and_preflight(
        api_client: TestClient) -> None:
    """M1 sync: PD-2 fields come out of plan_run for /dag/submit and /dag/preflight alike."""
    ws = _thread(api_client, "t-r1p3")
    a, b = _good(ws, "A.mzML"), _good(ws, "B.mzML")
    c = ws / "C.mzML"
    c.write_bytes(HEAD)
    r = _submit(api_client, "t-r1p3", [a, b, c])
    body = r.json()
    assert r.status_code == 400
    assert [x["path"] for x in body["bad_files"]] == [str(c)]
    assert "INPUT_TRUNCATED" in body["bad_files"][0]["reason"]
    assert body["ok_files"] == [str(a), str(b)] and body["resubmit_without_bad_files"] is True
    pf = api_client.post("/dag/preflight", json={
        "thread_id": "t-r1p3", "steps": [{"step_id": "a", "tool": "msconvert", "params": {}}],
        "edges": [], "raw_paths": [str(x) for x in (a, b, c)], "submitting": True})
    pb = pf.json()
    assert pf.status_code == 400 and [x["path"] for x in pb["bad_files"]] == [str(c)]
    assert pb["ok_files"] == [str(a), str(b)] and pb["resubmit_without_bad_files"] is True
