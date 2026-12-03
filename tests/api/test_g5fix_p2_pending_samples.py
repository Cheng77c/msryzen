"""FIX-P2 ② / DEC-176: who may run the spectra of a sample list still waiting for the user.

The agent may not: after a refusal on a tab that references the unconfirmed list it made a new tab
(or cloned one, or split the files into one tab each) and ran the very files of the list it had
proposed (lt-lfq-two-samples r1 msg 51-54, r2 msg 58-61; lt-td-two-samples r2 msg 45-48, r3 msg
30-36). The user may: a run started in the workbench (the REST routes, ``by_user``) is the user's
own decision. The agent's paths are in tests/agent/test_g5fix_p2_agent_pending_samples.py.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _submit, _thread


def _propose(client: TestClient, ws, tid: str, files=("S1.mzML", "S2.mzML")) -> dict:
    m = client.post("/sample-manifests", json={
        "project": str(ws), "name": "inferred", "origin": "agent", "thread_id": tid,
        "rows": [{"file": f} for f in files]}).json()
    assert m["status"] == "proposed", m
    return m


def test_the_user_may_run_the_files_of_an_unconfirmed_list_from_the_workbench(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-p2a")
    s1, s2 = _good(ws, "S1.mzML"), _good(ws, "S2.mzML")
    _propose(api_client, ws, "t-p2a")
    both = _submit(api_client, "t-p2a", [s1, s2])
    assert both.status_code == 200, both.text
    pre = api_client.post("/dag/preflight", json={
        "thread_id": "t-p2a", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(s1)]})
    assert pre.status_code == 200 and pre.json()["valid"], pre.text
