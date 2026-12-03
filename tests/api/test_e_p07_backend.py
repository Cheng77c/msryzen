"""E-P07 backend: PF-29 (`submitting` on /dag/preflight) and PF-30 (a missing
workspace input is a 400 INPUT_NOT_FOUND, not a 500)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager

from tests.api.test_p07_submit_refusals import _good, _jobs, _submit, _thread


def _lack_msconvert(client: TestClient) -> None:
    get_job_manager()._service.locate = lambda spec: (
        ("/nonexistent/bin/msconvert", None) if spec.name == "msconvert" else ("/bin/true", None))


def _preflight(client: TestClient, tid: str, raw: Path, **extra):
    return client.post("/dag/preflight", json={
        "thread_id": tid, "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(raw)], **extra})


def test_preflight_defaults_to_submit_level_so_a_missing_tool_is_an_error(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-pf29a")
    _lack_msconvert(api_client)
    r = _preflight(api_client, "t-pf29a", _good(ws))
    assert r.status_code == 400
    body = r.json()
    assert [e["code"] for e in body["errors"]][:1] == ["TOOL_UNAVAILABLE"]


def test_preflight_submitting_false_gives_the_draft_level_warning(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-pf29b")
    _lack_msconvert(api_client)
    r = _preflight(api_client, "t-pf29b", _good(ws), submitting=False)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["valid"] is True
    assert [w["code"] for w in body["warnings"] if w["code"] == "TOOL_UNAVAILABLE"] == ["TOOL_UNAVAILABLE"]
    assert not [e for e in body["errors"] if e["code"] == "TOOL_UNAVAILABLE"]


def test_a_workspace_input_that_does_not_exist_is_a_400_with_input_not_found(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-pf30")
    missing = ws / "never-written.mzML"
    r = _submit(api_client, "t-pf30", [missing])
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["error_code"] == "INPUT_NOT_FOUND"
    assert missing.name in body["message"] and "[INPUT_NOT_FOUND]" in body["message"]
    assert str(ws) not in body["message"]
    assert _jobs(ws) == []


def test_an_input_outside_the_workspace_is_still_not_reported_as_missing(api_client: TestClient, tmp_path: Path) -> None:
    ws = _thread(api_client, "t-pf30b")
    outside = tmp_path / "elsewhere.mzML"
    outside.write_bytes(b"x")
    r = _submit(api_client, "t-pf30b", [outside])
    assert r.status_code == 500 or r.json()["error_code"] != "INPUT_NOT_FOUND"
    assert _jobs(ws) == []
