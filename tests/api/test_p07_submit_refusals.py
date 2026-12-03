"""P0-7 through the real entries: a run that cannot work is refused before it exists.

A1 (tool missing), A4 (truncated input), A5 (disk), A6 (enum), A7 / PF-6 (template data
requirements), TOOL_UNAVAILABLE for a switched-off tool. "Before it exists" is checked
two ways: the refusal is a 400 with the reason, and no run directory was created.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_manager
from topdown_agent.workspace import layout

HEAD = (b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="2">'
        b'<spectrum index="0" id="scan=1"><binary>AAAA</binary></spectrum>\n')
TAIL = b'</spectrumList></run></mzML>\n'


def _thread(client: TestClient, tid: str) -> Path:
    ws = Path(os.environ["STUDIO_WORKSPACE"]) / tid
    ws.mkdir(parents=True, exist_ok=True)
    assert client.put(f"/threads/{tid}/workspace", json={"path": str(ws)}).status_code == 200
    return ws


def _jobs(ws: Path) -> list[Path]:
    root = ws / layout.PRODUCT_RUNS_DIR
    return sorted(root.rglob("*")) if root.exists() else []


def _submit(client: TestClient, tid: str, raws: list[Path], tool: str = "msconvert",
            params: dict | None = None, **extra) -> object:
    return client.post("/dag/submit", json={
        "thread_id": tid,
        "steps": [{"step_id": "a", "tool": tool, "params": params or {}}], "edges": [],
        "raw_paths": [str(r) for r in raws], **extra})


def _good(ws: Path, name: str = "ok.mzML") -> Path:
    f = ws / name
    f.write_bytes(HEAD + TAIL)
    return f


def test_a_good_run_still_goes_through(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-ok")
    r = _submit(api_client, "t-ok", [_good(ws)])
    assert r.status_code == 200, r.text
    assert _jobs(ws)


def test_a_missing_tool_is_refused_before_the_run_directory_exists(api_client: TestClient) -> None:
    """A1."""
    ws = _thread(api_client, "t-miss")
    svc = get_job_manager()._service
    svc.locate = lambda spec: (("/nonexistent/bin/msconvert", None) if spec.name == "msconvert"
                               else ("/bin/true", None))
    r = _submit(api_client, "t-miss", [_good(ws)])
    assert r.status_code == 400, r.text
    body = r.json()
    assert body["error_code"] == "INVALID_DAG"
    assert "TOOL_UNAVAILABLE" in body["message"] or "找不到程序" in body["message"]
    assert "/nonexistent/bin/msconvert" in body["message"]
    assert svc.calls == [] and _jobs(ws) == []
    # the front end shows it by code, as it does for /dag/preflight
    assert "[TOOL_UNAVAILABLE]" in body["message"] and body["codes"][0] == "TOOL_UNAVAILABLE"


def test_a_missing_tool_is_named_in_the_preflight_with_its_code(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-miss2")
    get_job_manager()._service.locate = lambda spec: (
        ("/nonexistent/bin/msconvert", None) if spec.name == "msconvert" else ("/bin/true", None))
    r = api_client.post("/dag/preflight", json={
        "thread_id": "t-miss2", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(_good(ws))]})
    assert r.status_code == 400
    assert r.json()["errors"][0]["code"] == "TOOL_UNAVAILABLE"
    assert r.json()["errors"][0]["field"] == "steps.a.tool"


@pytest.mark.parametrize("cut", ["between_spectra", "inside_array", "no_closing_tag"])
def test_a_truncated_mzml_is_refused_and_named(api_client: TestClient, cut: str) -> None:
    """A4."""
    ws = _thread(api_client, "t-cut")
    f = ws / "cut.mzML"
    f.write_bytes({"between_spectra": HEAD,
                   "inside_array": HEAD[:-20],
                   "no_closing_tag": HEAD + b"</spectrumList></run>"}[cut])
    r = _submit(api_client, "t-cut", [f])
    assert r.status_code == 400, r.text
    assert "INPUT_TRUNCATED" in r.json()["message"] and str(f) in r.json()["message"]
    assert get_job_manager()._service.calls == [] and _jobs(ws) == []


def test_a_complete_mzml_with_crlf_is_not_refused(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-crlf")
    f = ws / "crlf.mzML"
    f.write_bytes((HEAD + TAIL).replace(b"\n", b"\r\n"))
    assert _submit(api_client, "t-crlf", [f]).status_code == 200


def test_too_little_disk_is_refused_and_says_how_much(api_client: TestClient) -> None:
    """A5, the floor."""
    from topdown_agent.service.models import ToolServiceConfig
    ws = _thread(api_client, "t-disk")
    svc = get_job_manager()._service
    svc.config = ToolServiceConfig(disk={"min_free_bytes": 1 << 60})
    r = _submit(api_client, "t-disk", [_good(ws)])
    assert r.status_code == 400, r.text
    assert "DISK_LOW" in r.json()["message"]
    assert "需要约" in r.json()["message"] and "只剩" in r.json()["message"]
    assert svc.calls == [] and _jobs(ws) == []


def test_a_probe_that_fails_is_refused(api_client: TestClient, monkeypatch) -> None:
    """A5, the probe: the write 'succeeds' and the file reads back empty."""
    ws = _thread(api_client, "t-probe")
    good = _good(ws)
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes",
                        lambda self: b"" if ".td-disk-probe-" in self.name else real(self))
    r = _submit(api_client, "t-probe", [good])
    assert r.status_code == 400, r.text
    assert "DISK_PROBE_FAILED" in r.json()["message"]
    assert _jobs(ws) == []


def test_a_str_choice_outside_its_list_is_refused(api_client: TestClient) -> None:
    """A6, through /dag/preflight."""
    r = api_client.post("/dag/preflight", json={
        "steps": [{"step_id": "s", "tool": "msfragger-closed",
                   "params": {"labile_search_mode": "bogus"}}], "edges": []})
    assert r.status_code == 400
    assert any(e["field"] == "steps.s.params.labile_search_mode" and e["code"] == "INVALID_PARAM_VALUE"
               for e in r.json()["errors"]), r.json()


def test_template_data_requirements_follow_the_template_id(api_client: TestClient) -> None:
    """A7 / PF-6: fp-nonspecific-hla-tmt10 with label-free data."""
    from topdown_agent.templates import load_all
    from topdown_agent.api.templates import _resolve_root
    index, _ = load_all(_resolve_root())
    tpl = index["fp-nonspecific-hla-tmt10"]
    steps = [{"step_id": s.step_id, "tool": s.tool, "params": dict(s.params or {}),
              **({"inputs": {b.name: {"from": b.source} for b in s.inputs}} if s.inputs else {})}
             for s in tpl.steps]
    edges = [{"from": e.src, "to": e.dst} for e in tpl.edges]
    ws = _thread(api_client, "template-preflight")
    body = {"thread_id": "template-preflight", "steps": steps, "edges": edges,
            "raw_paths": [str(_good(ws))], "dataset_context": {"labeling": "LFQ"}}
    plain = api_client.post("/dag/preflight", json=body).json()["errors"]
    carried = api_client.post("/dag/preflight", json={**body, "template_id": tpl.id}).json()["errors"]
    # Label-free data against a TMT template: only the carried id makes the TEMPLATE'S own
    # requirement speak (the one-shot DAG is called oneshot-<hash>, which matched nothing).
    assert not [e for e in plain if tpl.id in e["message"]]
    assert [e for e in carried if e["code"] == "LABELING_MISMATCH" and tpl.id in e["message"]]
    # No labeling metadata at all: the template refuses to run blind; the generic rule only warns.
    body["dataset_context"] = {}
    plain = api_client.post("/dag/preflight", json=body).json()["errors"]
    carried = api_client.post("/dag/preflight", json={**body, "template_id": tpl.id}).json()["errors"]
    assert "DATASET_CONTEXT_REQUIRED" not in {e["code"] for e in plain}
    assert "DATASET_CONTEXT_REQUIRED" in {e["code"] for e in carried}


def test_a_disabled_tool_is_the_structured_issue(api_client: TestClient) -> None:
    from topdown_agent.service import tool_settings
    tool_settings.set_enabled("msbooster", False)
    r = api_client.post("/dag/preflight", json={
        "steps": [{"step_id": "s1", "tool": "msbooster"}], "edges": []})
    assert r.status_code == 400
    first = r.json()["errors"][0]
    assert (first["code"], first["field"]) == ("TOOL_UNAVAILABLE", "steps.s1.tool")
    assert first["message"] == "工具「MSBooster」已在设置中停用，启用后才能运行"


def test_a_path_msconvert_cannot_open_is_refused_before_the_run_exists(api_client: TestClient) -> None:
    """WIN-PATH-2 (c) / F8: msconvert runs under Wine on Linux and stops at 250
    characters; the run is refused up front, naming the file, its length and the limit."""
    ws = _thread(api_client, "t-long")
    f = _good(ws, "r" * 200 + "_sample77.mzML")
    r = _submit(api_client, "t-long", [f])
    assert r.status_code == 400, r.text
    body = r.json()
    assert "[PATH_TOO_LONG]" in body["message"] and body["codes"][0] == "PATH_TOO_LONG"
    assert "250" in body["message"] and "rrrrrrrrrrrr" in body["message"]
    assert get_job_manager()._service.calls == [] and _jobs(ws) == []


def test_the_preflight_reports_the_same_overlong_path(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-long2")
    f = _good(ws, "r" * 200 + "_sample77.mzML")
    r = api_client.post("/dag/preflight", json={
        "thread_id": "t-long2", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
        "raw_paths": [str(f)]})
    assert r.status_code == 400
    assert [e["code"] for e in r.json()["errors"]] == ["PATH_TOO_LONG"]
