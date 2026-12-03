"""G2-4: ``/dag/preflight`` and ``/dag/submit`` agree on every fault (P2-M1, PF-1, PF-19, PF-47).

For each fault the same request goes to the preflight (judged as a run, the default) and to the
submission. The conclusion (accepted or refused) and the refusal's codes must be the same, and a
refused submission must leave no run directory. Before ``plan_run`` the preflight called a run
with a missing raw file, a truncated file or a full disk valid, and the submission refused it.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.test_p07_submit_refusals import _good, _jobs, _thread
from topdown_agent.api.deps import get_job_manager, get_thread_store
from topdown_agent.workspace.paths import path_context


def _ask(client: TestClient, tid: str, raws: list[Path | str], *, tool: str = "msconvert",
         params: dict | None = None, **extra) -> tuple[tuple[bool, set[str]], tuple[bool, set[str]]]:
    body = {"thread_id": tid,
            "steps": [{"step_id": "a", "tool": tool, "params": params or {}}], "edges": [],
            "raw_paths": [str(r) for r in raws], **extra}
    pre = client.post("/dag/preflight", json=body)
    sub = client.post("/dag/submit", json=body)
    pre_codes = {e["code"] for e in pre.json().get("errors", [])}
    j = sub.json()
    sub_codes = set(j.get("codes") or []) | set(re.findall(r"\[([A-Z][A-Z_]+)\]", j.get("message", "")))
    return (pre.status_code == 200, pre_codes), (sub.status_code == 200, sub_codes)


def _faults(client: TestClient, ws: Path):
    """name -> (raws, kwargs, setup)"""
    def disk() -> None:
        from topdown_agent.service.models import ToolServiceConfig
        get_job_manager()._service.config = ToolServiceConfig(disk={"min_free_bytes": 1 << 60})

    def missing_tool() -> None:
        get_job_manager()._service.locate = lambda spec: (
            ("/nonexistent/bin/msconvert", None) if spec.name == "msconvert" else ("/bin/true", None))

    cut = ws / "cut.mzML"
    cut.write_bytes(b'<?xml version="1.0"?>\n<mzML><run id="r"><spectrumList count="2">\n')
    return {
        "missing_raw": ([], {}, None),
        "path_missing": ([ws / "gone.mzML"], {}, None),
        "truncated": ([cut], {}, None),
        "tool_unavailable": ([_good(ws)], {}, missing_tool),
        "enum_invalid": ([_good(ws)], {"tool": "msfragger-closed",
                                       "params": {"labile_search_mode": "bogus"}}, None),
        "disk_low": ([_good(ws)], {}, disk),
        "path_too_long": ([_good(ws, "r" * 200 + "_sample77.mzML")], {}, None),
        # the execution inputs besides the graph (cx 5, opus N5)
        "annotation_missing": ([_good(ws)], {"annotation_path": str(ws / "no-such.tsv")}, None),
        "override_invalid": ([_good(ws)], {"overrides": {"a": {"output_format": "bogus"}}}, None),
        # several faults at once: the submission refuses with every one the preflight lists
        "tool_unavailable_and_disk_low": ([_good(ws)], {}, lambda: (missing_tool(), disk())),
    }


FAULTS = ["missing_raw", "path_missing", "truncated", "tool_unavailable", "enum_invalid",
          "disk_low", "path_too_long", "annotation_missing", "override_invalid",
          "tool_unavailable_and_disk_low"]


def test_a_good_run_is_accepted_by_both(api_client: TestClient) -> None:
    ws = _thread(api_client, "t-m-ok")
    pre, sub = _ask(api_client, "t-m-ok", [_good(ws)])
    assert pre == (True, set()) and sub[0] is True


def test_dag_preflight_checks_external_input_without_registering_its_root(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    thread_id = "t-readonly"
    ws = _thread(api_client, thread_id)
    data = ws.parent / "external"
    data.mkdir()
    raw = _good(data)
    request = {"thread_id": thread_id, "steps": [{"step_id": "a", "tool": "msconvert"}], "raw_paths": [str(raw)]}
    database = get_thread_store().database
    assert api_client.portal is not None
    before = api_client.portal.call(path_context, thread_id, database).roots
    report = api_client.post("/dag/preflight", json=request)
    assert report.status_code == 200, report.text
    assert api_client.portal.call(path_context, thread_id, database).roots == before
    submitted = api_client.post("/dag/submit", json=request)
    assert submitted.status_code == 200, submitted.text
    assert set(api_client.portal.call(path_context, thread_id, database).roots.values()) == {ws, data}


@pytest.mark.parametrize("fault", FAULTS)
def test_g2_4_preflight_and_submit_reach_the_same_conclusion(api_client: TestClient, fault: str) -> None:
    ws = _thread(api_client, f"t-m-{fault}")
    raws, kw, setup = _faults(api_client, ws)[fault]
    if setup:
        setup()
    pre, sub = _ask(api_client, f"t-m-{fault}", raws, **kw)
    assert pre[0] is False and sub[0] is False, (fault, pre, sub)    # both refuse
    assert pre[1] and pre[1] == sub[1], (fault, pre, sub)             # for the same reasons
    if fault == "tool_unavailable_and_disk_low":
        assert {"TOOL_UNAVAILABLE", "DISK_LOW"} <= pre[1], pre
    assert _jobs(ws) == [] and get_job_manager()._service.calls == []


def test_g2_4_a_fault_the_preflight_cannot_see_is_reported_by_the_guard(api_client: TestClient) -> None:
    """Rule 17: the comparison goes red when the two disagree (here: a preflight blind to the disk)."""
    from topdown_agent.runtime import plan_run as pr
    ws = _thread(api_client, "t-m-red")
    raws, kw, setup = _faults(api_client, ws)["disk_low"]
    setup()
    real = pr.plan_run

    async def blind(adapter, req, *, submitting):
        plan = await real(adapter, req, submitting=submitting)
        if not submitting:
            return plan
        plan.errors = [e for e in plan.errors if e["code"] != "DISK_LOW"]   # the old preflight
        return plan
    orig = pr.plan_run
    pr.plan_run = blind
    try:
        body = {"thread_id": "t-m-red", "steps": [{"step_id": "a", "tool": "msconvert"}], "edges": [],
                "raw_paths": [str(raws[0])]}
        # the preview goes through plan_run; the submission through plan_run too, so make
        # only the preview blind by calling it directly
        pre = api_client.post("/dag/preflight", json=body)
    finally:
        pr.plan_run = orig
    assert pre.status_code == 200, "a blind preflight calls the run valid ..."
    sub = api_client.post("/dag/submit", json=body)
    assert sub.status_code == 400 and "DISK_LOW" in sub.text, "... and the submission refuses: a mismatch"
