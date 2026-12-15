"""WINFIX-G3C (G1-12): the five entries give one answer for a tool that is not in the package, at every phase of the detection.

Phase 1 (nothing detected yet) and phase 2 (a scan that did not finish and goes on in the background) read "unverified" at
every listing, never "missing". The program was never located, so no run of it can start: the run entries refuse it with
DETECTION_PENDING, quoting that same unverified reason. Phase 3 (a scan that finished and did not find it) reads "missing" at
every entry. The phase moves with time, so what must hold is agreement at each instant, not one answer for the whole run.
Rule 17: the same comparison with one entry sent to `registry.default_locator` has to report disagreement.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.test_tool_status_entries import _THERE, RUN_ENTRIES, _entry_answers
from topdown_agent.agent.tools import find_tools
from topdown_agent.service import registry, tool_discovery, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

OUTSIDE = "ptmprophet"        # not in the package, and used by templates


@pytest.fixture(autouse=True)
def _clean():
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _slim() -> ToolService:
    bundled = frozenset(n for n in TOOL_SPECS if n != OUTSIDE)
    return ToolService(ToolServiceConfig(
        binaries={n: ToolBinaryConfig(binary=_THERE, launcher="", version=None) for n in bundled},
        bundled_tools=bundled))


def _states(out: dict[str, dict[str, str]]) -> dict[str, str | None]:
    return {e: m.get(OUTSIDE) for e, m in out.items()}


def _pending_everywhere(refusals: dict[str, dict[str, str]]) -> bool:
    """Every run entry refused the tool outside the package with DETECTION_PENDING."""
    return all("DETECTION_PENDING" in refusals.get(e, {}).get(OUTSIDE, "") for e in RUN_ENTRIES)


#: what each entry says about the tool outside the package, per phase. While detection runs the run entries refuse it,
#: quoting its unverified reason (no program was located), and every listing says unverified.
CHECKING = {"/api/tools": "unverified", "/api/templates": "unverified", "/dag/preflight": "unverified",
            "ToolService.validate": "unverified", "ToolService.submit": "unverified", "agent catalogue": "unverified"}
MISSING = {e: "missing" for e in CHECKING}


def test_one_answer_while_the_detection_runs_and_after_it_lands(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()

    def slow_discover(source=None, *a, stop=None, sink=None, **kw):
        release.wait(30)

    monkeypatch.setattr(tool_discovery, "discover", slow_discover)
    svc = _slim()
    # nothing detected yet
    refusals: dict[str, dict[str, str]] = {}
    assert _states(_entry_answers(api_client, svc, tmp_path, refusals)) == CHECKING
    assert _pending_everywhere(refusals), refusals
    # the real detection, past its budget: an incomplete scan is committed and the scan goes on in the background
    snap = tool_supply.detect(budget=0.3)
    assert snap.complete is False
    refusals = {}
    assert _states(_entry_answers(api_client, svc, tmp_path, refusals)) == CHECKING
    assert _pending_everywhere(refusals), refusals
    # the scan lands
    release.set()
    deadline = time.time() + 30
    while not tool_supply.summary()["complete"] and time.time() < deadline:
        time.sleep(0.1)
    assert tool_supply.summary()["complete"]
    assert _states(_entry_answers(api_client, svc, tmp_path)) == MISSING


def test_rule17_one_entry_on_the_default_locator_turns_it_red(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    svc = _slim()
    monkeypatch.setattr(find_tools, "_locator", lambda adapter: registry.default_locator)
    got = _states(_entry_answers(api_client, svc, tmp_path))
    assert got != CHECKING, got


def test_a_tool_switched_off_in_settings_reads_the_same_at_every_entry(
        api_client: TestClient, tmp_path: Path) -> None:
    """The winpc G1-12 failure: "agent catalogue: diaumpire ok vs /api/tools blocked". A tool switched off in the
    settings is refused at every entry and listed as unavailable by the agent's catalogue."""
    from topdown_agent.api.deps import get_job_manager
    svc = _slim()
    get_job_manager()._service = svc
    r = api_client.put("/api/tools/diaumpire/enabled", json={"enabled": False})
    assert r.status_code == 200, r.text
    listed = {t["name"]: t for t in api_client.get("/api/tools?include_disabled=true").json()["tools"]}
    assert listed["diaumpire"]["state"] == "disabled", listed["diaumpire"]
    from tests.api.conftest import select_workspace_for_test

    thread_id = "disabled-preflight"
    select_workspace_for_test(api_client, thread_id, tmp_path)
    raw = tmp_path / "input.mzML"
    raw.write_text("<mzML></mzML>")
    pf = api_client.post("/dag/preflight", json={
        "thread_id": thread_id, "steps": [{"step_id": "s", "tool": "diaumpire"}],
        "edges": [], "raw_paths": [str(raw)]}).json()
    assert any(e["code"] == "TOOL_UNAVAILABLE" for e in pf.get("errors", ())), pf
    tpls = api_client.get("/api/templates").json()["templates"]
    flagged = [u for t in tpls for u in t.get("unavailable_tools", ()) if u["tool"] == "diaumpire"]
    assert flagged and all(u["state"] == "disabled" for u in flagged), flagged
    # the agent: a switched-off tool is not a candidate in the catalogue (the scenario reads absence as "blocked") and
    # the per-turn note names it
    assert "diaumpire" not in _entry_answers_catalogue_only(svc)
    block = tool_status.build_unavailable_block(registry.view(None), svc)
    assert "- diaumpire（disabled）" in block, block


def test_rule17_a_catalogue_that_cannot_see_the_settings_reports_a_switched_off_tool_as_ok(
        api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The comparison above has to be able to fail: a catalogue process pointed at another settings directory
    (what a driver that does not hand over the backend's environment produces) reads the tool as usable."""
    svc = _slim()
    assert api_client.put("/api/tools/diaumpire/enabled", json={"enabled": False}).status_code == 200
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "elsewhere"))
    got = _entry_answers_catalogue_only(svc)
    assert got.get("diaumpire") == "ok", got


def _entry_answers_catalogue_only(svc: ToolService) -> dict[str, str]:
    class _A:
        _svc = svc
    view = registry.view(None)
    locate = find_tools._locator(_A())
    saved = find_tools.SEARCH_LIMIT
    find_tools.SEARCH_LIMIT = 10_000
    try:
        hits, _ = find_tools._search(view, locate, query="", family="", input_extension="")
    finally:
        find_tools.SEARCH_LIMIT = saved
    return {h["name"]: h["state"] for h in hits}
