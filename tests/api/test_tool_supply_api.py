"""P2-S13: the tool-supply endpoints and what every entry says about a cut package.

Linux part of the test strategy §3.8: a slim package, a program installed while the
app is open (redetect, no restart), the user pointing at a program, templates greyed
and restored, five entries giving one answer, startup detection off the startup path.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.test_tool_status_entries import RUN_ENTRIES, _disagreements, _entry_answers, _unlocated_tools
from topdown_agent.api.deps import get_job_manager
from topdown_agent.service import tool_settings, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates import load_all
from topdown_agent.api.templates import _resolve_root

THERE = "/bin/true"


def _slim(bundled: set[str]) -> ToolService:
    return ToolService(ToolServiceConfig(
        binaries={n: ToolBinaryConfig(binary=THERE, launcher="") for n in bundled},
        bundled_tools=frozenset(bundled)))


@pytest.fixture
def apps(tmp_path, monkeypatch):
    """A fake machine: detection looks only under tmp_path/apps; PATH holds a fake java."""
    root = tmp_path / "apps"
    root.mkdir()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "java").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "java").chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir))

    class Src:
        def uninstall_entries(self): return ()
        def app_paths(self): return ()
        def path_dirs(self): return []
        def common_dirs(self): return [str(root)]

    monkeypatch.setattr(tool_supply.tool_discovery, "default_source", lambda: Src())
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    tool_supply.detect()                 # a finished scan of this empty machine: "not found" now means missing
    yield root
    tool_supply._reset_for_tests()


def _templates_using(tool: str) -> list[str]:
    index, _ = load_all(_resolve_root())
    return sorted(t.id for t in index.values() if any(s.tool == tool for s in t.steps))


def _by_id(client: TestClient) -> dict[str, dict]:
    return {t["id"]: t for t in client.get("/api/templates").json()["templates"]}


def _row(client: TestClient, name: str) -> dict:
    return next(t for t in client.get("/api/tools").json()["tools"] if t["name"] == name)


def test_redetect_picks_up_a_tool_installed_while_the_app_is_open(
        api_client: TestClient, apps: Path) -> None:
    get_job_manager()._service = _slim(set())
    tool_settings.set_license("msfragger-closed", True)
    using = _templates_using("msfragger-closed")
    assert using
    before = api_client.get("/api/tools").json()
    assert _row(api_client, "msfragger-closed")["source"] == "missing"
    greyed = _by_id(api_client)
    shown = [t for t in using if t in greyed]                      # some templates are hidden
    assert shown and all(greyed[t]["runnable"] is False for t in shown)

    jar = apps / "msfragger" / "MSFragger-4.4.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"PK")
    assert _row(api_client, "msfragger-closed")["source"] == "missing"       # nothing scans by itself

    r = api_client.post("/api/tools/redetect")
    assert r.status_code == 200 and r.json()["complete"] is True, r.text
    after = api_client.get("/api/tools").json()
    assert after["rev"] != before["rev"] and r.json()["rev"] == after["rev"]
    row = _row(api_client, "msfragger-closed")
    assert (row["source"], row["state"], row["available"]) == ("installed", "ok", True)
    listed = _by_id(api_client)
    for t in shown:
        assert "msfragger-closed" not in [u["tool"] for u in listed[t]["unavailable_tools"]], t


def test_templates_that_need_a_missing_tool_are_greyed_with_the_tool_and_reason(
        api_client: TestClient, apps: Path) -> None:
    get_job_manager()._service = _slim(set(TOOL_SPECS) - {"ionquant"})
    listed = _by_id(api_client)
    using = [t for t in _templates_using("ionquant") if t in listed]
    assert using
    for tid in using[:2]:                      # every instantiate loads all templates: two are enough
        t = listed[tid]
        assert t["runnable"] is False
        miss = next(u for u in t["unavailable_tools"] if u["tool"] == "ionquant")
        assert miss["state"] == "missing" and "未随安装包" in miss["reason"]
        r = api_client.post(f"/api/templates/{tid}/instantiate", json={"parent_node_id": "x", "thread_id": ""})
        assert r.status_code == 409 and "ionquant" in r.text
    assert api_client.get(f"/api/templates/{using[0]}").status_code == 200   # viewable, not runnable


def test_pointing_at_a_program_is_checked_saved_and_cleared(
        api_client: TestClient, apps: Path, tmp_path: Path, monkeypatch) -> None:
    get_job_manager()._service = _slim(set())
    odd = tmp_path / "somewhere" / "topfd"
    odd.parent.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(odd.parent)]))
    odd.write_text("#!/bin/sh\nexit 0\n")
    odd.chmod(0o755)
    sibling = odd.parent / "toppic"
    sibling.write_text("#!/bin/sh\necho 'Version: 1.8.1'\n")
    sibling.chmod(0o755)

    r = api_client.put("/api/tools/topfd/path", json={"path": "relative/topfd"})
    assert r.status_code == 422 and "绝对路径" in r.json()["detail"]
    r = api_client.put("/api/tools/topfd/path", json={"path": str(tmp_path / "nope")})
    assert r.status_code == 422 and tool_settings.read_paths() == {}        # refused: nothing saved
    r = api_client.put("/api/tools/topfd/path", json={"path": str(odd)})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "configured" and tool_settings.read_paths() == {"topfd": str(odd.resolve())}
    assert _row(api_client, "topfd")["source"] == "configured"
    assert api_client.put("/api/tools/nonesuch/path", json={"path": str(odd)}).status_code == 404

    r = api_client.delete("/api/tools/topfd/path")
    assert r.status_code == 200 and r.json()["source"] == "missing"
    assert tool_settings.read_paths() == {}


def test_a_row_names_the_path_the_user_pointed_at_even_when_the_program_is_gone(
        api_client: TestClient, apps: Path, tmp_path: Path, monkeypatch) -> None:
    """`configured_path` is what the settings hold, whether or not it works now: a deleted
    program reads as missing with no path in use, and only this field tells that apart from
    a tool that was never pointed anywhere."""
    get_job_manager()._service = _slim(set())
    odd = tmp_path / "somewhere" / "topfd"
    odd.parent.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(odd.parent)]))
    odd.write_text("#!/bin/sh\nexit 0\n")
    odd.chmod(0o755)
    sibling = odd.parent / "toppic"
    sibling.write_text("#!/bin/sh\necho 'Version: 1.8.1'\n")
    sibling.chmod(0o755)
    assert _row(api_client, "topfd")["configured_path"] is None
    assert api_client.put("/api/tools/topfd/path", json={"path": str(odd)}).status_code == 200
    assert _row(api_client, "topfd")["configured_path"] == str(odd.resolve())
    odd.unlink()
    tool_status.invalidate()
    row = _row(api_client, "topfd")
    assert row["supply"]["path"] is None                 # nothing is in use ...
    assert row["configured_path"] == str(odd.resolve())  # ... but the setting is still there
    assert _row(api_client, "sage")["configured_path"] is None
    assert api_client.delete("/api/tools/topfd/path").status_code == 200
    assert _row(api_client, "topfd")["configured_path"] is None


def test_the_license_can_be_acknowledged_only_where_it_applies(
        api_client: TestClient, apps: Path) -> None:
    get_job_manager()._service = _slim(set())
    assert api_client.put("/api/tools/topfd/license", json={"confirmed": True}).status_code == 400
    r = api_client.put("/api/tools/msfragger-closed/license", json={"confirmed": True})
    assert r.status_code == 200
    assert tool_settings.read_licenses()["msfragger-closed"]["confirmed"] is True


@pytest.mark.parametrize("bundled", [
    set(TOOL_SPECS) - {"msfragger-closed", "ionquant", "crystalc", "ptmshepherd",
                       "diatracer", "msbooster"},
    {"topfd", "toppic", "flashdeconv", "msconvert"},
])
def test_every_entry_gives_one_answer_for_a_cut_package(
        api_client: TestClient, apps: Path, tmp_path: Path, bundled: set[str]) -> None:
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    answers = _entry_answers(api_client, _slim(bundled), tmp_path)
    assert _disagreements(answers) == []
    base = answers["/api/tools"]
    assert {t for t, s in base.items() if s == "missing"} == set(TOOL_SPECS) - bundled
    for entry, got in answers.items():
        assert got, entry


def test_every_entry_gives_one_answer_when_a_program_is_broken(
        api_client: TestClient, apps: Path, tmp_path: Path) -> None:
    """A program that is there but cannot be used (no license) reads the same everywhere."""
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    jar = apps / "msfragger" / "MSFragger-4.4.jar"
    jar.parent.mkdir()
    jar.write_bytes(b"PK")
    svc = _slim(set(TOOL_SPECS) - {"msfragger-closed"})
    tool_supply.detect()
    answers = _entry_answers(api_client, svc, tmp_path)
    assert _disagreements(answers) == []
    assert answers["/api/tools"]["msfragger-closed"] == "broken"              # the full state, everywhere
    assert _row(api_client, "msfragger-closed")["state"] == "broken"


def test_a_sabotaged_entry_is_caught_by_the_comparison(
        api_client: TestClient, apps: Path, tmp_path: Path, monkeypatch) -> None:
    """Rule 17: send one entry back to a locator that ignores the supply; the comparison must go red."""
    from topdown_agent.agent.tools import find_tools
    from topdown_agent.service import registry
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    monkeypatch.setattr(find_tools, "_locator", lambda adapter: registry.default_locator)
    answers = _entry_answers(api_client, _slim({"topfd"}), tmp_path)
    assert any(line.startswith("agent catalogue") for line in _disagreements(answers))


def test_startup_detection_runs_off_the_startup_path(tmp_path, monkeypatch) -> None:
    """The app is up before a slow scan finishes, and the scan did start."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "1")
    started: list[float] = []

    def slow_detect(**kw):
        started.append(time.monotonic())
        time.sleep(2.5)

    monkeypatch.setattr(tool_supply, "detect", slow_detect)
    from topdown_agent.api.app import app
    t0 = time.monotonic()
    with TestClient(app) as client:
        up = time.monotonic() - t0
        assert client.get("/ok").status_code in (200, 404)
        deadline = time.monotonic() + 2
        while not started and time.monotonic() < deadline:
            time.sleep(0.05)
    assert started, "startup detection never started"
    assert up < 2.0, f"startup waited for the scan ({up:.1f}s)"


def test_every_entry_says_unverified_not_missing_while_the_scan_has_not_finished(
        api_client: TestClient, apps: Path, tmp_path: Path) -> None:
    """No scan result yet: every status/listing entry says `unverified`, never `missing`.

    The program was never located (only its default name is known), so no run of it can start:
    the run entries (/dag/preflight, ToolService.validate / submit) refuse it with
    DETECTION_PENDING, quoting that same unverified reason, and a template that needs it is not
    runnable. A template that needs nothing unavailable is untouched.
    """
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    refusals: dict[str, dict[str, str]] = {}
    answers = _entry_answers(api_client, _slim(set(TOOL_SPECS) - {"topfd"}), tmp_path, refusals)
    assert _unlocated_tools(api_client) == {"topfd"}
    assert _disagreements(answers, {"topfd"}) == []
    assert answers["/api/tools"]["topfd"] == "unverified"
    assert answers["agent catalogue"]["topfd"] == "unverified"
    assert answers["/api/templates"].get("topfd", "unverified") == "unverified"
    for entry in RUN_ENTRIES:
        assert answers[entry]["topfd"] == "unverified", entry               # refused, with the unverified reason
        assert "DETECTION_PENDING" in refusals[entry]["topfd"], entry
    listed = _by_id(api_client)
    assert all(t["runnable"] for t in listed.values()
               if "runnable" in t and not t.get("unavailable_tools"))
    needing = [t for t in listed.values() if "runnable" in t and
               "topfd" in {u["tool"] for u in t.get("unavailable_tools", ())}]
    assert needing
    for t in needing:
        assert t["runnable"] is False, t["id"]
        issue = next(u for u in t["unavailable_tools"] if u["tool"] == "topfd")
        assert (issue["state"], issue["blocks_submit"]) == ("unverified", True), t["id"]


def test_a_submit_and_validate_that_ignore_the_status_are_caught_by_the_comparison(
        api_client: TestClient, apps: Path, tmp_path: Path, monkeypatch) -> None:
    """Rule 17 for the run entries: if validate / submit stopped asking the status, the comparison goes red."""
    (tmp_path / "a.mzML").write_bytes(b"<mzML></mzML>")
    ok = lambda spec, service, *, enabled=True, degraded=None: tool_status.ToolStatus(     # noqa: E731
        spec.name, "ok", True, True, None, "bundled")
    monkeypatch.setattr(tool_status, "status", ok)
    answers = _entry_answers(api_client, _slim({"topfd"}), tmp_path)
    lines = _disagreements(answers)
    assert any(line.startswith("ToolService.submit") for line in lines), lines[:5]
    assert any(line.startswith("ToolService.validate") for line in lines), lines[:5]


def test_s13fix_a_disabled_tool_reads_disabled_in_the_list_and_the_detail(
        api_client: TestClient, apps: Path) -> None:
    """PD-1: the program is there, the tool is switched off: the list row and the single-tool
    answer say what every other entry says, not "available"."""
    get_job_manager()._service = _slim(set(TOOL_SPECS))
    assert api_client.put("/api/tools/sage/enabled", json={"enabled": False}).status_code == 200
    rows = api_client.get("/api/tools?include_disabled=true").json()
    row = next(r for r in (rows["tools"] if isinstance(rows, dict) else rows) if r["name"] == "sage")
    one = api_client.get("/api/tools/sage").json()
    for got in (row, one):
        assert (got["state"], got["available"], got["enabled"]) == ("disabled", False, False), got
        assert "已在设置中停用" in got["unavailable_reason"]


def test_set_tool_path_returns_structured_version_mismatch_error_and_accepts_reported_as(
        api_client: TestClient, apps: Path, tmp_path: Path, monkeypatch) -> None:
    get_job_manager()._service = _slim(set())
    bad = tmp_path / "bad" / "sage"
    bad.parent.mkdir()
    bad.write_text("#!/bin/sh\necho 'sage 0.9.0'\n", encoding="utf-8")
    bad.chmod(0o755)
    good = tmp_path / "good" / "sage"
    good.parent.mkdir()
    good.write_text("#!/bin/sh\necho 'sage 0.14.6'\n", encoding="utf-8")
    good.chmod(0o755)
    monkeypatch.setenv("STUDIO_SANDBOX_EXEC_PREFIXES", json.dumps([str(bad.parent), str(good.parent)]))
    r_bad = api_client.put("/api/tools/sage/path", json={"path": str(bad)})
    assert r_bad.status_code == 422, r_bad.text
    assert r_bad.json()["error_code"] == "VERSION_MISMATCH"
    assert tool_settings.read_paths() == {}

    r_good = api_client.put("/api/tools/sage/path", json={"path": str(good)})
    assert r_good.status_code == 200, r_good.text
    assert r_good.json()["source"] == "configured"


def test_supply_state_and_redetect_distinguish_partial_limit_from_failure_and_absence(
    api_client: TestClient, apps: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    get_job_manager()._service = _slim(set())
    limit_reports = [
        {
            "root": str(apps),
            "stop_reason": "limit",
            "limit": "depth",
            "visited": 100,
            "results": 0,
            "unreadable": 0,
            "vanished": 0,
            "pruned": 1,
            "elapsed_seconds": 0.05,
        }
    ]
    monkeypatch.setattr(
        tool_supply.tool_discovery,
        "discover",
        lambda *_a, **_k: tool_supply.tool_discovery.DiscoveryResults([], limit_reports),
    )

    redetect = api_client.post("/api/tools/redetect")
    assert redetect.status_code == 200, redetect.text
    assert redetect.json()["complete"] is True

    state = api_client.get("/api/tools/supply/state").json()
    assert state["complete"] is True
    assert state["partial"] is True
    assert state["failed"] is False
    assert state["settled"] is True

    snap = tool_supply.snapshot()
    assert snap is not None and snap.complete is False
    assert _row(api_client, "sage")["state"] == "unverified"

    def _boom(*_a: object, **_k: object):
        raise RuntimeError("disk I/O failure")

    monkeypatch.setattr(tool_supply.tool_discovery, "discover", _boom)
    failed_redetect = api_client.post("/api/tools/redetect")
    assert failed_redetect.status_code == 200, failed_redetect.text
    assert failed_redetect.json()["complete"] is False

    failed_state = api_client.get("/api/tools/supply/state").json()
    assert failed_state["complete"] is False
    assert failed_state["partial"] is False
    assert failed_state["failed"] is True
