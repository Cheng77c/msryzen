"""P2-S13 fix round 1, at the API: damaged settings, the user's own packs, list and revision order."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api import tools_meta
from topdown_agent.api.deps import get_job_manager
from topdown_agent.service import registry, tool_settings, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS

THERE = "/bin/true"


def _slim(bundled: set[str]) -> ToolService:
    return ToolService(ToolServiceConfig(
        binaries={n: ToolBinaryConfig(binary=THERE, launcher="") for n in bundled},
        bundled_tools=frozenset(bundled)))


@pytest.fixture(autouse=True)
def _clean():
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply._reset_for_tests()


def _settings(tmp_path: Path) -> Path:
    return tmp_path / ".msryzen/state/registry" / tool_settings.SETTINGS_FILE


def test_a_damaged_settings_file_does_not_take_the_tool_endpoints_down(
        api_client: TestClient, tmp_path: Path) -> None:
    get_job_manager()._service = _slim({"topfd"})
    f = _settings(tmp_path)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{this is not json")
    listed = api_client.get("/api/tools")
    assert listed.status_code == 200, listed.text[:300]
    assert listed.json()["warnings"] and "tool-settings.json" in listed.json()["warnings"][0]
    assert any(t["name"] == "topfd" and t["state"] == "ok" for t in listed.json()["tools"])
    assert api_client.post("/api/tools/redetect").status_code == 200
    assert api_client.get("/api/tools/supply/state").json()["warnings"]
    assert api_client.get("/api/templates").status_code == 200


def test_changing_a_setting_over_a_damaged_file_is_refused_and_the_file_is_not_touched(
        api_client: TestClient, tmp_path: Path) -> None:
    get_job_manager()._service = _slim(set())
    f = _settings(tmp_path)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{this is not json")
    r = api_client.put("/api/tools/msfragger-closed/license", json={"confirmed": True})
    assert r.status_code == 409 and "tool-settings.json" in r.json()["detail"], r.text
    assert f.read_text() == "{this is not json"


_REAL_VIEW = registry.view


def _view_with(spec):
    base = _REAL_VIEW(None)
    return dataclasses.replace(base, tools={**base.tools, spec.name: spec})


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_a_user_or_workspace_pack_can_be_pointed_at_a_program(
        origin: str, api_client: TestClient, tmp_path: Path, monkeypatch) -> None:
    get_job_manager()._service = _slim({"topfd"})
    prog = tmp_path / "mytool" / "mytool"
    prog.parent.mkdir()
    prog.write_text("#!/bin/sh\nexit 0\n")
    prog.chmod(0o755)
    spec = dataclasses.replace(TOOL_SPECS["sage"], name="mytool", origin=origin,
                               default_binary="/nonexistent/mytool")
    monkeypatch.setattr(registry, "view", lambda ws: _view_with(spec))

    async def ws_for(thread_id):
        return "WS" if thread_id else None
    monkeypatch.setattr(tools_meta, "_workspace_for", ws_for)
    url = "/api/tools/mytool/path" + ("?thread_id=t1" if origin == "workspace" else "")
    r = api_client.put(url, json={"path": str(prog)})
    assert r.status_code == 200, r.text
    assert r.json()["source"] == "configured"


def test_a_path_for_a_tool_nobody_defined_is_still_refused_when_the_file_is_the_wrong_one(
        api_client: TestClient, tmp_path: Path) -> None:
    get_job_manager()._service = _slim(set())
    other = tmp_path / "notepad"
    other.write_text("#!/bin/sh\nexit 0\n")
    other.chmod(0o755)
    r = api_client.put("/api/tools/percolator/path", json={"path": str(other)})   # no known program
    assert r.status_code == 422, r.text
    assert tool_settings.read_paths() == {}


def test_the_revision_is_taken_before_the_list_so_a_late_scan_cannot_pair_old_rows_with_a_new_one(
        api_client: TestClient, monkeypatch) -> None:
    get_job_manager()._service = _slim({"topfd"})
    order: list[str] = []
    real_rev, real_desc = tool_status.revision, tools_meta.tool_catalog.describe_view

    def rev(*a, **k):
        order.append("rev")
        return real_rev(*a, **k)

    def desc(*a, **k):
        order.append("rows")
        return real_desc(*a, **k)

    monkeypatch.setattr(tool_status, "revision", rev)
    monkeypatch.setattr(tools_meta.tool_catalog, "describe_view", desc)
    assert api_client.get("/api/tools").status_code == 200
    assert order == ["rev", "rows"], order
