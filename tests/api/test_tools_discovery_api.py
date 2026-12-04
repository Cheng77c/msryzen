"""API tests for unified discovery in /api/tools/catalog, /api/tools/scan-dirs, and refresh."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.api.test_tools_setup_api import managed_env as _managed_env_fixture
from topdown_agent.launcher.paths import LauncherPaths
from topdown_agent.launcher.scan_dirs import SCAN_DIRS_FILENAME
from topdown_agent.runtime import tool_discovery_view as dv
from topdown_agent.service import tool_settings, tool_status, tool_supply

managed_env = _managed_env_fixture


@pytest.fixture(autouse=True)
def _reset_caches() -> Any:
    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply.flush_detect(timeout=3.0)
    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    tool_status.invalidate()


class _FixedSource:
    def __init__(self, *, path_dirs: list[str] | None = None, common_dirs: list[str] | None = None) -> None:
        self._path_dirs = path_dirs or []
        self._common_dirs = common_dirs or []

    def uninstall_entries(self) -> tuple[Any, ...]:
        return ()

    def app_paths(self) -> tuple[Any, ...]:
        return ()

    def path_dirs(self) -> list[str]:
        return list(self._path_dirs)

    def common_dirs(self) -> list[str]:
        return list(self._common_dirs)


def test_catalog_exposes_unified_discovery_in_managed_and_unmanaged_modes(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    # Managed mode catalog includes discovery block and scenario/module diff fields.
    resp = api_client.get("/api/tools/catalog")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    disc = body["discovery"]
    assert disc["status"] in ("idle", "scanning", "ready")
    assert isinstance(disc["default_dirs"], list)
    assert disc["custom_dirs"] == []
    rt_by_id = {rt["id"]: rt for rt in disc["runtimes"]}
    assert set(rt_by_id) == {"java21", "dotnet8", "stats-r", "wine"}
    assert all(rt["ready"] is False for rt in rt_by_id.values())
    assert isinstance(disc["open_tools"], list)
    assert isinstance(disc["restricted_candidates"], list)

    for mod in body["modules"]:
        assert "satisfied_by_host" in mod
        assert "host_tools_found" in mod
        assert "missing_tools" in mod

    for scen in body["scenarios"]:
        assert "required_tools" in scen
        assert "satisfied_tools" in scen
        assert "missing_tools" in scen
        assert "missing_modules" in scen

    # Unmanaged mode catalog ALSO includes discovery block.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "unmanaged-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "unmanaged-state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "unmanaged-run"))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "unmanaged-state" / "msryzen"))
    unmanaged = api_client.get("/api/tools/catalog")
    assert unmanaged.status_code == 200, unmanaged.text
    ubody = unmanaged.json()
    assert ubody["managed_install_available"] is False
    assert "discovery" in ubody
    assert set(rt["id"] for rt in ubody["discovery"]["runtimes"]) == {"java21", "dotnet8", "stats-r", "wine"}


def test_catalog_discovers_host_runtime_open_tool_and_restricted_candidate_readonly(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths: LauncherPaths = managed_env["paths"]
    host_bin = tmp_path / "host-bin"
    host_bin.mkdir()
    java_stub = host_bin / "java"
    java_stub.write_text('#!/bin/sh\necho \'openjdk version "21.0.5" 2024-10-15\' >&2\n', encoding="utf-8")
    java_stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(host_bin))

    apps_dir = tmp_path / "host-apps"
    apps_dir.mkdir()
    sage_bin = apps_dir / "sage"
    sage_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sage_bin.chmod(0o755)
    msf_jar = apps_dir / "MSFragger-4.4.jar"
    msf_jar.write_bytes(managed_env["msf_jar"])

    tool_supply.detect(source=_FixedSource(common_dirs=[str(apps_dir)]))

    hash_calls: list[Path] = []
    real_hash = dv._hash_regular_nofollow

    def _spy_sha(p: Path, expected: tuple[int, int, int, int]) -> str | None:
        hash_calls.append(p)
        return real_hash(p, expected)

    monkeypatch.setattr(dv, "_hash_regular_nofollow", _spy_sha)

    first = api_client.get("/api/tools/catalog").json()
    second = api_client.get("/api/tools/catalog").json()
    assert len(hash_calls) == 1  # cached across repeated GET /api/tools/catalog calls

    disc = first["discovery"]
    assert disc["status"] == "ready"
    rt_by_id = {rt["id"]: rt for rt in disc["runtimes"]}
    assert rt_by_id["java21"]["ready"] is True
    assert rt_by_id["java21"]["source"] == "system"
    assert rt_by_id["java21"]["version"] == "21.0.5"

    open_by_tool = {t["tool"]: t for t in disc["open_tools"]}
    assert "sage" in open_by_tool
    assert open_by_tool["sage"]["source"] == "installed"

    rc = [c for c in disc["restricted_candidates"] if c["tool"] == "msfragger"]
    assert len(rc) == 1
    assert rc[0]["path"] == str(msf_jar)
    assert rc[0]["sha256"] == hashlib.sha256(managed_env["msf_jar"]).hexdigest()
    assert rc[0]["sha256_matched"] is True
    assert rc[0]["already_installed"] is False

    # Discovery MUST NEVER auto-accept licenses or auto-bind restricted tools.
    assert tool_settings.read_paths(paths.state_dir / "registry") == {}
    assert tool_settings.read_licenses(paths.state_dir / "registry") == {}

    # Module host-satisfaction reflects host java21 and sage.
    mod_by_name = {m["name"]: m for m in second["modules"]}
    assert mod_by_name["java21"]["satisfied_by_host"] is True
    assert mod_by_name["java21"]["host_tools_found"] == ["java21"]
    assert mod_by_name["java21"]["missing_tools"] == []
    assert mod_by_name["bottomup-open"]["satisfied_by_host"] is True
    assert mod_by_name["bottomup-open"]["host_tools_found"] == ["sage"]
    assert mod_by_name["bottomup-open"]["missing_tools"] == []

    # Restricted entry surfaces host_matched_path and host_usable without auto-installing.
    msf_restr = next(r for r in second["restricted"] if r["name"] == "msfragger")
    assert (msf_restr["installed"], msf_restr["host_matched_path"], msf_restr["host_mismatch_path"]) == (
        False, str(msf_jar), None,
    )
    assert msf_restr["host_usable"] is True

    # Scenario diff treats host-usable restricted tools as satisfied while preserving restricted list.
    fp = {s["id"]: s for s in second["scenarios"]}["bottomup-fragpipe"]
    assert {"java21", "msfragger"} <= set(fp["satisfied_tools"])
    assert "msfragger" not in fp["missing_tools"] and "ionquant" in fp["missing_tools"]
    assert "msfragger" in fp["restricted"] and fp["missing_modules"] == [] and fp["estimated_bytes"] == 0


def test_scan_dirs_endpoints_refresh_and_omitted_scan_dir_path(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths: LauncherPaths = managed_env["paths"]
    custom = tmp_path / "custom-fragpipe"
    custom.mkdir()
    msf_jar = custom / "MSFragger-4.4.jar"
    msf_jar.write_bytes(managed_env["msf_jar"])

    # Static routes are not intercepted by /api/tools/{name}.
    g0 = api_client.get("/api/tools/scan-dirs")
    assert g0.status_code == 200, g0.text
    assert g0.json()["custom_dirs"] == []

    # Invalid inputs rejected with 422.
    for bad in ("", "   ", "relative/dir", "/tmp/bad\x00dir", str(tmp_path / "missing-dir")):
        assert api_client.post("/api/tools/scan-dirs", json={"path": bad}).status_code == 422, bad
    reg_file = tmp_path / "file.bin"
    reg_file.write_bytes(b"x")
    assert api_client.post("/api/tools/scan-dirs", json={"path": str(reg_file)}).status_code == 422

    # Valid POST persists custom dir, runs bounded scan, and returns scan report.
    p1 = api_client.post("/api/tools/scan-dirs", json={"path": str(custom)})
    assert p1.status_code == 200, p1.text
    p1_body = p1.json()
    assert str(custom.resolve()) in p1_body["custom_dirs"]
    assert (paths.state_dir / SCAN_DIRS_FILENAME).is_file()
    assert len(p1_body["scan"]["candidates"]) == 1
    assert p1_body["scan"]["candidates"][0]["tool"] == "msfragger"
    assert p1_body["scan"]["candidates"][0]["sha256_matched"] is True

    # Catalog discovery immediately surfaces the scanned candidate.
    cat = api_client.get("/api/tools/catalog").json()
    assert str(custom.resolve()) in cat["discovery"]["custom_dirs"]
    cands = cat["discovery"]["restricted_candidates"]
    assert any(c["tool"] == "msfragger" and c["sha256_matched"] is True for c in cands)

    # POST /api/tools/scan-dir with omitted path scans default + custom dirs.
    monkeypatch.setattr(
        "topdown_agent.launcher.scan_dirs.default_linux_scan_dirs",
        lambda home=None: [],
    )
    scan_all = api_client.post("/api/tools/scan-dir", json={})
    assert scan_all.status_code == 200, scan_all.text
    assert any(c["tool"] == "msfragger" for c in scan_all.json()["candidates"])

    # POST /api/tools/discovery/refresh triggers background scan and returns scanning status.
    ref = api_client.post("/api/tools/discovery/refresh")
    assert ref.status_code in (200, 202), ref.text
    assert ref.json()["status"] == "scanning"
    tool_supply.flush_detect(timeout=3.0)

    # DELETE removes custom dir.
    d1 = api_client.delete("/api/tools/scan-dirs", params={"path": str(custom)})
    assert d1.status_code == 200, d1.text
    assert d1.json()["custom_dirs"] == []
    assert api_client.get("/api/tools/scan-dirs").json()["custom_dirs"] == []


def test_discovery_endpoints_do_no_blocking_io_under_blockbuster(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blockbuster import blockbuster_ctx

    scan_dir = tmp_path / "bb-custom"
    scan_dir.mkdir()
    monkeypatch.setattr(
        "topdown_agent.launcher.scan_dirs.default_linux_scan_dirs",
        lambda home=None: [],
    )
    with blockbuster_ctx():
        assert api_client.get("/api/tools/scan-dirs").status_code == 200
        assert api_client.post("/api/tools/scan-dirs", json={"path": str(scan_dir)}).status_code == 200
        assert api_client.post("/api/tools/scan-dir", json={}).status_code == 200
        assert api_client.get("/api/tools/catalog").status_code == 200
        assert api_client.post("/api/tools/discovery/refresh").status_code in (200, 202)
        assert api_client.delete("/api/tools/scan-dirs", params={"path": str(scan_dir)}).status_code == 200


def test_disabling_tool_via_api_excludes_it_from_catalog_discovery_and_host_satisfaction(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("PATH", str(empty_bin))

    apps_dir = tmp_path / "host-apps"
    apps_dir.mkdir()
    sage_bin = apps_dir / "sage"
    sage_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    sage_bin.chmod(0o755)

    tool_supply.detect(source=_FixedSource(common_dirs=[str(apps_dir)]))
    before = api_client.get("/api/tools/catalog").json()
    assert any(t["tool"] == "sage" for t in before["discovery"]["open_tools"])
    mod_before = next(m for m in before["modules"] if m["name"] == "bottomup-open")
    assert mod_before["satisfied_by_host"] is True

    # Disable sage via the real HTTP API (writes to tool_settings.registry_root()).
    toggle = api_client.put("/api/tools/sage/enabled", json={"enabled": False})
    assert toggle.status_code == 200, toggle.text

    after = api_client.get("/api/tools/catalog").json()
    assert all(t["tool"] != "sage" for t in after["discovery"]["open_tools"])
    mod_after = next(m for m in after["modules"] if m["name"] == "bottomup-open")
    assert mod_after["satisfied_by_host"] is False

