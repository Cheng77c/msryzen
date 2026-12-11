"""/api/tool-trust — the settings page's view of installed programs, and the only
writer of confirmation records (design §5, §5.1)."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.service import tool_discovery, trust


@pytest.fixture
def exe(tmp_path, monkeypatch) -> str:
    monkeypatch.delenv(trust.ENV_TRUST_DIR, raising=False)
    p = tmp_path / "Programs" / "TopPIC" / "toppic"
    p.parent.mkdir(parents=True)
    shutil.copy2(sys.executable if sys.platform == "win32" else "/bin/true", p)
    src = tool_discovery.PosixSource()
    src.path_dirs = lambda: [str(p.parent)]           # type: ignore[method-assign]
    src.common_dirs = lambda: []                       # type: ignore[method-assign]
    monkeypatch.setattr(tool_discovery, "default_source", lambda: src)
    return str(p)


def test_list_confirm_revoke(api_client: TestClient, exe: str, tmp_path: Path):
    body = api_client.get("/api/tool-trust/programs").json()
    assert "applies" not in body
    assert [(c["tool"], c["path"], c["state"]) for c in body["candidates"]] == [
        ("toppic-suite", exe, "unconfirmed")]
    assert body["records"] == []

    r = api_client.post("/api/tool-trust/programs/confirm", json={"path": exe, "label": "TopPIC"})
    assert r.status_code == 200
    rec = r.json()["record"]
    assert (rec["path"], rec["state"], rec["label"]) == (os.path.realpath(exe), "confirmed", "TopPIC")
    assert rec["sha256"] == trust.file_sha256(exe)
    assert (tmp_path / ".msryzen/state/registry" / "trust").is_dir()
    body = api_client.get("/api/tool-trust/programs").json()
    assert [c["state"] for c in body["candidates"]] == ["confirmed"]
    assert [r["state"] for r in body["records"]] == ["confirmed"]

    r = api_client.post("/api/tool-trust/programs/revoke", json={"path": exe})
    assert r.status_code == 200 and r.json()["record"]["state"] == "revoked"
    assert [c["state"] for c in api_client.get("/api/tool-trust/programs").json()["candidates"]] == [
        "revoked"]


@pytest.mark.parametrize("path", ["relative/toppic", "/no/such/program"])
def test_confirm_refuses_what_is_not_an_existing_absolute_file(api_client: TestClient, path: str):
    assert api_client.post("/api/tool-trust/programs/confirm", json={"path": path}).status_code == 400


def test_revoke_unknown_is_404(api_client: TestClient, exe: str):
    assert api_client.post("/api/tool-trust/programs/revoke", json={"path": exe}).status_code == 404


def test_a_tool_named_installed_is_not_shadowed(api_client: TestClient):
    """The routes live under their own prefix, not under /api/tools/{name}."""
    assert api_client.get("/api/tools/installed").status_code == 404


def test_runtime_environment_facts_exposed_on_trust_and_supply_endpoints(
    api_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    programs = api_client.get("/api/tool-trust/programs").json()
    supply = api_client.get("/api/tools/supply/state").json()
    expected_plat = "windows" if sys.platform == "win32" else "darwin" if sys.platform == "darwin" else "linux"
    assert programs["platform"] == expected_plat
    assert programs["sandbox_profile"] == "desktop"
    assert supply["platform"] == expected_plat
    assert supply["sandbox_profile"] == "desktop"

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    assert api_client.get("/api/tool-trust/programs").json()["sandbox_profile"] == "sandbox"
    assert api_client.get("/api/tools/supply/state").json()["sandbox_profile"] == "sandbox"
