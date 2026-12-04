"""API characterization and attack-list tests for /api/tools setup, catalog, tasks, and hot reload."""
from __future__ import annotations

import hashlib
import io
import json
import threading
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from deploy.linux.assemble_test_release import pack_deterministic_tar_gz
from tests.launcher.test_tool_import import _create_java21_module, _seed_release
from topdown_agent.api.deps import get_job_manager
from topdown_agent.launcher.config_gen import GENERATED_TOOL_SERVICE_TOML, generate_tool_service_config
from topdown_agent.launcher.generations import INSTALL_LOCK_FILENAME, read_installed_modules
from topdown_agent.launcher.paths import LauncherPaths, load_current_runtime
from topdown_agent.platform_layer import file_lock
from topdown_agent.runtime.tool_tasks import reset_tool_task_manager
from topdown_agent.service import tool_settings, tool_status, tool_supply
from topdown_agent.service.service import ToolService


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)
    return buf.getvalue()


@dataclass
class _FakeResponse:
    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    chunk_delay_s: float = 0.0
    _stream: io.BytesIO = field(init=False)

    def __post_init__(self) -> None:
        self._stream = io.BytesIO(self.body)

    def read(self, size: int = -1) -> bytes:
        if self.chunk_delay_s > 0:
            time.sleep(self.chunk_delay_s)
        return self._stream.read(size)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self._stream.close()


def _create_tool_module(
    release_dir: Path,
    *,
    name: str,
    version: str,
    depends: list[str] | None = None,
    vendor_licenses: list[str] | None = None,
    tool_name: str | None = None,
    default: bool = False,
) -> dict[str, Any]:
    """Build a deterministic module tarball with an executable stub tool."""
    stage = release_dir / f".{name}-stage"
    bin_name = tool_name or name
    tool_bin = stage / "bin" / bin_name
    tool_bin.parent.mkdir(parents=True, exist_ok=True)
    tool_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    tool_bin.chmod(0o755)
    lic = stage / "licenses" / "LICENSE.txt"
    lic.parent.mkdir(parents=True, exist_ok=True)
    lic.write_text("License text\n", encoding="utf-8")

    canonical = "".join(
        f"F\t{p.relative_to(stage).as_posix()}\t{_sha256(p.read_bytes())}\n"
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    )
    digest = _sha256(canonical.encode("utf-8"))[:12]
    tools_section = (
        {tool_name: {"binary": f"bin/{tool_name}", "version": version}}
        if tool_name
        else {}
    )
    manifest = {
        "schema": 1,
        "name": name,
        "version": version,
        "digest": digest,
        "depends": list(depends or ()),
        "default": default,
        "vendor_licenses": list(vendor_licenses or ()),
        "conda_envs": [],
        "roots": {},
        "env": {},
        "env_paths": {},
        "runtimes": {},
        "tools": tools_section,
    }
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tar_name = f"{name}-{digest}.tar.gz"
    size, sha = pack_deterministic_tar_gz(stage, release_dir / tar_name)
    for item in sorted(stage.rglob("*"), reverse=True):
        item.unlink() if item.is_file() else item.rmdir()
    stage.rmdir()
    return {
        "version": version,
        "digest": digest,
        "depends": list(depends or ()),
        "default": default,
        "payload": {"file": tar_name, "size": size, "sha256": sha},
        "vendor_licenses": list(vendor_licenses or ()),
        "tools": (
            {tool_name: {"version": version, "license": "MIT", "license_file": "licenses/LICENSE.txt"}}
            if tool_name
            else {}
        ),
    }


def _configure_xdg(monkeypatch: pytest.MonkeyPatch, paths: LauncherPaths) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(paths.data_dir.parent))
    monkeypatch.setenv("XDG_STATE_HOME", str(paths.state_dir.parent))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(paths.run_dir.parent))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))


def _poll_task(client: TestClient, task_id: str, timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/api/tools/tasks/{task_id}")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.02)
    raise AssertionError(f"task {task_id} did not finish within {timeout}s")


@pytest.fixture(autouse=True)
def _reset_setup_state():
    reset_tool_task_manager()
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    reset_tool_task_manager()
    tool_supply._reset_for_tests()
    tool_status.invalidate()


def _build_restricted_table(
    msf_jar: bytes,
    msf_zip: bytes,
    iq_jar: bytes,
    iq_zip: bytes,
    mq_dll: bytes,
    mq_zip: bytes,
) -> dict[str, Any]:
    return {
        "msfragger": {
            "version": "4.4",
            "acquire": "nesvilab_upgrader",
            "accepted_sha256": [_sha256(msf_jar), _sha256(msf_zip)],
            "requires": ["java21"],
            "license_url": "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
            "official_url": "https://msfragger.nesvilab.org/",
            "endpoint": "https://msfragger-upgrader.nesvilab.org/upgrader/",
            "download_id": "Release 4.4$zip",
            "allowed_download_hosts": ["msfragger-upgrader.nesvilab.org"],
            "agreements": [
                {
                    "id": "academic",
                    "field": "transfer",
                    "value": "academic",
                    "label": "MSFragger Academic License",
                    "url": "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
                },
                {
                    "id": "thermo_raw",
                    "field": "agreement2",
                    "value": "true",
                    "label": "Thermo Raw File Reader License",
                    "url": "https://msfragger-upgrader.nesvilab.org/msfragger/RawFileRdr.pdf",
                },
            ],
        },
        "ionquant": {
            "version": "1.11.20",
            "acquire": "direct_license",
            "accepted_sha256": [_sha256(iq_jar), _sha256(iq_zip)],
            "requires": ["java21"],
            "license_url": "https://downloads.example.org/ionquant/LICENSE.pdf",
            "official_url": "https://ionquant.nesvilab.org/",
            "download_url": "https://downloads.example.org/ionquant/IonQuant-1.11.20.zip",
            "allowed_download_hosts": ["downloads.example.org"],
        },
        "maxquant": {
            "version": "2.8.1.0",
            "acquire": "url_or_import",
            "accepted_sha256": [_sha256(mq_dll), _sha256(mq_zip)],
            "requires": ["dotnet8"],
            "license_url": "https://maxquant.org/",
            "official_url": "https://maxquant.org/",
            "register_url": "https://maxquant.org/download_asset/maxquant/latest",
            "allowed_download_hosts": ["maxquant.org", "*.maxquant.org"],
        },
    }


class _EmptyDiscoverySource:
    def uninstall_entries(self) -> tuple[Any, ...]:
        return ()

    def app_paths(self) -> tuple[Any, ...]:
        return ()

    def path_dirs(self) -> list[str]:
        return []

    def common_dirs(self) -> list[str]:
        return []


@pytest.fixture
def managed_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Seed an isolated Linux managed runtime with modules and restricted tools."""
    msf_jar = b"PK\x03\x04msfragger-4.4-jar-bytes"
    msf_zip = _zip_bytes({"MSFragger-4.4/MSFragger-4.4.jar": msf_jar})
    iq_jar = b"PK\x03\x04ionquant-1.11.20-jar-bytes"
    iq_zip = _zip_bytes({"IonQuant-1.11.20/IonQuant-1.11.20.jar": iq_jar})
    mq_dll = b"MZmaxquant-2.8.1.0-dll-bytes"
    mq_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": mq_dll})

    rel_dir = tmp_path / "release-0.2.0"
    rel_dir.mkdir(parents=True, exist_ok=True)
    modules = {
        "wine": _create_tool_module(rel_dir, name="wine", version="11.23", default=True),
        "topdown": _create_tool_module(
            rel_dir,
            name="topdown",
            version="1.8.1",
            depends=["wine"],
            vendor_licenses=["thermo"],
            tool_name="topfd",
            default=True,
        ),
        "bottomup-open": _create_tool_module(rel_dir, name="bottomup-open", version="1.0.0", tool_name="sage"),
        "java21": _create_java21_module(rel_dir),
        "dotnet8": _create_tool_module(rel_dir, name="dotnet8", version="8.0.34", vendor_licenses=["bruker"]),
    }
    restricted = _build_restricted_table(msf_jar, msf_zip, iq_jar, iq_zip, mq_dll, mq_zip)
    paths, rel_dir, raw_manifest = _seed_release(tmp_path, restricted=restricted, modules=modules)
    _configure_xdg(monkeypatch, paths)

    cfg_path = generate_tool_service_config(load_current_runtime(paths.data_dir), paths)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_path))
    monkeypatch.setattr(tool_supply.tool_discovery, "default_source", _EmptyDiscoverySource)
    return {
        "paths": paths,
        "rel_dir": rel_dir,
        "cfg_path": cfg_path,
        "manifest": raw_manifest,
        "msf_jar": msf_jar,
        "msf_zip": msf_zip,
        "iq_jar": iq_jar,
        "iq_zip": iq_zip,
        "mq_dll": mq_dll,
        "mq_zip": mq_zip,
    }


# ── Attack 1: Unmanaged environment degrades gracefully ──────────────────────


def test_unmanaged_catalog_returns_false_and_install_is_refused(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "empty-state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "empty-run"))

    resp = api_client.get("/api/tools/catalog")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["managed_install_available"] is False
    assert body["product_version"] is None
    assert body["wizard_completed"] is False
    assert body["modules"] == []
    assert isinstance(body["restricted"], list)
    assert isinstance(body["scenarios"], list)

    inst = api_client.post(
        "/api/tools/modules/install",
        json={"modules": ["topdown"], "accepted_vendor_licenses": ["thermo"]},
    )
    assert inst.status_code in (400, 503), inst.text
    assert inst.json()["error_code"] == "MANAGED_INSTALL_UNAVAILABLE"

    acq = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={"mode": "local_path", "path": "/tmp/fake.jar", "accepted_licenses": True},
    )
    assert acq.status_code in (400, 503), acq.text


# ── Attack 7: Route precedence, profile, setup-state ─────────────────────────


def test_static_setup_routes_are_not_intercepted_by_tool_name_route(
    api_client: TestClient, managed_env: dict[str, Any],
) -> None:
    assert api_client.get("/api/tools/catalog").status_code == 200
    assert api_client.get("/api/tools/tasks").status_code == 200
    assert api_client.get("/api/tools/academic-profile").status_code == 200
    assert api_client.get("/api/tools/setup-state").status_code == 200

    catalog = api_client.get("/api/tools/catalog").json()
    assert catalog["managed_install_available"] is True
    assert catalog["product_version"] == "0.2.0"
    mod_by_name = {m["name"]: m for m in catalog["modules"]}
    assert "topdown" in mod_by_name
    assert mod_by_name["topdown"]["depends"] == ["wine"]
    assert mod_by_name["topdown"]["vendor_licenses"] == ["thermo"]
    assert "thermo" in mod_by_name["topdown"]["vendor_license_notices"]
    assert mod_by_name["topdown"]["installed"] is False
    restr_by_name = {r["name"]: r for r in catalog["restricted"]}
    assert restr_by_name["msfragger"]["acquire"] == "nesvilab_upgrader"
    assert len(restr_by_name["msfragger"]["agreements"]) == 2
    assert "msfragger-closed" in restr_by_name["msfragger"]["bound_tools"]
    scenario_ids = {s["id"] for s in catalog["scenarios"]}
    assert {"topdown-default", "bottomup-open", "bottomup-fragpipe", "dia", "maxquant", "stats-r"} <= scenario_ids


def test_academic_profile_and_setup_state_roundtrip_and_validation(
    api_client: TestClient, managed_env: dict[str, Any],
) -> None:
    paths: LauncherPaths = managed_env["paths"]
    assert api_client.get("/api/tools/academic-profile").json() == {"profile": None}

    bad = api_client.put(
        "/api/tools/academic-profile",
        json={"first_name": "Ada", "last_name": "Lovelace", "email": "not-an-email", "institution": "Uni"},
    )
    assert bad.status_code == 422

    ok = api_client.put(
        "/api/tools/academic-profile",
        json={
            "first_name": "Ada",
            "last_name": "Lovelace",
            "email": "ada@example.org",
            "institution": "State University",
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["profile"]["email"] == "ada@example.org"
    assert api_client.get("/api/tools/academic-profile").json()["profile"]["first_name"] == "Ada"
    profile_file = paths.state_dir / "academic-profile.json"
    assert profile_file.is_file()
    assert (profile_file.stat().st_mode & 0o777) == 0o600

    assert api_client.get("/api/tools/setup-state").json() == {"wizard_completed": False}
    put_state = api_client.put("/api/tools/setup-state", json={"wizard_completed": True})
    assert put_state.status_code == 200
    assert put_state.json() == {"wizard_completed": True}
    assert api_client.get("/api/tools/setup-state").json() == {"wizard_completed": True}
    assert api_client.get("/api/tools/catalog").json()["wizard_completed"] is True


# ── Attack 2: Fail-closed license & agreement validation (422) ───────────────


def test_module_install_rejects_missing_vendor_license_without_starting_task(
    api_client: TestClient, managed_env: dict[str, Any],
) -> None:
    resp = api_client.post(
        "/api/tools/modules/install",
        json={"modules": ["topdown"], "accepted_vendor_licenses": []},
    )
    assert resp.status_code == 422, resp.text
    body = resp.json()
    assert body["error_code"] == "VENDOR_LICENSES_NOT_ACCEPTED"
    assert "thermo" in body["missing_vendor_licenses"]
    assert api_client.get("/api/tools/tasks").json()["tasks"] == []


def test_restricted_acquire_rejects_unaccepted_licenses_without_network(
    api_client: TestClient, managed_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    net_calls: list[str] = []

    def _forbid_http(req: Any, _timeout: float) -> Any:
        net_calls.append(req.full_url)
        raise AssertionError("network must not be called on 422 pre-validation failure")

    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _forbid_http)

    r1 = api_client.post(
        "/api/tools/restricted/ionquant/acquire",
        json={"mode": "direct_license", "accepted_licenses": False},
    )
    assert r1.status_code == 422

    r2 = api_client.post(
        "/api/tools/restricted/maxquant/acquire",
        json={
            "mode": "url",
            "url": "https://maxquant.org/MaxQuant.zip",
            "accepted_licenses": False,
            "accepted_vendor_licenses": ["bruker"],
        },
    )
    assert r2.status_code == 422

    r3 = api_client.post(
        "/api/tools/restricted/maxquant/acquire",
        json={
            "mode": "url",
            "url": "https://maxquant.org/MaxQuant.zip",
            "accepted_licenses": True,
            "accepted_vendor_licenses": [],
        },
    )
    assert r3.status_code == 422
    assert r3.json()["error_code"] == "VENDOR_LICENSES_NOT_ACCEPTED"

    r4 = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={"mode": "local_path", "path": "/tmp/MSFragger-4.4.jar", "accepted_licenses": False},
    )
    assert r4.status_code == 422
    assert net_calls == []
    assert api_client.get("/api/tools/tasks").json()["tasks"] == []


def test_nesvilab_acquire_rejects_incomplete_agreements_or_code_without_network(
    api_client: TestClient, managed_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    net_calls: list[str] = []

    def _forbid_http(req: Any, _timeout: float) -> Any:
        net_calls.append(req.full_url)
        raise AssertionError("network must not be called on 422 pre-validation failure")

    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _forbid_http)

    r_partial = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={
            "mode": "nesvilab_upgrader",
            "action": "request_code",
            "accepted_agreements": ["academic"],
            "profile": {
                "first_name": "Ada",
                "last_name": "Lovelace",
                "email": "ada@example.org",
                "institution": "State University",
            },
        },
    )
    assert r_partial.status_code == 422
    assert r_partial.json()["error_code"] == "AGREEMENTS_NOT_ACCEPTED"

    r_empty_code = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={
            "mode": "nesvilab_upgrader",
            "action": "download",
            "accepted_agreements": ["academic", "thermo_raw"],
            "verification_code": "   ",
        },
    )
    assert r_empty_code.status_code == 422
    assert api_client.post(
        "/api/tools/restricted/nonexistent/acquire",
        json={"mode": "local_path", "path": "/tmp/x", "accepted_licenses": True},
    ).status_code == 404
    assert api_client.get("/api/tools/tasks/no-such-task").status_code == 404
    assert net_calls == []
    assert api_client.get("/api/tools/tasks").json()["tasks"] == []


# ── Attack 3: Exclusive install lock contention ──────────────────────────────


def test_module_install_and_restricted_acquire_report_install_lock_busy(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    paths: LauncherPaths = managed_env["paths"]
    jar = tmp_path / "MSFragger-4.4.jar"
    jar.write_bytes(managed_env["msf_jar"])

    lock_path = paths.data_dir / INSTALL_LOCK_FILENAME
    with file_lock.exclusive(lock_path, timeout=0.0):
        r_mod = api_client.post(
            "/api/tools/modules/install",
            json={"modules": ["bottomup-open"], "accepted_vendor_licenses": []},
        )
        assert r_mod.status_code == 202, r_mod.text
        done_mod = _poll_task(api_client, r_mod.json()["task_id"])
        assert done_mod["status"] == "failed"
        assert done_mod["error_code"] == "INSTALL_LOCK_BUSY"

        r_res = api_client.post(
            "/api/tools/restricted/msfragger/acquire",
            json={
                "mode": "local_path",
                "path": str(jar),
                "link": True,
                "accepted_licenses": True,
            },
        )
        assert r_res.status_code == 202, r_res.text
        done_res = _poll_task(api_client, r_res.json()["task_id"])
        assert done_res["status"] == "failed"
        assert done_res["error_code"] == "INSTALL_LOCK_BUSY"


# ── Attack 4 & 6: Async install, acquire, cancel, and hot reload closed loop ─


def test_module_install_triggers_hot_reload_of_tool_service_and_supply_state(
    api_client: TestClient, managed_env: dict[str, Any],
) -> None:
    paths: LauncherPaths = managed_env["paths"]
    cfg_path: Path = managed_env["cfg_path"]
    real_svc = ToolService.from_config_file(cfg_path)
    get_job_manager()._service = real_svc
    tool_supply.detect()

    before_supply = api_client.get("/api/tools/supply/state").json()
    before_sage = next(t for t in api_client.get("/api/tools").json()["tools"] if t["name"] == "sage")
    assert before_sage["source"] == "missing"

    resp = api_client.post(
        "/api/tools/modules/install",
        json={"modules": ["bottomup-open"], "accepted_vendor_licenses": []},
    )
    assert resp.status_code == 202, resp.text
    done = _poll_task(api_client, resp.json()["task_id"])
    assert done["status"] == "completed", done
    assert "bottomup-open" in read_installed_modules(paths.data_dir)
    assert (paths.run_dir / GENERATED_TOOL_SERVICE_TOML).is_file()
    assert "sage" in real_svc.config.binaries

    after_supply = api_client.get("/api/tools/supply/state").json()
    assert after_supply["generation"] > before_supply["generation"]
    after_sage = next(t for t in api_client.get("/api/tools").json()["tools"] if t["name"] == "sage")
    assert after_sage["source"] == "bundled"
    assert after_sage["available"] is True


def test_nesvilab_request_code_and_download_hot_reload(
    api_client: TestClient, managed_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    paths: LauncherPaths = managed_env["paths"]
    real_svc = ToolService.from_config_file(managed_env["cfg_path"])
    get_job_manager()._service = real_svc
    tool_supply.detect()

    def _fake_opener(req: Any, _timeout: float) -> _FakeResponse:
        if req.full_url.endswith("upgrade_download.php"):
            return _FakeResponse(status=200, body=b"Verification code sent to your email.")
        if "download.php" in req.full_url:
            return _FakeResponse(
                status=200,
                body=managed_env["msf_zip"],
                headers={
                    "Content-Type": "application/zip",
                    "Content-Length": str(len(managed_env["msf_zip"])),
                    "Content-Disposition": 'attachment; filename="MSFragger-4.4.zip"',
                },
            )
        raise AssertionError(f"unexpected url: {req.full_url}")

    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))
    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _fake_opener)

    req_code = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={
            "mode": "nesvilab_upgrader",
            "action": "request_code",
            "accepted_agreements": ["academic", "thermo_raw"],
            "save_profile": True,
            "profile": {
                "first_name": "Ada",
                "last_name": "Lovelace",
                "email": "ada@example.org",
                "institution": "State University",
            },
        },
    )
    assert req_code.status_code == 200, req_code.text
    assert req_code.json()["ok"] is True and req_code.json()["email_sent"] is True
    assert (paths.state_dir / "academic-profile.json").is_file()

    dl = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={
            "mode": "nesvilab_upgrader",
            "action": "download",
            "accepted_agreements": ["academic", "thermo_raw"],
            "verification_code": "CODE-12345",
        },
    )
    assert dl.status_code == 202, dl.text
    done = _poll_task(api_client, dl.json()["task_id"])
    assert done["status"] == "completed", done
    assert done["downloaded_bytes"] == len(managed_env["msf_zip"])
    assert "java" in real_svc.config.runtimes

    catalog = api_client.get("/api/tools/catalog").json()
    msf_row = next(r for r in catalog["restricted"] if r["name"] == "msfragger")
    assert msf_row["installed"] is True and msf_row["linked"] is False
    assert msf_row["binary_path"] is not None


def test_local_path_link_mode_and_url_ssrf_and_transitive_module_closure(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    paths: LauncherPaths = managed_env["paths"]
    real_svc = ToolService.from_config_file(managed_env["cfg_path"])
    get_job_manager()._service = real_svc
    tool_supply.detect()

    # Link mode for ionquant in place (no copy into data_dir/tools).
    local_iq = tmp_path / "external" / "IonQuant-1.11.20.jar"
    local_iq.parent.mkdir(parents=True)
    local_iq.write_bytes(managed_env["iq_jar"])
    link_resp = api_client.post(
        "/api/tools/restricted/ionquant/acquire",
        json={"mode": "local_path", "path": str(local_iq), "link": True, "accepted_licenses": True},
    )
    assert link_resp.status_code == 202, link_resp.text
    done_link = _poll_task(api_client, link_resp.json()["task_id"])
    assert done_link["status"] == "completed" and done_link["result"]["linked"] is True
    iq_row = next(r for r in api_client.get("/api/tools/catalog").json()["restricted"] if r["name"] == "ionquant")
    assert iq_row["installed"] is True and iq_row["linked"] is True
    assert iq_row["binary_path"] == str(local_iq.resolve())

    # URL mode with disallowed host fails task with structured SSRF error + URLs.
    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))
    bad_url = api_client.post(
        "/api/tools/restricted/maxquant/acquire",
        json={
            "mode": "url",
            "url": "https://evil.example.org/MaxQuant.zip",
            "accepted_licenses": True,
            "accepted_vendor_licenses": ["bruker"],
        },
    )
    assert bad_url.status_code == 202, bad_url.text
    done_bad = _poll_task(api_client, bad_url.json()["task_id"])
    assert done_bad["status"] == "failed" and done_bad["error_code"] == "SSRF_HOST_NOT_ALLOWED"
    assert done_bad["official_url"] == "https://maxquant.org/"

    # Transitive module install: requesting 'topdown' installs both 'wine' and 'topdown'.
    mod_resp = api_client.post(
        "/api/tools/modules/install",
        json={"modules": ["topdown"], "accepted_vendor_licenses": ["thermo"]},
    )
    assert mod_resp.status_code == 202, mod_resp.text
    done_mod = _poll_task(api_client, mod_resp.json()["task_id"])
    assert done_mod["status"] == "completed", done_mod
    installed = read_installed_modules(paths.data_dir)
    assert {"wine", "topdown"} <= set(installed)


def test_redetect_endpoint_reloads_updated_tool_service_toml(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    cfg_path: Path = managed_env["cfg_path"]
    real_svc = ToolService.from_config_file(cfg_path)
    get_job_manager()._service = real_svc
    tool_supply.detect()
    assert "topfd" not in real_svc.config.binaries

    stub = tmp_path / "topfd-stub"
    stub.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    stub.chmod(0o755)
    cfg_path.write_text(
        f'[supply]\nbundled = ["topfd"]\n\n[tools.topfd]\nbinary = "{stub}"\n',
        encoding="utf-8",
    )
    r = api_client.post("/api/tools/redetect")
    assert r.status_code == 200, r.text
    assert real_svc.config.binaries["topfd"].binary == str(stub)
    topfd_row = next(t for t in api_client.get("/api/tools").json()["tools"] if t["name"] == "topfd")
    assert topfd_row["source"] == "bundled"


def test_cancel_running_download_task_marks_cancelled(
    api_client: TestClient, managed_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    started = threading.Event()
    big_zip = managed_env["iq_zip"] + b"\x00" * (256 * 1024)

    class _SlowResponse:
        status = 200
        headers = {
            "Content-Type": "application/zip",
            "Content-Length": str(len(big_zip)),
            "Content-Disposition": 'attachment; filename="IonQuant-1.11.20.zip"',
        }

        def __init__(self) -> None:
            self._stream = io.BytesIO(big_zip)

        def read(self, size: int = -1) -> bytes:
            started.set()
            time.sleep(0.05)
            return self._stream.read(min(size, 4096) if size > 0 else 4096)

        def __enter__(self) -> _SlowResponse:
            return self

        def __exit__(self, *_args: object) -> None:
            self._stream.close()

    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))
    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: (lambda _req, _t: _SlowResponse()))

    resp = api_client.post(
        "/api/tools/restricted/ionquant/acquire",
        json={"mode": "direct_license", "accepted_licenses": True},
    )
    assert resp.status_code == 202, resp.text
    task_id = resp.json()["task_id"]
    assert started.wait(timeout=3.0)

    cancel_resp = api_client.post(f"/api/tools/tasks/{task_id}/cancel")
    assert cancel_resp.status_code == 200, cancel_resp.text
    done = _poll_task(api_client, task_id)
    assert done["status"] == "cancelled"
    assert done["stage"] == "cancelled"


# ── Attack 5: Scan directory limits, invalid paths, symlink safety ───────────


def test_scan_dir_finds_candidates_enforces_limits_and_skips_symlinks(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    scan_root = tmp_path / "scan-root"
    scan_root.mkdir()
    msf = scan_root / "MSFragger-4.4.jar"
    msf.write_bytes(managed_env["msf_jar"])

    # Symlink directory pointing outside must NOT be followed.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "IonQuant-1.11.20.jar").write_bytes(managed_env["iq_jar"])
    (scan_root / "linked-dir").symlink_to(outside)

    # Deeper nested directory to test max_depth clamping.
    deep = scan_root / "a" / "b" / "c" / "d" / "e" / "f" / "g"
    deep.mkdir(parents=True)
    (deep / "IonQuant-1.11.20.jar").write_bytes(managed_env["iq_jar"])

    res = api_client.post(
        "/api/tools/scan-dir",
        json={"path": str(scan_root), "max_depth": 99, "max_entries": 999999},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["root"] == str(scan_root)
    assert body["timed_out"] is False
    # Depth clamped to 6 -> depth 7 file is truncated, symlink skipped -> only msfragger found!
    assert body["truncated"] is True
    assert len(body["candidates"]) == 1
    cand = body["candidates"][0]
    assert cand["tool"] == "msfragger"
    assert cand["version"] == "4.4"
    assert cand["path"] == str(msf)
    assert cand["sha256_matched"] is True
    assert cand["already_installed"] is False

    # Already installed flag reflects local registry.
    tool_settings.set_path("msfragger-closed", str(msf), root=managed_env["paths"].state_dir / "registry")
    res2 = api_client.post("/api/tools/scan-dir", json={"path": str(scan_root), "max_depth": 1})
    assert res2.status_code == 200
    assert res2.json()["candidates"][0]["already_installed"] is True

    # Reject non-existent path and symlink root.
    assert api_client.post("/api/tools/scan-dir", json={"path": str(tmp_path / "missing-dir")}).status_code == 400
    sym_root = tmp_path / "sym-root"
    sym_root.symlink_to(scan_root)
    assert api_client.post("/api/tools/scan-dir", json={"path": str(sym_root)}).status_code == 400


def test_setup_endpoints_do_no_blocking_io_on_event_loop_under_blockbuster(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    from blockbuster import blockbuster_ctx

    scan_dir = tmp_path / "bb-scan"
    scan_dir.mkdir()
    with blockbuster_ctx():
        assert api_client.get("/api/tools/catalog").status_code == 200
        assert api_client.get("/api/tools/tasks").status_code == 200
        assert api_client.get("/api/tools/setup-state").status_code == 200
        assert api_client.put("/api/tools/setup-state", json={"wizard_completed": True}).status_code == 200
        assert api_client.get("/api/tools/academic-profile").status_code == 200
        assert api_client.post("/api/tools/scan-dir", json={"path": str(scan_dir)}).status_code == 200


# ── Review P0 / P1 / P2 regression tests ─────────────────────────────────────


def _apply_real_launcher_backend_env(
    monkeypatch: pytest.MonkeyPatch,
    paths: LauncherPaths,
    tmp_path: Path,
) -> Path:
    """Build real backend env via ``build_service_specs`` and strip all ``XDG_*`` vars."""
    from topdown_agent.launcher.config_gen import LaunchContext, build_service_specs
    from topdown_agent.launcher.ports import PortSet

    runtime = load_current_runtime(paths.data_dir)
    for rel in ("core/bin/python", "core/bin/node", "viewer-env/bin/python"):
        p = runtime.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            p.chmod(0o755)
    (runtime.app_dir / "templates").mkdir(parents=True, exist_ok=True)
    (runtime.app_dir / "langgraph.json").write_text('{"dependencies": ["."], "graphs": {}}\n', encoding="utf-8")
    (runtime.viewer_back_dir).mkdir(parents=True, exist_ok=True)
    (runtime.chatui_dir).mkdir(parents=True, exist_ok=True)

    ctx = LaunchContext(
        runtime=runtime,
        paths=paths,
        ports=PortSet.from_base(52010),
        workspace=tmp_path,
        token="t" * 64,
        home=tmp_path / "isolated-home",
        username="tester",
    )
    be_env = build_service_specs(ctx)["backend"].env
    for xdg_var in ("XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
        monkeypatch.delenv(xdg_var, raising=False)
    for key, val in be_env.items():
        if key not in ("PATH", "STUDIO_DESKTOP_TOKEN"):
            monkeypatch.setenv(key, val)
    return Path(be_env["TOOL_SERVICE_CONFIG"])


def test_real_launcher_env_separate_runtime_dir_keeps_reloaded_tools_after_redetect(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 Case A: real launcher strips XDG_RUNTIME_DIR; install + redetect must keep new tools."""
    base_paths: LauncherPaths = managed_env["paths"]
    sep_run_dir = tmp_path / "separate-xdg-runtime" / "msryzen"
    paths = LauncherPaths(
        data_dir=base_paths.data_dir,
        state_dir=base_paths.state_dir,
        run_dir=sep_run_dir,
        run_dir_from_xdg=True,
        pg_sock_dir=sep_run_dir / "pg",
        pg_sock_fallback=False,
    )
    cfg_path = _apply_real_launcher_backend_env(monkeypatch, paths, tmp_path)
    assert cfg_path == sep_run_dir / GENERATED_TOOL_SERVICE_TOML

    real_svc = ToolService.from_config_file(cfg_path)
    get_job_manager()._service = real_svc
    tool_supply.detect()
    assert api_client.get("/api/tools/catalog").json()["managed_install_available"] is True

    resp = api_client.post(
        "/api/tools/modules/install",
        json={"modules": ["bottomup-open"], "accepted_vendor_licenses": []},
    )
    assert resp.status_code == 202, resp.text
    assert _poll_task(api_client, resp.json()["task_id"])["status"] == "completed"
    assert real_svc.config.bundled_tools is not None and "sage" in real_svc.config.bundled_tools

    # Subsequent POST /api/tools/redetect must reload the updated TOOL_SERVICE_CONFIG, not wipe it.
    redetect = api_client.post("/api/tools/redetect")
    assert redetect.status_code == 200, redetect.text
    assert real_svc.config.bundled_tools is not None and "sage" in real_svc.config.bundled_tools
    assert "sage" in real_svc.config.binaries


def test_real_launcher_env_custom_data_and_state_dirs_resolve_catalog_and_writes(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0 Case B: real launcher strips XDG_DATA_HOME/XDG_STATE_HOME; catalog and state writes stay aligned."""
    paths: LauncherPaths = managed_env["paths"]
    _apply_real_launcher_backend_env(monkeypatch, paths, tmp_path)

    cat = api_client.get("/api/tools/catalog")
    assert cat.status_code == 200, cat.text
    assert cat.json()["managed_install_available"] is True
    assert cat.json()["product_version"] == "0.2.0"

    assert api_client.put("/api/tools/setup-state", json={"wizard_completed": True}).status_code == 200
    assert (paths.state_dir / "setup-state.json").is_file()
    put_prof = api_client.put(
        "/api/tools/academic-profile",
        json={
            "first_name": "Grace",
            "last_name": "Hopper",
            "email": "grace@example.org",
            "institution": "Research Institute",
        },
    )
    assert put_prof.status_code == 200, put_prof.text
    assert (paths.state_dir / "academic-profile.json").is_file()


@pytest.mark.parametrize("bad_path", ["", "   ", "/tmp/bad\x00path", "/tmp/bad\npath", "/tmp/bad\x1fpath"])
def test_scan_dir_and_local_path_reject_empty_nul_and_control_chars_with_422(
    api_client: TestClient, managed_env: dict[str, Any], bad_path: str,
) -> None:
    r_scan = api_client.post("/api/tools/scan-dir", json={"path": bad_path})
    assert r_scan.status_code == 422, (bad_path, r_scan.status_code, r_scan.text)
    assert r_scan.json()["error_code"] == "INVALID_PATH"

    r_acq = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={"mode": "local_path", "path": bad_path, "accepted_licenses": True},
    )
    assert r_acq.status_code == 422, (bad_path, r_acq.status_code, r_acq.text)
    assert r_acq.json()["error_code"] == "INVALID_PATH"
    assert api_client.get("/api/tools/tasks").json()["tasks"] == []


@pytest.mark.parametrize("bad_code", ["CODE\x001", "CODE\x1b1", "CODE\x7f1", "CODE\n1"])
def test_nesvilab_download_rejects_control_chars_in_verification_code_with_422(
    api_client: TestClient, managed_env: dict[str, Any], bad_code: str,
) -> None:
    resp = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={
            "mode": "nesvilab_upgrader",
            "action": "download",
            "accepted_agreements": ["academic", "thermo_raw"],
            "verification_code": bad_code,
        },
    )
    assert resp.status_code == 422, (bad_code, resp.status_code, resp.text)
    assert resp.json()["error_code"] == "INVALID_VERIFICATION_CODE"
    assert api_client.get("/api/tools/tasks").json()["tasks"] == []
