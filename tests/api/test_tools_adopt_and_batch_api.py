"""API tests for restricted tool host adopt, adopt-detected, mismatch dedup, and batch Nesvilab codes."""
from __future__ import annotations

import hashlib
import io
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.api.test_tools_setup_api import _create_tool_module, _poll_task, _zip_bytes
from tests.api.test_tools_setup_api import managed_env as _managed_env_fixture
from tests.launcher.test_tool_import import _create_java21_module, _seed_release
from topdown_agent.api.deps import get_job_manager
from topdown_agent.launcher.config_gen import generate_tool_service_config
from topdown_agent.launcher.paths import LauncherPaths, load_current_runtime
from topdown_agent.runtime import tool_discovery_view as dv
from topdown_agent.runtime.tool_tasks import reset_tool_task_manager
from topdown_agent.service import tool_settings, tool_status, tool_supply
from topdown_agent.service.service import ToolService

managed_env = _managed_env_fixture


@pytest.fixture(autouse=True)
def _reset_caches() -> Any:
    reset_tool_task_manager()
    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    yield
    tool_supply.flush_detect(timeout=3.0)
    reset_tool_task_manager()
    dv.reset_discovery_caches()
    tool_supply._reset_for_tests()
    tool_status.invalidate()


class _FixedSource:
    def __init__(self, *, common_dirs: list[str] | None = None) -> None:
        self._common_dirs = common_dirs or []

    def uninstall_entries(self) -> tuple[Any, ...]:
        return ()

    def app_paths(self) -> tuple[Any, ...]:
        return ()

    def path_dirs(self) -> list[str]:
        return []

    def common_dirs(self) -> list[str]:
        return list(self._common_dirs)


@dataclass
class _FakeResponse:
    status: int = 200
    body: bytes = b""
    headers: dict[str, str] = field(default_factory=dict)
    _stream: io.BytesIO = field(init=False)

    def __post_init__(self) -> None:
        self._stream = io.BytesIO(self.body)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self._stream.close()


def _seed_java_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    host_bin = tmp_path / "host-bin"
    host_bin.mkdir(exist_ok=True)
    java_stub = host_bin / "java"
    java_stub.write_text('#!/bin/sh\necho \'openjdk version "21.0.5" 2024-10-15\' >&2\n', encoding="utf-8")
    java_stub.chmod(0o755)
    monkeypatch.setenv("PATH", str(host_bin))
    return host_bin


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _multi_nesvilab_restricted_table(
    msf_jar: bytes, iq_jar: bytes, dt_jar: bytes, mq_dll: bytes,
) -> dict[str, Any]:
    return {
        "msfragger": {
            "version": "4.4",
            "acquire": "nesvilab_upgrader",
            "accepted_sha256": [_sha256(msf_jar)],
            "requires": ["java21"],
            "license_url": "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf",
            "official_url": "https://msfragger.nesvilab.org/",
            "endpoint": "https://msfragger-upgrader.nesvilab.org/upgrader/",
            "download_id": "Release 4.4$zip",
            "allowed_download_hosts": ["msfragger-upgrader.nesvilab.org"],
            "agreements": [
                {"id": "academic", "field": "transfer", "value": "academic", "label": "Academic", "url": "https://example.org/a"},
                {"id": "thermo_raw", "field": "agreement2", "value": "true", "label": "Thermo", "url": "https://example.org/t"},
            ],
        },
        "ionquant": {
            "version": "1.11.20",
            "acquire": "nesvilab_upgrader",
            "accepted_sha256": [_sha256(iq_jar)],
            "requires": ["java21"],
            "license_url": "https://msfragger-upgrader.nesvilab.org/ionquant/LICENSE-ACADEMIC.pdf",
            "official_url": "https://ionquant.nesvilab.org/",
            "endpoint": "https://msfragger-upgrader.nesvilab.org/ionquant/",
            "download_id": "1.11.20$zip",
            "allowed_download_hosts": ["msfragger-upgrader.nesvilab.org"],
            "agreements": [
                {"id": "academic", "field": "transfer", "value": "academic", "label": "Academic", "url": "https://example.org/i"},
            ],
        },
        "diatracer": {
            "version": "2.2.1",
            "acquire": "nesvilab_upgrader",
            "accepted_sha256": [_sha256(dt_jar)],
            "requires": ["java21"],
            "license_url": "https://msfragger-upgrader.nesvilab.org/diatracer/LICENSE-ACADEMIC.pdf",
            "official_url": "https://diatracer.nesvilab.org/",
            "endpoint": "https://msfragger-upgrader.nesvilab.org/diatracer/",
            "download_id": "2.2.1$zip",
            "allowed_download_hosts": ["msfragger-upgrader.nesvilab.org"],
            "agreements": [
                {"id": "academic", "field": "transfer", "value": "academic", "label": "Academic", "url": "https://example.org/d"},
            ],
        },
        "maxquant": {
            "version": "2.8.1.0",
            "acquire": "url_or_import",
            "accepted_sha256": [_sha256(mq_dll)],
            "requires": ["dotnet8"],
            "license_url": "https://maxquant.org/",
            "official_url": "https://maxquant.org/",
            "register_url": "https://maxquant.org/download_asset/maxquant/latest",
            "allowed_download_hosts": ["maxquant.org"],
        },
    }


@pytest.fixture
def multi_nesvilab_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Managed environment with three Nesvilab tools and one url_or_import tool."""
    msf_jar = b"PK\x03\x04msfragger-4.4-jar"
    iq_jar = b"PK\x03\x04ionquant-1.11.20-jar"
    dt_jar = b"PK\x03\x04diatracer-2.2.1-jar"
    mq_dll = b"MZmaxquant-2.8.1.0-dll"

    rel_dir = tmp_path / "release-0.2.0"
    rel_dir.mkdir(parents=True, exist_ok=True)
    modules = {
        "java21": _create_java21_module(rel_dir),
        "dotnet8": _create_tool_module(rel_dir, name="dotnet8", version="8.0.34"),
    }
    restricted = _multi_nesvilab_restricted_table(msf_jar, iq_jar, dt_jar, mq_dll)
    paths, _, _ = _seed_release(tmp_path, restricted=restricted, modules=modules)
    monkeypatch.setenv("XDG_DATA_HOME", str(paths.data_dir.parent))
    monkeypatch.setenv("XDG_STATE_HOME", str(paths.state_dir.parent))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(paths.run_dir.parent))
    monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
    cfg_path = generate_tool_service_config(load_current_runtime(paths.data_dir), paths)
    monkeypatch.setenv("TOOL_SERVICE_CONFIG", str(cfg_path))
    monkeypatch.setattr(tool_supply.tool_discovery, "default_source", _FixedSource)
    return {
        "paths": paths,
        "cfg_path": cfg_path,
        "msf_jar": msf_jar,
        "iq_jar": iq_jar,
        "dt_jar": dt_jar,
        "mq_dll": mq_dll,
    }


def test_same_tool_mismatch_dedup_across_catalog_scan_dir_and_scan_dirs(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    mq_dir = tmp_path / "maxquant-host"
    mq_dir.mkdir()
    mq_dll = mq_dir / "MaxQuantCmd.dll"
    mq_exe = mq_dir / "MaxQuantCmd.exe"
    msf_old = mq_dir / "MSFragger-3.0.jar"
    mq_dll.write_bytes(managed_env["mq_dll"])
    mq_exe.write_bytes(b"windows-wrapper-exe")
    msf_old.write_bytes(b"old-msfragger-jar")

    scan_dir_resp = api_client.post("/api/tools/scan-dir", json={"path": str(mq_dir)})
    assert scan_dir_resp.status_code == 200, scan_dir_resp.text
    cands = scan_dir_resp.json()["candidates"]
    assert [c["path"] for c in cands if c["tool"] == "maxquant"] == [str(mq_dll)]
    assert [c["path"] for c in cands if c["tool"] == "msfragger"] == [str(msf_old)]

    add_resp = api_client.post("/api/tools/scan-dirs", json={"path": str(mq_dir)})
    assert add_resp.status_code == 200, add_resp.text
    add_cands = add_resp.json()["scan"]["candidates"]
    assert [c["path"] for c in add_cands if c["tool"] == "maxquant"] == [str(mq_dll)]

    cat = api_client.get("/api/tools/catalog").json()
    disc_mq = [c for c in cat["discovery"]["restricted_candidates"] if c["tool"] == "maxquant"]
    assert [c["path"] for c in disc_mq] == [str(mq_dll)]
    restr_by_name = {r["name"]: r for r in cat["restricted"]}
    assert restr_by_name["maxquant"]["host_matched_path"] == str(mq_dll)
    assert restr_by_name["maxquant"]["host_mismatch_path"] is None
    assert restr_by_name["maxquant"]["host_usable"] is True
    assert restr_by_name["msfragger"]["host_matched_path"] is None
    assert restr_by_name["msfragger"]["host_mismatch_path"] == str(msf_old)
    assert restr_by_name["msfragger"]["host_usable"] is False


def test_adopt_verified_and_custom_version_in_managed_mode(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_java_stub(tmp_path, monkeypatch)
    paths: LauncherPaths = managed_env["paths"]
    real_svc = ToolService.from_config_file(managed_env["cfg_path"])
    get_job_manager()._service = real_svc
    tool_supply.detect()

    verified_jar = tmp_path / "MSFragger-4.4.jar"
    verified_jar.write_bytes(managed_env["msf_jar"])

    resp = api_client.post("/api/tools/restricted/msfragger/adopt", json={"path": str(verified_jar)})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert body["tool"] == "msfragger"
    assert body["path"] == str(verified_jar.resolve())
    assert body["sha256"] == _sha256(managed_env["msf_jar"])
    assert body["sha256_matched"] is True
    assert body["custom_version"] is False
    assert "msfragger-closed" in body["registered_tools"]
    assert not (paths.data_dir / "tools").exists()

    # Both /api/tools/catalog and /api/tools immediately reflect adopted tool and confirmed license.
    cat = api_client.get("/api/tools/catalog").json()
    msf_cat = next(r for r in cat["restricted"] if r["name"] == "msfragger")
    assert msf_cat["installed"] is True
    assert msf_cat["linked"] is True
    assert msf_cat["host_usable"] is True
    assert msf_cat["binary_path"] == str(verified_jar.resolve())

    tools = {t["name"]: t for t in api_client.get("/api/tools").json()["tools"]}
    assert tools["msfragger-closed"]["source"] == "configured"
    assert tools["msfragger-closed"]["available"] is True

    # Unverified custom version rejected by default, accepted with allow_unverified_version=True.
    custom_iq = tmp_path / "IonQuant-1.9.0.jar"
    custom_iq.write_bytes(b"custom-local-ionquant-bytes")
    refused = api_client.post("/api/tools/restricted/ionquant/adopt", json={"path": str(custom_iq)})
    assert refused.status_code == 422, refused.text
    refused_body = refused.json()
    assert refused_body["ok"] is False
    assert refused_body["error_code"] == "VERSION_MISMATCH"
    assert "allow_unverified_version" in refused_body["next_step"]
    assert "ionquant" not in tool_settings.read_paths()

    accepted = api_client.post(
        "/api/tools/restricted/ionquant/adopt",
        json={"path": str(custom_iq), "allow_unverified_version": True},
    )
    assert accepted.status_code == 200, accepted.text
    acc_body = accepted.json()
    assert acc_body["ok"] is True
    assert acc_body["sha256_matched"] is False
    assert acc_body["custom_version"] is True
    iq_cat = next(r for r in api_client.get("/api/tools/catalog").json()["restricted"] if r["name"] == "ionquant")
    assert iq_cat["installed"] is True
    assert iq_cat["host_usable"] is True
    tools_after = {t["name"]: t for t in api_client.get("/api/tools").json()["tools"]}
    assert tools_after["ionquant"]["source"] == "configured"
    assert tools_after["ionquant"]["available"] is True


def test_adopt_works_in_unmanaged_runtime_without_managed_release(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_java_stub(tmp_path, monkeypatch)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "unmanaged-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "unmanaged-state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "unmanaged-run"))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)
    monkeypatch.delenv("TOOL_SERVICE_CONFIG", raising=False)
    monkeypatch.setattr(tool_supply.tool_discovery, "default_source", _FixedSource)

    real_svc = ToolService()
    get_job_manager()._service = real_svc
    tool_supply.detect()

    cat_before = api_client.get("/api/tools/catalog").json()
    assert cat_before["managed_install_available"] is False

    custom_jar = tmp_path / "MSFragger-4.3.jar"
    custom_jar.write_bytes(b"custom-msfragger-unmanaged")
    resp = api_client.post(
        "/api/tools/restricted/msfragger/adopt",
        json={"path": str(custom_jar), "allow_unverified_version": True},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    assert resp.json()["custom_version"] is True

    cat_after = api_client.get("/api/tools/catalog").json()
    msf_cat = next(r for r in cat_after["restricted"] if r["name"] == "msfragger")
    assert msf_cat["installed"] is True
    assert msf_cat["binary_path"] == str(custom_jar.resolve())
    tools_after = {t["name"]: t for t in api_client.get("/api/tools").json()["tools"]}
    assert tools_after["msfragger-closed"]["source"] == "configured"
    assert tools_after["msfragger-closed"]["available"] is True


def test_adopt_fail_closed_validation(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    assert api_client.post(
        "/api/tools/restricted/nonexistent/adopt",
        json={"path": str(tmp_path / "x.jar")},
    ).status_code == 404

    target = tmp_path / "MSFragger-4.4.jar"
    target.write_bytes(managed_env["msf_jar"])
    sym = tmp_path / "MSFragger-link.jar"
    sym.symlink_to(target)
    archive = tmp_path / "MSFragger-4.4.zip"
    archive.write_bytes(_zip_bytes({"MSFragger-4.4.jar": managed_env["msf_jar"]}))
    wrong_name = tmp_path / "unrelated.txt"
    wrong_name.write_bytes(b"not a jar")

    bad_paths = [
        "",
        "   ",
        "relative/MSFragger-4.4.jar",
        "/tmp/bad\x00MSFragger-4.4.jar",
        "/tmp/bad\nMSFragger-4.4.jar",
        str(tmp_path / "does-not-exist.jar"),
        str(tmp_path),
        str(sym),
        str(archive),
        str(wrong_name),
        "/proc/version",
    ]
    for bad in bad_paths:
        res = api_client.post(
            "/api/tools/restricted/msfragger/adopt",
            json={"path": bad, "allow_unverified_version": True},
        )
        assert res.status_code == 422, (bad, res.status_code, res.text)
        assert res.json()["error_code"] == "INVALID_PATH", (bad, res.json())


def test_adopt_detected_adopts_only_verified_and_skips_mismatches(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_java_stub(tmp_path, monkeypatch)
    real_svc = ToolService.from_config_file(managed_env["cfg_path"])
    get_job_manager()._service = real_svc

    apps = tmp_path / "detected-apps"
    apps.mkdir()
    msf_jar = apps / "MSFragger-4.4.jar"
    msf_jar.write_bytes(managed_env["msf_jar"])
    iq_bad = apps / "IonQuant-1.0.jar"
    iq_bad.write_bytes(b"unverified-ionquant")

    tool_supply.detect(source=_FixedSource(common_dirs=[str(apps)]))
    scan_res = api_client.post("/api/tools/scan-dir", json={"path": str(apps)})
    assert scan_res.status_code == 200, scan_res.text

    resp = api_client.post("/api/tools/restricted/adopt-detected")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["ok"] is True
    assert [a["tool"] for a in body["adopted"]] == ["msfragger"]
    assert body["adopted"][0]["path"] == str(msf_jar.resolve())
    assert "msfragger-closed" in body["adopted"][0]["registered_tools"]
    skipped_by_tool = {s["tool"]: s for s in body["skipped"]}
    assert skipped_by_tool["ionquant"]["reason"] == "version_mismatch"
    assert "ionquant" not in tool_settings.read_paths()

    # Second call skips already-installed msfragger.
    resp2 = api_client.post("/api/tools/restricted/adopt-detected", json={"tools": ["msfragger"]})
    assert resp2.status_code == 200, resp2.text
    assert resp2.json()["adopted"] == []
    assert resp2.json()["skipped"][0]["tool"] == "msfragger"
    assert resp2.json()["skipped"][0]["reason"] == "already_installed"

    # Unknown tool in filter returns 404.
    assert api_client.post("/api/tools/restricted/adopt-detected", json={"tools": ["nope"]}).status_code == 404


_VALID_PROFILE = {
    "first_name": "Ada",
    "last_name": "Lovelace",
    "email": "ada@example.org",
    "institution": "State University",
}


def test_batch_nesvilab_request_codes_prevalidates_without_network(
    api_client: TestClient, multi_nesvilab_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    paths: LauncherPaths = multi_nesvilab_env["paths"]
    net_calls: list[str] = []

    def _forbid_http(req: Any, _timeout: float) -> Any:
        net_calls.append(req.full_url)
        raise AssertionError("network must not be called on pre-validation failure")

    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))
    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _forbid_http)

    assert api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={"tools": [], "profile": _VALID_PROFILE, "accepted_agreements": {}, "save_profile": True},
    ).status_code == 422
    assert api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={"tools": ["unknown_tool"], "profile": _VALID_PROFILE, "accepted_agreements": {}},
    ).status_code == 404
    r_mode = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={"tools": ["maxquant"], "profile": _VALID_PROFILE, "accepted_agreements": {}},
    )
    assert r_mode.status_code == 422 and r_mode.json()["error_code"] == "UNSUPPORTED_ACQUIRE_MODE"
    r_ag = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={
            "tools": ["msfragger", "ionquant"],
            "profile": _VALID_PROFILE,
            "accepted_agreements": {"msfragger": ["academic"], "ionquant": ["academic"]},
            "save_profile": True,
        },
    )
    assert r_ag.status_code == 422 and r_ag.json()["error_code"] == "AGREEMENTS_NOT_ACCEPTED"
    assert net_calls == []
    assert not (paths.state_dir / "academic-profile.json").exists()


def test_batch_nesvilab_request_codes_runs_concurrently_and_reports_partial_errors(
    api_client: TestClient, multi_nesvilab_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.api.tools_setup as tools_setup_mod

    paths: LauncherPaths = multi_nesvilab_env["paths"]
    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))

    # Concurrent execution verified via Barrier(3): all 3 tools must be in-flight at once!
    barrier = threading.Barrier(3, timeout=3.0)
    seen_urls: list[str] = []
    lock = threading.Lock()

    def _concurrent_opener(req: Any, _timeout: float) -> _FakeResponse:
        with lock:
            seen_urls.append(req.full_url)
        barrier.wait()
        return _FakeResponse(status=200, body=b"Verification code sent.")

    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _concurrent_opener)
    ok_resp = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={
            "tools": ["msfragger", "ionquant", "diatracer", "msfragger"],
            "profile": _VALID_PROFILE,
            "accepted_agreements": {
                "msfragger": ["academic", "thermo_raw"],
                "ionquant": ["academic"],
                "diatracer": ["academic"],
            },
            "save_profile": True,
        },
    )
    assert ok_resp.status_code == 200, ok_resp.text
    ok_body = ok_resp.json()
    assert ok_body["ok"] is True and ok_body["email"] == "ada@example.org"
    assert [r["tool"] for r in ok_body["results"]] == ["msfragger", "ionquant", "diatracer"]
    assert all(r["ok"] is True for r in ok_body["results"]) and len(seen_urls) == 3
    assert (paths.state_dir / "academic-profile.json").is_file()

    def _partial_opener(req: Any, _timeout: float) -> _FakeResponse:
        if "/ionquant/" in req.full_url:
            return _FakeResponse(status=200, body=b"Please use an institutional email address.")
        return _FakeResponse(status=200, body=b"Verification code sent.")

    monkeypatch.setattr(tools_setup_mod, "_default_http_opener", lambda: _partial_opener)
    partial = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={
            "tools": ["msfragger", "ionquant"],
            "profile": _VALID_PROFILE,
            "accepted_agreements": {"msfragger": ["academic", "thermo_raw"], "ionquant": ["academic"]},
        },
    )
    assert partial.status_code == 200, partial.text
    pbody = partial.json()
    assert pbody["ok"] is False
    by_tool = {r["tool"]: r for r in pbody["results"]}
    assert by_tool["msfragger"]["ok"] is True
    assert by_tool["ionquant"]["ok"] is False
    assert by_tool["ionquant"]["error_code"] == "INSTITUTIONAL_EMAIL_REQUIRED" and "next_step" in by_tool["ionquant"]


def test_batch_nesvilab_requires_managed_runtime_and_endpoints_avoid_event_loop_io(
    api_client: TestClient, multi_nesvilab_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blockbuster import blockbuster_ctx

    import topdown_agent.api.tools_setup as tools_setup_mod

    _seed_java_stub(tmp_path, monkeypatch)
    monkeypatch.setattr(tools_setup_mod, "_default_resolver", lambda: (lambda _h, _p: ("93.184.216.34",)))
    monkeypatch.setattr(
        tools_setup_mod,
        "_default_http_opener",
        lambda: (lambda _req, _t: _FakeResponse(status=200, body=b"Verification code sent.")),
    )

    jar = tmp_path / "MSFragger-4.4.jar"
    jar.write_bytes(multi_nesvilab_env["msf_jar"])

    with blockbuster_ctx():
        assert api_client.post("/api/tools/restricted/adopt-detected").status_code == 200
        assert api_client.post("/api/tools/restricted/msfragger/adopt", json={"path": str(jar)}).status_code == 200
        assert api_client.post(
            "/api/tools/restricted/nesvilab/request-codes",
            json={
                "tools": ["ionquant"],
                "profile": {
                    "first_name": "Ada",
                    "last_name": "Lovelace",
                    "email": "ada@example.org",
                    "institution": "State University",
                },
                "accepted_agreements": {"ionquant": ["academic"]},
            },
        ).status_code == 200

    # Unmanaged runtime returns 503 for batch nesvilab request-codes.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "no-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "no-state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "no-run"))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)
    unmanaged = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={
            "tools": ["ionquant"],
            "profile": {
                "first_name": "Ada",
                "last_name": "Lovelace",
                "email": "ada@example.org",
                "institution": "State University",
            },
            "accepted_agreements": {"ionquant": ["academic"]},
        },
    )
    assert unmanaged.status_code == 503
    assert unmanaged.json()["error_code"] == "MANAGED_INSTALL_UNAVAILABLE"


def test_adopt_rejects_proc_self_root_intermediate_symlink_and_world_writable_grandparent(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path,
) -> None:
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    jar = real_dir / "MSFragger-4.4.jar"
    jar.write_bytes(managed_env["msf_jar"])

    # 1. /proc/self/root lexical bypass pointing to a valid verified JAR must be rejected.
    proc_path = f"/proc/self/root{jar}"
    r_proc = api_client.post("/api/tools/restricted/msfragger/adopt", json={"path": proc_path})
    assert r_proc.status_code == 422, r_proc.text
    assert r_proc.json()["error_code"] == "INVALID_PATH"

    # 2. Intermediate symlink directory must be rejected.
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)
    r_sym = api_client.post(
        "/api/tools/restricted/msfragger/adopt",
        json={"path": str(sym_dir / "MSFragger-4.4.jar")},
    )
    assert r_sym.status_code == 422, r_sym.text
    assert r_sym.json()["error_code"] == "INVALID_PATH"

    # 3. World-writable non-sticky grandparent directory (0o777/sub755/jar) must be rejected.
    gp = tmp_path / "gp-777"
    sub = gp / "sub-755"
    sub.mkdir(parents=True)
    gp_jar = sub / "MSFragger-4.4.jar"
    gp_jar.write_bytes(managed_env["msf_jar"])
    gp.chmod(0o777)
    sub.chmod(0o755)
    try:
        r_gp = api_client.post("/api/tools/restricted/msfragger/adopt", json={"path": str(gp_jar)})
        assert r_gp.status_code == 422, r_gp.text
        assert r_gp.json()["error_code"] == "INVALID_PATH"
    finally:
        gp.chmod(0o755)


def test_managed_adopt_custom_then_acquire_verified_does_not_shadow_upgrade(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_java_stub(tmp_path, monkeypatch)
    real_svc = ToolService.from_config_file(managed_env["cfg_path"])
    get_job_manager()._service = real_svc
    tool_supply.detect()

    old_jar = tmp_path / "MSFragger-4.3.jar"
    old_jar.write_bytes(b"custom-old-msfragger-4.3")
    adopt_resp = api_client.post(
        "/api/tools/restricted/msfragger/adopt",
        json={"path": str(old_jar), "allow_unverified_version": True},
    )
    assert adopt_resp.status_code == 200, adopt_resp.text
    assert "msfragger-closed" not in tool_settings.read_paths(tool_settings.registry_root())

    new_jar = tmp_path / "MSFragger-4.4.jar"
    new_jar.write_bytes(managed_env["msf_jar"])
    acq_resp = api_client.post(
        "/api/tools/restricted/msfragger/acquire",
        json={"mode": "local_path", "path": str(new_jar), "accepted_licenses": True},
    )
    assert acq_resp.status_code == 202, acq_resp.text
    done = _poll_task(api_client, acq_resp.json()["task_id"])
    assert done["status"] == "completed", done
    upgraded_path = done["result"]["binary_path"]

    cat = api_client.get("/api/tools/catalog").json()
    msf_cat = next(r for r in cat["restricted"] if r["name"] == "msfragger")
    assert msf_cat["binary_path"] == upgraded_path
    assert msf_cat["linked"] is False
    assert msf_cat["installed_version"] == "4.4"

    tools = {t["name"]: t for t in api_client.get("/api/tools").json()["tools"]}
    assert tools["msfragger-closed"]["configured_path"] == upgraded_path
    assert tools["msfragger-closed"]["supply"]["path"] == upgraded_path
    assert tools["msfragger-closed"]["available"] is True


def test_adopt_unlisted_restricted_tool_fails_closed_on_filename_check() -> None:
    from topdown_agent.api import tools_setup_adopt

    assert tools_setup_adopt._matches_expected_filename("unlisted_custom_tool", "passwd") is False


def test_adopt_and_discovery_reject_non_executable_native_binaries_and_prefer_dll_over_exe(
    api_client: TestClient, managed_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unmanaged fallback catalog includes diann; verify 0o644 native binary is rejected, 0o755 accepted.
    diann_bin = tmp_path / "diann-2.0"
    diann_bin.write_bytes(b"#!/bin/sh\nexit 0\n")
    diann_bin.chmod(0o644)

    mq_dir = tmp_path / "mq-unverified"
    mq_dir.mkdir()
    mq_exe = mq_dir / "MaxQuant.exe"
    mq_dll = mq_dir / "MaxQuantCmd.dll"
    mq_exe.write_bytes(b"unverified-mq-exe")
    mq_dll.write_bytes(b"unverified-mq-dll")
    mq_exe.chmod(0o644)
    mq_dll.chmod(0o644)

    scan_resp = api_client.post("/api/tools/scan-dir", json={"path": str(mq_dir)})
    assert scan_resp.status_code == 200, scan_resp.text
    cat = api_client.get("/api/tools/catalog").json()
    mq_row = next(r for r in cat["restricted"] if r["name"] == "maxquant")
    assert mq_row["host_mismatch_path"] == str(mq_dll)

    # Switch to unmanaged fallback so diann is in restricted specs.
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "unmanaged-data"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "unmanaged-state"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "unmanaged-run"))
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.delenv("MSRYZEN_DATA_DIR", raising=False)

    r_noexec = api_client.post(
        "/api/tools/restricted/diann/adopt",
        json={"path": str(diann_bin), "allow_unverified_version": True},
    )
    assert r_noexec.status_code == 422, r_noexec.text
    assert r_noexec.json()["error_code"] == "INVALID_PATH"

    diann_bin.chmod(0o755)
    r_exec = api_client.post(
        "/api/tools/restricted/diann/adopt",
        json={"path": str(diann_bin), "allow_unverified_version": True},
    )
    assert r_exec.status_code == 200, r_exec.text


def test_batch_nesvilab_profile_save_error_returns_500_and_adopt_is_nonblocking(
    api_client: TestClient, multi_nesvilab_env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.launcher import academic_profile
    from topdown_agent.launcher.paths import LauncherError

    def _boom(_state_dir: Path, _profile: Any) -> None:
        raise LauncherError("simulated profile write failure")

    monkeypatch.setattr(academic_profile, "save_academic_profile", _boom)
    r_err = api_client.post(
        "/api/tools/restricted/nesvilab/request-codes",
        json={
            "tools": ["ionquant"],
            "profile": _VALID_PROFILE,
            "accepted_agreements": {"ionquant": ["academic"]},
            "save_profile": True,
        },
    )
    assert r_err.status_code == 500, r_err.text
    assert r_err.json()["ok"] is False
    assert r_err.json()["error_code"] == "PROFILE_WRITE_ERROR"

    # Adopt must trigger async detection rather than blocking synchronously on tool_supply.detect().
    triggered: list[bool] = []

    def _forbid_sync_detect(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("adopt must not run blocking tool_supply.detect synchronously")

    def _record_trigger(*_args: Any, **_kwargs: Any) -> str:
        triggered.append(True)
        return "scanning"

    monkeypatch.setattr(tool_supply, "detect", _forbid_sync_detect)
    monkeypatch.setattr(tool_supply, "trigger_detect", _record_trigger)
    jar = tmp_path / "MSFragger-4.4.jar"
    jar.write_bytes(multi_nesvilab_env["msf_jar"])
    r_adopt = api_client.post("/api/tools/restricted/msfragger/adopt", json={"path": str(jar)})
    assert r_adopt.status_code == 200, r_adopt.text
    assert triggered == [True]

