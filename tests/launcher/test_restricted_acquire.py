"""Unit and attack-list tests for three-tier restricted tool acquisition and SSRF guard."""
from __future__ import annotations

import hashlib
import http.client
import io
import socket
import ssl
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.launcher.test_tool_import import _make_zip, _seed_release
from topdown_agent.launcher.academic_profile import AcademicProfile
from topdown_agent.launcher.generations import INSTALL_LOCK_FILENAME, read_current_pointer
from topdown_agent.launcher.installer import InstallerDeps
from topdown_agent.launcher.restricted_acquire import (
    AcquireDeps,
    AcquireError,
    acquire_direct_license,
    acquire_from_url,
    acquire_nesvilab_download,
    request_nesvilab_verification,
)
from topdown_agent.platform_layer import file_lock
from topdown_agent.service import tool_settings

_PRIVATE_IPV4_A = ".".join(("10", "0", "0", "1"))
_PRIVATE_IPV4_B = ".".join(("10", "0", "0", "5"))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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


def _public_resolver(_host: str, _port: int) -> tuple[str, ...]:
    return ("93.184.216.34",)


def _profile() -> AcademicProfile:
    return AcademicProfile(
        first_name="Ada",
        last_name="Lovelace",
        email="ada@example.org",
        institution="State University",
    )


def _nesvilab_restricted(
    msf_zip_bytes: bytes,
    msf_jar_bytes: bytes,
    iq_jar_bytes: bytes,
    mq_dll_bytes: bytes,
) -> dict[str, Any]:
    return {
        "msfragger": {
            "version": "4.4",
            "acquire": "nesvilab_upgrader",
            "accepted_sha256": [_sha256(msf_jar_bytes), _sha256(msf_zip_bytes)],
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
                    "label": "Thermo Raw File Reader License Agreement",
                    "url": "https://msfragger-upgrader.nesvilab.org/msfragger/RawFileRdr_License_Agreement_RevA.pdf",
                },
                {
                    "id": "bruker_tdf",
                    "field": "agreement3",
                    "value": "true",
                    "label": "Bruker SDK Library Distribution Conditions",
                    "url": "https://msfragger-upgrader.nesvilab.org/msfragger/EULA%20TDF-SDK.pdf",
                },
            ],
        },
        "ionquant": {
            "version": "1.11.20",
            "acquire": "direct_license",
            "accepted_sha256": [_sha256(iq_jar_bytes)],
            "requires": ["java21"],
            "license_url": "https://downloads.example.org/ionquant/LICENSE.pdf",
            "official_url": "https://ionquant.nesvilab.org/",
            "download_url": "https://downloads.example.org/ionquant/IonQuant-1.11.20.zip",
            "allowed_download_hosts": ["downloads.example.org", "*.cdn.example.org"],
        },
        "maxquant": {
            "version": "2.8.1.0",
            "acquire": "url_or_import",
            "accepted_sha256": [_sha256(mq_dll_bytes)],
            "requires": [],
            "license_url": "https://maxquant.org/",
            "official_url": "https://maxquant.org/",
            "register_url": "https://maxquant.org/download_asset/maxquant/latest",
            "allowed_download_hosts": ["maxquant.org", "*.maxquant.org"],
        },
    }


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)
    return buf.getvalue()


class TestSsrfGuard:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "http://maxquant.org/download/MaxQuant.zip",
            "file:///etc/passwd",
            "https://user:pass@" + "maxquant.org/download/MaxQuant.zip",
            "https://127.0.0.1/MaxQuant.zip",
            f"https://{_PRIVATE_IPV4_A}/MaxQuant.zip",
            "https://169.254.169.254/latest/meta-data/",
            "https://[::1]/MaxQuant.zip",
            "https://maxquant.org:8443/MaxQuant.zip",
            "https://evilmaxquant.org/MaxQuant.zip",
            "https://attacker.example/MaxQuant.zip",
        ],
    )
    def test_ssrf_blocks_unsafe_scheme_host_ip_or_port(self, tmp_path: Path, bad_url: str) -> None:
        mq_dll = b"MZ-maxquant-dll"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"msfzip", b"msfjar", b"iqjar", mq_dll),
        )
        called = False

        def fail_if_called(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            nonlocal called
            called = True
            return _FakeResponse(status=200, body=b"should-not-happen")

        deps = AcquireDeps(resolver=_public_resolver, http_opener=fail_if_called)
        with pytest.raises(AcquireError):
            acquire_from_url(paths, "maxquant", bad_url, accept_license=True, deps=deps)
        assert called is False

    @pytest.mark.parametrize(
        "resolved_ips",
        [
            ("127.0.0.1",),
            (_PRIVATE_IPV4_A,),
            ("169.254.169.254",),
            ("::1",),
            ("::ffff:127.0.0.1",),
            ("93.184.216.34", _PRIVATE_IPV4_B),
        ],
    )
    def test_ssrf_blocks_dns_resolving_to_non_public_ip(
        self, tmp_path: Path, resolved_ips: tuple[str, ...],
    ) -> None:
        mq_dll = b"MZ-maxquant-dns"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"msfzip", b"msfjar", b"iqjar", mq_dll),
        )
        called = False

        def fail_opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            nonlocal called
            called = True
            return _FakeResponse()

        deps = AcquireDeps(resolver=lambda _h, _p: resolved_ips, http_opener=fail_opener)
        with pytest.raises(AcquireError) as exc_info:
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
                accept_license=True,
                deps=deps,
            )
        assert called is False
        assert exc_info.value.official_url == "https://maxquant.org/"

    @pytest.mark.parametrize(
        "redirect_target",
        [
            "https://127.0.0.1/secret",
            "https://169.254.169.254/latest/meta-data/",
            "https://evil.example.net/payload.zip",
            "http://maxquant.org/downgrade.zip",
        ],
    )
    def test_ssrf_blocks_redirect_to_disallowed_host_or_private_ip(
        self, tmp_path: Path, redirect_target: str,
    ) -> None:
        mq_dll = b"MZ-maxquant-redir"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"msfzip", b"msfjar", b"iqjar", mq_dll),
        )
        seen_urls: list[str] = []

        def opener(req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            seen_urls.append(req.full_url)
            return _FakeResponse(status=302, headers={"Location": redirect_target})

        deps = AcquireDeps(resolver=_public_resolver, http_opener=opener)
        with pytest.raises(AcquireError):
            acquire_from_url(
                paths,
                "maxquant",
                "https://maxquant.org/download_asset/maxquant/latest",
                accept_license=True,
                deps=deps,
            )
        assert len(seen_urls) == 1

    def test_ssrf_blocks_redirect_loop_exceeding_max_redirects(self, tmp_path: Path) -> None:
        mq_dll = b"MZ-maxquant-loop"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"msfzip", b"msfjar", b"iqjar", mq_dll),
        )

        def loop_opener(req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            return _FakeResponse(status=302, headers={"Location": "https://dl.maxquant.org/next"})

        deps = AcquireDeps(resolver=_public_resolver, http_opener=loop_opener, max_redirects=5)
        with pytest.raises(AcquireError, match="redirect"):
            acquire_from_url(
                paths,
                "maxquant",
                "https://maxquant.org/download_asset/maxquant/latest",
                accept_license=True,
                deps=deps,
            )

    def test_download_exceeding_max_bytes_rejected(self, tmp_path: Path) -> None:
        mq_dll = b"MZ-maxquant-huge"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"msfzip", b"msfjar", b"iqjar", mq_dll),
        )
        big_payload = b"PK\x03\x04" + b"X" * 2048

        def opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            return _FakeResponse(status=200, body=big_payload, headers={"Content-Type": "application/zip"})

        deps = AcquireDeps(resolver=_public_resolver, http_opener=opener, max_bytes=512)
        with pytest.raises(AcquireError, match="size limit"):
            acquire_from_url(
                paths,
                "maxquant",
                "https://maxquant.org/download_asset/maxquant/latest",
                accept_license=True,
                deps=deps,
            )


class TestLicenseAndAgreementGates:
    def test_direct_license_refuses_without_explicit_acceptance(self, tmp_path: Path) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        called = False

        def opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            nonlocal called
            called = True
            return _FakeResponse()

        deps = AcquireDeps(resolver=_public_resolver, http_opener=opener)
        with pytest.raises(AcquireError) as exc_info:
            acquire_direct_license(paths, "ionquant", accept_license=False, deps=deps)
        assert called is False
        assert exc_info.value.error_code == "LICENSE_NOT_ACCEPTED"

    def test_url_or_import_refuses_without_explicit_acceptance(self, tmp_path: Path) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        called = False

        def opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            nonlocal called
            called = True
            return _FakeResponse()

        deps = AcquireDeps(resolver=_public_resolver, http_opener=opener)
        with pytest.raises(AcquireError) as exc_info:
            acquire_from_url(
                paths,
                "maxquant",
                "https://maxquant.org/download_asset/maxquant/latest",
                accept_license=False,
                deps=deps,
            )
        assert called is False
        assert exc_info.value.error_code == "LICENSE_NOT_ACCEPTED"

    def test_nesvilab_refuses_when_any_required_agreement_missing(self, tmp_path: Path) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        called = False

        def opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            nonlocal called
            called = True
            return _FakeResponse()

        deps = AcquireDeps(resolver=_public_resolver, http_opener=opener)
        # Missing bruker_tdf (agreement3) for MSFragger.
        partial = ("academic", "thermo_raw")
        with pytest.raises(AcquireError) as exc_req:
            request_nesvilab_verification(paths, "msfragger", _profile(), partial, deps=deps)
        assert exc_req.value.error_code == "AGREEMENTS_NOT_ACCEPTED"
        assert "bruker_tdf" in exc_req.value.message

        with pytest.raises(AcquireError) as exc_dl:
            acquire_nesvilab_download(paths, "msfragger", "CODE123", partial, deps=deps)
        assert exc_dl.value.error_code == "AGREEMENTS_NOT_ACCEPTED"
        assert called is False


class TestThreeTierFlowsAndVerification:
    def test_nesvilab_verification_submits_multipart_and_detects_non_institutional_email(
        self, tmp_path: Path,
    ) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        captured: list[tuple[str, bytes, str]] = []

        def ok_opener(req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            captured.append((req.full_url, bytes(req.data or b""), req.get_header("Content-type") or ""))
            return _FakeResponse(status=200, body=b"Verification code sent to your email.")

        deps_ok = AcquireDeps(resolver=_public_resolver, http_opener=ok_opener)
        res = request_nesvilab_verification(
            paths,
            "msfragger",
            _profile(),
            ("academic", "thermo_raw", "bruker_tdf"),
            deps=deps_ok,
        )
        assert res.tool == "msfragger"
        assert res.email == "ada@example.org"
        assert len(captured) == 1
        url, body, ctype = captured[0]
        assert url == "https://msfragger-upgrader.nesvilab.org/upgrader/upgrade_download.php"
        assert ctype.startswith("multipart/form-data; boundary=")
        body_text = body.decode("utf-8")
        for expected_part in (
            'name="first_name"\r\n\r\nAda',
            'name="last_name"\r\n\r\nLovelace',
            'name="email"\r\n\r\nada@example.org',
            'name="organization"\r\n\r\nState University',
            'name="transfer"\r\n\r\nacademic',
            'name="agreement2"\r\n\r\ntrue',
            'name="agreement3"\r\n\r\ntrue',
            'name="download"\r\n\r\nRelease 4.4$zip',
            'name="is_fragpipe"\r\n\r\ntrue',
        ):
            assert expected_part in body_text

        # Non-institutional email error returns structured AcquireError with official_url.
        def reject_opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            return _FakeResponse(status=200, body=b"Please use your institutional email address.")

        deps_rej = AcquireDeps(resolver=_public_resolver, http_opener=reject_opener)
        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                AcademicProfile("Ada", "Lovelace", "ada@example.com", "Home"),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=deps_rej,
            )
        assert exc_info.value.error_code == "INSTITUTIONAL_EMAIL_REQUIRED"
        assert exc_info.value.official_url == "https://msfragger.nesvilab.org/"

    def test_nesvilab_download_installs_verified_zip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        msf_jar = b"PK\x03\x04msfragger-4.4-jar"
        msf_zip = _zip_bytes({"MSFragger-4.4/MSFragger-4.4.jar": msf_jar})
        iq_jar = b"PK\x03\x04ionquant-1.11.20-jar"
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(msf_zip, msf_jar, iq_jar, b"mq"),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        progress_events: list[tuple[int, int | None]] = []

        def good_opener(req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            assert req.full_url == (
                "https://msfragger-upgrader.nesvilab.org/upgrader/download.php"
                "?token=CODE-42&download=Release+4.4%24zip"
            )
            return _FakeResponse(
                status=200,
                body=msf_zip,
                headers={"Content-Type": "application/zip", "Content-Length": str(len(msf_zip))},
            )

        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        deps_ok = AcquireDeps(
            resolver=_public_resolver,
            http_opener=good_opener,
            installer_deps=inst_deps,
            reload_backend_fn=lambda _p, _t: True,
            on_progress=lambda d, t: progress_events.append((d, t)),
        )
        result = acquire_nesvilab_download(
            paths,
            "msfragger",
            "CODE-42",
            ("academic", "thermo_raw", "bruker_tdf"),
            deps=deps_ok,
        )
        assert result.tool == "msfragger"
        assert result.binary_path.is_file()
        assert "java21" in result.installed_modules
        assert progress_events and progress_events[-1][0] == len(msf_zip)

    def test_nesvilab_download_rejects_expired_html_wrong_tool_and_tampered_sha(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        msf_jar = b"PK\x03\x04msfragger-4.4-jar"
        msf_zip = _zip_bytes({"MSFragger-4.4/MSFragger-4.4.jar": msf_jar})
        iq_jar = b"PK\x03\x04ionquant-1.11.20-jar"
        iq_zip = _zip_bytes({"IonQuant-1.11.20/IonQuant-1.11.20.jar": iq_jar})
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(msf_zip, msf_jar, iq_jar, b"mq"),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        def expired_opener(_req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            return _FakeResponse(
                status=200,
                body=b"<html><body>Your download link has expired.</body></html>",
                headers={"Content-Type": "text/html; charset=utf-8"},
            )

        with pytest.raises(AcquireError) as exc_exp:
            acquire_nesvilab_download(
                paths,
                "msfragger",
                "OLD-CODE",
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=AcquireDeps(resolver=_public_resolver, http_opener=expired_opener, installer_deps=inst_deps),
            )
        assert exc_exp.value.official_url == "https://msfragger.nesvilab.org/"

        with pytest.raises(AcquireError) as exc_wrong:
            acquire_nesvilab_download(
                paths,
                "msfragger",
                "CODE-IQ",
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=iq_zip, headers={"Content-Type": "application/zip"}
                    ),
                    installer_deps=inst_deps,
                ),
            )
        assert "msfragger" in exc_wrong.value.message.lower()

        tampered_zip = _zip_bytes({"MSFragger-4.4/MSFragger-4.4.jar": b"tampered"})
        with pytest.raises(AcquireError) as exc_sha:
            acquire_nesvilab_download(
                paths,
                "msfragger",
                "CODE-BAD",
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=tampered_zip, headers={"Content-Type": "application/zip"}
                    ),
                    installer_deps=inst_deps,
                ),
            )
        assert exc_sha.value.official_url == "https://msfragger.nesvilab.org/"

    def test_direct_license_and_url_or_import_succeed_and_reject_cross_tool(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        iq_jar = b"PK\x03\x04ionquant-direct-ok"
        iq_zip = _zip_bytes({"IonQuant-1.11.20/IonQuant-1.11.20.jar": iq_jar})
        mq_dll = b"MZ-maxquant-url-ok"
        mq_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": mq_dll})
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", iq_jar, mq_dll),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        # Tier 1: direct_license with redirect to allowed subdomain CDN.
        def iq_opener(req: urllib.request.Request, _timeout: float) -> _FakeResponse:
            if req.full_url.startswith("https://downloads.example.org/"):
                return _FakeResponse(status=302, headers={"Location": "https://eu.cdn.example.org/IonQuant.zip"})
            return _FakeResponse(status=200, body=iq_zip, headers={"Content-Type": "application/zip"})

        res_iq = acquire_direct_license(
            paths,
            "ionquant",
            accept_license=True,
            deps=AcquireDeps(resolver=_public_resolver, http_opener=iq_opener, installer_deps=inst_deps),
        )
        assert res_iq.tool == "ionquant"
        assert tool_settings.read_paths(paths.state_dir / "registry")["ionquant"] == str(res_iq.binary_path)

        # Tier 3: url_or_import with extensionless URL (zip detected via magic bytes).
        res_mq = acquire_from_url(
            paths,
            "maxquant",
            "https://maxquant.org/download_asset/maxquant/latest",
            accept_license=True,
            deps=AcquireDeps(
                resolver=_public_resolver,
                http_opener=lambda _r, _t: _FakeResponse(
                    status=200, body=mq_zip, headers={"Content-Type": "application/octet-stream"}
                ),
                installer_deps=inst_deps,
            ),
        )
        assert res_mq.tool == "maxquant"
        assert res_mq.binary_path.name == "MaxQuantCmd.dll"

        # Cross-tool attack on url_or_import: IonQuant zip passed for maxquant URL must fail.
        with pytest.raises(AcquireError):
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/fake.zip",
                accept_license=True,
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=iq_zip, headers={"Content-Type": "application/zip"}
                    ),
                    installer_deps=inst_deps,
                ),
            )
        assert _make_zip is not None


class _FakePinnedSocket:
    def __init__(
        self,
        response_bytes: bytes,
        dialed: list[tuple[Any, ...]],
        sent_chunks: list[bytes],
        fail_ips: set[str] | None = None,
    ) -> None:
        self._response_bytes = response_bytes
        self._dialed = dialed
        self._sent_chunks = sent_chunks
        self._fail_ips = fail_ips or set()

    def settimeout(self, _timeout: float | None) -> None:
        return None

    def setsockopt(self, *_args: Any) -> None:
        return None

    def bind(self, _addr: Any) -> None:
        return None

    def connect(self, addr: tuple[Any, ...]) -> None:
        self._dialed.append(addr)
        if str(addr[0]) in self._fail_ips:
            raise ConnectionRefusedError(f"refused {addr[0]}")

    def sendall(self, data: bytes) -> None:
        self._sent_chunks.append(bytes(data))

    def makefile(self, _mode: str, *_args: Any, **_kwargs: Any) -> io.BytesIO:
        return io.BytesIO(self._response_bytes)

    def close(self) -> None:
        return None


def _http_200_zip(body: bytes) -> bytes:
    header = (
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: application/zip\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    )
    return header.encode("ascii") + body


class TestDnsRebindingAndErrorWrapping:
    def test_dns_rebinding_default_opener_resolves_once_and_dials_pinned_ip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mq_dll = b"MZ-maxquant-rebind"
        mq_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": mq_dll})
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", mq_dll),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))

        dns_calls: list[tuple[str, int]] = []
        dialed: list[tuple[Any, ...]] = []
        create_conn_addrs: list[tuple[Any, ...]] = []
        sent_chunks: list[bytes] = []
        tls_hostnames: list[str | None] = []
        raw_http = _http_200_zip(mq_zip)
        orig_create_conn = socket.create_connection

        def rebinding_getaddrinfo(host: str, port: int, *_args: Any, **_kwargs: Any) -> list[Any]:
            dns_calls.append((host, int(port)))
            ip = "93.184.216.34" if len(dns_calls) == 1 else "127.0.0.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port)))]

        def spy_create_connection(address: tuple[Any, ...], *args: Any, **kwargs: Any) -> Any:
            create_conn_addrs.append(address)
            return orig_create_conn(address, *args, **kwargs)

        def fake_socket(*_args: Any, **_kwargs: Any) -> _FakePinnedSocket:
            return _FakePinnedSocket(raw_http, dialed, sent_chunks)

        def fake_wrap_socket(
            _self: ssl.SSLContext, sock: Any, *, server_hostname: str | None = None, **_kwargs: Any,
        ) -> Any:
            tls_hostnames.append(server_hostname)
            return sock

        monkeypatch.setattr(socket, "getaddrinfo", rebinding_getaddrinfo)
        monkeypatch.setattr(socket, "create_connection", spy_create_connection)
        monkeypatch.setattr(socket, "socket", fake_socket)
        monkeypatch.setattr(ssl.SSLContext, "wrap_socket", fake_wrap_socket)

        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        res = acquire_from_url(
            paths,
            "maxquant",
            "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
            accept_license=True,
            deps=AcquireDeps(installer_deps=inst_deps),
        )
        assert res.tool == "maxquant"
        assert len(dns_calls) == 1
        assert dialed == [("93.184.216.34", 443)]
        assert ("127.0.0.1", 443) not in dialed
        assert create_conn_addrs == []
        assert tls_hostnames == ["dl.maxquant.org"]
        assert b"Host: dl.maxquant.org\r\n" in b"".join(sent_chunks)

    def test_custom_resolver_pins_ips_and_falls_back_without_getaddrinfo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mq_dll = b"MZ-maxquant-fallback"
        mq_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": mq_dll})
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", mq_dll),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))

        dialed: list[tuple[Any, ...]] = []
        sent_chunks: list[bytes] = []
        raw_http = _http_200_zip(mq_zip)

        def forbid_getaddrinfo(*_args: Any, **_kwargs: Any) -> list[Any]:
            raise AssertionError("socket.getaddrinfo must not be called when custom resolver is provided")

        def fake_socket(*_args: Any, **_kwargs: Any) -> _FakePinnedSocket:
            return _FakePinnedSocket(raw_http, dialed, sent_chunks, fail_ips={"93.184.216.34"})

        def fake_wrap_socket(_self: ssl.SSLContext, sock: Any, **_kwargs: Any) -> Any:
            return sock

        monkeypatch.setattr(socket, "getaddrinfo", forbid_getaddrinfo)
        monkeypatch.setattr(socket, "socket", fake_socket)
        monkeypatch.setattr(ssl.SSLContext, "wrap_socket", fake_wrap_socket)

        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)
        res = acquire_from_url(
            paths,
            "maxquant",
            "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
            accept_license=True,
            deps=AcquireDeps(
                resolver=lambda _h, _p: ("93.184.216.34", "93.184.216.35"),
                installer_deps=inst_deps,
            ),
        )
        assert res.tool == "maxquant"
        assert dialed == [("93.184.216.34", 443), ("93.184.216.35", 443)]

    @pytest.mark.parametrize(
        ("stage", "exc_factory"),
        [
            ("open", lambda: http.client.BadStatusLine("HTTP/1.1 bad")),
            ("open", lambda: http.client.RemoteDisconnected("peer closed")),
            ("first_read", lambda: http.client.IncompleteRead(b"partial", 100)),
            ("first_read", lambda: TimeoutError("initial read timed out")),
            ("stream_read", lambda: http.client.IncompleteRead(b"partial", 100)),
            ("stream_read", lambda: TimeoutError("stream timed out")),
            ("stream_read", lambda: ConnectionResetError("reset by peer")),
        ],
    )
    def test_network_read_and_http_exceptions_wrapped_as_network_error(
        self, tmp_path: Path, stage: str, exc_factory: Any,
    ) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )

        class _FailingStreamResp:
            status = 200
            headers: dict[str, str] = {"Content-Type": "application/zip"}

            def __init__(self) -> None:
                self._calls = 0

            def read(self, _size: int = -1) -> bytes:
                self._calls += 1
                if stage == "first_read" or (stage == "stream_read" and self._calls > 1):
                    raise exc_factory()
                return b"PK\x03\x04chunk"

            def __enter__(self) -> _FailingStreamResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        def failing_opener(_req: urllib.request.Request, _timeout: float) -> Any:
            if stage == "open":
                raise exc_factory()
            return _FailingStreamResp()

        with pytest.raises(AcquireError) as exc_info:
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
                accept_license=True,
                deps=AcquireDeps(resolver=_public_resolver, http_opener=failing_opener),
            )
        assert exc_info.value.error_code == "NETWORK_ERROR"

    def test_local_disk_write_failure_maps_to_download_write_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        orig_open = open

        def failing_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if "w" in mode and str(file).endswith(".zip"):
                raise OSError("no space left on device")
            return orig_open(file, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", failing_open)
        with pytest.raises(AcquireError) as exc_info:
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
                accept_license=True,
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=b"PK\x03\x04payload", headers={"Content-Type": "application/zip"}
                    ),
                ),
            )
        assert exc_info.value.error_code == "DOWNLOAD_WRITE_ERROR"

    @pytest.mark.parametrize(
        "exc_factory",
        [
            lambda: http.client.IncompleteRead(b"part", 10),
            lambda: TimeoutError("verification read timed out"),
        ],
    )
    def test_nesvilab_verification_read_failure_wrapped_as_network_error(
        self, tmp_path: Path, exc_factory: Any,
    ) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )

        class _FailingBodyResp:
            status = 200
            headers: dict[str, str] = {"Content-Type": "text/plain"}

            def read(self, _size: int = -1) -> bytes:
                raise exc_factory()

            def __enter__(self) -> _FailingBodyResp:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                _profile(),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=AcquireDeps(resolver=_public_resolver, http_opener=lambda _r, _t: _FailingBodyResp()),
            )
        assert exc_info.value.error_code == "NETWORK_ERROR"

    def test_invalid_academic_profile_and_unready_release_wrap_as_acquire_error(
        self, tmp_path: Path,
    ) -> None:
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        bad_profile = AcademicProfile(first_name="", last_name="Lovelace", email="not-email", institution="Org")
        with pytest.raises(AcquireError) as exc_prof:
            request_nesvilab_verification(
                paths,
                "msfragger",
                bad_profile,
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=AcquireDeps(resolver=_public_resolver, http_opener=lambda _r, _t: _FakeResponse()),
            )
        assert exc_prof.value.error_code == "INVALID_ACADEMIC_PROFILE"
        assert exc_prof.value.official_url == "https://msfragger.nesvilab.org/"
        assert exc_prof.value.license_url == "https://msfragger-upgrader.nesvilab.org/msfragger/LICENSE-ACADEMIC.pdf"

        (paths.data_dir / "current.json").write_text("{broken-json", encoding="utf-8")
        with pytest.raises(AcquireError) as exc_ptr:
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant.zip",
                accept_license=True,
                deps=AcquireDeps(resolver=_public_resolver, http_opener=lambda _r, _t: _FakeResponse()),
            )
        assert exc_ptr.value.error_code == "RELEASE_NOT_READY"

        paths2, _, _ = _seed_release(
            tmp_path / "missing-rel",
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
        )
        ptr2 = read_current_pointer(paths2.data_dir)
        assert ptr2 is not None
        (paths2.data_dir / ptr2.current / "release.json").unlink()
        with pytest.raises(AcquireError) as exc_rel:
            acquire_direct_license(
                paths2,
                "ionquant",
                accept_license=True,
                deps=AcquireDeps(resolver=_public_resolver, http_opener=lambda _r, _t: _FakeResponse()),
            )
        assert exc_rel.value.error_code == "RELEASE_NOT_READY"

    def test_import_lock_contention_maps_to_install_lock_busy_vs_verification_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        mq_dll = b"MZ-maxquant-lock"
        mq_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": mq_dll})
        paths, _, _ = _seed_release(
            tmp_path,
            restricted=_nesvilab_restricted(b"z", b"m", b"iq", mq_dll),
        )
        monkeypatch.setenv("STUDIO_STATE_DIR", str(paths.state_dir))
        inst_deps = InstallerDeps(out=io.StringIO(), err=io.StringIO(), conda_unpack_fn=lambda _p: None)

        with (
            file_lock.exclusive(paths.data_dir / INSTALL_LOCK_FILENAME, timeout=1.0),
            pytest.raises(AcquireError) as exc_lock,
        ):
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
                accept_license=True,
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=mq_zip, headers={"Content-Type": "application/zip"}
                    ),
                    installer_deps=inst_deps,
                ),
            )
        assert exc_lock.value.error_code == "INSTALL_LOCK_BUSY"

        bad_zip = _zip_bytes({"MaxQuant_v2.8.1.0/bin/MaxQuantCmd.dll": b"tampered"})
        with pytest.raises(AcquireError) as exc_verify:
            acquire_from_url(
                paths,
                "maxquant",
                "https://dl.maxquant.org/MaxQuant_2.8.1.0.zip",
                accept_license=True,
                deps=AcquireDeps(
                    resolver=_public_resolver,
                    http_opener=lambda _r, _t: _FakeResponse(
                        status=200, body=bad_zip, headers={"Content-Type": "application/zip"}
                    ),
                    installer_deps=inst_deps,
                ),
            )
        assert exc_verify.value.error_code == "IMPORT_VERIFICATION_FAILED"
