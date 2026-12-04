"""Tests for Nesvilab upgrade_download.php HTML verification response handling."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.launcher.test_restricted_acquire import _nesvilab_restricted, _profile, _public_resolver
from tests.launcher.test_tool_import import _seed_release
from topdown_agent.launcher.academic_profile import AcademicProfile
from topdown_agent.launcher.nesvilab_response import (
    classify_nesvilab_verification_body,
    parse_nesvilab_html,
)
from topdown_agent.launcher.restricted_acquire import (
    AcquireDeps,
    AcquireError,
    request_nesvilab_verification,
)

_BOOTSTRAP_HEAD = (
    "<html>\n"
    "<head><title>diaTracer download tool</title>\n"
    '    <meta charset="utf-8">\n'
    '    <link rel="stylesheet" href="https://maxcdn.bootstrapcdn.com/bootstrap/4.0.0/css/bootstrap.min.css"'
    ' integrity="sha384-Gn5384xqQ1aoWXA+058RXPxPg6fy4IWvTNh0E263XmFcJlSAwiGgFAW/dAiS6JXm"'
    ' crossorigin="anonymous">\n'
    "</head>\n"
)


@dataclass
class _HtmlResponse:
    body: bytes
    status: int = 200
    headers: dict[str, str] = field(default_factory=lambda: {"Content-Type": "text/html; charset=UTF-8"})
    _stream: io.BytesIO = field(init=False)

    def __post_init__(self) -> None:
        self._stream = io.BytesIO(self.body)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> _HtmlResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self._stream.close()


def _html_page(body_inner: str, *, head: str = _BOOTSTRAP_HEAD) -> bytes:
    return f'{head}<body>\n<div class="container">\n    {body_inner}\n</div>\n</body>\n</html>\n'.encode()


def _seed_msfragger(tmp_path: Path) -> Any:
    paths, _, _ = _seed_release(
        tmp_path,
        restricted=_nesvilab_restricted(b"z", b"m", b"iq", b"mq"),
    )
    return paths


class TestNesvilabHtmlVerificationResponses:
    @pytest.mark.parametrize(
        ("body_inner", "expected_substring"),
        [
            (
                '<div class="my-2 alert alert-success">'
                "An email with the verification code has been sent to your address."
                "</div>",
                "An email with the verification code has been sent to your address.",
            ),
            (
                '<div class="my-2 alert alert-success">'
                "Verification email sent! Please enter the verification code in FragPipe. "
                "Links become expired after 24 hours; if not found in inbox, check spam."
                "</div>",
                "Verification email sent!",
            ),
            (
                '<div class="my-2 alert alert-success">'
                "A verification code has been sent to your institutional email address."
                "</div>",
                "A verification code has been sent to your institutional email address.",
            ),
            (
                "<p>Thank you! Check your inbox &amp; spam folder for the verification code.</p>",
                "Thank you! Check your inbox & spam folder for the verification code.",
            ),
        ],
    )
    def test_html_success_page_accepted_with_clean_message(
        self, tmp_path: Path, body_inner: str, expected_substring: str,
    ) -> None:
        paths = _seed_msfragger(tmp_path)
        payload = _html_page(body_inner)
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=payload),
        )
        res = request_nesvilab_verification(
            paths,
            "msfragger",
            _profile(),
            ("academic", "thermo_raw", "bruker_tdf"),
            deps=deps,
        )
        assert res.tool == "msfragger"
        assert expected_substring in res.message
        assert "<html" not in res.message.lower()
        assert "bootstrap" not in res.message.lower()

    def test_html_institutional_email_danger_raises_clean_error(self, tmp_path: Path) -> None:
        paths = _seed_msfragger(tmp_path)
        payload = _html_page(
            '<div class="my-2 alert alert-danger">Please use your institutional email address.</div>',
        )
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=payload),
        )
        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                AcademicProfile("Ada", "Lovelace", "ada@example.com", "Home"),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=deps,
            )
        assert exc_info.value.error_code == "INSTITUTIONAL_EMAIL_REQUIRED"
        assert "Please use your institutional email address." in exc_info.value.message
        assert "<html" not in exc_info.value.message.lower()
        assert "bootstrap" not in exc_info.value.message.lower()

    def test_unrelated_danger_alert_with_institutional_footer_stays_verification_rejected(
        self, tmp_path: Path,
    ) -> None:
        paths = _seed_msfragger(tmp_path)
        payload = _html_page(
            '<div class="my-2 alert alert-danger">First name cannot be blank.</div>'
            "<footer>Note: an institutional email address is required.</footer>",
        )
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=payload),
        )
        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                _profile(),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=deps,
            )
        assert exc_info.value.error_code == "VERIFICATION_REJECTED"
        assert "First name cannot be blank." in exc_info.value.message

    @pytest.mark.parametrize(
        ("body_inner", "expected_text"),
        [
            (
                '<div class="my-2 alert alert-danger">First name cannot be blank.</div>',
                "First name cannot be blank.",
            ),
            (
                '<div class="my-2 alert alert-danger">Please agree to the Agreement in the previous page.</div>',
                "Please agree to the Agreement in the previous page.",
            ),
            (
                '<div class="my-2 alert alert-danger">Invalid email address.</div>',
                "Invalid email address.",
            ),
            (
                '<div class="my-2 alert alert-warning">Too many requests. Please try again later.</div>',
                "Too many requests. Please try again later.",
            ),
            (
                '<div class="my-2 alert alert-danger"><b>Rejected:</b> Line 1<br>Line 2</div>',
                "Rejected: Line 1 Line 2",
            ),
            (
                '<div class="my-2 alert alert-danger"></div>',
                "rejected",
            ),
        ],
    )
    def test_html_alert_danger_or_warning_rejected_with_extracted_body_text(
        self, tmp_path: Path, body_inner: str, expected_text: str,
    ) -> None:
        paths = _seed_msfragger(tmp_path)
        payload = _html_page(body_inner)
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=payload),
        )
        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                _profile(),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=deps,
            )
        assert exc_info.value.error_code == "VERIFICATION_REJECTED"
        assert expected_text.lower() in exc_info.value.message.lower()
        assert "<html" not in exc_info.value.message.lower()
        assert "bootstrap" not in exc_info.value.message.lower()

    @pytest.mark.parametrize(
        "raw_html",
        [
            b"<html><head><title>502 Bad Gateway</title></head><body><h1>502 Bad Gateway</h1></body></html>",
            b"<html><head><title>404 Not Found</title></head><body></body></html>",
            b"<html><head><title>429 Too Many Requests</title></head><body><h1>Too Many Requests</h1></body></html>",
            b"<html><head><title>401 Unauthorized</title></head><body><h1>Unauthorized</h1></body></html>",
            b"<html><head><title>Error</title></head><body><p>Service Unavailable</p></body></html>",
            (
                b"<html><head><title>diaTracer download tool</title></head>"
                b"<body><h1>Internal Server Error</h1></body></html>"
            ),
            (
                b"<html><head><title>diaTracer download tool</title></head>"
                b"<body><div class='container'></div></body></html>"
            ),
            (
                b"<html><head><title>diaTracer download tool</title></head>"
                b"<body><form method='post'><input name='email'></form></body></html>"
            ),
            b"<html><head><title>Wi-Fi Login</title></head><body><form><p>Sign in</p></form></body></html>",
            (
                b"<html><head><title>diaTracer download tool</title></head>"
                b"<body><b>Warning</b>: mail(): Failed to connect</body></html>"
            ),
            (
                b"<html><body><b>Fatal error</b> (E_ERROR) "
                b"Uncaught Exception in /var/www/upgrade_download.php</body></html>"
            ),
            b"<html><body><div class='alert alert-danger'>Unclosed danger message",
            (
                b"<html><head><title>diaTracer</title><meta charset='utf-8'>"
                b"<body><div class='alert alert-danger'>Invalid email address.</div></body></html>"
            ),
            b"<html><head><title>diaTracer</head><body><div class='alert alert-danger'>Rejected!</div></body></html>",
            b"<html><head><style>body { color: red; ",
            b"",
        ],
    )
    def test_error_blank_form_truncated_and_malformed_html_fail_closed(
        self, tmp_path: Path, raw_html: bytes,
    ) -> None:
        paths = _seed_msfragger(tmp_path)
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=raw_html),
        )
        with pytest.raises(AcquireError) as exc_info:
            request_nesvilab_verification(
                paths,
                "msfragger",
                _profile(),
                ("academic", "thermo_raw", "bruker_tdf"),
                deps=deps,
            )
        assert exc_info.value.error_code == "VERIFICATION_REJECTED"
        assert "<html" not in exc_info.value.message.lower()

    def test_non_danger_class_prefix_does_not_false_reject(self, tmp_path: Path) -> None:
        paths = _seed_msfragger(tmp_path)
        payload = _html_page(
            '<div class="my-2 not-alert-danger alert-info">Verification email queued.</div>',
        )
        deps = AcquireDeps(
            resolver=_public_resolver,
            http_opener=lambda _req, _timeout: _HtmlResponse(body=payload),
        )
        res = request_nesvilab_verification(
            paths,
            "msfragger",
            _profile(),
            ("academic", "thermo_raw", "bruker_tdf"),
            deps=deps,
        )
        assert res.message == "Verification email queued."

    def test_tag_stack_handles_unclosed_p_and_stray_end_tags_in_danger_alert(self) -> None:
        parsed_unclosed = parse_nesvilab_html(
            '<div class="alert alert-danger"><p>Bad<p>More</div><p>Footer</p>',
        )
        assert parsed_unclosed.danger_messages == ("Bad More",)

        parsed_stray = parse_nesvilab_html(
            '<div class="alert alert-danger">First</span> Second</div>',
        )
        assert parsed_stray.danger_messages == ("First Second",)

    def test_control_characters_and_entities_stripped_from_classified_message(self) -> None:
        classified = classify_nesvilab_verification_body(
            "<html><body><p>Sent\x1b[31m\x00 &#x1b;ok</p></body></html>",
        )
        assert classified.status == "ok"
        assert "\x1b" not in classified.message
        assert "\x00" not in classified.message
        assert classified.message == "Sent[31m ok"

    def test_empty_success_placeholder_prose_notice_and_script_in_title_handled(self) -> None:
        empty_placeholder = classify_nesvilab_verification_body(
            '<html><body><div class="alert alert-success"></div><h1>502 Bad Gateway</h1></body></html>',
        )
        assert empty_placeholder.status == "rejected"

        prose_notice = classify_nesvilab_verification_body(
            '<html><body><div class="alert alert-success">Verification code sent.</div>'
            "<p>Notice: check your spam folder.</p></body></html>",
        )
        assert prose_notice.status == "ok"
        assert prose_notice.message == "Verification code sent."

        script_in_title = parse_nesvilab_html(
            '<html><head><title>diaTracer<script>var s="404";</script></head><body><p>OK</p></body></html>',
        )
        assert script_in_title.title == "diaTracer"
        assert classify_nesvilab_verification_body(
            '<html><head><title>diaTracer<script>var s="404";</script></head><body><p>OK</p></body></html>',
        ).status == "ok"
