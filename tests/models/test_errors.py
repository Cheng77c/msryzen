"""classify() over SDK exceptions, raw httpx errors and envelope ValueErrors (L10 §2.5)."""
from __future__ import annotations

from collections.abc import Callable

import anthropic
import httpx
import openai
import pytest
from google.genai import errors as genai_errors
from langchain_anthropic.chat_models import AnthropicContextOverflowError
from langchain_openai import StreamChunkTimeoutError
from langchain_openai.chat_models.base import (
    OpenAIAPIError,
    OpenAIAuthenticationError,
    OpenAIContextOverflowError,
    OpenAIModelNotFoundError,
    OpenAIRateLimitError,
    OpenAITimeoutError,
)

from topdown_agent.models.errors import ModelCallError, classify

REQUEST = httpx.Request("POST", "https://upstream.example/v1/messages")
UPSTREAM_TEXT = "upstream said sk-leak-1234 at https://internal.example"


def response(status: int, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, request=REQUEST, headers=headers)


def anthropic_status(cls: type[anthropic.APIStatusError], status: int, body: object = None,
                     headers: dict[str, str] | None = None) -> Callable[[], BaseException]:
    return lambda: cls(UPSTREAM_TEXT, response=response(status, headers), body=body)


def openai_status(cls: type[openai.APIStatusError], status: int, body: object = None,
                  headers: dict[str, str] | None = None) -> Callable[[], BaseException]:
    return lambda: cls(UPSTREAM_TEXT, response=response(status, headers), body=body)


def genai_error(status: int) -> Callable[[], BaseException]:
    cls = genai_errors.ServerError if status >= 500 else genai_errors.ClientError
    return lambda: cls(status, {"error": {"code": status, "message": UPSTREAM_TEXT, "status": "X"}})


# (id, exception factory, stream_started, kind, retry_owner, status_code)
CASES: list[tuple[str, Callable[[], BaseException], bool, str, str, int | None]] = [
    ("httpx-remote-protocol", lambda: httpx.RemoteProtocolError("peer closed", request=REQUEST), True,
     "stream_interrupted", "graph", None),
    ("httpx-read-error", lambda: httpx.ReadError("reset", request=REQUEST), True, "stream_interrupted", "graph", None),
    ("httpx-read-timeout", lambda: httpx.ReadTimeout("idle", request=REQUEST), True, "read_timeout", "graph", None),
    ("stream-chunk-timeout", lambda: StreamChunkTimeoutError(1.0, model_name="m"), True, "read_timeout", "graph",
     None),
    ("anthropic-connection", lambda: anthropic.APIConnectionError(request=REQUEST), False, "connection", "sdk", None),
    ("anthropic-timeout", lambda: anthropic.APITimeoutError(request=REQUEST), False, "connection", "sdk", None),
    ("openai-timeout-wrapper", lambda: OpenAITimeoutError(request=REQUEST), False, "connection", "sdk", None),
    ("openai-connection", lambda: openai.APIConnectionError(request=REQUEST), False, "connection", "sdk", None),
    ("anthropic-503", anthropic_status(anthropic.InternalServerError, 503), False, "upstream", "sdk", 503),
    ("genai-502", genai_error(502), False, "upstream", "sdk", 502),
    ("genai-503", genai_error(503), False, "upstream", "sdk", 503),
    ("genai-400", genai_error(400), False, "bad_request", "none", 400),
    ("genai-401", genai_error(401), False, "authentication", "none", 401),
    ("genai-429", genai_error(429), False, "rate_limit", "sdk", 429),
    ("genai-502-after-stream-start", genai_error(502), True, "stream_interrupted", "graph", 502),
    ("anthropic-529", anthropic_status(anthropic.APIStatusError, 529), False, "upstream", "sdk", 529),
    ("openai-api-error-wrapper", openai_status(OpenAIAPIError, 500), False, "upstream", "sdk", 500),
    ("anthropic-429", anthropic_status(anthropic.RateLimitError, 429, headers={"retry-after": "2"}), False,
     "rate_limit", "sdk", 429),
    ("openai-rate-limit-wrapper", openai_status(OpenAIRateLimitError, 429), False, "rate_limit", "sdk", 429),
    ("openai-insufficient-quota", openai_status(openai.RateLimitError, 429, {"code": "insufficient_quota"}),
     False, "quota", "none", 429),
    ("http-402", anthropic_status(anthropic.APIStatusError, 402), False, "quota", "none", 402),
    ("anthropic-401", anthropic_status(anthropic.AuthenticationError, 401), False, "authentication", "none", 401),
    ("openai-401-wrapper", openai_status(OpenAIAuthenticationError, 401), False, "authentication", "none", 401),
    ("anthropic-403", anthropic_status(anthropic.PermissionDeniedError, 403), False, "permission", "none", 403),
    ("anthropic-404", anthropic_status(anthropic.NotFoundError, 404), False, "not_found", "none", 404),
    ("openai-404-wrapper", openai_status(OpenAIModelNotFoundError, 404), False, "not_found", "none", 404),
    ("anthropic-400", anthropic_status(anthropic.BadRequestError, 400), False, "bad_request", "none", 400),
    ("anthropic-context-overflow", anthropic_status(AnthropicContextOverflowError, 400), False, "context_overflow",
     "none", 400),
    ("openai-context-overflow", openai_status(OpenAIContextOverflowError, 400), False, "context_overflow", "none",
     400),
    ("sse-error-after-start", anthropic_status(anthropic.APIStatusError, 200), True, "stream_interrupted", "graph",
     200),
    ("sse-overloaded-after-start", anthropic_status(anthropic.InternalServerError, 529), True, "stream_interrupted",
     "graph", 529),
    ("openai-sse-error-after-start", lambda: openai.APIError(UPSTREAM_TEXT, request=REQUEST, body={"code": 500}),
     True, "stream_interrupted", "graph", None),
    ("openai-bare-api-error-before-start", lambda: openai.APIError(UPSTREAM_TEXT, request=REQUEST, body=None),
     False, "unknown", "none", None),
    ("envelope-streaming-ainvoke", lambda: ValueError("No generations found in stream."), True, "error_envelope",
     "graph", None),
    ("envelope-streaming-astream", lambda: ValueError("No generation chunks were returned"), False, "error_envelope",
     "graph", None),
    ("envelope-dict-retryable", lambda: ValueError({"message": UPSTREAM_TEXT, "code": 500}), False, "error_envelope",
     "graph", 500),
    ("envelope-dict-rate-limit-text", lambda: ValueError({"type": "rate_limit_exceeded", "message": "slow down"}),
     False, "error_envelope", "graph", None),
    ("envelope-dict-final", lambda: ValueError({"message": "bad model", "code": 400}), False, "error_envelope",
     "none", 400),
    ("unrelated-value-error", lambda: ValueError("invalid literal for int()"), False, "unknown", "none", None),
    ("unrelated-runtime-error", lambda: RuntimeError(UPSTREAM_TEXT), False, "unknown", "none", None),
]


@pytest.mark.parametrize(("make", "started", "kind", "owner", "status"), [c[1:] for c in CASES],
                         ids=[c[0] for c in CASES])
def test_classify_maps_exception(make: Callable[[], BaseException], started: bool, kind: str, owner: str,
                                 status: int | None) -> None:
    result = classify(make(), stream_started=started)
    assert (result.kind, result.retry_owner, result.status_code) == (kind, owner, status)
    assert "sk-leak" not in result.detail and "internal.example" not in result.detail


def test_langchain_wrapped_genai_client_error_uses_cause_status() -> None:
    from langchain_google_genai.chat_models import GoogleAuthenticationError

    try:
        try:
            raise genai_errors.ClientError(401, {"error": {"code": 401, "message": UPSTREAM_TEXT}})
        except genai_errors.ClientError as inner:
            raise GoogleAuthenticationError("wrapped") from inner
    except GoogleAuthenticationError as wrapped:
        result = classify(wrapped, stream_started=False)
    assert (result.kind, result.retry_owner, result.status_code) == ("authentication", "none", 401)


def test_rate_limit_carries_retry_after() -> None:
    exc = anthropic_status(anthropic.RateLimitError, 429, headers={"retry-after": "1"})()
    assert classify(exc, stream_started=False).retry_after_s == 1.0


def test_stream_flag_decides_status_error_after_headers() -> None:
    exc = anthropic_status(anthropic.InternalServerError, 503)()
    assert classify(exc, stream_started=False).kind == "upstream"
    assert classify(exc, stream_started=True).kind == "stream_interrupted"


@pytest.mark.parametrize(
    ("kind", "owner"),
    [("total_timeout", "none"), ("empty_response", "graph"), ("max_tokens_exhausted", "none"), ("refusal", "none"),
     ("not_configured", "none")],
)
def test_layer_kinds_have_fixed_retry_owner(kind: str, owner: str) -> None:
    error = ModelCallError(kind)  # type: ignore[arg-type]  # parametrized literal
    assert (error.retry_owner, str(error)) == (owner, f"model call failed: {kind}")


def test_unknown_kind_is_refused() -> None:
    with pytest.raises(ValueError):
        ModelCallError("timeout")  # type: ignore[arg-type]  # deliberately invalid literal


@pytest.mark.parametrize(
    ("exc_factory", "expected_marker"),
    [
        (
            anthropic_status(
                anthropic.BadRequestError, 400,
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Schema is too complex"}},
            ),
            True,
        ),
        (
            lambda: anthropic.BadRequestError(
                f"Schema is too complex for {UPSTREAM_TEXT}", response=response(400), body=None,
            ),
            True,
        ),
        (
            anthropic_status(
                anthropic.BadRequestError, 400,
                {"type": "error", "error": {"type": "invalid_request_error", "message": "Unknown parameter"}},
            ),
            False,
        ),
    ],
    ids=["body-message", "exc-message", "other-400"],
)
def test_bad_request_marks_strict_schema_too_complex(
    exc_factory: Callable[[], BaseException], expected_marker: bool,
) -> None:
    result = classify(exc_factory(), stream_started=False)
    assert (result.kind, result.retry_owner, result.status_code) == ("bad_request", "none", 400)
    assert ("STRICT_SCHEMA_TOO_COMPLEX" in result.detail) is expected_marker
    assert "sk-leak" not in result.detail and "internal.example" not in result.detail


def test_classification_survives_lazy_sdk_import_for_5xx_and_wrapped_cause() -> None:
    """L10-F5: the SDK imports moved into the functions; 5xx and ``__cause__`` wrapping still classify."""
    upstream = anthropic_status(anthropic.InternalServerError, 503)()
    assert (classify(upstream, stream_started=False).kind, classify(upstream, stream_started=False).retry_owner) \
        == ("upstream", "sdk")
    try:
        try:
            raise genai_errors.ServerError(503, {"error": {"code": 503, "message": "x"}})
        except genai_errors.ServerError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        result = classify(wrapped, stream_started=False)
    assert (result.kind, result.status_code) == ("upstream", 503)


def test_genai_classification_when_module_already_imported() -> None:
    # L10-F6: the genai check consults sys.modules, so it must still fire once the SDK is loaded.
    assert classify(genai_error(502)(), stream_started=False).kind == "upstream"
    assert classify(genai_error(503)(), stream_started=False).kind == "upstream"
    assert classify(genai_error(400)(), stream_started=False).kind == "bad_request"
    assert classify(genai_error(401)(), stream_started=False).kind == "authentication"
    try:
        try:
            raise genai_errors.ServerError(502, {"error": {"code": 502, "message": "x"}})
        except genai_errors.ServerError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert classify(wrapped, stream_started=False).kind == "upstream"


def test_non_genai_error_classifies_without_importing_genai() -> None:
    import subprocess
    import sys
    probe = (
        "import sys\n"
        "from topdown_agent.models.errors import classify\n"
        "k = classify(ValueError('x'), stream_started=False).kind\n"
        "print(k, 'google.genai' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True,
                         check=True, timeout=120)
    assert out.stdout.split() == ["unknown", "False"]
