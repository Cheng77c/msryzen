"""Classify model-call failures from the SDKs' typed exceptions into ``ModelCallError`` kinds."""
from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING, Any, Literal, get_args

import anthropic
import httpx
import openai
from langchain_core.exceptions import ContextOverflowError
from langchain_openai import StreamChunkTimeoutError

if TYPE_CHECKING:
    from google.genai import errors as genai_errors

Kind = Literal[
    "connection", "upstream", "rate_limit", "quota", "authentication", "permission", "not_found",
    "bad_request", "context_overflow", "stream_interrupted", "read_timeout", "total_timeout",
    "error_envelope", "empty_response", "max_tokens_exhausted", "refusal", "not_configured", "unknown",
]
RetryOwner = Literal["sdk", "graph", "none"]

_SDK_RETRIED = frozenset({"connection", "upstream", "rate_limit"})
_GRAPH_RETRIED = frozenset({"stream_interrupted", "read_timeout", "error_envelope", "empty_response"})
_STATUS_KINDS: dict[int, Kind] = {
    400: "bad_request", 401: "authentication", 402: "quota", 403: "permission", 404: "not_found", 429: "rate_limit",
}
# langchain-core's texts when a streamed HTTP 200 carried an error envelope instead of SSE chunks:
# ``ainvoke`` (generate_from_stream) and ``astream`` respectively.
_STREAM_ENVELOPE_TEXTS = frozenset({"No generations found in stream.", "No generation chunks were returned"})
_RETRYABLE_ENVELOPE_STATUS = frozenset({408, 409, 429})
# Provider category terms inside the envelope's own type/code/message fields, never model prose.
_RETRYABLE_ENVELOPE_TERMS = re.compile(
    r"rate[_ -]?limit|concurrenc|too many requests|timeout|timed out|overload|unavailable|server[_ -]?error"
    r"|internal[_ -]?error"
)
STRICT_SCHEMA_TOO_COMPLEX = "STRICT_SCHEMA_TOO_COMPLEX"


class ModelCallError(Exception):
    """A failed model call; ``detail`` is a fixed text and never echoes upstream bodies (keys, addresses)."""

    def __init__(
        self,
        kind: Kind,
        *,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        retry_owner: RetryOwner | None = None,
        detail_code: str | None = None,
    ) -> None:
        if kind not in get_args(Kind):
            raise ValueError(f"unknown model error kind {kind!r}")
        self.kind: Kind = kind
        self.retry_owner: RetryOwner = retry_owner or _default_owner(kind)
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        base = f"model call failed: {kind}" + (f" (HTTP {status_code})" if status_code else "")
        self.detail = f"{base}: {detail_code}" if detail_code else base
        super().__init__(self.detail)


def _default_owner(kind: Kind) -> RetryOwner:
    if kind in _SDK_RETRIED:
        return "sdk"
    if kind in _GRAPH_RETRIED:
        return "graph"
    return "none"


def _retry_after(exc: anthropic.APIStatusError | openai.APIStatusError) -> float | None:
    try:
        return float(exc.response.headers["retry-after"])
    except (KeyError, ValueError):
        return None


def _body_error(body: object) -> dict[str, Any]:
    # openai passes the inner ``error`` object as ``body``; anthropic passes the whole response body.
    if not isinstance(body, dict):
        return {}
    inner = body.get("error")
    return inner if isinstance(inner, dict) else body


def _is_complex_schema_error(
    exc: anthropic.APIStatusError | openai.APIStatusError, error: dict[str, Any],
) -> bool:
    body_msg = error.get("message")
    text = body_msg if isinstance(body_msg, str) and body_msg else getattr(exc, "message", "")
    return "schema is too complex" in str(text).lower()


def _from_status(exc: anthropic.APIStatusError | openai.APIStatusError) -> ModelCallError:
    status = exc.status_code
    error = _body_error(exc.body)
    if status == 429 and "insufficient_quota" in (error.get("code"), error.get("type")):
        return ModelCallError("quota", status_code=status)
    if status >= 500:
        return ModelCallError("upstream", status_code=status)
    if status == 400 and _is_complex_schema_error(exc, error):
        return ModelCallError("bad_request", status_code=status, detail_code=STRICT_SCHEMA_TOO_COMPLEX)
    kind = _STATUS_KINDS.get(status, "unknown")
    retry_after = _retry_after(exc) if kind == "rate_limit" else None
    return ModelCallError(kind, status_code=status, retry_after_s=retry_after)


def _genai_error(exc: BaseException) -> genai_errors.APIError | None:
    # google.genai is heavy (~1.5 s) and only loaded when a gemini protocol is configured. An
    # APIError instance can exist only if its module was imported, so an absent module means no match.
    module = sys.modules.get("google.genai.errors")
    if module is None:
        return None
    # langchain-google-genai re-raises client errors as its own types with the SDK error as ``__cause__``.
    if isinstance(exc, module.APIError):
        return exc
    cause = exc.__cause__
    return cause if isinstance(cause, module.APIError) else None


def _from_genai(exc: genai_errors.APIError) -> ModelCallError:
    # google.genai carries the HTTP status in ``code`` and has no retry-after header handling here.
    status = _int(exc.code)
    if status is None:
        return ModelCallError("unknown")
    if status >= 500:
        return ModelCallError("upstream", status_code=status)
    return ModelCallError(_STATUS_KINDS.get(status, "unknown"), status_code=status)


def is_strict_schema_too_complex(exc: BaseException, *, stream_started: bool = False) -> bool:
    """Return whether ``exc`` is the 400 ``Schema is too complex`` strict-tool failure."""
    err = exc if isinstance(exc, ModelCallError) else classify(exc, stream_started=stream_started)
    return err.kind == "bad_request" and STRICT_SCHEMA_TOO_COMPLEX in err.detail


def _int(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _from_envelope(exc: ValueError) -> ModelCallError | None:
    if len(exc.args) == 1 and isinstance(exc.args[0], str) and exc.args[0] in _STREAM_ENVELOPE_TEXTS:
        # Streaming hides the envelope body, so the failure is treated as retryable.
        return ModelCallError("error_envelope")
    if len(exc.args) != 1 or not isinstance(exc.args[0], dict):
        return None
    inner = exc.args[0]
    status = _int(inner.get("status_code") or inner.get("status") or inner.get("code"))
    descriptor = " ".join(str(inner.get(k, "")) for k in ("type", "code", "message")).lower()
    retryable = (status is not None and (status in _RETRYABLE_ENVELOPE_STATUS or status >= 500)) or bool(
        _RETRYABLE_ENVELOPE_TERMS.search(descriptor)
    )
    return ModelCallError("error_envelope", status_code=status, retry_owner="graph" if retryable else "none")


def check_response_envelope(value: Any) -> ModelCallError | None:
    """Return a ``ModelCallError`` when a returned message/payload embeds an API error envelope."""
    if isinstance(value, dict):
        if "error" in value:
            err = value["error"]
            if isinstance(err, dict):
                return _from_envelope(ValueError(err))
            if err:
                return ModelCallError("error_envelope", retry_owner="none")
        return None
    for field in ("model_extra", "additional_kwargs", "response_metadata"):
        extra = getattr(value, field, None)
        if isinstance(extra, dict) and (err := check_response_envelope(extra)) is not None:
            return err
    return None


def classify(exc: BaseException, *, stream_started: bool) -> ModelCallError:
    """Map an exception raised by a model call to a ``ModelCallError``.

    Raw ``httpx`` transport errors only escape the SDKs after the response headers arrived, so they
    are stream failures; SDK-wrapped errors happened before. An SDK ``APIError`` raised once the
    stream has started is an SSE ``error`` event, which the caller signals via ``stream_started``.
    """
    if isinstance(exc, StreamChunkTimeoutError | httpx.TimeoutException):
        return ModelCallError("read_timeout")
    if isinstance(exc, httpx.TransportError):
        return ModelCallError("stream_interrupted")
    if isinstance(exc, anthropic.APIConnectionError | openai.APIConnectionError):
        return ModelCallError("connection")
    if isinstance(exc, ContextOverflowError):
        return ModelCallError("context_overflow", status_code=getattr(exc, "status_code", None))
    if stream_started and isinstance(exc, anthropic.APIError | openai.APIError):
        # An SSE error event: anthropic raises APIStatusError, openai a bare APIError.
        return ModelCallError("stream_interrupted", status_code=getattr(exc, "status_code", None))
    if isinstance(exc, anthropic.APIStatusError | openai.APIStatusError):
        return _from_status(exc)
    if genai_exc := _genai_error(exc):
        err = _from_genai(genai_exc)
        if stream_started:
            return ModelCallError("stream_interrupted", status_code=err.status_code)
        return err
    if isinstance(exc, ValueError) and (envelope := _from_envelope(exc)):
        return envelope
    return ModelCallError("unknown")


_STOP_REASONS_EXHAUSTED = frozenset({"max_tokens", "length"})


def reply_text_and_blocks(resp: Any) -> tuple[str, list[str]]:
    """Return joined assistant text and ordered content-block type labels from an AI reply."""
    content = getattr(resp, "content", None)
    if isinstance(content, str):
        return content, (["text"] if content else [])
    if not isinstance(content, list):
        return "", []
    texts: list[str] = []
    types: list[str] = []
    for block in content:
        if isinstance(block, str) and block:
            texts.append(block)
            types.append("text")
        elif isinstance(block, dict):
            btype = str(block.get("type") or "")
            types.append(btype)
            if btype == "text" and isinstance(block.get("text"), str):
                texts.append(block["text"])
    return "".join(texts), types


def _extract_thinking_tokens(details: object) -> int | None:
    if not isinstance(details, dict):
        return None
    val = details.get("thinking_tokens")
    if val is None:
        val = details.get("reasoning")
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def empty_reply_info(resp: Any, block_types: list[str]) -> dict[str, Any]:
    """Extract L10 §8.4 structured fields for empty-text / refusal diagnostics."""
    meta = resp.response_metadata if isinstance(getattr(resp, "response_metadata", None), dict) else {}
    stop_reason = meta.get("stop_reason") or meta.get("finish_reason")
    stop_details = meta.get("stop_details")
    stop_category = stop_details.get("category") if isinstance(stop_details, dict) else None
    meta_usage = meta.get("usage") if isinstance(meta.get("usage"), dict) else {}
    usage = resp.usage_metadata if isinstance(getattr(resp, "usage_metadata", None), dict) else {}
    output_tokens = usage.get("output_tokens")
    if output_tokens is None:
        output_tokens = meta_usage.get("output_tokens")
    thinking_tokens = _extract_thinking_tokens(usage.get("output_token_details") or usage.get("output_tokens_details"))
    if thinking_tokens is None:
        thinking_tokens = _extract_thinking_tokens(
            meta_usage.get("output_tokens_details") or meta_usage.get("output_token_details")
        )
    thinking_exhausted = stop_reason in _STOP_REASONS_EXHAUSTED and (
        "thinking" in block_types
        or (isinstance(thinking_tokens, int) and bool(output_tokens) and thinking_tokens == output_tokens)
    )
    return {
        "stop_reason": stop_reason,
        "stop_category": stop_category,
        "block_types": block_types,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "thinking_exhausted": thinking_exhausted,
    }
