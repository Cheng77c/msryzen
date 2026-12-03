"""Classify model failures and render short user-facing messages without upstream details.

Leaf module under ``topdown_agent.models`` so launcher and preflight callers can
format probe errors without importing ``topdown_agent.agent`` or sandbox checks.
"""
from __future__ import annotations

import sys

from topdown_agent.models.errors import ModelCallError, classify

_CONNECTION_ERROR_MAX_DEPTH = 8

_STATUS_MESSAGES: dict[int, str] = {
    401: "模型服务鉴权失败，请检查密钥配置后重试。",
    402: "模型服务额度不足，请充值后重试。",
    403: "模型服务拒绝了本次请求，请检查网络代理或出口后重试。",
    429: "模型服务当前请求过多，请稍后重试。",
}

_CONNECTION_MESSAGE = "网络连接失败，请检查网络后重试。"
_SERVER_ERROR_MESSAGE = "模型服务暂时不可用，请稍后重试。"
_TOOLS_UNKNOWN_MESSAGE = "该模型可能不支持工具调用，请在模型设置中关闭其工具调用，或更换模型。"

_KIND_TO_MESSAGE_KEY = {
    "rate_limit": "rate_limit",
    "upstream": "upstream",
    "connection": "connection",
    "stream_interrupted": "connection",
    "read_timeout": "timeout",
    "total_timeout": "timeout",
    "authentication": "authentication",
    "quota": "quota",
    "permission": "permission",
    "error_envelope": "response_error",
}

_STRUCTURED_MESSAGES: dict[str, tuple[str, str]] = {
    "rate_limit": (_STATUS_MESSAGES[429], "The model service is busy. Please try again later."),
    "upstream": (
        _SERVER_ERROR_MESSAGE,
        "The model service is temporarily unavailable. Please try again later or contact your administrator.",
    ),
    "connection": (
        _CONNECTION_MESSAGE,
        "The connection to the model service was interrupted. Check your network and try again.",
    ),
    "timeout": (
        "模型服务响应超时，请稍后重试；持续出现时请联系管理员。",
        "The model service timed out. Please try again later or contact your administrator.",
    ),
    "authentication": (
        _STATUS_MESSAGES[401],
        "The model service could not authenticate this request. "
        "Contact your administrator to check the connection settings, then try again.",
    ),
    "quota": (
        _STATUS_MESSAGES[402],
        "The model service has no available quota. Contact your administrator before trying again.",
    ),
    "permission": (
        _STATUS_MESSAGES[403],
        "The model service declined this request. Adjust your request or contact your administrator.",
    ),
    "response_error": (
        "模型服务未能处理本次请求，请稍后重试或联系管理员。",
        "The model service could not process this request. Please try again later or contact your administrator.",
    ),
}

_KIND_TO_API_MESSAGE = {
    "rate_limit": _STATUS_MESSAGES[429],
    "authentication": _STATUS_MESSAGES[401],
    "quota": _STATUS_MESSAGES[402],
    "permission": _STATUS_MESSAGES[403],
    "upstream": _SERVER_ERROR_MESSAGE,
}


def _status_of(exc: BaseException) -> int | None:
    raw = getattr(exc, "status_code", None)
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _is_connection_failure(exc: BaseException) -> bool:
    # Look up SDK modules via sys.modules so error rendering never pays import cost on cold error paths.
    conn_types = tuple(
        mod.APIConnectionError
        for mod_name in ("openai", "anthropic")
        if (mod := sys.modules.get(mod_name)) is not None and hasattr(mod, "APIConnectionError")
    )
    cur: BaseException | None = exc
    depth = 0
    while cur is not None and depth < _CONNECTION_ERROR_MAX_DEPTH:
        if isinstance(cur, ModelCallError) and cur.kind == "connection":
            return True
        if conn_types and isinstance(cur, conn_types):
            return True
        cur = cur.__cause__ or cur.__context__
        depth += 1
    return False


def _classify_chain(exc: BaseException) -> ModelCallError:
    if isinstance(exc, ModelCallError):
        return exc
    failure = classify(exc, stream_started=False)
    if failure.kind != "unknown":
        return failure
    cur: BaseException | None = exc.__cause__ or exc.__context__
    depth = 0
    while cur is not None and depth < _CONNECTION_ERROR_MAX_DEPTH:
        if isinstance(cur, ModelCallError):
            return cur
        candidate = classify(cur, stream_started=False)
        if candidate.kind != "unknown":
            return candidate
        cur = cur.__cause__ or cur.__context__
        depth += 1
    return failure


def _language_none_error(exc: BaseException, *, tools_unknown: bool) -> str | None:
    if _is_connection_failure(exc):
        return _CONNECTION_MESSAGE
    if isinstance(exc, ModelCallError) and exc.kind in _KIND_TO_API_MESSAGE:
        return _KIND_TO_API_MESSAGE[exc.kind]
    status = _status_of(exc)
    if status in _STATUS_MESSAGES:
        return _STATUS_MESSAGES[status]
    if status is not None and status >= 500:
        return _SERVER_ERROR_MESSAGE
    return _TOOLS_UNKNOWN_MESSAGE if tools_unknown and status in (400, 422) else None


def friendly_llm_error(
    exc: BaseException,
    *,
    tools_unknown: bool = False,
    language: str | None = None,
) -> str | None:
    """Render a recognized model failure, or return ``None`` for caller fallback.

    Explicit ``language`` selects structured conversation messages. Omitting it
    preserves the established Chinese messages and recognition rules of API callers.
    """
    if language is None:
        return _language_none_error(exc, tools_unknown=tools_unknown)
    failure = _classify_chain(exc)
    msg_key = _KIND_TO_MESSAGE_KEY.get(failure.kind)
    if msg_key is not None:
        return _STRUCTURED_MESSAGES[msg_key][language == "en"]
    status = failure.status_code if failure.status_code is not None else _status_of(exc)
    if tools_unknown and status in (400, 422):
        return (
            "This model may not support tool calls. Disable tool calls in its settings or choose another model."
            if language == "en"
            else _TOOLS_UNKNOWN_MESSAGE
        )
    return None


__all__ = ["friendly_llm_error"]
