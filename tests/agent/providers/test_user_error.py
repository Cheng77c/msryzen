"""Tests for ``friendly_llm_error`` using official SDK exceptions and ``ModelCallError``."""
from __future__ import annotations

import anthropic
import httpx
import openai
import pytest

from topdown_agent.agent.providers.user_error import friendly_llm_error
from topdown_agent.models.errors import ModelCallError

_REQ = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def _status_resp(status: int) -> httpx.Response:
    return httpx.Response(status, request=_REQ)


def _server_error_500() -> openai.InternalServerError:
    return openai.InternalServerError("boom", response=_status_resp(500), body=None)


def _connection_failure_wrapped() -> openai.InternalServerError:
    inner = openai.APIConnectionError(request=_REQ)
    outer = _server_error_500()
    try:
        raise outer from inner
    except openai.InternalServerError as raised:
        return raised


@pytest.mark.parametrize(
    ("exc", "expected_substring"),
    [
        (openai.AuthenticationError("bad key", response=_status_resp(401), body=None), "鉴权失败"),
        (openai.APIStatusError("quota", response=_status_resp(402), body=None), "额度不足"),
        (openai.PermissionDeniedError("blocked", response=_status_resp(403), body=None), "检查网络代理或出口"),
        (
            anthropic.PermissionDeniedError("Request not allowed", response=_status_resp(403), body=None),
            "检查网络代理或出口",
        ),
        (ModelCallError("permission", status_code=403), "检查网络代理或出口"),
        (openai.RateLimitError("busy", response=_status_resp(429), body=None), "请求过多"),
        (ModelCallError("rate_limit", status_code=429), "请求过多"),
    ],
    ids=["401", "402", "403", "anthropic_403", "model_call_error_403", "429", "model_call_error_rate_limit"],
)
def test_classifies_known_failures(exc: BaseException, expected_substring: str) -> None:
    msg = friendly_llm_error(exc)
    assert msg is not None
    assert expected_substring in msg
    assert "内容审计" not in msg
    assert "你" not in msg and "您" not in msg
    assert "sk-" not in msg
    assert "http://" not in msg and "https://" not in msg


def test_real_5xx_gets_generic_unavailable_message() -> None:
    msg = friendly_llm_error(_server_error_500())
    assert msg is not None
    assert "暂时不可用" in msg
    assert "网络" not in msg


def test_connection_failure_wrapped_in_500_is_recognised_as_connection() -> None:
    for exc in (
        _connection_failure_wrapped(),
        anthropic.APIConnectionError(request=_REQ),
        ModelCallError("connection"),
    ):
        msg = friendly_llm_error(exc)
        assert msg is not None
        assert "网络连接失败" in msg
        assert "暂时不可用" not in msg


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("bad tool schema"),
        openai.BadRequestError("bad request", response=_status_resp(400), body=None),
        RuntimeError("unrelated local bug"),
    ],
    ids=["ValueError", "BadRequestError400", "RuntimeError"],
)
def test_unrecognised_failures_return_none(exc: BaseException) -> None:
    assert friendly_llm_error(exc) is None


def test_status_code_non_numeric_string_is_not_treated_as_a_code() -> None:
    class _Weird(Exception):
        status_code = "forbidden"

    assert friendly_llm_error(_Weird()) is None


def test_unknown_tool_capability_turns_400_into_a_tool_hint_only_when_asked() -> None:
    exc = openai.BadRequestError("tools not supported", response=_status_resp(400), body=None)
    assert friendly_llm_error(exc) is None
    msg = friendly_llm_error(exc, tools_unknown=True)
    assert msg is not None and "可能不支持工具调用" in msg
    assert "tools not supported" not in msg
    assert friendly_llm_error(RuntimeError("x"), tools_unknown=True) is None


def test_language_mode_renders_structured_categories() -> None:
    timeout_msg = friendly_llm_error(ModelCallError("read_timeout"), language="en")
    assert timeout_msg is not None and "timed out" in timeout_msg
    env_msg = friendly_llm_error(ValueError({"error": {"type": "server_error"}}), language="zh")
    assert env_msg is not None and "未能处理" in env_msg
