"""L10-F3: bad_request user text must not blame Settings; the log must carry a redacted reason."""
from __future__ import annotations

import logging

import httpx
import openai

from topdown_agent.agent import reason_steps
from topdown_agent.models.errors import ModelCallError

FAKE_KEY = "sk-" + "A1b2C3d4" * 6


def _bad_request(message: str, code: str = "invalid_value") -> openai.BadRequestError:
    req = httpx.Request("POST", "https://upstream.invalid/v1/chat")
    resp = httpx.Response(400, request=req)
    return openai.BadRequestError(message, response=resp, body={"code": code, "message": message})


def test_bad_request_text_does_not_say_check_settings() -> None:
    msg = reason_steps._build_llm_error_message(_bad_request("nope"), [], {}, None)
    assert msg is not None
    assert msg.response_metadata["llm_failure"]["kind"] == "bad_request"
    assert "Check Settings" not in msg.content
    en = reason_steps._FRIENDLY_MESSAGES["bad_request"][1]
    assert "Check Settings" not in en
    assert "retry" in en.lower()


def test_bad_request_log_has_type_status_and_redacted_reason(caplog) -> None:
    long_tail = "x" * 400
    exc = _bad_request(f"bad param, key {FAKE_KEY} rejected {long_tail}", code="invalid_value")
    with caplog.at_level(logging.WARNING, logger=reason_steps._log.name):
        reason_steps._build_llm_error_message(exc, [], {}, None)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "BadRequestError" in text
    assert "400" in text
    assert "invalid_value" in text
    assert "bad param" in text
    assert FAKE_KEY not in text and "A1b2C3d4" not in text
    assert "[provider details omitted]" not in text
    assert "x" * 201 not in text


def test_model_call_error_log_keeps_fixed_detail(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=reason_steps._log.name):
        reason_steps._build_llm_error_message(ModelCallError("rate_limit", status_code=429), [], {}, None)
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "ModelCallError" in text and "429" in text
