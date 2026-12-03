"""call_structured retries transient LLM failures (P0 retry, was missed)."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from topdown_agent.runtime.experimentalist.stages.llm import _client
from topdown_agent.runtime.experimentalist.stages.llm._client import (
    LLMCallFailed, call_structured,
)


class _Out(BaseModel):
    x: int


@pytest.fixture(autouse=True)
def _fast_retry(monkeypatch):
    monkeypatch.setenv("LLM_RETRY_BASE_DELAY_S", "0")
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")


async def test_retries_then_succeeds(monkeypatch):
    calls = {"n": 0}

    async def flaky(*, tool_name, schema, system, user):
        calls["n"] += 1
        if calls["n"] < 2:
            raise LLMCallFailed("transient 503")
        return _Out(x=42)

    monkeypatch.setattr(_client, "_call_structured_once", flaky)
    out = await call_structured(tool_name="t", schema=_Out, system="s", user="u")
    assert out.x == 42
    assert calls["n"] == 2          # failed once, retried, succeeded


async def test_gives_up_after_max_retries(monkeypatch):
    calls = {"n": 0}

    async def always_fail(*, tool_name, schema, system, user):
        calls["n"] += 1
        raise LLMCallFailed("down")

    monkeypatch.setattr(_client, "_call_structured_once", always_fail)
    with pytest.raises(LLMCallFailed):
        await call_structured(tool_name="t", schema=_Out, system="s", user="u")
    assert calls["n"] == 3          # 1 + 2 retries
