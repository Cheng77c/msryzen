"""call_structured() — LangChain wrapper with forced tool_choice."""
from __future__ import annotations

import pytest
from pydantic import BaseModel

from topdown_agent.runtime.experimentalist.stages.llm import _client as llm_client


class _Out(BaseModel):
    label: str
    score: float


class _FakeChain:
    def __init__(self, payload):
        self._payload = payload
        self.messages_seen = None

    async def ainvoke(self, messages):
        self.messages_seen = messages
        from types import SimpleNamespace
        return SimpleNamespace(tool_calls=[{"args": self._payload}])


@pytest.mark.asyncio
async def test_call_structured_validates_and_returns(monkeypatch):
    fake = _FakeChain({"label": "ok", "score": 0.9})
    monkeypatch.setattr(llm_client, "_build_chain", lambda *_: fake)
    llm_client.reset_chains_for_tests()

    out = await llm_client.call_structured(
        tool_name="emit", schema=_Out, system="sys", user="hello",
    )
    assert isinstance(out, _Out) and out.label == "ok" and out.score == 0.9
    assert fake.messages_seen[0]["role"] == "system"
    assert fake.messages_seen[1]["content"] == "hello"


@pytest.mark.asyncio
async def test_call_structured_no_tool_call_raises(monkeypatch):
    class _Empty:
        async def ainvoke(self, msgs):
            from types import SimpleNamespace
            return SimpleNamespace(tool_calls=[])
    monkeypatch.setattr(llm_client, "_build_chain", lambda *_: _Empty())
    llm_client.reset_chains_for_tests()
    with pytest.raises(llm_client.LLMCallFailed, match="no tool_call"):
        await llm_client.call_structured(
            tool_name="emit", schema=_Out, system="s", user="u",
        )


@pytest.mark.asyncio
async def test_call_structured_invalid_payload_raises(monkeypatch):
    fake = _FakeChain({"label": "missing_score"})
    monkeypatch.setattr(llm_client, "_build_chain", lambda *_: fake)
    llm_client.reset_chains_for_tests()
    with pytest.raises(llm_client.LLMCallFailed, match="invalid"):
        await llm_client.call_structured(
            tool_name="emit", schema=_Out, system="s", user="u",
        )
