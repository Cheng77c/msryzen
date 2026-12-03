"""Graph-layer retry contract across goal and ordinary conversations (GRAPH_RETRY = 1)."""
from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import StreamChunkTimeoutError

from tests.agent.test_permission_gating import _build_graph
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import thread_stop
from topdown_agent.runtime import state_db

TID = "33333333-3333-3333-3333-333333333333"


class Script(list):
    """Scripted model consuming items by call index; raises exceptions when encountered."""

    def __init__(self, items, on_raise=None):
        super().__init__(items)
        self.calls = 0
        self.on_raise = on_raise

    def __getitem__(self, _index):
        item = list.__getitem__(self, min(self.calls, len(self) - 1))
        self.calls += 1
        if isinstance(item, BaseException):
            if self.on_raise:
                self.on_raise()
            raise item
        return item


def _read_timeout():
    return StreamChunkTimeoutError(10.0)


def _mid_stream_drop():
    return httpx.RemoteProtocolError("peer closed stream")


def _error_envelope():
    return ValueError("No generations found in stream.")


def _auth():
    req = httpx.Request("POST", "https://example.invalid")
    return openai.AuthenticationError("denied", response=httpx.Response(401, request=req), body=None)


def _rate_limit():
    req = httpx.Request("POST", "https://example.invalid")
    return openai.RateLimitError("busy", response=httpx.Response(429, request=req), body=None)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    (tmp_path / "state").mkdir(exist_ok=True)
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()
    yield
    state_db.get_job_store.cache_clear()
    state_db.get_thread_store.cache_clear()


async def _run(tmp_path, script, *, goal=True):
    if goal:
        await asyncio.to_thread(goal_mode.create, TID, "Analyze the samples")
    compiled = _build_graph(tmp_path, script)
    return await compiled.ainvoke(
        {"messages": [HumanMessage(content="Analyze the samples", id="h1")], "approval_mode": "auto",
         "pending_approval": None},
        {"configurable": {"thread_id": TID}},
    )


def _visible_ai(result):
    return [m for m in result["messages"] if isinstance(m, AIMessage)
            and not (m.id or "").startswith("do-not-render-")]


@pytest.mark.parametrize("error", [_read_timeout, _mid_stream_drop, _error_envelope])
async def test_goal_transient_failure_retries_once_and_completes(tmp_path, error):
    script = Script([error(), AIMessage(content="Analysis finished.")])
    result = await _run(tmp_path, script)
    replies = _visible_ai(result)
    assert script.calls == 2
    assert [m.content for m in replies] == ["Analysis finished."], "user sees one reply, no error text"
    assert not any((m.response_metadata or {}).get("llm_error") for m in result["messages"])


async def test_goal_two_transient_failures_end_with_failure(tmp_path):
    script = Script([_read_timeout(), _read_timeout(), AIMessage(content="never")])
    result = await _run(tmp_path, script)
    last = result["messages"][-1]
    assert script.calls == 2, "the retry count is fixed at one"
    assert last.response_metadata["llm_error"] == "StreamChunkTimeoutError"
    assert last.response_metadata["llm_failure"]["kind"] == "read_timeout"


@pytest.mark.parametrize("error", [_auth, _rate_limit])
async def test_goal_sdk_owned_failure_is_not_retried_by_graph(tmp_path, error):
    script = Script([error(), AIMessage(content="never")])
    result = await _run(tmp_path, script)
    assert script.calls == 1
    assert result["messages"][-1].response_metadata.get("llm_error")


async def test_failure_after_tool_calls_does_not_run_tools_twice(tmp_path):
    call = AIMessage(content="", tool_calls=[{"id": "c1", "name": "list_directory", "args": {"path": "."}}])
    script = Script([call, _mid_stream_drop(), AIMessage(content="Done.")])
    result = await _run(tmp_path, script)
    tool_results = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert script.calls == 3
    assert [m.tool_call_id for m in tool_results] == ["c1"]
    assert _visible_ai(result)[-1].content == "Done."


async def test_stop_during_the_retry_takes_effect_immediately(tmp_path):
    script = Script([_read_timeout(), AIMessage(content="never")],
                    on_raise=lambda: thread_stop.cancel_active(TID))
    result = await _run(tmp_path, script)
    assert script.calls == 1, "no second call after the user stopped"
    assert not any(m.content == "never" for m in result["messages"] if isinstance(m, AIMessage))


async def test_retry_is_not_booked_as_a_goal_turn_or_error(tmp_path):
    script = Script([_read_timeout(), AIMessage(content="Analysis finished.")])
    await _run(tmp_path, script)
    g = goal_mode.load(TID) or {}
    assert int(g.get("turns") or 0) == 0
    assert not g.get("error_streak") and not g.get("llm_error_streak")


async def test_ordinary_conversation_uses_same_single_graph_retry(tmp_path):
    script = Script([_read_timeout(), _read_timeout(), AIMessage(content="never")])
    result = await _run(tmp_path, script, goal=False)
    assert script.calls == 2
    assert result["messages"][-1].response_metadata["llm_failure"]["kind"] == "read_timeout"


async def test_retry_log_is_structured_and_carries_no_request_content(tmp_path, caplog):
    script = Script([_read_timeout(), AIMessage(content="Analysis finished.")])
    with caplog.at_level("WARNING", logger="topdown_agent.agent.graph"):
        await _run(tmp_path, script)
    lines = [r.getMessage() for r in caplog.records if "retry 1/1" in r.getMessage()]
    assert lines and "kind=read_timeout" in lines[0]
    assert "Analyze the samples" not in " ".join(r.getMessage() for r in caplog.records)
