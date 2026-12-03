"""Model failures, streamed replies, and graph exits through the compiled agent."""

import asyncio
import inspect
import logging
import time
from typing import get_args
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from openai import APIError

from tests.helpers.fake_model import FakeModel
from tests.helpers.state import make_job_store, state_env
from topdown_agent.agent import goal, hooks, reason_steps, run_wake, thread_stop
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import _llm_ainvoke_with_retry, build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph, segments
from topdown_agent.agent.tools import StableStructuredTool
from topdown_agent.models.errors import Kind, ModelCallError
from topdown_agent.repos import agent_segments


@pytest.fixture
async def agent(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *args, **kwargs: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _: False)
    monkeypatch.setattr(goal, "is_demo", lambda _: False)
    store = await make_job_store(tmp_path)
    adapter = AgentAdapter(Mock(), None, tmp_path)
    for name in ("build_tree_context_cached", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        monkeypatch.setattr(adapter, name, AsyncMock(return_value=""))

    def compile_graph(model, tools=()):
        builder = build_agent_graph(model, list(tools), adapter)
        return compile_agent_graph(builder, checkpointer=MemorySaver(), database=store.database)

    async def outcome():
        async with store.database.read() as conn:
            row, = await agent_segments.for_request(conn, "req-question")
        return row["exit"], row["exit_code"]

    yield compile_graph, outcome
    await store.close()


def _config(**kwargs) -> RunnableConfig:
    return {"configurable": {"thread_id": "model-layer", "ui_lang": "en"}, "run_id": uuid4(), **kwargs}


def _prompt(**kwargs) -> dict:
    return {"messages": [HumanMessage(id="question", content="Please check the results.")], **kwargs}


@pytest.mark.parametrize("stop_mode", ["signal", "cancelled"])
async def test_stop_keeps_text_drops_tool_calls(agent, monkeypatch, stop_mode, persist_request_stop):
    compile_graph, outcome = agent
    cfg = _config()
    thread_id = cfg["configurable"]["thread_id"]
    ready = asyncio.Event()
    text = [f"[{index}]" for index in range(50)]
    model_call = None
    invoke = FakeModel.ainvoke

    async def capture_call(self, *args, **kwargs):
        nonlocal model_call
        model_call = asyncio.current_task()
        return await invoke(self, *args, **kwargs)

    monkeypatch.setattr(FakeModel, "ainvoke", capture_call)

    async def stream():
        for index, token in enumerate(text):
            if index == 20:
                ready.set()
                await asyncio.Future()
            yield AIMessageChunk(content=[{"type": "text", "text": token},
                                          {"type": "thinking", "thinking": "private"}],
                                 tool_call_chunks=[{"index": 0, "name": "list_directory",
                                                    "id": "partial", "args": "{"}])

    graph = compile_graph(FakeModel(emit=stream, streaming=True))
    async with asyncio.TaskGroup() as tasks:
        run = tasks.create_task(graph.ainvoke(_prompt(), cfg))
        await asyncio.wait_for(ready.wait(), timeout=10)
        await persist_request_stop(thread_id)
        if stop_mode == "signal":
            thread_stop.cancel_active(thread_id)
        else:
            assert model_call is not None
            model_call.cancel()
    result = run.result()

    history = (await graph.aget_state(cfg)).values["messages"]
    partial, = [message for message in history if isinstance(message, AIMessage)]
    assert result["messages"][-1] == partial
    assert partial.content == "".join(text[:20])
    assert partial.response_metadata == {"stopped_partial": True}
    assert not partial.tool_calls and not partial.invalid_tool_calls and not partial.additional_kwargs
    assert await outcome() == ("stopped", "USER_STOP")


async def test_stop_uncancels_during_selection(agent, monkeypatch, persist_request_stop):
    compile_graph, outcome = agent
    cfg = _config()
    selecting = asyncio.Future()

    async def wait_for_cancel(*args, **kwargs):
        selecting.set_result(asyncio.current_task())
        await asyncio.Future()

    monkeypatch.setattr(reason_steps, "select_model", wait_for_cancel)
    model = FakeModel(replies=[AIMessage(content="Checked.")])
    graph = compile_graph(model)
    async with asyncio.TaskGroup() as tasks:
        run = tasks.create_task(graph.ainvoke(_prompt(), cfg))
        reason_task = await asyncio.wait_for(selecting, timeout=10)
        await persist_request_stop(cfg["configurable"]["thread_id"])
        reason_task.cancel()

    assert not model.calls
    assert all(isinstance(message, HumanMessage) for message in run.result()["messages"])
    assert await outcome() == ("stopped", "USER_STOP")
    assert reason_task.cancelling() == 0


async def test_shadow_records_first_event_and_max_gap(agent, monkeypatch, caplog):
    compile_graph, outcome = agent
    cfg = _config()
    clock = [1000.0]
    counters = []
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])

    async def stream():
        counters.append(segments.current(cfg).counters)
        clock[0] += 180
        yield AIMessageChunk(content="Everything")
        clock[0] += 15
        yield AIMessageChunk(content=" looks")
        clock[0] += 27
        yield AIMessageChunk(content=" ready.", chunk_position="last")

    graph = compile_graph(FakeModel(emit=stream, streaming=True))
    with caplog.at_level(logging.INFO):
        result = await graph.ainvoke(_prompt(), cfg)
    timing = result["messages"][-1].response_metadata["timing"]
    assert result["messages"][-1].content == "Everything looks ready."
    assert (timing["first_event_s"], timing["max_gap_s"]) == (180, 27)
    assert (counters[0].first_event_s, counters[0].max_gap_s) == (180, 27)
    records = [record for record in caplog.records if hasattr(record, "first_event_s")]
    record, = records
    assert (record.first_event_s, record.max_gap_s) == (180, 27)
    assert await outcome() == ("reply_done", None)


@pytest.mark.parametrize("kind", [kind for kind in get_args(Kind) if kind != "context_overflow"])
async def test_l1_does_not_retry_any_error_kind(agent, kind):
    compile_graph, outcome = agent
    statuses = {"upstream": 503, "rate_limit": 429, "stream_interrupted": 529,
                "authentication": 401, "quota": 402, "permission": 403}
    failure = ModelCallError(kind, status_code=statuses.get(kind))
    model = FakeModel(replies=[failure])
    try:
        await compile_graph(model).ainvoke(_prompt(), _config())
    except ModelCallError as raised:
        assert raised is failure

    assert len(model.calls) == 1
    assert await outcome() == ("error", f"LLM_{kind.upper()}")


def test_retry_docstring_states_exception_contract():
    doc = inspect.getdoc(_llm_ainvoke_with_retry) or ""
    assert "ModelCallError" in doc and "raise" in doc.lower()
    assert "classify" in doc.lower() or "retry" in doc.lower()
    assert len(inspect.getsourcelines(_llm_ainvoke_with_retry)[0]) <= 96


@pytest.mark.parametrize("failure, code", [(httpx.ReadError("dropped"), "STREAM_INTERRUPTED"),
                                          (ValueError("fake failure"), "UNKNOWN")])
async def test_native_failure_records_classified_exit(agent, failure, code):
    compile_graph, outcome = agent
    model = FakeModel(replies=[failure])
    graph = compile_graph(model)
    if isinstance(failure, ValueError):
        with pytest.raises(ValueError) as caught:
            await graph.ainvoke(_prompt(), _config())
        assert caught.value is failure
    else:
        result = await graph.ainvoke(_prompt(), _config())
        assert result["messages"][-1].response_metadata["llm_error"] == "ReadError"
        assert len(model.calls) == 2
    assert await outcome() == ("error", f"LLM_{code}")


async def test_context_overflow_exception_records_context_overflow(agent):
    compile_graph, outcome = agent
    failure = ContextOverflowError("Input too large")
    model = FakeModel(replies=[failure])
    with pytest.raises(ContextOverflowError):
        await compile_graph(model).ainvoke(_prompt(), _config())

    assert len(model.calls) == 2
    assert await outcome() == ("error", "LLM_CONTEXT_OVERFLOW")


async def test_response_body_error_records_error_envelope(agent):
    compile_graph, outcome = agent
    model = FakeModel(replies=[ValueError({"code": 429})])
    result = await compile_graph(model).ainvoke(_prompt(), _config())

    assert len(model.calls) == 2
    assert result["messages"][-1].response_metadata["llm_failure"]["kind"] == "error_envelope"
    assert await outcome() == ("error", "LLM_ERROR_ENVELOPE")


@pytest.mark.parametrize("source", ["selection", "postprocessing"])
async def test_non_model_exception_keeps_exception_exit(agent, monkeypatch, source):
    compile_graph, outcome = agent
    model = FakeModel(replies=[AIMessage(content="Checked.")])
    failure = ValueError("Unexpected application data")
    if source == "selection":
        monkeypatch.setattr(reason_steps, "select_model", AsyncMock(side_effect=failure))
    else:
        monkeypatch.setattr(reason_steps, "read_usage", Mock(side_effect=failure))

    with pytest.raises(ValueError) as caught:
        await compile_graph(model).ainvoke(_prompt(), _config())

    assert caught.value is failure
    assert await outcome() == ("error", "EXCEPTION:ValueError")


async def test_sse_error_after_a_chunk_records_stream_interrupted(agent):
    compile_graph, outcome = agent
    failure = APIError("Fake SSE error", httpx.Request("POST", "https://example.invalid"), body=None)

    async def stream():
        yield AIMessageChunk(content="First event")
        raise failure

    graph = compile_graph(FakeModel(emit=stream, streaming=True))
    with pytest.raises(APIError) as caught:
        await graph.ainvoke(_prompt(), _config())
    assert caught.value is failure
    assert await outcome() == ("error", "LLM_STREAM_INTERRUPTED")


@pytest.mark.parametrize("recovers", [True, False])
async def test_context_overflow_trims_and_retries_once(agent, recovers):
    compile_graph, outcome = agent
    failure = ModelCallError("context_overflow", status_code=400)
    model = FakeModel(replies=[failure, AIMessage(content="Checked.") if recovers else failure])
    inputs = _prompt()
    inputs["messages"] = [HumanMessage(id="earlier", content="Earlier question."),
                          AIMessage(content="Earlier answer."), *inputs["messages"]]
    graph = compile_graph(model)
    if recovers:
        result = await graph.ainvoke(inputs, _config())
        assert result["messages"][-1].content == "Checked."
    else:
        with pytest.raises(ModelCallError) as caught:
            await graph.ainvoke(inputs, _config())
        assert caught.value is failure
    before, after = model.calls
    assert any(message.id == "earlier" for message in before)
    assert all(message.id != "earlier" for message in after)
    assert any(message.id == "question" for message in after)
    assert await outcome() == (("reply_done", None) if recovers else ("error", "LLM_CONTEXT_OVERFLOW"))


def _listing(received):
    async def list_directory(index: int, config: RunnableConfig) -> str:
        received.append(config["configurable"])
        return '{"ok": true}'

    return StableStructuredTool.from_function(coroutine=list_directory, description="List a directory.")


def _tool_reply(index: int) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "list_directory", "id": f"list-{index}",
                                             "args": {"index": index}}])


async def test_tools_node_injects_call_context(agent):
    compile_graph, outcome = agent
    received = []
    graph = compile_graph(FakeModel(replies=[_tool_reply(0), AIMessage(content="Checked.")]), [_listing(received)])
    cfg = _config()
    result = await graph.ainvoke(_prompt(approval_mode="auto"), cfg)
    tool_config, = received
    assert tool_config["request_id"] == "req-question"
    assert tool_config["segment_id"] == str(cfg["run_id"])
    assert tool_config["tool_call_id"] == "list-0"
    assert any(isinstance(message, ToolMessage) and message.tool_call_id == "list-0" for message in result["messages"])
    assert await outcome() == ("reply_done", None)


@pytest.mark.parametrize("from_env", [False, True])
async def test_step_budget_closes_before_graph_recursion_limit(agent, monkeypatch, from_env):
    compile_graph, outcome = agent
    received = []
    replies = [_tool_reply(index).model_copy(update={"content": "Progress recorded."}) for index in range(10)]
    model = FakeModel(replies=replies)
    monkeypatch.setenv("STUDIO_RECURSION_LIMIT", "20" if from_env else "2000")
    cfg = _config() if from_env else _config(recursion_limit=20)
    graph = compile_graph(model, [_listing(received)])
    result = await graph.ainvoke(_prompt(approval_mode="auto"), cfg)
    assert graph.config.get("recursion_limit") == (20 if from_env else 2000)
    assert received
    assert model.tools_bound[-1] is False and all(model.tools_bound[:-1])
    assert result["messages"][-1].content == "Progress recorded."
    assert not result["messages"][-1].tool_calls
    assert await outcome() == ("limit", "STEP_BUDGET")
