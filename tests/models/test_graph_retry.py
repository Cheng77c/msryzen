"""Graph-layer model retry, total timeout, and empty-reply classification (L10 §5, §8.4, Attack A12)."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import anthropic
import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.helpers.state import make_job_store, state_env
from tests.models.conftest import ANTHROPIC_RECORD, OPENAI_RECORD, record_dict, scaled
from topdown_agent.agent import continuation, goal, hooks, run_wake
from topdown_agent.agent import graph as graph_mod
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools._schema_validation import TOOL_INPUT_EXAMPLES
from topdown_agent.agent.tools._shared import StableStructuredTool
from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema
from topdown_agent.agent.tools.find_tools import FindToolsSchema
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord
from topdown_agent.repos import agent_segments

HITS = web.AppKey("hits", Counter)
REQ_LOG = web.AppKey("req_log", list)
SCALED_CONNECT = 0.2
SCALED_IDLE = 0.45
SCALED_TOTAL = 2.5
RETRY_AFTER_TOTAL = 6.0


def _sse(name: str, data: dict[str, Any]) -> bytes:
    import json

    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


def _a_start() -> bytes:
    return _sse("message_start", {"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": "fake", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1},
    }})


def _a_block(index: int, block: dict[str, Any], *deltas: dict[str, Any]) -> bytes:
    out = _sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": block})
    for delta in deltas:
        out += _sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
    return out + _sse("content_block_stop", {"type": "content_block_stop", "index": index})


def _a_end(reason: str, *, output_tokens: int = 5, thinking_tokens: int | None = None) -> bytes:
    usage: dict[str, Any] = {"output_tokens": output_tokens}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    return (
        _sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": reason, "stop_sequence": None},
            "usage": usage,
        })
        + _sse("message_stop", {"type": "message_stop"})
    )


def _oa_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    import json

    data = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "fake",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(data)}\n\n".encode()


_OA_DONE = b"data: [DONE]\n\n"
_THINKING = _a_block(
    0,
    {"type": "thinking", "thinking": "", "signature": ""},
    {"type": "thinking_delta", "thinking": "hmm"},
    {"type": "signature_delta", "signature": "sig"},
)


async def _hold_open(
    request: web.Request, seconds: float, *, every: float = 0.05,
    beat: bytes | None = None, response: web.StreamResponse | None = None,
) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and request.transport is not None and not request.transport.is_closing():
        if beat is not None and response is not None:
            await response.write(beat)
        await asyncio.sleep(every)


async def _handle_anthropic(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    script = request.app.get("script")
    idx = request.app[HITS]["requests"]
    request.app[HITS]["requests"] += 1
    if isinstance(script, list) and script:
        mode = script[min(idx, len(script) - 1)]
    if mode == "503":
        return web.json_response({"type": "error", "error": {"type": "api_error", "message": "down"}}, status=503)
    if mode == "429":
        return web.json_response(
            {"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}},
            status=429, headers={"retry-after": "1"},
        )
    response = web.StreamResponse(headers={"content-type": "text/event-stream"})
    await response.prepare(request)
    if mode == "hang":
        await response.write(_a_start())
        await _hold_open(request, 10.0)
    elif mode == "ping":
        await response.write(_a_start())
        await _hold_open(request, 10.0, every=0.15, beat=_sse("ping", {"type": "ping"}), response=response)
    elif mode == "slow":
        await response.write(_a_start() + _sse("content_block_start", {
            "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""},
        }))
        delta = _sse("content_block_delta", {
            "type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "tok "},
        })
        await _hold_open(request, 10.0, every=0.2, beat=delta, response=response)
    elif mode == "cut":
        chunk = _a_block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "a"})
        await response.write(_a_start() + chunk)
        request.transport.close()
    elif mode == "ok":
        await response.write(_a_start() + _a_block(
            0, {"type": "text", "text": ""}, {"type": "text_delta", "text": "hello"},
        ) + _a_end("end_turn"))
    elif mode == "empty":
        await response.write(_a_start() + _a_block(
            0, {"type": "text", "text": ""}, {"type": "text_delta", "text": ""},
        ) + _a_end("end_turn"))
    elif mode == "maxtok":
        await response.write(_a_start() + _THINKING + _a_end("max_tokens", output_tokens=120, thinking_tokens=120))
    elif mode == "refusal":
        await response.write(_a_start() + _a_end("refusal"))
    return response


async def _handle_openai(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    script = request.app.get("script")
    idx = request.app[HITS]["requests"]
    request.app[HITS]["requests"] += 1
    if isinstance(script, list) and script:
        mode = script[min(idx, len(script) - 1)]
    if mode == "503":
        return web.json_response({"error": {"message": "down", "type": "server_error"}}, status=503)
    if mode == "429":
        return web.json_response(
            {"error": {"message": "slow", "type": "rate_limit"}},
            status=429, headers={"retry-after": "1"},
        )
    if mode == "envelope":
        return web.json_response({"error": {"message": "upstream failed", "code": 500}})
    response = web.StreamResponse(headers={"content-type": "text/event-stream"})
    await response.prepare(request)
    first = _oa_chunk({"role": "assistant", "content": ""})
    if mode == "hang":
        await response.write(first)
        await _hold_open(request, 10.0)
    elif mode == "comments":
        await response.write(first)
        await _hold_open(request, 10.0, every=0.15, beat=b": keepalive\n\n", response=response)
    elif mode == "slow":
        await response.write(first)
        await _hold_open(request, 10.0, every=0.2, beat=_oa_chunk({"content": "tok "}), response=response)
    elif mode == "cut":
        await response.write(_oa_chunk({"role": "assistant", "content": "a"}))
        request.transport.close()
    elif mode == "ok":
        await response.write(first + _oa_chunk({"content": "hello"}) + _oa_chunk({}, "stop") + _OA_DONE)
    elif mode == "empty":
        await response.write(first + _oa_chunk({}, "stop") + _OA_DONE)
    elif mode == "length":
        await response.write(first + _oa_chunk({}, "length") + _OA_DONE)
    return response


@pytest.fixture
async def server() -> AsyncIterator[TestServer]:
    app = web.Application()
    app[HITS] = Counter()
    app.router.add_post("/oa/{mode}/v1/chat/completions", _handle_openai)
    app.router.add_post("/{mode}/v1/messages", _handle_anthropic)
    srv = TestServer(app, host="127.0.0.1")
    await srv.start_server()
    yield srv
    await srv.close()


def _record(
    protocol: str, base_url: str, *, idle: float = SCALED_IDLE, total: float = SCALED_TOTAL,
    model: str | None = None, strict_tools: bool = True,
) -> ModelRecord:
    raw = ANTHROPIC_RECORD if protocol == "anthropic" else OPENAI_RECORD
    overrides: dict[str, Any] = {"base_url": base_url}
    if model is not None:
        overrides["model"] = model
    if not strict_tools:
        overrides["capabilities"] = {**raw["capabilities"], "strict_tools": False}
    rec = ModelRecord.model_validate(record_dict(raw, **overrides))
    return scaled(rec, connect=SCALED_CONNECT, idle=idle, total=total)


def _url(protocol: str, server: TestServer, mode: str) -> str:
    path = f"/{mode}" if protocol == "anthropic" else f"/oa/{mode}/v1"
    return f"http://127.0.0.1:{server.port}{path}"


@pytest.fixture
async def prod_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activate_records: Callable[[dict[str, ModelRecord]], None],
):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    store = await make_job_store(tmp_path)
    adapter = AgentAdapter(Mock(), None, tmp_path)
    for name in ("build_background_jobs_block", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        monkeypatch.setattr(adapter, name, AsyncMock(return_value=""))

    builder = graph_mod.build_agent_graph(None, [], adapter, annotate_model=None)
    compiled = compile_agent_graph(builder, checkpointer=MemorySaver(), database=store.database)

    async def run_turn(thread_id: str = "graph-retry") -> tuple[dict[str, Any], dict[str, Any], float]:
        cfg = {"configurable": {"thread_id": thread_id, "ui_lang": "en"}, "run_id": uuid4()}
        msg_id = f"q-{thread_id}"
        began = time.monotonic()
        result = await compiled.ainvoke({"messages": [HumanMessage(id=msg_id, content="hello")]}, cfg)
        elapsed = time.monotonic() - began
        async with store.database.read() as conn:
            row, = await agent_segments.for_request(conn, f"req-{msg_id}")
        return result, dict(row), elapsed

    yield run_turn, activate_records
    await store.close()


@pytest.mark.parametrize(
    ("protocol", "mode", "expected_requests", "exit_code"),
    [
        ("anthropic", "hang", 2, "LLM_READ_TIMEOUT"),
        ("openai", "hang", 2, "LLM_READ_TIMEOUT"),
        ("openai", "comments", 2, "LLM_READ_TIMEOUT"),
        ("anthropic", "cut", 2, "LLM_STREAM_INTERRUPTED"),
        ("openai", "cut", 2, "LLM_STREAM_INTERRUPTED"),
        ("openai", "envelope", 2, "LLM_ERROR_ENVELOPE"),
        ("anthropic", "empty", 2, "LLM_EMPTY_RESPONSE"),
        ("openai", "empty", 2, "LLM_EMPTY_RESPONSE"),
        ("anthropic", "ping", 1, "LLM_TOTAL_TIMEOUT"),
        ("anthropic", "slow", 1, "LLM_TOTAL_TIMEOUT"),
        ("openai", "slow", 1, "LLM_TOTAL_TIMEOUT"),
        ("anthropic", "503", 3, "LLM_UPSTREAM"),
        ("openai", "503", 3, "LLM_UPSTREAM"),
        ("anthropic", "429", 3, "LLM_RATE_LIMIT"),
        ("openai", "429", 3, "LLM_RATE_LIMIT"),
        ("anthropic", "maxtok", 1, "LLM_MAX_TOKENS_EXHAUSTED"),
        ("openai", "length", 1, "LLM_MAX_TOKENS_EXHAUSTED"),
        ("anthropic", "refusal", 1, "LLM_REFUSAL"),
    ],
)
async def test_graph_retry_contract_with_fake_service(
    prod_graph, server: TestServer, protocol: str, mode: str, expected_requests: int, exit_code: str,
) -> None:
    run_turn, activate_records = prod_graph
    assert graph_mod.GRAPH_RETRY == 1
    total = RETRY_AFTER_TOTAL if mode == "429" else SCALED_TOTAL
    rec = _record(protocol, _url(protocol, server, mode), total=total)
    activate_records({"main": rec, "aux": rec})
    _, row, _ = await run_turn()
    assert server.app[HITS]["requests"] == expected_requests
    assert (row["exit"], row["exit_code"]) == ("error", exit_code)


@pytest.mark.parametrize(
    ("protocol", "first_mode"),
    [
        ("anthropic", "cut"),
        ("openai", "cut"),
        ("anthropic", "hang"),
        ("openai", "hang"),
        ("anthropic", "empty"),
        ("openai", "empty"),
        ("openai", "envelope"),
    ],
)
async def test_graph_retry_recovers_on_second_attempt(
    prod_graph, server: TestServer, protocol: str, first_mode: str,
) -> None:
    run_turn, activate_records = prod_graph
    server.app["script"] = [first_mode, "ok"]
    rec = _record(protocol, _url(protocol, server, "scripted"), total=4.0)
    activate_records({"main": rec, "aux": rec})
    result, row, _ = await run_turn()
    assert server.app[HITS]["requests"] == 2
    assert (row["exit"], row["exit_code"]) == ("reply_done", None)
    assert continuation.reply_text(result["messages"][-1].content) == "hello"
    assert result["messages"][-1].response_metadata["timing"]["retries"] == 1
    assert row["llm_calls"] == 2


async def test_total_timeout_caps_logical_call_including_retry(prod_graph, server: TestServer) -> None:
    """When idle fires once and the second attempt stalls, total cuts off the logical call."""
    run_turn, activate_records = prod_graph
    rec = _record("anthropic", _url("anthropic", server, "hang"), idle=0.6, total=0.9)
    activate_records({"main": rec, "aux": rec})
    _, row, elapsed = await run_turn()
    assert server.app[HITS]["requests"] == 2
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_TOTAL_TIMEOUT")
    assert 0.8 <= elapsed <= 1.5, elapsed


async def test_empty_max_tokens_logs_thinking_exhaustion_details(
    prod_graph, server: TestServer, caplog: pytest.LogCaptureFixture,
) -> None:
    run_turn, activate_records = prod_graph
    rec = _record("anthropic", _url("anthropic", server, "maxtok"))
    activate_records({"main": rec, "aux": rec})
    with caplog.at_level(logging.WARNING, logger="topdown_agent.agent.graph"):
        result, row, _ = await run_turn()
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_MAX_TOKENS_EXHAUSTED")
    assert "output token limit" in result["messages"][-1].content
    empty_logs = [
        r for r in caplog.records
        if "empty" in r.getMessage().lower() or getattr(r, "thinking_exhausted", False)
    ]
    assert empty_logs


async def test_not_configured_returns_friendly_error_and_records_exit(
    prod_graph, tmp_path: Path,
) -> None:
    run_turn, _ = prod_graph
    factory.activate(None, state_dir=tmp_path, env_getter=lambda _n: None)
    result, row, _ = await run_turn()
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_NOT_CONFIGURED")
    assert "Settings" in result["messages"][-1].content


async def test_settings_activation_switches_model_without_rebuilding_graph(
    prod_graph, server: TestServer,
) -> None:
    run_turn, activate_records = prod_graph
    activate_records({"main": _record("anthropic", _url("anthropic", server, "ok"), model="claude-haiku-v1"),
                      "aux": _record("anthropic", _url("anthropic", server, "ok"), model="claude-haiku-v1")})
    _, row1, _ = await run_turn(thread_id="x6-reload")
    assert row1["request_model"] == "claude-haiku-v1"

    activate_records({"main": _record("anthropic", _url("anthropic", server, "ok"), model="claude-haiku-v2"),
                      "aux": _record("anthropic", _url("anthropic", server, "ok"), model="claude-haiku-v2")})
    _, row2, _ = await run_turn(thread_id="x6-reload-2")
    assert row2["request_model"] == "claude-haiku-v2"


def test_fake_service_error_injection_is_classified_with_large_idle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation sanity check: direct ModelCallError is never retried by _llm_ainvoke_with_retry."""
    calls = 0

    class _Raise:
        async def ainvoke(self, *_a: Any, **_k: Any) -> AIMessage:
            nonlocal calls
            calls += 1
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))

    monkeypatch.setattr(factory, "model_record", lambda _role: _record("anthropic", "https://example.invalid"))
    with pytest.raises(anthropic.APIConnectionError):
        asyncio.run(graph_mod._llm_ainvoke_with_retry(_Raise(), [HumanMessage("hi")], {}))
    assert calls == 1


def test_empty_reply_warning_logs_stop_details_model_limits_and_response_usage_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _StubBound:
        max_tokens = 32000
        effort = "medium"

    class _StubBinding:
        bound = _StubBound()
        kwargs: dict[str, Any] = {}

        def __init__(self, reply: AIMessage) -> None:
            self._reply = reply

        async def ainvoke(self, *_args: Any, **_kwargs: Any) -> AIMessage:
            return self._reply

    caplog.set_level(logging.WARNING, logger="topdown_agent.agent.graph")
    exhausted_reply = AIMessage(
        content=[{"type": "thinking", "thinking": "long thought"}],
        response_metadata={
            "stop_reason": "max_tokens",
            "usage": {"output_tokens": 120, "output_tokens_details": {"thinking_tokens": 120}},
        },
        usage_metadata=None,
    )
    with pytest.raises(graph_mod.ModelCallError) as exhausted_exc:
        asyncio.run(graph_mod._llm_ainvoke_with_retry(_StubBinding(exhausted_reply), [HumanMessage("hi")], {}))
    assert exhausted_exc.value.kind == "max_tokens_exhausted"

    exhausted_rec = caplog.records[-1]
    assert exhausted_rec.thinking_tokens == 120
    assert exhausted_rec.output_tokens == 120
    assert exhausted_rec.max_tokens == 32000
    assert exhausted_rec.effort == "medium"
    assert exhausted_rec.thinking_exhausted is True

    refusal_reply = AIMessage(
        content="",
        response_metadata={"stop_reason": "refusal", "stop_details": {"category": "cybersecurity"}},
    )
    with pytest.raises(graph_mod.ModelCallError) as refusal_exc:
        asyncio.run(graph_mod._llm_ainvoke_with_retry(_StubBinding(refusal_reply), [HumanMessage("hi")], {}))
    assert refusal_exc.value.kind == "refusal"

    refusal_rec = caplog.records[-1]
    assert refusal_rec.stop_category == "cybersecurity"
    assert "cybersecurity" in refusal_rec.getMessage()
    assert refusal_rec.max_tokens == 32000
    assert refusal_rec.effort == "medium"


def _a_text_reply(text: str) -> bytes:
    return _a_start() + _a_block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": text}) + _a_end(
        "end_turn",
    )


def _a_tool_use(call_id: str, name: str, args: dict[str, Any]) -> bytes:
    return _a_block(
        0,
        {"type": "tool_use", "id": call_id, "name": name, "input": {}},
        {"type": "input_json_delta", "partial_json": json.dumps(args)},
    )


def _sse_reply(body: bytes) -> web.StreamResponse:
    return web.Response(status=200, headers={"content-type": "text/event-stream"}, body=body)


def _strict_complex_400() -> web.Response:
    return web.json_response(
        {"type": "error", "error": {"type": "invalid_request_error", "message": "Schema is too complex"}},
        status=400,
    )


@pytest.fixture
async def anthropic_scripted_server() -> AsyncIterator[tuple[TestServer, list[dict[str, Any]], dict[str, Callable]]]:
    responder: dict[str, Callable] = {
        "fn": lambda _idx, _body: _sse_reply(_a_text_reply("ok")),
    }

    async def handle(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        request.app[REQ_LOG].append(body)
        return responder["fn"](len(request.app[REQ_LOG]) - 1, body)

    app = web.Application()
    app[REQ_LOG] = []
    app.router.add_post("/v1/messages", handle)
    srv = TestServer(app, host="127.0.0.1")
    await srv.start_server()
    yield srv, app[REQ_LOG], responder
    await srv.close()


def _sample_tools() -> list[StableStructuredTool]:
    return [
        StableStructuredTool.from_function(
            func=lambda **_kw: '{"ok": true}', name="find_tools",
            description="Search tools.", args_schema=FindToolsSchema,
        ),
        StableStructuredTool.from_function(
            func=lambda **_kw: '{"ok": true}', name="edit_workflow",
            description="Edit workflow.", args_schema=EditWorkflowSchema,
            metadata={"input_examples": TOOL_INPUT_EXAMPLES["edit_workflow"]},
        ),
        StableStructuredTool.from_function(
            func=lambda **_kw: '{"ok": true}', name="uniprot_fetch",
            description="Fetch UniProt entry.", args_schema=FindToolsSchema,
            metadata={"defer_loading": True},
        ),
    ]


@pytest.fixture
async def tools_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, activate_records: Callable[[dict[str, ModelRecord]], None],
):
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(hooks, "dispatch_turn_end", lambda *a, **k: None)
    monkeypatch.setattr(run_wake, "pending_for", lambda _tid: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    store = await make_job_store(tmp_path)
    adapter = AgentAdapter(Mock(), None, tmp_path)
    for name in ("build_background_jobs_block", "build_recent_user_ops_block", "build_canvas_summary",
                 "build_unresolved_failures_block", "build_active_sweeps_block"):
        monkeypatch.setattr(adapter, name, AsyncMock(return_value=""))
    compiled = compile_agent_graph(
        graph_mod.build_agent_graph(None, _sample_tools(), adapter),
        checkpointer=MemorySaver(), database=store.database,
    )

    async def run_turn(
        server: TestServer, *, thread_id: str, msg: Any, strict_tools: bool = True,
        tools: list[StableStructuredTool] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        rec = _record("anthropic", f"http://127.0.0.1:{server.port}", strict_tools=strict_tools)
        activate_records({"main": rec, "aux": rec})
        graph = (
            compile_agent_graph(
                graph_mod.build_agent_graph(None, tools, adapter),
                checkpointer=MemorySaver(), database=store.database,
            )
            if tools is not None
            else compiled
        )
        cfg = {"configurable": {"thread_id": thread_id, "ui_lang": "en"}, "run_id": uuid4()}
        result = await graph.ainvoke({"messages": msg, "approval_mode": "auto"}, cfg)
        req_id = f"req-{msg[-1].id}"
        async with store.database.read() as conn:
            row, = await agent_segments.for_request(conn, req_id)
        return result, dict(row)

    yield run_turn
    await store.close()


async def test_strict_400_falls_back_once_on_first_call_and_stays_disabled(
    tools_runner, anthropic_scripted_server: tuple[TestServer, list[dict[str, Any]], dict[str, Callable]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    srv, reqs, responder = anthropic_scripted_server
    tool_reply = _a_start() + _a_tool_use("tu_1", "find_tools", {"query": "sage"}) + _a_end("tool_use")
    ok_reply = _a_text_reply("ok")

    def respond(idx: int, _body: dict[str, Any]) -> web.StreamResponse:
        if idx == 0:
            return _strict_complex_400()
        return _sse_reply(tool_reply if idx == 1 else ok_reply)

    responder["fn"] = respond
    with caplog.at_level(logging.WARNING, logger="topdown_agent.agent.reason_steps"):
        _, row1 = await tools_runner(srv, thread_id="strict-fallback", msg=[HumanMessage(id="m1", content="hi")])
        _, row2 = await tools_runner(srv, thread_id="strict-fallback", msg=[HumanMessage(id="m2", content="again")])

    assert (row1["exit"], row1["llm_calls"]) == ("reply_done", 3)
    assert (row2["exit"], row2["llm_calls"]) == ("reply_done", 1)
    assert len(reqs) == 4
    assert {t["name"]: t for t in reqs[0]["tools"]}["find_tools"]["strict"] is True
    for later in reqs[1:]:
        assert all("strict" not in t for t in later["tools"])
    assert json.dumps(reqs[1]["tools"], sort_keys=True) == json.dumps(reqs[2]["tools"], sort_keys=True)
    assert json.dumps(reqs[2]["tools"], sort_keys=True) == json.dumps(reqs[3]["tools"], sort_keys=True)
    assert any("strict" in r.getMessage().lower() for r in caplog.records)


@pytest.mark.parametrize("second_turn", [False, True], ids=["retries-at-most-once", "no-retry-after-first-call"])
async def test_strict_400_bounds_fallback_to_first_call_only(
    tools_runner, anthropic_scripted_server: tuple[TestServer, list[dict[str, Any]], dict[str, Callable]],
    second_turn: bool,
) -> None:
    srv, reqs, responder = anthropic_scripted_server
    ok_reply = _a_text_reply("ok")
    if second_turn:
        responder["fn"] = lambda idx, _b: _sse_reply(ok_reply) if idx == 0 else _strict_complex_400()
        await tools_runner(srv, thread_id="strict-t2", msg=[HumanMessage(id="m1", content="hi")])
        _, row = await tools_runner(srv, thread_id="strict-t2", msg=[HumanMessage(id="m2", content="fail")])
        assert len(reqs) == 2
    else:
        responder["fn"] = lambda _idx, _b: _strict_complex_400()
        _, row = await tools_runner(srv, thread_id="strict-once", msg=[HumanMessage(id="m1", content="fail")])
        assert len(reqs) == 2
        assert {t["name"]: t for t in reqs[0]["tools"]}["find_tools"]["strict"] is True
        assert all("strict" not in t for t in reqs[1]["tools"])
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_BAD_REQUEST")


async def test_ordinary_400_on_first_call_does_not_retry_without_strict(
    tools_runner, anthropic_scripted_server: tuple[TestServer, list[dict[str, Any]], dict[str, Callable]],
) -> None:
    srv, reqs, responder = anthropic_scripted_server
    responder["fn"] = lambda _idx, _b: web.json_response(
        {"type": "error", "error": {"type": "invalid_request_error", "message": "Invalid input"}}, status=400,
    )
    _, row = await tools_runner(srv, thread_id="plain-400", msg=[HumanMessage(id="m1", content="hi")])
    assert len(reqs) == 1
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_BAD_REQUEST")


async def test_native_defer_loading_and_tool_reference_roundtrip_keeps_tools_byte_identical(
    tools_runner, anthropic_scripted_server: tuple[TestServer, list[dict[str, Any]], dict[str, Callable]],
) -> None:
    srv, reqs, responder = anthropic_scripted_server
    fetch_call = _a_start() + _a_tool_use("tu_fetch", "uniprot_fetch", {"query": "P04637"}) + _a_end("tool_use")
    done_reply = _a_text_reply("done")
    responder["fn"] = lambda idx, _b: _sse_reply(fetch_call if idx == 0 else done_reply)

    seed = [
        HumanMessage(id="m0", content="find uniprot_fetch"),
        AIMessage(content="", tool_calls=[{"name": "find_tools", "args": {"query": "uniprot_fetch"}, "id": "tu_find"}]),
        ToolMessage(content=[{"type": "tool_reference", "tool_name": "uniprot_fetch"}], tool_call_id="tu_find"),
        HumanMessage(id="m1", content="fetch P04637"),
    ]
    _, row = await tools_runner(srv, thread_id="native-defer", msg=seed)
    assert row["exit"] == "reply_done"
    assert len(reqs) == 2
    by_name = {t["name"]: t for t in reqs[0]["tools"]}
    assert by_name["find_tools"]["strict"] is True
    assert by_name["edit_workflow"]["input_examples"] == TOOL_INPUT_EXAMPLES["edit_workflow"]
    assert by_name["uniprot_fetch"]["defer_loading"] is True
    assert json.dumps(reqs[0]["tools"], sort_keys=True) == json.dumps(reqs[1]["tools"], sort_keys=True)
    tool_ref_blocks = [
        blk for m in reqs[0]["messages"] if isinstance(m.get("content"), list) for blk in m["content"]
        if blk.get("type") == "tool_result" and blk.get("tool_use_id") == "tu_find"
    ]
    assert tool_ref_blocks[0]["content"] == [{"type": "tool_reference", "tool_name": "uniprot_fetch"}]


@pytest.mark.parametrize(
    ("strict_tools", "include_strict_tool"),
    [(False, True), (True, False)],
    ids=["strict-capability-disabled", "no-strict-tool-bound"],
)
async def test_strict_400_does_not_retry_when_strict_not_active(
    tools_runner, anthropic_scripted_server: tuple[TestServer, list[dict[str, Any]], dict[str, Callable]],
    strict_tools: bool, include_strict_tool: bool,
) -> None:
    srv, reqs, responder = anthropic_scripted_server
    responder["fn"] = lambda _idx, _b: _strict_complex_400()
    tools = None if include_strict_tool else [t for t in _sample_tools() if t.name != "find_tools"]
    _, row = await tools_runner(
        srv, thread_id=f"no-strict-{strict_tools}-{include_strict_tool}",
        msg=[HumanMessage(id="m1", content="fail")], strict_tools=strict_tools, tools=tools,
    )
    assert len(reqs) == 1
    assert all("strict" not in t for t in reqs[0]["tools"])
    assert (row["exit"], row["exit_code"]) == ("error", "LLM_BAD_REQUEST")
