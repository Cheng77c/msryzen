"""L10 §5.6 fake-service cases on the objects get_model() returns (no real model, no real key).

Two in-process aiohttp servers speak Anthropic and OpenAI SSE; the first path segment picks the
behavior. Timeouts are scaled to connect=0.5, idle=1, total=4. ``logical_call`` stands in for the
graph contract (L10 §5.1): one ``asyncio.timeout(total)`` around at most two attempts, a second
attempt only when the failure's retry owner is the graph.
"""
from __future__ import annotations

import asyncio
import json
import socket
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx
import openai
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from langchain_core.messages import AIMessageChunk, HumanMessage
from langchain_openai import StreamChunkTimeoutError
from langchain_openai.chat_models.base import OpenAIAPIError, OpenAIRateLimitError, OpenAITimeoutError

from tests.models.conftest import ANTHROPIC_RECORD, OPENAI_RECORD, record_dict, scaled
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord
from topdown_agent.models.errors import ModelCallError, classify

CONNECT, IDLE, TOTAL = 0.5, 1.0, 4.0
CONNECT_CASE_TOTAL = 20.0
HITS = web.AppKey("hits", Counter)
MODEL_ERRORS = (httpx.HTTPError, anthropic.APIError, openai.APIError, ValueError, TimeoutError)


# ---- fake servers ----

def sse(name: str, data: dict[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


def a_start() -> bytes:
    return sse("message_start", {"type": "message_start", "message": {
        "id": "msg_x", "type": "message", "role": "assistant", "model": "fake", "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 1}}})


def a_block(index: int, block: dict[str, Any], *deltas: dict[str, Any]) -> bytes:
    out = sse("content_block_start", {"type": "content_block_start", "index": index, "content_block": block})
    for delta in deltas:
        out += sse("content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta})
    return out + sse("content_block_stop", {"type": "content_block_stop", "index": index})


def a_text(index: int, text: str) -> bytes:
    return a_block(index, {"type": "text", "text": ""}, {"type": "text_delta", "text": text})


def a_end(reason: str) -> bytes:
    return (sse("message_delta", {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None},
                                  "usage": {"output_tokens": 5}})
            + sse("message_stop", {"type": "message_stop"}))


def oa_chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    data = {"id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "fake",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(data)}\n\n".encode()


OA_DONE = b"data: [DONE]\n\n"
THINKING_ONLY = a_block(0, {"type": "thinking", "thinking": "", "signature": ""},
                        {"type": "thinking_delta", "thinking": "hmm"}, {"type": "signature_delta", "signature": "s"})


async def until_closed(request: web.Request, seconds: float, every: float = 0.05,
                       beat: bytes | None = None, response: web.StreamResponse | None = None) -> None:
    """Hold the stream open (optionally writing ``beat`` each ``every`` s) until the client goes away."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and request.transport is not None and not request.transport.is_closing():
        if beat is not None and response is not None:
            await response.write(beat)
        await asyncio.sleep(every)


async def open_stream(request: web.Request) -> web.StreamResponse:
    response = web.StreamResponse(headers={"content-type": "text/event-stream"})
    await response.prepare(request)
    return response


async def anthropic_handler(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    request.app[HITS]["requests"] += 1
    if mode == "503":
        return web.json_response({"type": "error", "error": {"type": "api_error", "message": "x"}}, status=503)
    if mode == "429":
        return web.json_response({"type": "error", "error": {"type": "rate_limit_error", "message": "x"}},
                                 status=429, headers={"retry-after": "1"})
    response = await open_stream(request)
    if mode == "hang":
        await response.write(a_start())
        await until_closed(request, 30)
    elif mode == "ping":
        await response.write(a_start())
        await until_closed(request, 30, every=0.3, beat=sse("ping", {"type": "ping"}), response=response)
    elif mode == "slow":
        await response.write(a_start() + sse("content_block_start", {
            "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}))
        delta = sse("content_block_delta", {"type": "content_block_delta", "index": 0,
                                            "delta": {"type": "text_delta", "text": "tok "}})
        await until_closed(request, 10, every=0.5, beat=delta, response=response)
    elif mode == "cut":
        await response.write(a_start() + a_text(0, "a") + a_text(1, "b") + a_text(2, "c"))
        request.transport.close()
    else:
        await response.write(a_start() + ANTHROPIC_ENDINGS[mode])
    return response


ANTHROPIC_ENDINGS = {
    "ok": a_text(0, "hello") + a_end("end_turn"),
    "empty": a_text(0, "") + a_end("end_turn"),
    "maxtok": THINKING_ONLY + a_end("max_tokens"),
    "refusal": a_end("refusal"),
}


async def openai_handler(request: web.Request) -> web.StreamResponse:
    mode = request.match_info["mode"]
    request.app[HITS]["requests"] += 1
    if mode == "503":
        return web.json_response({"error": {"message": "x", "type": "server_error"}}, status=503)
    if mode == "429":
        return web.json_response({"error": {"message": "x", "type": "rate_limit"}}, status=429,
                                 headers={"retry-after": "1"})
    if mode == "envelope":
        return web.json_response({"error": {"message": "upstream failed", "code": 500}})
    response = await open_stream(request)
    first = oa_chunk({"role": "assistant", "content": ""})
    if mode == "hang":
        await response.write(first)
        await until_closed(request, 30)
    elif mode == "comments":
        await response.write(first)
        await until_closed(request, 30, every=0.3, beat=b": keepalive\n\n", response=response)
    elif mode == "slow":
        await response.write(first)
        await until_closed(request, 10, every=0.5, beat=oa_chunk({"content": "tok "}), response=response)
    elif mode == "cut":
        await response.write(oa_chunk({"role": "assistant", "content": "a"}) + oa_chunk({"content": "b"})
                             + oa_chunk({"content": "c"}))
        request.transport.close()
    else:
        await response.write(first + OPENAI_ENDINGS[mode] + OA_DONE)
    return response


OPENAI_ENDINGS = {
    "ok": oa_chunk({"content": "hello"}) + oa_chunk({}, "stop"),
    "empty": oa_chunk({}, "stop"),
    "length": oa_chunk({}, "length"),
}


@pytest.fixture
async def server() -> AsyncIterator[TestServer]:
    app = web.Application()
    app[HITS] = Counter()
    app.router.add_post("/oa/{mode}/v1/chat/completions", openai_handler)
    app.router.add_post("/{mode}/v1/messages", anthropic_handler)
    test_server = TestServer(app, host="127.0.0.1")
    await test_server.start_server()
    yield test_server
    await test_server.close()


@pytest.fixture
def stalled_port() -> Iterator[int]:
    """A local port whose accept queue is full, so new TCP handshakes never complete (connect timeout)."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(0)
    port = listener.getsockname()[1]
    filler = socket.create_connection(("127.0.0.1", port))
    yield port
    filler.close()
    listener.close()


# ---- the graph-side contract, emulated ----

@dataclass
class Outcome:
    kind: str
    exceptions: list[type[BaseException]] = field(default_factory=list)
    retry_after_s: float | None = None
    elapsed_s: float = 0.0


def reply_error(message: AIMessageChunk) -> ModelCallError | None:
    """Empty-reply judgement by stop reason (L10 §8.4); the graph owns this in production."""
    if message.text or message.tool_calls:
        return None
    reason = message.response_metadata.get("stop_reason") or message.response_metadata.get("finish_reason")
    if reason == "refusal":
        return ModelCallError("refusal")
    if reason in ("max_tokens", "length"):
        return ModelCallError("max_tokens_exhausted")
    return ModelCallError("empty_response")


async def attempt(outcome: Outcome) -> ModelCallError | None:
    started = False
    try:
        reply: AIMessageChunk | None = None
        async for chunk in factory.get_model("main").astream([HumanMessage("hi")]):
            started = True
            reply = chunk if reply is None else reply + chunk
    except MODEL_ERRORS as exc:
        outcome.exceptions.append(type(exc))
        return classify(exc, stream_started=started)
    assert reply is not None
    return reply_error(reply)


async def attempts(outcome: Outcome) -> ModelCallError | None:
    error = await attempt(outcome)
    if error is not None and error.retry_owner == "graph":
        error = await attempt(outcome)
    return error


async def logical_call() -> Outcome:
    factory.get_model("main")  # build the cached instance outside the timed window
    outcome, began = Outcome("ok"), time.monotonic()
    try:
        async with asyncio.timeout(factory.model_record("main").timeout.total):
            error = await attempts(outcome)
    except TimeoutError:
        error = ModelCallError("total_timeout")
    if error is not None:
        outcome.kind, outcome.retry_after_s = error.kind, error.retry_after_s
    outcome.elapsed_s = time.monotonic() - began
    return outcome


def scaled_record(protocol: str, base_url: str, *, idle: float = IDLE, total: float = TOTAL) -> ModelRecord:
    raw = ANTHROPIC_RECORD if protocol == "anthropic" else OPENAI_RECORD
    record = ModelRecord.model_validate(record_dict(raw))
    return scaled(record, connect=CONNECT, idle=idle, total=total).model_copy(update={"base_url": base_url})


def fake_url(protocol: str, server: TestServer, mode: str, stalled_port: int = 0) -> str:
    port = stalled_port if mode == "stalled" else server.port
    host = f"127.0.0.1:{port}"
    path = f"/{mode}" if protocol == "anthropic" else f"/oa/{mode}/v1"
    return f"http://{host}{path}"


# (id, protocol, mode, kind, server requests, exception types per attempt)
CASES: list[tuple[str, str, str, str, int | None, list[type[BaseException]]]] = [
    ("1-anthropic", "anthropic", "stalled", "connection", None, [anthropic.APITimeoutError]),
    ("1-openai", "openai", "stalled", "connection", None, [OpenAITimeoutError]),
    ("2-anthropic", "anthropic", "hang", "read_timeout", 2, [httpx.ReadTimeout, httpx.ReadTimeout]),
    ("2-openai", "openai", "hang", "read_timeout", 2, [StreamChunkTimeoutError, StreamChunkTimeoutError]),
    ("2p-anthropic-ping", "anthropic", "ping", "total_timeout", 1, []),
    ("2pp-openai-comments", "openai", "comments", "read_timeout", 2, [StreamChunkTimeoutError] * 2),
    ("3-anthropic", "anthropic", "slow", "total_timeout", 1, []),
    ("3-openai", "openai", "slow", "total_timeout", 1, []),
    ("4-anthropic", "anthropic", "503", "upstream", 3, [anthropic.InternalServerError]),
    ("4-openai", "openai", "503", "upstream", 3, [OpenAIAPIError]),
    ("5-anthropic", "anthropic", "cut", "stream_interrupted", 2, [httpx.RemoteProtocolError] * 2),
    ("5-openai", "openai", "cut", "stream_interrupted", 2, [httpx.RemoteProtocolError] * 2),
    ("6-anthropic", "anthropic", "429", "rate_limit", 3, [anthropic.RateLimitError]),
    ("6-openai", "openai", "429", "rate_limit", 3, [OpenAIRateLimitError]),
    ("7-anthropic", "anthropic", "empty", "empty_response", 2, []),
    ("7-openai", "openai", "empty", "empty_response", 2, []),
    ("8-anthropic", "anthropic", "maxtok", "max_tokens_exhausted", 1, []),
    ("8-openai", "openai", "length", "max_tokens_exhausted", 1, []),
    ("9-anthropic", "anthropic", "refusal", "refusal", 1, []),
    ("10-openai", "openai", "envelope", "error_envelope", 2, [ValueError, ValueError]),
    ("0-anthropic-ok", "anthropic", "ok", "ok", 1, []),
    ("0-openai-ok", "openai", "ok", "ok", 1, []),
]

# Lower and upper wall-clock bounds (s) where the case is about timing.
ELAPSED = {
    "stalled": (3 * CONNECT, 3 * CONNECT + 4.0),
    "hang": (2 * IDLE, 2 * IDLE + 1.5),
    "comments": (2 * IDLE, 2 * IDLE + 1.5),
    "ping": (TOTAL, TOTAL + 1.0),
    "slow": (TOTAL, TOTAL + 1.0),
}


@pytest.mark.parametrize(("protocol", "mode", "kind", "requests", "exceptions"), [c[1:] for c in CASES],
                         ids=[c[0] for c in CASES])
async def test_fake_service_case(activate_records: Callable[[dict[str, ModelRecord]], None], server: TestServer,
                                 stalled_port: int, protocol: str, mode: str, kind: str, requests: int | None,
                                 exceptions: list[type[BaseException]]) -> None:
    # Case 1 is about connect retries only; a wide total keeps it from racing the SDK's backoff.
    total = CONNECT_CASE_TOTAL if mode == "stalled" else TOTAL
    url = fake_url(protocol, server, mode, stalled_port)
    activate_records({"main": scaled_record(protocol, url, total=total)})
    outcome = await logical_call()
    assert outcome.kind == kind
    assert outcome.exceptions == exceptions
    if requests is not None:
        assert server.app[HITS]["requests"] == requests
    if kind == "rate_limit":
        assert outcome.retry_after_s == 1.0
    low, high = ELAPSED.get(mode, (0.0, TOTAL))
    assert low <= outcome.elapsed_s <= high, outcome.elapsed_s


async def test_large_idle_turns_read_timeout_into_total_timeout(
        activate_records: Callable[[dict[str, ModelRecord]], None], server: TestServer) -> None:
    """Mutation for case 2: if the factory did not pass ``idle`` through, the stall is not caught at idle."""
    activate_records({"main": scaled_record("anthropic", fake_url("anthropic", server, "hang"), idle=100.0)})
    outcome = await logical_call()
    assert (outcome.kind, server.app[HITS]["requests"]) == ("total_timeout", 1)


async def test_envelope_through_ainvoke_is_classified(
        activate_records: Callable[[dict[str, ModelRecord]], None], server: TestServer) -> None:
    activate_records({"main": scaled_record("openai", fake_url("openai", server, "envelope"))})
    with pytest.raises(ValueError) as info:
        await factory.get_model("main").ainvoke([HumanMessage("hi")])
    assert classify(info.value, stream_started=False).kind == "error_envelope"
