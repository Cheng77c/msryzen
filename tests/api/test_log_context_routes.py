"""Custom routes about one thread log with its thread_id, as the worker's lines do (L6 §5)."""
from __future__ import annotations

import importlib
import logging

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from topdown_agent.agent import goal as goal_mode
from topdown_agent.api import artifacts
from topdown_agent.api.app import app


@pytest.fixture()
def lg():
    root_level = logging.getLogger().level
    module = importlib.import_module("langgraph_api.logging")
    logging.getLogger().setLevel(root_level)
    token = module.worker_config.set(None)
    yield module
    module.worker_config.reset(token)


def test_a_thread_id_in_the_path_is_on_the_routes_log_context(lg, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict | None] = []

    def _load(thread_id: str) -> dict | None:
        seen.append(lg.worker_config.get())
        return None

    monkeypatch.setattr(goal_mode, "load_latest", _load)
    assert TestClient(app).get("/threads/t-path/goal").status_code == 200
    assert (seen[0] or {}).get("thread_id") == "t-path"


def test_a_thread_id_in_the_query_is_on_the_routes_log_context(lg, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict | None] = []

    class _Store:
        async def list_for_thread(self, thread_id: str, limit: int):
            seen.append(lg.worker_config.get())
            return [], 0

    monkeypatch.setattr(artifacts, "get_artifact_store", lambda: _Store())
    assert TestClient(app).get("/thread-outputs", params={"thread_id": "t-query"}).status_code == 200
    assert (seen[0] or {}).get("thread_id") == "t-query"


def test_a_route_without_a_thread_binds_none(lg, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict | None] = []

    async def _probe() -> JSONResponse:
        seen.append(lg.worker_config.get())
        return JSONResponse({})

    app.add_api_route("/__log-context-probe", _probe)
    try:
        assert TestClient(app).get("/__log-context-probe").status_code == 200
    finally:
        app.router.routes.pop()
    assert "thread_id" not in (seen[0] or {})


@pytest.mark.asyncio
async def test_the_binding_ends_with_the_route_not_with_the_connection(lg) -> None:
    """uvicorn starts the next pipelined request on a connection from the previous request's
    context; a thread_id bound by the first must not carry over to the second."""
    import asyncio
    import socket

    import uvicorn

    seen: dict[str, dict | None] = {}

    async def _first(thread_id: str) -> JSONResponse:
        seen["first"] = lg.worker_config.get()
        return JSONResponse({})

    async def _second() -> JSONResponse:
        seen["second"] = lg.worker_config.get()
        return JSONResponse({})

    app.add_api_route("/threads/{thread_id}/__log-context-first", _first)
    app.add_api_route("/__log-context-second", _second)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        while not server.started:
            await asyncio.sleep(0.01)
        reader, writer = await asyncio.open_connection(*sock.getsockname())
        writer.write(b"GET /threads/t-first/__log-context-first HTTP/1.1\r\nHost: x\r\n\r\n"
                     b"GET /__log-context-second HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        await writer.drain()
        await asyncio.wait_for(reader.read(), timeout=10)
        writer.close()
    finally:
        server.should_exit = True
        await serving
        del app.router.routes[-2:]
    assert (seen["first"] or {}).get("thread_id") == "t-first"
    assert "thread_id" not in (seen["second"] or {})
