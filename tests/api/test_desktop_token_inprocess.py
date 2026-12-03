"""In-process langgraph clients must pass the desktop gate (wake and stop run through it).

The in-process transport's base URL is ``http://api``; the gate accepts only a
literal loopback Host, so these clients must send both the token and that Host.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from topdown_agent.agent import run_wake
from topdown_agent.api.desktop_token import TOKEN_ENV, DesktopTokenMiddleware, internal_client_headers

GOOD = "token-of-this-launch-5f1c"


def _app() -> DesktopTokenMiddleware:
    async def runs(_request: object) -> JSONResponse:
        return JSONResponse([])

    return DesktopTokenMiddleware(Starlette(routes=[Route("/threads/t-1/runs", runs)]))


def _status(headers: dict[str, str] | None) -> int:
    async def call() -> int:
        transport = httpx.ASGITransport(app=_app())
        async with httpx.AsyncClient(transport=transport, base_url="http://api", headers=headers) as client:
            return (await client.get("/threads/t-1/runs")).status_code

    return asyncio.run(call())


@pytest.mark.parametrize(
    "headers_for",
    [run_wake._client_headers, internal_client_headers],
    ids=["run_wake", "api_internal"],
)
def test_in_process_client_headers_pass_the_desktop_gate(
    monkeypatch: pytest.MonkeyPatch, headers_for: Callable[[], dict[str, str] | None]
) -> None:
    monkeypatch.setenv(TOKEN_ENV, GOOD)
    assert _status(headers_for()) == 200


def test_token_without_loopback_host_is_refused_on_the_in_process_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(TOKEN_ENV, GOOD)
    assert _status({"x-topdown-token": GOOD}) == 403


@pytest.mark.parametrize("headers_for", [run_wake._client_headers, internal_client_headers])
def test_no_headers_when_the_gate_is_off(
    monkeypatch: pytest.MonkeyPatch, headers_for: Callable[[], dict[str, str] | None]
) -> None:
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    assert headers_for() is None
