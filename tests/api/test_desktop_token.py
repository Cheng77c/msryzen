"""Desktop local token middleware, in process (docs/design/desktop-client.md §4.1).

The live-server half — langgraph's built-in routes, their websocket, and the
old-launch token — is in test_desktop_token_server.py. This file pins the
middleware's own contract on our FastAPI app and on a bare websocket app.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3

import pytest
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute
from starlette.testclient import TestClient, WebSocketDenialResponse

from topdown_agent.api.desktop_token import DesktopTokenMiddleware, is_loopback_host

GOOD = "token-of-this-launch-5f1c"
BAD = {"none": None, "wrong": "wrong-token", "old": "token-of-last-launch-9a2e", "prefix": GOOD[:-1]}
VALID_HOST = "127.0.0.1:2024"
ALLOWED_HOSTS = ("127.0.0.1", "127.0.0.1:80", "127.0.0.1:2024", "127.0.0.1:51004", "127.0.0.1:65535")
REJECTED_HOSTS = (
    "",
    "   ",
    "localhost",
    "localhost:2024",
    "evil.test",
    "evil.test:2024",
    "127.0.0.1.evil.test:2024",
    "[::1]",
    "[::1]:2024",
    "::1",
    "127.0.0.1:",
    "127.0.0.1:0",
    "127.0.0.1:65536",
    "127.0.0.1:abc",
    "127.0.0.1:1:2",
    "127.0.0.1:2024 ",
)


def _hdr(token: str | None, host: str | None = VALID_HOST) -> dict[str, str]:
    headers: dict[str, str] = {}
    if host is not None:
        headers["Host"] = host
    if token is not None:
        headers["X-Topdown-Token"] = token
    return headers


def _panel_rows(db_path: str) -> list[tuple]:
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT thread_id, panel_type FROM threads").fetchall()


def _select_workspace(api_client, thread_id: str, token: str | None) -> None:
    """Rows are created when a workspace is selected; a panel PATCH needs one."""
    import os

    path = os.environ["STUDIO_WORKSPACE"]
    os.makedirs(path, exist_ok=True)
    r = api_client.put(f"/threads/{thread_id}/workspace", json={"path": path}, headers=_hdr(token))
    assert r.status_code == 200, r.text


@pytest.fixture
def db_path(api_client) -> str:
    """The state db the api_client fixture's stores write to (under tmp_path)."""
    from topdown_agent.api.deps import studio_db_path
    return studio_db_path()


# ── unset: no check at all ─────────────────────────────────────────────────


def test_unset_token_means_no_check(api_client, monkeypatch, db_path):
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    _select_workspace(api_client, "t-unset", None)
    r = api_client.patch("/threads/t-unset", content='{"panel_type": "bottom-up"}',
                         headers={"Content-Type": "text/plain", "Host": "evil.test:2024"})
    assert r.status_code == 200
    assert ("t-unset", "bottom-up") in _panel_rows(db_path)


def test_empty_token_means_no_check(api_client, monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "")
    assert api_client.get("/threads/t-empty", headers={"Host": "localhost:2024"}).status_code == 200


# ── set: refuse without the exact header, and store nothing ────────────────


@pytest.mark.parametrize("cred", sorted(BAD))
@pytest.mark.parametrize("content_type", ["text/plain", "application/json"])
def test_bad_token_is_refused_with_no_side_effect(api_client, monkeypatch, db_path, cred, content_type):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    # A row exists, so the "no row" check below is meaningful.
    _select_workspace(api_client, "t-seed", GOOD)
    api_client.patch("/threads/t-seed", json={"panel_type": "top-down"}, headers=_hdr(GOOD))
    before = _panel_rows(db_path)

    r = api_client.patch("/threads/t-attack", content='{"panel_type": "bottom-up"}',
                         headers={"Content-Type": content_type, **_hdr(BAD[cred])})

    assert r.status_code == 401
    assert GOOD not in r.text
    assert _panel_rows(db_path) == before


def test_good_token_passes(api_client, monkeypatch, db_path):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    _select_workspace(api_client, "t-ok", GOOD)
    r = api_client.patch("/threads/t-ok", json={"panel_type": "bottom-up"}, headers=_hdr(GOOD))
    assert r.status_code == 200
    assert ("t-ok", "bottom-up") in _panel_rows(db_path)


def test_token_in_query_string_is_not_accepted(api_client, monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    r = api_client.get(
        f"/threads/t1?token={GOOD}&X-Topdown-Token={GOOD}&x-topdown-token={GOOD}",
        headers={"Host": VALID_HOST},
    )
    assert r.status_code == 401


def test_cookie_is_not_accepted_backend_stays_header_only(api_client, monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    r = api_client.get(
        "/threads/t1",
        headers={"Host": VALID_HOST, "Cookie": f"msryzen_sid_abc={GOOD}"},
    )
    assert r.status_code == 401


def test_preflight_and_probes_pass_without_token(api_client, monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    pre = api_client.options("/threads/t1", headers={
        "Host": VALID_HOST,
        "Origin": "http://127.0.0.1:3000",
        "Access-Control-Request-Method": "PATCH",
        "Access-Control-Request-Headers": "x-topdown-token,content-type",
    })
    assert pre.status_code == 200
    # Our app serves neither probe (langgraph does); what matters is that the
    # gate lets them reach routing instead of answering 401 or 403.
    for host in ALLOWED_HOSTS:
        assert api_client.get("/ok", headers={"Host": host}).status_code not in (401, 403)
        assert api_client.get("/health", headers={"Host": host}).status_code not in (401, 403)
    # Only GET is exempt on the probe paths.
    assert api_client.post("/ok", headers={"Host": VALID_HOST}).status_code == 401


@pytest.mark.parametrize("host", ALLOWED_HOSTS)
def test_loopback_host_is_allowed(host: str) -> None:
    assert is_loopback_host(host) is True


@pytest.mark.parametrize("host", REJECTED_HOSTS)
def test_non_loopback_host_is_rejected_with_403(api_client, monkeypatch, host: str) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    assert is_loopback_host(host) is False
    # Rejected even with a valid token, on probes, and on OPTIONS preflights.
    assert api_client.get("/threads/t1", headers=_hdr(GOOD, host=host)).status_code == 403
    assert api_client.get("/ok", headers={"Host": host}).status_code == 403
    assert api_client.get("/health", headers={"Host": host}).status_code == 403
    assert api_client.options("/threads/t1", headers={"Host": host}).status_code == 403


def test_missing_or_duplicate_host_header_is_rejected_with_403(monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)

    async def run_with_headers(raw_headers: list[tuple[bytes, bytes]]) -> int:
        sent: list[dict] = []

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(msg):
            sent.append(msg)

        scope = {"type": "http", "method": "GET", "path": "/ok", "headers": raw_headers}
        await DesktopTokenMiddleware(inner)(scope, receive, send)
        return sent[0]["status"]

    assert asyncio.run(run_with_headers([])) == 403
    assert asyncio.run(run_with_headers([(b"host", b"127.0.0.1:2024"), (b"host", b"evil.test")])) == 403
    assert asyncio.run(run_with_headers([(b"host", b"127.0.0.1:51004")])) == 200


def test_rejection_log_does_not_contain_the_token(api_client, monkeypatch, caplog):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    with caplog.at_level(logging.DEBUG):
        api_client.get("/threads/t1", headers=_hdr(GOOD + "x"))
    assert "desktop token: rejected" in caplog.text
    assert GOOD not in caplog.text


# ── websocket scope ────────────────────────────────────────────────────────


async def _echo(ws):
    await ws.accept()
    await ws.send_text("hello")
    await ws.close()


_ws_app = Starlette(routes=[WebSocketRoute("/ws", _echo)])
_ws_app.add_middleware(DesktopTokenMiddleware)


@pytest.mark.parametrize("cred", sorted(BAD))
def test_websocket_without_good_token_is_refused_before_accept(monkeypatch, cred):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(_ws_app, base_url=f"http://{VALID_HOST}")
    with pytest.raises(WebSocketDenialResponse) as denied:
        with client.websocket_connect("/ws", headers=_hdr(BAD[cred])):
            pass
    assert denied.value.status_code == 401


def test_websocket_with_bad_host_is_refused_with_403(monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(_ws_app, base_url="http://evil.test:2024")
    with (
        pytest.raises(WebSocketDenialResponse) as denied,
        client.websocket_connect("/ws", headers={"X-Topdown-Token": GOOD}),
    ):
        pass
    assert denied.value.status_code == 403


def test_websocket_with_good_token_connects(monkeypatch):
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    with TestClient(_ws_app, base_url=f"http://{VALID_HOST}").websocket_connect("/ws", headers=_hdr(GOOD)) as ws:
        assert ws.receive_text() == "hello"


def test_websocket_close_fallback_without_http_response_extension(monkeypatch):
    """Servers without the websocket.http.response extension get a 1008 close."""
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    sent: list[dict] = []
    inner_called = False

    async def inner(scope, receive, send):
        nonlocal inner_called
        inner_called = True

    async def receive():
        return {"type": "websocket.connect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "websocket",
        "path": "/ws",
        "headers": [(b"host", VALID_HOST.encode())],
        "extensions": {},
    }
    asyncio.run(DesktopTokenMiddleware(inner)(scope, receive, send))
    assert not inner_called
    assert sent == [{"type": "websocket.close", "code": 1008}]
