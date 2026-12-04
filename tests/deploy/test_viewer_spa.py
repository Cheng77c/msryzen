"""Tests for the desktop token and Host gate in deploy/viewer/viewer_spa.py."""
from __future__ import annotations

import asyncio
import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient, WebSocketDenialResponse

VIEWER_SPA_PATH = Path(__file__).resolve().parents[2] / "deploy" / "viewer" / "viewer_spa.py"
GOOD = "viewer-token-this-launch-8a1d"
VALID_HOST = "127.0.0.1:51005"
ALLOWED_HOSTS = ("127.0.0.1", "127.0.0.1:80", "127.0.0.1:7000", "127.0.0.1:51005", "127.0.0.1:65535")
REJECTED_HOSTS = (
    "",
    "   ",
    "localhost",
    "localhost:7000",
    "evil.test",
    "evil.test:7000",
    "127.0.0.1.evil.test:7000",
    "[::1]",
    "[::1]:7000",
    "::1",
    "127.0.0.1:",
    "127.0.0.1:0",
    "127.0.0.1:65536",
    "127.0.0.1:abc",
    "127.0.0.1:1:2",
)
BAD_TOKENS = {"none": None, "wrong": "wrong-token", "old": "viewer-token-old-launch", "prefix": GOOD[:-1]}


def _load_viewer_spa(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """Import deploy/viewer/viewer_spa.py against an in-memory stub of the external viewer app."""
    dist = tmp_path / "front" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>viewer-spa</body></html>", encoding="utf-8")

    async def health(_req):
        return JSONResponse({"status": "ok"})

    async def datasets(_req):
        return JSONResponse([{"slug": "demo-1"}])

    async def ws_echo(ws):
        await ws.accept()
        await ws.send_text("ok")
        await ws.close()

    inner_app = Starlette(
        routes=[
            Route("/health", health, methods=["GET", "POST"]),
            Route("/api/v1/datasets", datasets, methods=["GET"]),
            WebSocketRoute("/ws", ws_echo),
        ]
    )

    # Stub external proteo-viewer modules because viewer_spa.py imports them at module load time.
    app_pkg = ModuleType("app")
    app_core = ModuleType("app.core")
    app_core_config = ModuleType("app.core.config")
    app_core_config.BACKEND_ROOT = tmp_path / "back"
    app_main = ModuleType("app.main")
    app_main.app = inner_app
    for name, mod in (
        ("app", app_pkg),
        ("app.core", app_core),
        ("app.core.config", app_core_config),
        ("app.main", app_main),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("VIEWER_TD_FRONTEND_DIST", str(dist))

    spec = importlib.util.spec_from_file_location("viewer_spa_under_test", VIEWER_SPA_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def viewer_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    return _load_viewer_spa(monkeypatch, tmp_path)


def test_unset_or_empty_token_passes_without_host_or_auth_check(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(viewer_module.app)
    monkeypatch.delenv("STUDIO_DESKTOP_TOKEN", raising=False)
    assert client.get("/api/v1/datasets", headers={"Host": "evil.test:7000"}).status_code == 200
    assert client.get("/datasets/demo-1", headers={"Host": "localhost:7000"}).status_code == 200

    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "")
    assert client.get("/api/v1/datasets", headers={"Host": "evil.test:7000"}).status_code == 200


@pytest.mark.parametrize("host", ALLOWED_HOSTS)
def test_allowed_loopback_hosts_pass_health_and_authed_routes(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(viewer_module.app)
    assert viewer_module.is_loopback_host(host) is True
    assert client.get("/health", headers={"Host": host}).status_code == 200
    assert client.get("/api/v1/datasets", headers={"Host": host, "X-Topdown-Token": GOOD}).status_code == 200
    assert client.get("/datasets/demo-1", headers={"Host": host, "X-Topdown-Token": GOOD}).status_code == 200


@pytest.mark.parametrize("host", REJECTED_HOSTS)
def test_non_loopback_host_is_rejected_with_403_including_health(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(viewer_module.app)
    assert viewer_module.is_loopback_host(host) is False
    assert client.get("/health", headers={"Host": host}).status_code == 403
    assert client.get("/health", headers={"Host": host, "X-Topdown-Token": GOOD}).status_code == 403
    assert client.get("/api/v1/datasets", headers={"Host": host, "X-Topdown-Token": GOOD}).status_code == 403


def test_missing_or_duplicate_host_header_returns_403(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)

    async def call_gate(raw_headers: list[tuple[bytes, bytes]]) -> int:
        sent: list[dict] = []

        async def inner(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b""})

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(msg):
            sent.append(msg)

        scope = {"type": "http", "method": "GET", "path": "/health", "headers": raw_headers}
        await viewer_module.ViewerTokenMiddleware(inner)(scope, receive, send)
        return sent[0]["status"]

    assert asyncio.run(call_gate([])) == 403
    assert asyncio.run(call_gate([(b"host", b"127.0.0.1:7000"), (b"host", b"evil.test")])) == 403
    assert asyncio.run(call_gate([(b"host", b"127.0.0.1:7000")])) == 200


@pytest.mark.parametrize("cred", sorted(BAD_TOKENS))
def test_bad_or_missing_token_returns_401(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch, cred: str
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(viewer_module.app)
    headers = {"Host": VALID_HOST}
    if BAD_TOKENS[cred] is not None:
        headers["X-Topdown-Token"] = BAD_TOKENS[cred]
    res = client.get("/api/v1/datasets", headers=headers)
    assert res.status_code == 401
    assert GOOD not in res.text


def test_cookie_and_query_string_tokens_are_rejected_and_post_health_requires_token(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(viewer_module.app)
    assert client.get(
        "/api/v1/datasets",
        headers={"Host": VALID_HOST, "Cookie": f"msryzen_sid_1234={GOOD}"},
    ).status_code == 401
    assert client.get(
        f"/api/v1/datasets?token={GOOD}&X-Topdown-Token={GOOD}",
        headers={"Host": VALID_HOST},
    ).status_code == 401
    assert client.post("/health", headers={"Host": VALID_HOST}).status_code == 401


def test_rejection_log_never_contains_token(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    client = TestClient(viewer_module.app)
    with caplog.at_level(logging.DEBUG):
        client.get("/api/v1/datasets", headers={"Host": VALID_HOST, "X-Topdown-Token": GOOD + "x"})
    assert "viewer token: rejected" in caplog.text
    assert GOOD not in caplog.text


def test_websocket_checks_host_and_header_token(
    viewer_module: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", GOOD)
    bad_host_client = TestClient(viewer_module.app, base_url="http://evil.test:7000")
    with (
        pytest.raises(WebSocketDenialResponse) as denied_host,
        bad_host_client.websocket_connect("/ws", headers={"X-Topdown-Token": GOOD}),
    ):
        pass
    assert denied_host.value.status_code == 403

    good_host_client = TestClient(viewer_module.app, base_url=f"http://{VALID_HOST}")
    with (
        pytest.raises(WebSocketDenialResponse) as denied_tok,
        good_host_client.websocket_connect("/ws", headers={"Host": VALID_HOST}),
    ):
        pass
    assert denied_tok.value.status_code == 401

    with good_host_client.websocket_connect(
        "/ws", headers={"Host": VALID_HOST, "X-Topdown-Token": GOOD}
    ) as ws:
        assert ws.receive_text() == "ok"
