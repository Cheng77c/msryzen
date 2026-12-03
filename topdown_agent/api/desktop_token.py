"""Local desktop token and Host gate (docs/design/linux-release.md §7.3).

On a desktop install every port is on 127.0.0.1, which a web page in the
user's browser may still reach. The CORS policy is ``*`` and langgraph's
default auth is ``noop``, and a ``text/plain`` POST skips the CORS preflight —
so without a gate a page can create runs and, having read ``approval_id`` from
the state endpoint, approve its own tool calls.

The desktop launcher or shell starts the runtime with a fresh random
``STUDIO_DESKTOP_TOKEN`` and injects it as ``X-Topdown-Token`` on server-side
and Electron requests. This middleware stays header-only and also enforces a
strict ``127.0.0.1`` Host check to block DNS rebinding (including on probes).

- Unset (or empty) ``STUDIO_DESKTOP_TOKEN``: no check at all — server
  deployments behave exactly as before.
- It is a plain ASGI middleware added to our FastAPI app. langgraph-api lifts
  a user app's middleware to the global stack, so it also guards langgraph's
  built-in routes (``/threads/{id}/runs`` ...) and their websockets.
- Host check runs before probe and preflight exemptions: any Host other than
  literal ``127.0.0.1`` (with optional port) is rejected with 403.
- Let through without a token (after Host check): CORS preflights (``OPTIONS``)
  and ``GET /ok`` / ``GET /health`` probes.
- The token is read from the header only — never cookies or query strings —
  and is never echoed or logged.
"""
from __future__ import annotations

import hmac
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

TOKEN_ENV = "STUDIO_DESKTOP_TOKEN"
TOKEN_HEADER = b"x-topdown-token"
_HOST_HEADER = b"host"
_PROBE_PATHS = frozenset({"/ok", "/health"})
_REJECT_BODY = b'{"detail":"missing or invalid desktop token"}'
_HOST_REJECT_BODY = b'{"detail":"forbidden host"}'


def _expected_token() -> str | None:
    return os.environ.get(TOKEN_ENV)


def internal_client_headers() -> dict[str, str] | None:
    """Headers an in-process langgraph client needs to pass this gate, or None when it is off.

    The in-process client's base URL is ``http://api``; its own Host would be refused.
    """
    token = _expected_token()
    if not token:
        return None
    return {TOKEN_HEADER.decode("ascii"): token, _HOST_HEADER.decode("ascii"): "127.0.0.1"}


def is_loopback_host(host: str) -> bool:
    """Return True only for literal ``127.0.0.1`` with an optional valid TCP port."""
    if not host or any(ch.isspace() for ch in host):
        return False
    if ":" in host:
        hostname, port_str = host.rsplit(":", 1)
        if not port_str.isascii() or not port_str.isdigit():
            return False
        port = int(port_str)
        if port < 1 or port > 65535:
            return False
    else:
        hostname = host
    return hostname == "127.0.0.1"


def _has_valid_host(headers: list[tuple[bytes, bytes]]) -> bool:
    hosts = [v for k, v in headers if k == _HOST_HEADER]
    return len(hosts) == 1 and is_loopback_host(hosts[0].decode("latin1"))


async def _send_reject(
    scope: dict[str, Any],
    receive: Any,
    send: Any,
    status: int,
    body: bytes,
) -> None:
    response_headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ]
    if scope["type"] == "http":
        await send({"type": "http.response.start", "status": status, "headers": response_headers})
        await send({"type": "http.response.body", "body": body})
        return
    # WebSocket: consume the connect event, then refuse the handshake with an
    # HTTP status where supported, else a policy-violation close.
    await receive()
    if "websocket.http.response" in scope.get("extensions", {}):
        await send({"type": "websocket.http.response.start", "status": status, "headers": response_headers})
        await send({"type": "websocket.http.response.body", "body": body})
    else:
        await send({"type": "websocket.close", "code": 1008})


class DesktopTokenMiddleware:
    """Enforce loopback Host validation and ``X-Topdown-Token`` auth when enabled."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind = scope["type"]
        expected = _expected_token()
        if kind not in ("http", "websocket") or not expected:
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers", ()))
        if not _has_valid_host(headers):
            logger.warning("desktop token: rejected host on %s %s", kind, scope.get("path"))
            await _send_reject(scope, receive, send, 403, _HOST_REJECT_BODY)
            return

        if kind == "http" and (
            scope["method"] == "OPTIONS"
            or (scope["method"] == "GET" and scope["path"] in _PROBE_PATHS)
        ):
            await self.app(scope, receive, send)
            return

        supplied = next((v for k, v in headers if k == TOKEN_HEADER), b"")
        if hmac.compare_digest(supplied, expected.encode()):
            await self.app(scope, receive, send)
            return

        logger.warning("desktop token: rejected %s %s", kind, scope.get("path"))
        await _send_reject(scope, receive, send, 401, _REJECT_BODY)
