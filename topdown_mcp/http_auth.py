"""Bearer authentication and the bind guard for the streamable-HTTP transport.

Two separate rules, and the second is the one that matters:

* **a token is configured → every HTTP request must carry it** (401 otherwise);
* **no token → the server refuses to listen anywhere but loopback.**

The second exists because the first is not self-enforcing: a server started
with no ``--token-env`` value set is a server with no authentication at all,
and the failure mode of getting that wrong is silent. Aligned with
ToolUniverse's SMCP, which refuses the same combination
(`tu_smcp.py:430-447` in the m6-0 reference copy).

The token is read from an environment variable, never from a flag: an argv is
world-readable through ``/proc/<pid>/cmdline``.

Plain ASGI rather than ``BaseHTTPMiddleware``: the MCP streamable-HTTP endpoint
is a long-lived streaming response, and ``BaseHTTPMiddleware`` buffers through
an anyio stream that has no business sitting in that path.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import os

_LOOPBACK_NAMES = {"localhost", "localhost.localdomain"}


class AuthError(ValueError):
    """The requested transport/host/token combination is refused at startup."""


def is_loopback(host: str) -> bool:
    """Whether binding *host* exposes nothing beyond this machine."""
    name = (host or "").strip().strip("[]").lower()
    if name in _LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def read_token(env_var: str, environ: dict[str, str] | None = None) -> str | None:
    """The configured token, or None. An empty value counts as unset."""
    value = (environ if environ is not None else os.environ).get(env_var) or ""
    return value or None


def check_bind(host: str, token: str | None, env_var: str) -> None:
    """Refuse a network-reachable listener that nothing authenticates."""
    if token is None and not is_loopback(host):
        raise AuthError(
            f"refusing to listen on {host!r} without authentication: "
            f"set {env_var} to a token, or bind 127.0.0.1"
        )


class BearerAuth:
    """ASGI middleware demanding ``Authorization: Bearer <token>``."""

    def __init__(self, app, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        offered = b""
        for key, value in scope.get("headers", ()):
            if key.lower() == b"authorization":
                offered = value
                break
        # compare_digest keeps the comparison constant-time; it also tolerates
        # the empty header, which is the common case for an unauthenticated client.
        if not hmac.compare_digest(offered, self._expected):
            await _unauthorized(send)
            return
        await self.app(scope, receive, send)


async def _unauthorized(send) -> None:
    body = json.dumps({"error": "unauthorized",
                       "detail": "Authorization: Bearer <token> required"}).encode()
    await send({"type": "http.response.start", "status": 401, "headers": [
        (b"content-type", b"application/json"),
        (b"www-authenticate", b'Bearer realm="topdown-mcp"'),
        (b"content-length", str(len(body)).encode()),
    ]})
    await send({"type": "http.response.body", "body": body})
