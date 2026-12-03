"""ASGI entry point that serves the external proteo-viewer API *and* its SPA.

The external viewer's own ``app.main:app`` is API-only — upstream dropped the
static mount its predecessor had, and ships the UI as a separate Vite dev
server. Our contract is a single origin: the agent hands out
``<base>/datasets/<slug>`` and the browser opens it, so the deep link and
``/api/v1`` must answer on one port (``VIEWER_TD_URL`` ==
``VIEWER_TD_PUBLIC_BASE_URL`` in dev, one compose service in production).

This module adds exactly that: mount ``front/dist`` at ``/`` with an
index.html fallback so client-side routes resolve. Nothing else is wrapped —
the viewer's routes, middleware and lifespan are untouched.

Used by ``scripts/dev/viewer-td.sh`` and by ``Dockerfile.viewer-td``; both run
``uvicorn viewer_spa:app`` with this file on ``PYTHONPATH``.
"""

from __future__ import annotations

import hmac
import logging
import os
from pathlib import Path
from typing import Any

from app.core.config import BACKEND_ROOT
from app.main import app
from starlette.middleware.gzip import GZipMiddleware
from starlette.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

TOKEN_ENV = "STUDIO_DESKTOP_TOKEN"
TOKEN_HEADER = b"x-topdown-token"
_HOST_HEADER = b"host"
_PROBE_PATHS = frozenset({"/health"})
_REJECT_BODY = b'{"detail":"missing or invalid desktop token"}'
_HOST_REJECT_BODY = b'{"detail":"forbidden host"}'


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
    await receive()
    if "websocket.http.response" in scope.get("extensions", {}):
        await send({"type": "websocket.http.response.start", "status": status, "headers": response_headers})
        await send({"type": "websocket.http.response.body", "body": body})
    else:
        await send({"type": "websocket.close", "code": 1008})


class ViewerTokenMiddleware:
    """Header-only token and loopback Host gate for the desktop viewer process."""

    def __init__(self, inner: Any) -> None:
        self.app = inner

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        kind = scope["type"]
        expected = os.environ.get(TOKEN_ENV)  # noqa: TID251  reason: standalone viewer without topdown_agent settings
        if kind not in ("http", "websocket") or not expected:
            await self.app(scope, receive, send)
            return

        headers = list(scope.get("headers", ()))
        if not _has_valid_host(headers):
            logger.warning("viewer token: rejected host on %s %s", kind, scope.get("path"))
            await _send_reject(scope, receive, send, 403, _HOST_REJECT_BODY)
            return

        if kind == "http" and scope["method"] == "GET" and scope["path"] in _PROBE_PATHS:
            await self.app(scope, receive, send)
            return

        supplied = next((v for k, v in headers if k == TOKEN_HEADER), b"")
        if hmac.compare_digest(supplied, expected.encode()):
            await self.app(scope, receive, send)
            return

        logger.warning("viewer token: rejected %s %s", kind, scope.get("path"))
        await _send_reject(scope, receive, send, 401, _REJECT_BODY)


# Spectrum payloads are multi-MB JSON; without compression the page is
# bandwidth-bound on any non-LAN link.
app.add_middleware(GZipMiddleware, minimum_size=1024, compresslevel=3)
# Added after GZipMiddleware so the gate runs outermost on every request.
app.add_middleware(ViewerTokenMiddleware)


class _SPAStaticFiles(StaticFiles):
    """StaticFiles that falls back to index.html on 404.

    A deep link like ``/datasets/<slug>/…`` hits the server, not the React
    router, and a plain StaticFiles mount 404s it. API routes (``/api/v1``,
    ``/health``) are registered before this mount, so they never fall through.
    """

    async def get_response(self, path: str, scope):
        from starlette.exceptions import HTTPException as StarletteHTTPException

        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code == 404:
                return await super().get_response("index.html", scope)
            raise


def _dist() -> Path:
    configured = os.environ.get("VIEWER_TD_FRONTEND_DIST")
    if configured:
        return Path(configured)
    # back/ and front/ are siblings in both the checkout and the image.
    return BACKEND_ROOT.parent / "front" / "dist"


_dist_dir = _dist()
if (_dist_dir / "index.html").is_file():
    app.mount("/", _SPAStaticFiles(directory=str(_dist_dir), html=True), name="frontend")
else:  # API-only: the deep link will 404 until `pnpm build` has run.
    import logging

    logging.getLogger(__name__).warning(
        "viewer frontend dist missing at %s; serving API only", _dist_dir
    )
