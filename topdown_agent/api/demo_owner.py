"""Demo-mode browser owner: who started which thread, and the listings filtered by it (X-SIDE4).

In demo mode every browser gets a random ``demo_owner`` cookie. A thread created with the
cookie (``POST /threads``) or started from a preset is recorded against its owner in a small
SQLite table under the state directory. The set a request may see is the ``x-owned-threads``
header set plus the cookie owner's threads, minus the examples (``DemoSearchGate`` computes
the minus); the owner's threads are merged into that header here, so every gate that already
reads it sees the union. The cross-thread listings are filtered per row by that set.
"""
from __future__ import annotations

import asyncio
import codecs
import json
import logging
import re
import secrets
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs

import aiosqlite

from topdown_agent.api.demo_presets import demo_mode_enabled
from topdown_agent.config.settings import env_var, studio_state_dir
from topdown_agent.db.connection import Database
from topdown_agent.runtime.demo_presets import DemoConfigError
from topdown_agent.runtime.session_data import DEMO_OWNER_DB
from topdown_agent.workspace import read_roots

logger = logging.getLogger(__name__)

COOKIE = "demo_owner"
MAX_AGE = 30 * 24 * 3600
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_SCOPE_KEY = "demo_owner"
_REFRESH_SECONDS = 1.0
#: GET path -> response key holding its rows
_JSON_LISTS = {"/threads/deletions": "deletions", "/autosearch": "runs"}
_FILTERED = frozenset({"/thread-activity", "/threads/deletions", "/run-summary", "/autosearch", "/thread-events"})
_POSTED = frozenset({"/threads/search", "/threads/count"})
_MERGED = _FILTERED | _POSTED | {"/thread-workspaces", "/projects"}
#: Listings that also answer for the one thread a link names: the link already shows that
#: conversation, so its own runs and activity show with it; every other thread stays filtered.
_LINKED = frozenset({"/autosearch", "/thread-activity"})


_DDL = (
    "CREATE TABLE IF NOT EXISTS demo_owner (thread_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at TEXT NOT NULL)",
    "CREATE INDEX IF NOT EXISTS demo_owner_by_owner ON demo_owner (owner)",
)


def _database() -> Database:
    return Database(studio_state_dir() / DEMO_OWNER_DB)


async def record_thread(thread_id: str, owner: str | None) -> None:
    """Remember that ``owner`` started ``thread_id`` (no-op without an owner)."""
    if not owner or not thread_id:
        return
    async with _database() as db, db.write() as tx:
        for ddl in _DDL:
            await tx.execute(ddl)
        await tx.execute(
            "INSERT OR IGNORE INTO demo_owner (thread_id, owner, created_at) VALUES (?, ?, ?)",
            (read_roots.thread_identity(thread_id), owner, datetime.now(UTC).isoformat()))


async def record_thread_safely(thread_id: str, owner: str | None) -> None:
    """``record_thread`` that never raises: one retry, then a warning (the thread stays unowned).

    An unrecorded thread is in nobody's set, so demo listings keep it hidden (fail-closed).
    """
    for attempt in (1, 2):
        try:
            return await record_thread(thread_id, owner)
        except Exception:  # noqa: BLE001 - isolation point: recording ownership must never fail the request
            if attempt == 2:
                logger.warning("demo owner record failed for thread %s; it stays hidden from demo listings",
                               thread_id, exc_info=True)


def _cookie_secure(scope: dict[str, Any]) -> bool:
    """Secure unless forced off; on by env, https scheme or ``X-Forwarded-Proto: https``."""
    forced = (env_var("STUDIO_DEMO_COOKIE_SECURE") or "").strip()
    if forced == "0":
        return False
    if forced == "1" or scope.get("scheme") == "https":
        return True
    proto = next((v.decode("latin-1") for k, v in scope.get("headers") or () if k.lower() == b"x-forwarded-proto"), "")
    return proto.split(",")[0].strip().lower() == "https"


async def owned_threads(owner: str) -> set[str]:
    """The threads recorded against ``owner`` (empty before anything was recorded)."""
    path = studio_state_dir() / DEMO_OWNER_DB
    if not await asyncio.to_thread(path.exists):
        return set()
    try:
        sql = "SELECT thread_id FROM demo_owner WHERE owner = ?"
        async with _database() as db, db.read() as conn, conn.execute(sql, (owner,)) as cur:
            return {row[0] for row in await cur.fetchall()}
    except aiosqlite.OperationalError:  # the table appears with the first recorded thread
        return set()


def owner_of(scope: dict[str, Any]) -> str | None:
    """The owner token the gate attached to this request (None outside demo mode)."""
    return scope.get(_SCOPE_KEY)


def _cookie_token(headers: Any) -> str | None:
    values = [v.decode("latin-1") for k, v in headers or () if k.lower() == b"cookie"]
    pairs = (part.strip().partition("=") for value in values for part in value.split(";"))
    return next((val for name, _, val in pairs if name == COOKIE and _TOKEN.match(val)), None)


def _active(scope: dict[str, Any]) -> bool:
    root = scope.get("root_path") or ""
    return not (root == "/noauth" or root.startswith("/noauth/")) and demo_mode_enabled()


def _header_ids(headers: Any) -> list[str]:
    raw = next((v for k, v in headers or () if k.lower() == b"x-owned-threads"), b"")
    try:
        items = json.loads(raw) if raw else []
    except (ValueError, UnicodeDecodeError):
        return []
    return [s for s in items if isinstance(s, str)] if isinstance(items, list) else []


async def _merged_scope(scope: dict[str, Any], token: str) -> dict[str, Any]:
    owned = await owned_threads(token)
    if not owned:
        return scope
    headers = [h for h in scope.get("headers") or () if h[0].lower() != b"x-owned-threads"]
    merged = json.dumps([*_header_ids(scope.get("headers")), *sorted(owned)]).encode()
    return {**scope, "headers": [*headers, (b"x-owned-threads", merged)]}


def _linked_thread(path: str, query: str) -> set[str]:
    ids = parse_qs(query).get("thread_id", []) if path in _LINKED else []
    return {read_roots.thread_identity(ids[0].strip())} if len(ids) == 1 and ids[0].strip() else set()


def _row_allowed(row: Any, allowed: set[str]) -> bool:
    tid = row.get("thread_id") if isinstance(row, dict) else None
    return isinstance(tid, str) and read_roots.thread_identity(tid) in allowed


def filter_payload(path: str, query: str, payload: Any, allowed: set[str]) -> Any:
    """Keep only the rows of ``allowed`` threads in a listing response (other shapes pass)."""
    if not isinstance(payload, dict):
        return payload
    if path == "/thread-activity":
        threads = payload.get("threads")
        if isinstance(threads, dict):
            payload = {**payload, "threads": {t: v for t, v in threads.items()
                                              if read_roots.thread_identity(t) in allowed}}
        if payload.get("focus") is not None and not _row_allowed(payload["focus"], allowed):
            payload = {**payload, "focus": None}
        return payload
    if path == "/run-summary" and "since=" not in query:
        return payload  # one named thread: not a listing
    key = "requests" if path == "/run-summary" else _JSON_LISTS.get(path)
    if key and isinstance(payload.get(key), list):
        return {**payload, key: [r for r in payload[key] if _row_allowed(r, allowed)]}
    return payload


class DemoOwnerGate:
    """ASGI middleware: owner cookie, owner record of ``POST /threads`` and the listing filters."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or not _active(scope):
            return await self.app(scope, receive, send)
        token = _cookie_token(scope.get("headers"))
        send_out = send
        if token is None:
            token = secrets.token_urlsafe(24)
            send_out = self._with_cookie(scope, send)
        scope[_SCOPE_KEY] = token
        path = scope.get("path", "").rstrip("/") or "/"
        method = scope.get("method")
        if method == "POST" and path == "/threads":
            return await self.app(scope, receive, self._recording(send_out, token))
        if path not in _MERGED or method != ("POST" if path in _POSTED else "GET"):
            return await self.app(scope, receive, send_out)
        merged = await _merged_scope(scope, token)
        if path in _FILTERED:
            query = (scope.get("query_string") or b"").decode("latin-1")
            try:
                allowed = await _allowed(merged) | _linked_thread(path, query)
            except DemoConfigError:
                from topdown_agent.api.thread_gate import _DEMO_UNAVAILABLE, ThreadWriteGate
                return await ThreadWriteGate._reply(send_out, *_DEMO_UNAVAILABLE)
            if path == "/thread-events":
                return await self.app(merged, receive, _SseFilter(send_out, allowed, scope, token))
            return await self.app(merged, receive, _json_filter(send_out, path, query, allowed))
        await self.app(merged, receive, send_out)

    @staticmethod
    def _with_cookie(scope: dict[str, Any], send: Any) -> Any:
        async def wrapped(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                token = scope[_SCOPE_KEY]
                secure = "; Secure" if _cookie_secure(scope) else ""
                value = f"{COOKIE}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={MAX_AGE}{secure}"
                msg = {**msg, "headers": [*msg.get("headers", ()), (b"set-cookie", value.encode())]}
            await send(msg)
        return wrapped

    @staticmethod
    def _recording(send: Any, token: str) -> Any:
        status, chunks = 0, []

        async def wrapped(msg: dict[str, Any]) -> None:
            nonlocal status
            if msg["type"] == "http.response.start":
                status = msg["status"]
            elif msg["type"] == "http.response.body" and status in (200, 201):
                chunks.append(msg.get("body", b""))
                if not msg.get("more_body", False):
                    try:
                        body = json.loads(b"".join(chunks))
                    except ValueError:
                        body = None
                    if isinstance(body, dict) and isinstance(body.get("thread_id"), str):
                        await record_thread_safely(body["thread_id"], token)
            await send(msg)
        return wrapped


async def _allowed(scope: dict[str, Any]) -> set[str]:
    from topdown_agent.api.thread_gate import DemoSearchGate

    return await DemoSearchGate.allowed_threads(scope) or set()


def _json_filter(send: Any, path: str, query: str, allowed: set[str]) -> Callable[..., Any]:
    start: dict[str, Any] = {}
    chunks: list[bytes] = []

    async def wrapped(msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.start":
            start.update(msg)
            if msg["status"] != 200:
                await send(msg)
            return
        if start.get("status") != 200:
            return await send(msg)
        chunks.append(msg.get("body", b""))
        if msg.get("more_body", False):
            return
        raw = b"".join(chunks)
        try:
            out = json.dumps(filter_payload(path, query, json.loads(raw), allowed)).encode()
        except ValueError:
            out = raw
        headers = [h for h in start.get("headers", ()) if h[0].lower() != b"content-length"]
        await send({**start, "headers": [*headers, (b"content-length", str(len(out)).encode())]})
        await send({"type": "http.response.body", "body": out, "more_body": False})
    return wrapped


class _SseFilter:
    """Drop the events of threads outside the allowed set from a ``/thread-events`` stream."""

    def __init__(self, send: Any, allowed: set[str], scope: dict[str, Any], token: str) -> None:
        self.send, self.allowed, self.scope, self.token = send, allowed, scope, token
        self.buffer = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.refreshed = time.monotonic()
        self.passing = True

    async def _permitted(self, tid: str) -> bool:
        identity = read_roots.thread_identity(tid)
        if identity in self.allowed:
            return True
        if time.monotonic() - self.refreshed < _REFRESH_SECONDS:
            return False
        self.refreshed = time.monotonic()
        try:  # a thread created after the stream opened
            self.allowed = await _allowed(await _merged_scope(self.scope, self.token))
        except DemoConfigError:
            return False
        return identity in self.allowed

    async def _keep(self, block: str) -> bool:
        for line in block.splitlines():
            if line.startswith("data:"):
                try:
                    data = json.loads(line[5:])
                except ValueError:
                    return False
                tid = data.get("thread_id") if isinstance(data, dict) else None
                return not tid or (isinstance(tid, str) and await self._permitted(tid))
        return True  # heartbeat / comment

    async def __call__(self, msg: dict[str, Any]) -> None:
        if msg["type"] == "http.response.start":
            self.passing = msg["status"] == 200
            return await self.send(msg)
        if not self.passing:
            return await self.send(msg)
        self.buffer += self.decoder.decode(msg.get("body", b""))
        *blocks, self.buffer = self.buffer.split("\n\n")
        kept = ""
        for block in blocks:
            if await self._keep(block):
                kept += f"{block}\n\n"
        await self.send({**msg, "body": kept.encode()})
