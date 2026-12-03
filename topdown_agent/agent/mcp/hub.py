"""One process-wide hub holding a persistent session per MCP server.

`MultiServerMCPClient.get_tools()` returns tools that open a **new session per
call** (`client.py:175` docstring, `tools.py:460-478`). The m6-0 spike measured
what that costs over stdio, where each call restarts a Python subprocess:
1.19 s per call against 5.2 ms with one session kept open. So the hub keeps
the session.

**Why each server gets its own task.** An MCP stdio session is an anyio cancel
scope: entering and leaving it must happen in the same task, or anyio raises
"attempted to exit cancel scope in a different task". A hub that opened the
session inside `ensure_loaded()` and closed it inside `aclose()` would be doing
exactly that. So each server has an owner task that enters the session, hands
back the tool list, and then waits until it is told to stop. Calls are made
from whatever task is running — `call_tool` only writes to a stream and waits
for the reply, which is task-agnostic; it is the context manager that is not.

**The interceptor is not optional.** `call()` runs `interceptor.guard` itself
rather than relying on the adapter wrapping, and the client is *also*
constructed with `tool_interceptors=[guard]` so that anything built from it
later is covered too. Both roads lead through the same function.

Failure semantics (§2.6): a server that will not start is recorded in
`invalid` with its reason and does not stop the others from loading; a dead
session is reconnected and the call retried exactly once; a call that outlives
its `timeout_s` is abandoned and the session marked for reconnection.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.agent.mcp import config, interceptor, policy

_log = logging.getLogger(__name__)

#: Connecting is not calling, and must not borrow the call timeout. Starting a
#: stdio server means starting a process, importing its dependencies and
#: listing its tools: the local echo fixture measured 4-5 s, and ToolUniverse
#: imports hundreds of tool modules. A user who sets `timeout_s: 3` to keep
#: queries snappy would otherwise have made the server permanently
#: unreachable — which is how this constant was found.
CONNECT_FLOOR_S = 30.0

#: Error codes the tool layer turns into envelopes (§2.6).
UNAVAILABLE = "MCP_SERVER_UNAVAILABLE"
TIMEOUT = "MCP_TIMEOUT"
TOOL_ERROR = "MCP_TOOL_ERROR"
UNSUPPORTED = "MCP_UNSUPPORTED_CONTENT"


class McpError(Exception):
    """Carries the error code the envelope should use."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class _Server:
    """One server's live connection and what it offered."""
    cfg: config.ServerConfig
    session: Any = None
    tools: dict[str, Any] = field(default_factory=dict)   # exposed name -> mcp Tool
    missing: tuple[str, ...] = ()        # in `expose`, absent on the server
    task: asyncio.Task | None = None
    stop: asyncio.Event | None = None


class McpHub:
    """Lazily connected, process-wide. Not thread-safe; one event loop."""

    def __init__(self, root: Path | None = None) -> None:
        self._root = root
        self._servers: dict[str, _Server] = {}
        self._invalid: dict[str, str] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self._loaded = False

    # ── loading ─────────────────────────────────────────────────────────────

    async def ensure_loaded(self, *, refresh: bool = False) -> None:
        """Connect every enabled server. Called on first use, never at startup.

        One broken server must not hold up the service, so failures are
        recorded rather than raised — the same rule `registry.view` follows for
        toolpacks, and for the same reason: "malformed" must never read as
        "not there".
        """
        running = asyncio.get_running_loop()
        if self._loop is not None and self._loop is not running:
            # A different event loop (tests, a restarted server): the old
            # sessions belong to a loop that is gone. Drop them.
            self._servers.clear()
            self._invalid.clear()
            self._loaded = False
            self._lock = asyncio.Lock()
        self._loop = running

        async with self._lock:
            if self._loaded and not refresh:
                return
            if refresh:
                await self._close_all()
            cfg = config.load(self._root)
            self._invalid = dict(cfg.invalid)
            for name, entry in sorted(cfg.servers.items()):
                if not entry.enabled or name in self._servers:
                    continue
                try:
                    self._servers[name] = await self._connect(entry)
                except Exception as exc:           # noqa: BLE001
                    self._invalid[name] = _reason(exc)
            self._loaded = True

    async def _connect(self, entry: config.ServerConfig) -> _Server:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        # `env={}` is not "nothing extra": the MCP SDK passes it straight to the
        # child, which then starts with no PATH and no HOME and dies before it
        # speaks a word ("generator didn't yield", measured). `None` is the
        # value that means "the SDK's own safe default environment".
        resolved_env = config.resolve_env(entry)
        connection = {
            "transport": entry.transport,
            "command": entry.command,
            "args": list(entry.args),
            "env": resolved_env or None,
        }
        client = MultiServerMCPClient(
            {entry.name: connection}, tool_interceptors=[interceptor.guard])

        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        stop = asyncio.Event()

        async def own() -> None:
            try:
                async with client.session(entry.name) as session:
                    listed = await session.list_tools()
                    ready.set_result((session, listed.tools))
                    await stop.wait()
            except Exception as exc:               # noqa: BLE001
                if not ready.done():
                    ready.set_exception(exc)
                else:
                    _log.warning("MCP session for %s ended: %s", entry.name, exc)

        task = asyncio.create_task(own(), name=f"mcp-session-{entry.name}")
        connect_timeout = max(entry.timeout_s, CONNECT_FLOOR_S)
        try:
            session, listed = await asyncio.wait_for(ready, timeout=connect_timeout)
        except asyncio.TimeoutError as exc:
            stop.set()
            task.cancel()
            raise McpError(
                UNAVAILABLE,
                f"did not finish starting within {connect_timeout:g}s") from exc
        except BaseException:
            stop.set()
            task.cancel()
            raise

        offered = {t.name: t for t in listed}
        return _Server(
            cfg=entry,
            session=session,
            # Filtered by `expose` on our side as well as the server's: a
            # server gains and loses tools with its version, and the approval
            # granularity must not drift with it.
            tools={n: offered[n] for n in entry.expose if n in offered},
            missing=tuple(n for n in entry.expose if n not in offered),
            task=task,
            stop=stop,
        )

    # ── view ────────────────────────────────────────────────────────────────

    def view(self) -> dict[str, Any]:
        """A flat, synchronous snapshot for `find_tools` and the settings page.

        Deliberately **not** merged into `registry.RegistryView.tools`: those
        are `ToolSpec`s with binaries, parameters and outputs, and an MCP tool
        has none of them. Putting one there would tell the DAG editor and the
        template loader that it can be a pipeline step.
        """
        servers = []
        for name, srv in sorted(self._servers.items()):
            servers.append({
                "name": name,
                "status": "connected" if srv.session is not None else "idle",
                "transport": srv.cfg.transport,
                "enabled": srv.cfg.enabled,
                "tool_count": len(srv.tools),
                "invalid_reason": None,
                "missing": list(srv.missing),
            })
        for name, reason in sorted(self._invalid.items()):
            servers.append({
                "name": name, "status": "invalid", "transport": None,
                "enabled": True, "tool_count": 0,
                "invalid_reason": reason, "missing": [],
            })
        tools = []
        for name, srv in sorted(self._servers.items()):
            for tool_name, tool in sorted(srv.tools.items()):
                tools.append({
                    "server": name,
                    "name": tool_name,
                    "summary": (getattr(tool, "description", "") or "").strip(),
                    "risk": srv.cfg.risks.get(tool_name, policy.DEFAULT_RISK),
                })
        return {"servers": servers, "tools": tools}

    def schema_of(self, server: str, tool: str) -> dict | None:
        srv = self._servers.get(server)
        entry = srv.tools.get(tool) if srv else None
        if entry is None:
            return None
        return getattr(entry, "inputSchema", None) or {}

    # ── calling ─────────────────────────────────────────────────────────────

    async def call(self, server: str, tool: str, args: dict, *,
                   authorization: interceptor.CallContext | None = None) -> Any:
        """Call one tool. Raises McpError with the code the envelope needs.

        `authorization` is what the gate already decided, and only the
        `mcp_call` tool builds one with `gate_cleared=True`. Passing nothing is
        the honest answer for every other caller, and the interceptor then
        judges the call on its own.
        """
        await self.ensure_loaded()
        srv = self._servers.get(server)
        if srv is not None and srv.session is None:
            # A previous call timed out and left the session out of step with
            # the server. Start over before using it again.
            await self._reconnect(server)
            srv = self._servers.get(server)
        if srv is None:
            reason = self._invalid.get(server) or "not connected"
            raise McpError(UNAVAILABLE, f"MCP server {server!r} is unavailable: {reason}")
        if tool not in srv.tools:
            raise McpError(
                UNAVAILABLE,
                f"MCP server {server!r} did not offer a tool named {tool!r}"
                + (f" (configured in expose but absent: {', '.join(srv.missing)})"
                   if tool in srv.missing else ""))

        ctx = authorization or interceptor.CallContext(server=server, tool=tool)
        with interceptor.authorization(ctx):
            try:
                return await self._invoke(srv, tool, args)
            except McpError:
                raise
            except Exception as exc:               # noqa: BLE001
                # One reconnect, one retry (§2.2). A server that died between
                # calls is ordinary; a server that dies twice is broken.
                _log.warning("MCP call %s.%s failed, reconnecting: %s",
                             server, tool, exc)
                try:
                    await self._reconnect(server)
                except Exception as exc2:          # noqa: BLE001
                    raise McpError(
                        UNAVAILABLE,
                        f"{server}.{tool} failed and the server could not be "
                        f"restarted: {_reason(exc2)}") from exc
                srv = self._servers[server]
                try:
                    return await self._invoke(srv, tool, args)
                except McpError:
                    raise
                except Exception as exc3:          # noqa: BLE001
                    raise McpError(
                        UNAVAILABLE,
                        f"{server}.{tool} failed twice: {_reason(exc3)}") from exc3

    async def _invoke(self, srv: _Server, tool: str, args: dict) -> Any:
        async def handler(_request: Any) -> Any:
            return await srv.session.call_tool(tool, args)

        request = _Request(server_name=srv.cfg.name, name=tool, args=dict(args))
        try:
            return await asyncio.wait_for(
                interceptor.guard(request, handler), timeout=srv.cfg.timeout_s)
        except asyncio.TimeoutError as exc:
            # The session is now out of step with the server: a reply for the
            # abandoned call may still arrive. Mark it for reconnection.
            srv.session = None
            raise McpError(
                TIMEOUT,
                f"{srv.cfg.name}.{tool} did not answer within "
                f"{srv.cfg.timeout_s:g}s") from exc

    async def _reconnect(self, name: str) -> None:
        srv = self._servers.pop(name, None)
        if srv is not None:
            await _stop(srv)
        cfg = config.load(self._root).get(name)
        if cfg is None or not cfg.enabled:
            raise McpError(UNAVAILABLE, f"MCP server {name!r} is no longer configured")
        self._servers[name] = await self._connect(cfg)

    async def forget(self, name: str) -> None:
        """Drop one server's session, leaving the others alone.

        What switching a server off needs. A full `ensure_loaded(refresh=True)`
        would *connect* every other configured server to answer one switch —
        up to `CONNECT_FLOOR_S` each — so one click could hang for a minute on
        servers nobody asked about.
        """
        srv = self._servers.pop(name, None)
        if srv is not None:
            await _stop(srv)
        self._invalid.pop(name, None)
        self._loaded = False     # re-read the file the next time it is used

    # ── shutdown ────────────────────────────────────────────────────────────

    async def aclose(self) -> None:
        async with self._lock:
            await self._close_all()
            self._loaded = False

    async def _close_all(self) -> None:
        for srv in list(self._servers.values()):
            await _stop(srv)
        self._servers.clear()


@dataclass
class _Request:
    """What the interceptor sees — same field names adapters builds
    (`tools.py:499-505`), so one guard serves both roads."""
    server_name: str
    name: str
    args: dict


async def _stop(srv: _Server) -> None:
    if srv.stop is not None:
        srv.stop.set()
    if srv.task is not None:
        try:
            await asyncio.wait_for(asyncio.shield(srv.task), timeout=10)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            srv.task.cancel()
        except Exception:                          # noqa: BLE001
            _log.debug("MCP session task ended with an error", exc_info=True)
    srv.session = None


def _reason(exc: BaseException) -> str:
    """A readable one-liner. ExceptionGroup is what a dead stdio server raises
    (spike: `ExceptionGroup: unhandled errors in a TaskGroup`), and its own
    message says nothing — the causes do."""
    if isinstance(exc, McpError):
        return exc.message
    inner = getattr(exc, "exceptions", None)
    if inner:
        return "; ".join(_reason(e) for e in inner[:3])
    text = str(exc).strip()
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


# ── process-wide instance ───────────────────────────────────────────────────

_hub: McpHub | None = None


def get_hub() -> McpHub:
    global _hub
    if _hub is None:
        _hub = McpHub()
    return _hub


async def close_hub() -> None:
    """Called from the FastAPI lifespan shutdown (see the handover list)."""
    global _hub
    if _hub is not None:
        await _hub.aclose()
        _hub = None
