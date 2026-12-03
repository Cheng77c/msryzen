"""The two transports and the thing that guards the networked one.

The stdio test is the one that matters: it starts the real process, speaks the
real protocol over a pipe with the same client library the agent uses, and
reads back the tool list. "The module imports" and "the server object has ten
tools" are both true of a server that cannot start.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from langchain_mcp_adapters.client import MultiServerMCPClient

from topdown_mcp.http_auth import AuthError, BearerAuth, check_bind, is_loopback, read_token
from topdown_mcp.server import TOOL_NAMES, build_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def stdio_connection(workspace_root: Path) -> dict:
    """A connection whose child process looks like a deployed one.

    ``env`` is passed explicitly, and ``LANG`` is the reason. The MCP SDK
    otherwise hands the child a filtered environment with no locale variables
    at all, and CPython then turns on UTF-8 mode (PEP 540), which makes every
    ``read_text()`` decode as UTF-8 whatever ``setlocale`` did. That masks the
    locale bug `test_the_catalogue_still_works_after_a_pyopenms_call` exists to
    catch: with the guard removed, the test passed under the filtered
    environment and failed under this one.
    """
    return {"transport": "stdio", "command": sys.executable,
            "args": ["-m", "topdown_mcp", "--workspace", str(workspace_root)],
            "cwd": str(REPO_ROOT),
            "env": {**os.environ, "LANG": "C.UTF-8"}}


async def test_stdio_server_starts_and_lists_every_tool(workspace):
    client = MultiServerMCPClient({"topdown": stdio_connection(workspace.root)})
    async with client.session("topdown") as session:
        listing = await session.list_tools()
        assert {tool.name for tool in listing.tools} == set(TOOL_NAMES)


async def test_stdio_server_answers_a_call(workspace):
    """A listed tool that cannot be called is not a tool."""
    client = MultiServerMCPClient({"topdown": stdio_connection(workspace.root)})
    async with client.session("topdown") as session:
        result = await session.call_tool("ms_theoretical_masses",
                                         {"sequence": "PEPTIDER", "charges": [2]})
        assert not result.isError
        payload = json.loads(result.content[0].text)
        assert payload["formula"] == "C40H65N11O16"


def test_bind_guard_refuses_a_public_listener_without_a_token():
    """Known negative and known positive, so the guard cannot pass both ways."""
    with pytest.raises(AuthError):
        check_bind("0.0.0.0", None, "TOPDOWN_MCP_TOKEN")
    # ...and the three combinations it must allow
    check_bind("127.0.0.1", None, "TOPDOWN_MCP_TOKEN")
    check_bind("0.0.0.0", "secret", "TOPDOWN_MCP_TOKEN")
    check_bind("localhost", None, "TOPDOWN_MCP_TOKEN")


def test_loopback_detection_does_not_fall_for_a_lookalike_host():
    assert is_loopback("127.0.0.1") and is_loopback("::1") and is_loopback("localhost")
    assert not is_loopback("127.0.0.1.example.com")
    assert not is_loopback("0.0.0.0")
    assert not is_loopback("10.0.0.1")


def test_empty_token_variable_counts_as_unset():
    assert read_token("X", {"X": ""}) is None
    assert read_token("X", {}) is None
    assert read_token("X", {"X": "t"}) == "t"


async def test_http_transport_refuses_a_request_without_the_bearer_token(workspace):
    """401 without the token, *and* not 401 with it — one assertion is not a test."""
    httpx = pytest.importorskip("httpx")
    # The inner Starlette app is kept: the streamable-HTTP manager builds its
    # task group in the lifespan, and ASGITransport does not run one.
    inner = build_server(workspace).streamable_http_app()
    transport = httpx.ASGITransport(app=BearerAuth(inner, "s3cret"))
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    accept = "application/json, text/event-stream"
    # The port belongs in the base URL: FastMCP's DNS-rebinding guard allows
    # `127.0.0.1:*` and answers 421 to a Host header with no port at all, which
    # would make "not 401" true for a reason that has nothing to do with the token.
    async with inner.router.lifespan_context(inner), \
            httpx.AsyncClient(transport=transport,
                              base_url="http://127.0.0.1:8848") as client:
        anonymous = await client.post("/mcp", json=body,
                                      headers={"accept": accept})
        assert anonymous.status_code == 401
        assert anonymous.headers["www-authenticate"].startswith("Bearer")

        wrong = await client.post("/mcp", json=body,
                                  headers={"accept": accept,
                                           "authorization": "Bearer wrong"})
        assert wrong.status_code == 401

        authorized = await client.post("/mcp", json=body,
                                       headers={"accept": accept,
                                                "authorization": "Bearer s3cret"})
        # Reached the MCP handler: it answers JSON-RPC (a `tools/list` sent
        # without `initialize` has no session yet). Asserting only "not 401"
        # would also pass if the request died before ever getting there.
        assert authorized.status_code != 401
        assert json.loads(authorized.text)["jsonrpc"] == "2.0"


async def test_the_catalogue_still_works_after_a_pyopenms_call(workspace):
    """Order matters, and that is the bug this asserts against.

    pyOpenMS is imported on the first `ms_*` call and used to reset the process
    locale to C; the template loader reads YAML with `read_text()` and no
    encoding (`templates/loader.py:274`), so the *second* call used to die on
    the first template containing an em dash. Calling them the other way round
    passes either way — which is why this test fixes the order.
    """
    client = MultiServerMCPClient({"topdown": stdio_connection(workspace.root)})
    async with client.session("topdown") as session:
        picked = await session.call_tool("ms_peak_pick", {"mzml_path": "profile.mzML"})
        assert not picked.isError, picked.content

        templates = await session.call_tool("list_workflow_templates", {})
        assert not templates.isError, templates.content
        assert json.loads(templates.content[0].text)["count"] > 0
