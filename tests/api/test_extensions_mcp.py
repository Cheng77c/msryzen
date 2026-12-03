"""`/api/extensions/mcp-servers` — the settings page's view (design §6.5).

The router is not registered in `api/app.py`: wiring it up belongs to the
integration owner (see the track report's handover list), so these tests mount
it on an app of their own.
"""
from __future__ import annotations

import json
import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.agent.mcp import config, hub as mcp_hub, policy
from topdown_agent.api.extensions import router

# A program that exists here. Windows has no /usr/bin/true; the tests only need *a*
# real binary, and the interpreter running them is one.
_TRUE = sys.executable if sys.platform == "win32" else "/usr/bin/true"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    (tmp_path / ".msryzen/state/registry").mkdir(parents=True)
    policy.reset_cache()
    monkeypatch.setattr(mcp_hub, "_hub", mcp_hub.McpHub())
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app)
    policy.reset_cache()


def write_config(tmp_path, servers) -> None:
    (tmp_path / ".msryzen/state/registry" / config.SERVERS_FILE).write_text(
        json.dumps({"schema_version": 1, "servers": servers}), encoding="utf-8")
    policy.reset_cache()


def entry(**kw) -> dict:
    return {"transport": "stdio", "command": _TRUE,
            "expose": ["search", "fetch"],
            "policy": {"search": {"risk": "low"}}, **kw}


def test_nothing_configured_is_an_empty_list_not_an_error(client):
    assert client.get("/api/extensions/mcp-servers").json() == {"servers": []}


def test_a_configured_server_lists_what_it_will_expose(client, tmp_path):
    write_config(tmp_path, {"tu": entry()})
    body = client.get("/api/extensions/mcp-servers").json()
    server, = body["servers"]
    assert server["name"] == "tu"
    assert server["enabled"] is True
    assert server["transport"] == "stdio"
    assert server["status"] == "configured", "GET must not start servers"
    assert [t["name"] for t in server["tools"]] == ["search", "fetch"]
    assert {t["name"]: t["risk"] for t in server["tools"]} == {
        "search": "low", "fetch": "high"}, "unconfigured risk is high"


def test_a_malformed_entry_is_shown_as_invalid_with_its_reason(client, tmp_path):
    """"Malformed" must never render as "not there" — the settings page is
    required to show the reason in full."""
    write_config(tmp_path, {
        "ok": entry(),
        "broken": {"transport": "stdio", "expose": ["x"]},
        "wildcard": {"transport": "stdio", "command": _TRUE,
                     "expose": ["*"]},
    })
    by_name = {s["name"]: s
               for s in client.get("/api/extensions/mcp-servers").json()["servers"]}
    assert by_name["ok"]["status"] == "configured"
    assert by_name["broken"]["status"] == "invalid"
    assert "command is required" in by_name["broken"]["invalid_reason"]
    assert by_name["wildcard"]["status"] == "invalid"
    assert "decidable" in by_name["wildcard"]["invalid_reason"]


def test_a_switched_off_server_reads_as_disabled(client, tmp_path):
    write_config(tmp_path, {"tu": entry(enabled=False)})
    server, = client.get("/api/extensions/mcp-servers").json()["servers"]
    assert server["status"] == "disabled" and server["enabled"] is False


def test_the_switch_writes_the_file_and_nothing_else(client, tmp_path):
    write_config(tmp_path, {"tu": entry(), "gx": entry()})
    response = client.put("/api/extensions/mcp-servers/tu/enabled",
                          json={"enabled": False})
    assert response.status_code == 200
    assert response.json() == {"name": "tu", "enabled": False}

    doc = json.loads(
        (tmp_path / ".msryzen/state/registry" / config.SERVERS_FILE).read_text())
    assert doc["servers"]["tu"]["enabled"] is False
    assert doc["servers"]["tu"]["command"] == _TRUE
    assert doc["servers"]["tu"]["expose"] == ["search", "fetch"]
    assert "enabled" not in doc["servers"]["gx"], "the other entry is untouched"

    after = {s["name"]: s
             for s in client.get("/api/extensions/mcp-servers").json()["servers"]}
    assert after["tu"]["status"] == "disabled"
    assert after["gx"]["status"] == "configured", \
        "switching one server must not have connected — or judged — the others"


def test_switching_an_unknown_server_is_a_404(client, tmp_path):
    write_config(tmp_path, {"tu": entry()})
    assert client.put("/api/extensions/mcp-servers/nope/enabled",
                      json={"enabled": True}).status_code == 404


def test_the_api_refuses_to_repair_a_malformed_file(client, tmp_path):
    """Rewriting it would turn "malformed" into "absent"."""
    (tmp_path / ".msryzen/state/registry" / config.SERVERS_FILE).write_text("{oops")
    policy.reset_cache()
    assert client.put("/api/extensions/mcp-servers/tu/enabled",
                      json={"enabled": True}).status_code == 400
    assert (tmp_path / ".msryzen/state/registry" / config.SERVERS_FILE).read_text() == "{oops"


def test_the_switch_takes_effect_for_the_permission_engine_immediately(client, tmp_path):
    """Switching a server off must stop it being callable now, not at the next
    restart — the config cache is keyed on the file's mtime and size."""
    from topdown_agent.agent import permissions

    write_config(tmp_path, {"tu": entry()})
    assert permissions.decide(
        "mcp_call", {"server": "tu", "tool": "search"},
        {"approval_mode": "auto"}, workspace_root=None).behavior == "allow"

    client.put("/api/extensions/mcp-servers/tu/enabled", json={"enabled": False})
    decision = permissions.decide(
        "mcp_call", {"server": "tu", "tool": "search"},
        {"approval_mode": "auto"}, workspace_root=None)
    assert decision.behavior == "deny" and "switched off" in decision.reason
