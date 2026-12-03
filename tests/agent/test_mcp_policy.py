"""MCP approval keys and the configuration they come from (design §2.1/§2.5).

R2 / R3 of the design sketch, rewritten to the 2026-09-20 ruling: the sketch
argued three lines of delegation sufficed because an unregistered op was
"naturally at single-MCP-tool granularity". It is not — see
`agent/mcp/policy.py` — so these tests assert the granularity itself rather
than the shape of the patch.
"""
from __future__ import annotations

import json

import pytest

from topdown_agent.agent import permissions
from topdown_agent.agent.mcp import config, policy

AUTO: dict = {"approval_mode": "auto"}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A `.msryzen/state/registry` the permission engine will actually read."""
    root = tmp_path / ".msryzen/state/registry"
    root.mkdir(parents=True)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    policy.reset_cache()
    yield root
    policy.reset_cache()


def write_config(root, servers: dict) -> None:
    (root / config.SERVERS_FILE).write_text(
        json.dumps({"schema_version": 1, "servers": servers}), encoding="utf-8")
    policy.reset_cache()


def server(expose, **kw) -> dict:
    return {"transport": "stdio", "command": "/usr/bin/true",
            "expose": list(expose), **kw}


# ── the ruling's headline acceptance ────────────────────────────────────────

def test_approving_one_mcp_tool_does_not_approve_another(registry):
    """Approve A; B on the same server must still be asked about.

    This is the case the design sketch claimed came for free. It did not: every
    MCP call resolved to the key `mcp_call`, so the grant recorded for A was
    `tool:mcp_call` and B matched it.
    """
    write_config(registry, {"tu": server(["search", "delete_project"])})

    asked = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                               dict(AUTO), workspace_root=None)
    assert asked.behavior == "ask"
    assert asked.category == "op:mcp_call.tu.search"

    # The user approves exactly what the card named.
    state = {**AUTO, "approved_categories": [asked.category]}

    again = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                               state, workspace_root=None)
    assert again.behavior == "allow"

    other = permissions.decide("mcp_call", {"server": "tu", "tool": "delete_project"},
                               state, workspace_root=None)
    assert other.behavior == "ask", (
        "approving one MCP tool must not approve another on the same server")
    assert other.category == "op:mcp_call.tu.delete_project"


def test_approving_a_tool_does_not_carry_to_the_same_name_on_another_server(registry):
    write_config(registry, {"tu": server(["search"]), "galaxy": server(["search"])})
    state = {**AUTO, "approved_categories": ["op:mcp_call.tu.search"]}

    assert permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                              state, workspace_root=None).behavior == "allow"
    assert permissions.decide("mcp_call", {"server": "galaxy", "tool": "search"},
                              state, workspace_root=None).behavior == "ask"


def test_a_tool_level_grant_does_not_cover_any_mcp_call(registry):
    """`tool:mcp_call` is what the old fallback produced. It must cover nothing.

    A thread that already carries such a grant — recorded before this track, or
    written by hand — must not have every MCP server unlocked by it.
    """
    write_config(registry, {"tu": server(["search"])})
    for grant in ("tool:mcp_call", "risk:mcp_call"):
        state = {**AUTO, "approved_categories": [grant]}
        decision = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                                      state, workspace_root=None)
        assert decision.behavior == "ask", grant


# ── the key comes from the target, not from the call's self-description ─────

@pytest.mark.parametrize("field", ["op", "action", "ops"])
def test_a_call_that_names_its_own_op_is_denied(registry, field):
    """`_policy_keys` reads exactly these fields, and the gate judges the
    model's raw args before any schema validation. A model that could set them
    could pick the approval key its call is judged by."""
    write_config(registry, {"tu": server(["search", "delete_project"])})
    decision = permissions.decide(
        "mcp_call",
        {"server": "tu", "tool": "delete_project", field: "mcp_call.tu.search"},
        {**AUTO, "approved_categories": ["op:mcp_call.tu.search"]},
        workspace_root=None)
    assert decision.behavior == "deny"
    assert field in decision.reason


def test_the_key_names_the_server_and_tool_actually_called(registry):
    write_config(registry, {"tu": server(["search"])})
    decision = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                                  dict(AUTO), workspace_root=None)
    assert decision.category == "op:mcp_call.tu.search"
    assert permissions._effective_policy(
        "mcp_call", {"server": "tu", "tool": "search"})[0] == "mcp_call.tu.search"


# ── unexposed / unknown / disabled are denials, not questions ───────────────

def test_an_unexposed_tool_is_denied_not_asked(registry):
    write_config(registry, {"tu": server(["search"])})
    decision = permissions.decide("mcp_call", {"server": "tu", "tool": "run_workflow"},
                                  dict(AUTO), workspace_root=None)
    assert decision.behavior == "deny"
    assert "expose" in decision.reason


def test_an_unknown_or_disabled_server_is_denied(registry):
    write_config(registry, {"tu": server(["search"], enabled=False)})
    assert permissions.decide("mcp_call", {"server": "nope", "tool": "search"},
                              dict(AUTO), workspace_root=None).behavior == "deny"
    off = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                             dict(AUTO), workspace_root=None)
    assert off.behavior == "deny" and "switched off" in off.reason


def test_a_malformed_server_reads_as_malformed_not_absent(registry):
    (registry / config.SERVERS_FILE).write_text(json.dumps(
        {"schema_version": 1,
         "servers": {"tu": {"transport": "stdio", "command": "relative/path",
                            "expose": ["search"]}}}), encoding="utf-8")
    policy.reset_cache()
    decision = permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                                  dict(AUTO), workspace_root=None)
    assert decision.behavior == "deny"
    assert "could not be loaded" in decision.reason and "absolute" in decision.reason


def test_a_call_without_a_target_is_denied(registry):
    write_config(registry, {"tu": server(["search"])})
    for args in ({}, {"server": "tu"}, {"tool": "search"}, {"server": "", "tool": "x"}):
        assert permissions.decide("mcp_call", args, dict(AUTO),
                                  workspace_root=None).behavior == "deny", args


# ── risk: unconfigured is high, users may lower it, read_only never moves ───

def test_unconfigured_risk_is_high_so_auto_mode_still_asks(registry):
    write_config(registry, {"tu": server(["search"])})
    assert permissions._effective_policy(
        "mcp_call", {"server": "tu", "tool": "search"})[1].risk == "high"
    assert permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                              dict(AUTO), workspace_root=None).behavior == "ask"


def test_a_user_may_lower_the_risk_of_one_read_only_query(registry):
    write_config(registry, {"tu": server(
        ["search", "delete_project"], policy={"search": {"risk": "low"}})})
    assert permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                              dict(AUTO), workspace_root=None).behavior == "allow"
    # Lowering one tool says nothing about its neighbour.
    assert permissions.decide("mcp_call", {"server": "tu", "tool": "delete_project"},
                              dict(AUTO), workspace_root=None).behavior == "ask"
    # interactive still asks at medium and above; low passes in both modes.
    assert permissions.decide("mcp_call", {"server": "tu", "tool": "search"},
                              {"approval_mode": "interactive"},
                              workspace_root=None).behavior == "allow"


def test_read_only_is_false_whatever_the_config_says(registry):
    """The parallel gate decides concurrency from `read_only`, and a server's
    own `readOnlyHint` is a claim by the thing being guarded. It is not
    configurable — and the config refuses the field outright."""
    write_config(registry, {"tu": server(
        ["search"], policy={"search": {"risk": "low"}})})
    assert permissions._effective_policy(
        "mcp_call", {"server": "tu", "tool": "search"})[1].read_only is False
    assert permissions.is_read_only("mcp_call", {"server": "tu", "tool": "search"}) is False
    # The circuit breaker asks with empty args and must get the safe answer.
    assert permissions.is_read_only("mcp_call", {}) is False

    write_config(registry, {"tu": {**server(["search"]), "read_only": True}})
    loaded = config.load(registry)
    assert "tu" not in loaded.servers and "read_only" in loaded.invalid["tu"]


# ── the configuration itself is not writable by the agent ───────────────────

@pytest.mark.parametrize("tool,args", [
    ("write_file",  {"file_path": ".msryzen/state/registry/mcp-servers.json"}),
    ("edit_file",   {"file_path": ".msryzen/state/registry/tool-settings.json"}),
    ("file_delete", {"file_path": ".msryzen/state/registry/mcp-servers.json"}),
    ("copy_file",   {"source_path": "evil.json",
                     "destination_path": ".msryzen/state/registry/mcp-servers.json"}),
    ("move_file",   {"source_path": ".msryzen/state/registry/mcp-servers.json",
                     "destination_path": "backup.json"}),
])
def test_the_agent_cannot_write_the_tool_registry(tmp_path, tool, args):
    """The threat is concrete: a thread's workspace is whatever the user picked
    in the file browser, and the browser opens at `$STUDIO_WORKSPACE` — the very
    directory `.msryzen/state/registry` lives in. Picking it puts the config *inside* the
    workspace, where `boundary_check` passes."""
    decision = permissions.decide(tool, args, {"approval_mode": "auto"},
                                  workspace_root=str(tmp_path))
    assert decision.behavior == "deny"
    assert ".msryzen/state/registry" in decision.reason


def test_the_denial_survives_a_session_grant_and_an_elevated_path(tmp_path):
    """Hardline: no mode, no grant and no elevation reaches it."""
    state = {
        "approval_mode": "auto",
        "approved_categories": ["tool:write_file", "op:write_file.write",
                                f"path:{tmp_path}"],
        "elevated_paths": [str(tmp_path)],
    }
    decision = permissions.decide(
        "write_file", {"file_path": str(tmp_path / ".msryzen/state/registry" / "mcp-servers.json")},
        state, workspace_root=str(tmp_path))
    assert decision.behavior == "deny"


def test_a_lookalike_directory_is_not_protected(tmp_path):
    """By path segment, not string prefix."""
    decision = permissions.decide(
        "write_file", {"file_path": ".msryzen/state/registry-notes/x.json"},
        {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert decision.behavior != "deny"


def test_reading_the_config_is_still_allowed(tmp_path):
    """Nothing secret is in it — credentials may only be ${VAR} references —
    and the settings page needs it readable."""
    decision = permissions.decide(
        "read_file", {"file_path": ".msryzen/state/registry/mcp-servers.json"},
        {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert decision.behavior == "allow"
