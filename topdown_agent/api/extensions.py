"""`/api/extensions` — the settings page's view of MCP servers (design §6.5).

Shape agreed with m10-b:

    GET /api/extensions/mcp-servers
      -> {"servers": [{name, enabled, transport, status, invalid_reason,
                       tools: [{name, summary, risk}], missing: [...]}]}
    PUT /api/extensions/mcp-servers/{name}/enabled   {"enabled": bool}
      -> {"name", "enabled"}                 # same shape as /api/tools/{name}/enabled

**`status` is four values, and `invalid` is not `idle`.** A server whose entry
does not parse, or that will not start, must never render as "nothing there":
that is the mistake `registry.py:60-61` calls out for toolpacks, and the
settings page is required to show `invalid_reason` in full.

  configured  — in the file, not connected in this process (nothing has used it)
  connected   — a live session, `tools` is what it actually offered
  invalid     — malformed entry, or it would not start; `invalid_reason` says which
  disabled    — switched off by the user

**GET does not connect.** Rendering the settings page must not start every
configured server and wait out the ones that hang; `?probe=true` is the
"test connections" button, and it is the only thing here that connects.

**Hooks** (m6-b) live on the same router:

    GET /api/extensions/hooks
      -> {"hooks": [{id, event, matcher, command, timeout_s, scripts,
                     enabled, trust_state, note, last_run}],
          "disableAllHooks": bool, "invalid": [{label, reason}]}
    PUT /api/extensions/hooks/{id}/enabled   {"enabled": bool}
      -> {"id", "enabled", "digest"}

**The hooks switch is an approval of content, not a boolean.** `PUT` with
`enabled: true` stores a digest of the command, the matcher, the timeout, the
sandbox profile and every script the command names by absolute path, and the
runner re-checks it before every run. So `enabled` here is derived, never
stored, and `trust_state` distinguishes the two ways it can be false:

  unapproved — nobody has ever enabled this hook
  stale      — it was enabled, and then the command or a script it runs changed

Collapsing those two into "off" would hide exactly the event the digest exists
to catch, so the settings page must show `trust_state`, and `note` with it —
that is where "this approval pins nothing, the command names no script" is said.
"""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from topdown_agent.agent.hooks import user_hooks
from topdown_agent.agent.mcp import config, policy

router = APIRouter(prefix="/api/extensions", tags=["extensions"])


class EnabledBody(BaseModel):
    enabled: bool


def _tools_of(view: dict[str, Any], name: str) -> list[dict[str, Any]]:
    return [{"name": t["name"], "summary": t["summary"], "risk": t["risk"]}
            for t in view["tools"] if t["server"] == name]


def _declared_tools(entry: config.ServerConfig) -> list[dict[str, Any]]:
    """What the config says it will expose, for a server not connected yet.

    Summaries come from the server, so they are empty here: promising one
    before anything has been listed would be inventing it.
    """
    return [{"name": t, "summary": "",
             "risk": entry.risks.get(t, policy.DEFAULT_RISK)}
            for t in entry.expose]


@router.get("/mcp-servers")
async def list_mcp_servers(probe: bool = False) -> dict[str, Any]:
    """Every configured MCP server, with why the broken ones are broken."""
    from topdown_agent.agent.mcp import hub as mcp_hub

    cfg = await asyncio.to_thread(config.load)
    hub = mcp_hub.get_hub()
    if probe:
        await hub.ensure_loaded(refresh=True)
    live = hub.view()
    live_servers = {s["name"]: s for s in live["servers"]}

    servers: list[dict[str, Any]] = []
    for name, entry in sorted(cfg.servers.items()):
        seen = live_servers.get(name)
        if seen is not None and seen["status"] in ("connected", "invalid"):
            status = seen["status"]
            tools = _tools_of(live, name)
            missing = seen["missing"]
            reason = seen["invalid_reason"]
        else:
            status = "disabled" if not entry.enabled else "configured"
            tools = _declared_tools(entry)
            missing, reason = [], None
        if not entry.enabled:
            status = "disabled"
        servers.append({
            "name": name,
            "enabled": entry.enabled,
            "transport": entry.transport,
            "status": status,
            "invalid_reason": reason,
            "tools": tools,
            "missing": missing,
        })

    for name, reason in sorted(cfg.invalid.items()):
        servers.append({
            "name": name, "enabled": False, "transport": None,
            "status": "invalid", "invalid_reason": reason,
            "tools": [], "missing": [],
        })
    return {"servers": servers}


@router.put("/mcp-servers/{name}/enabled")
async def set_mcp_server_enabled(name: str, body: EnabledBody) -> dict[str, Any]:
    """Switch one server on or off for every thread.

    The only write this API makes, and it writes exactly one boolean: the rest
    of the entry — the command that gets executed, the credentials, the exposed
    tool list — is edited in the file by a person, never through the API and
    never by the agent (`permissions._protected_config_denial`).
    """
    from topdown_agent.agent.mcp import hub as mcp_hub

    try:
        await asyncio.to_thread(config.set_enabled, name, body.enabled)
    except config.ConfigError as exc:
        raise HTTPException(404 if "unknown MCP server" in str(exc) else 400,
                            str(exc)) from exc
    policy.reset_cache()
    # The switch takes effect now, not at the next restart. Switching off drops
    # that one session; switching on connects nothing — the hub is lazy, and
    # the first use pays for it. Reloading everything here would make one click
    # wait on every other configured server.
    await mcp_hub.get_hub().forget(name)
    return {"name": name, "enabled": body.enabled}


# ── hooks (m6-b) ─────────────────────────────────────────────────────────────

def _hook_view(cfg: user_hooks.HooksConfig, entry: user_hooks.HookEntry) -> dict[str, Any]:
    state = cfg.trust_state(entry)
    return {
        "id": entry.hook_id,
        "event": entry.event,
        "matcher": entry.matcher or "*",
        # The full text, always. A switch for something the user cannot read is
        # not a decision they are able to make.
        "command": entry.command,
        "timeout_s": entry.timeout_s,
        "scripts": list(entry.scripts),
        "enabled": state == "trusted",
        "trust_state": state,
        "note": user_hooks.unpinned_note(entry),
        "last_run": user_hooks.last_run(entry.hook_id),
    }


@router.get("/hooks")
async def list_hooks() -> dict[str, Any]:
    """Every configured hook, with why the ones that will not run will not."""
    cfg = await asyncio.to_thread(user_hooks.load)
    return {
        "hooks": [_hook_view(cfg, e) for e in cfg.entries],
        "disableAllHooks": cfg.disable_all,
        "invalid": [{"label": k, "reason": v} for k, v in sorted(cfg.invalid.items())],
    }


@router.put("/hooks/{hook_id}/enabled")
async def set_hook_enabled(hook_id: str, body: EnabledBody) -> dict[str, Any]:
    """Approve this hook's current content, or withdraw the approval.

    Enabling is the only way a hook ever runs, and it is not sticky: the digest
    written here is compared before every run, so editing the command or the
    script it calls switches the hook off by itself. No endpoint edits the
    command — that is done in the file, by a person.
    """
    try:
        return await asyncio.to_thread(user_hooks.set_enabled, hook_id, body.enabled)
    except user_hooks.ConfigError as exc:
        raise HTTPException(404, str(exc)) from exc
