"""Which approval key an MCP call is judged by, and with what policy.

This is the module `permissions._effective_policy` delegates to, and the whole
reason it exists is the ruling of 2026-09-20, which overturned the design
sketch's claim that three lines of delegation were enough because an
unregistered op "is naturally at single-MCP-tool granularity". It is not, and
the mechanism is worth writing down because it is not visible from any one
place in `permissions.py`:

1. `_policy_keys` proposes `mcp_call.<server>.<tool>` only when the caller put
   an `op` in the args at all;
2. `_effective_policy` keeps that key **only if it is registered in
   `OP_POLICY`** — its own docstring says *an unregistered op falls back to the
   tool*. MCP tools are discovered at runtime and can never be in that static
   table, so every MCP call fell back to the key `mcp_call`;
3. `decide()` then takes `cat = _grant_key("mcp_call")` → `tool:mcp_call`, and
   a session grant on that category returns `allow` for **every later MCP call
   on every server**.

So approving one read-only PRIDE search would have approved every tool on every
configured MCP server for the rest of the thread. (Worse than the ruling's own
wording, which said "other calls on the same tool".)

Two further things the sketch did not have:

* the key is built from `server` + `tool` — **the actual call target** — and a
  call that also carries `op` / `action` / `ops` is refused outright. Those are
  precisely the fields `_policy_keys` reads, `mcp_call`'s schema has none of
  them, and the gate judges the model's raw `tool_call["args"]` before any
  schema validation runs (`graph.py:938`). A model that could put its own `op`
  in could choose which approval key its call is judged by.
* an unexposed server or tool is a **denial**, not a fallback to asking:
  "ask" is answerable with a click, and the click would then be recorded as a
  grant.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from topdown_agent.agent.mcp import config
from topdown_agent.agent.tool_registry import ToolPolicy
from topdown_agent.config.settings import studio_workspace
from topdown_agent.workspace import layout

#: The one agent tool every MCP call goes through.
TOOL_NAME = "mcp_call"

#: Fields `permissions._policy_keys` reads. `mcp_call` declares none of them,
#: so their presence is an attempt to pick the approval key. Refused.
_KEY_FIELDS = ("op", "action", "ops")

#: Unconfigured risk is high (ruling P2), which means auto mode asks too
#: (`permissions.py:378-380`).
DEFAULT_RISK = "high"


@dataclass(frozen=True)
class Resolution:
    """Either an approval key with its policy, or a reason to refuse."""
    key: str | None = None
    policy: ToolPolicy | None = None
    reject: str | None = None

    @property
    def ok(self) -> bool:
        return self.reject is None


def approval_key(server: str, tool: str) -> str:
    return f"{TOOL_NAME}.{server}.{tool}"


# ── config cache ─────────────────────────────────────────────────────────────
# `decide()` runs on every tool call, so the file is stat'd rather than read.
# Keyed on (mtime_ns, size, path): a rewrite through os.replace lands a new
# inode, and both fields move together.
_cache: tuple[tuple[str, int, int], config.McpConfig] | None = None


def _stamp(path: Path) -> tuple[str, int, int]:
    try:
        st = path.stat()
    except OSError:
        return (str(path), -1, -1)
    return (str(path), st.st_mtime_ns, st.st_size)


def current_config(root: Path | None = None) -> config.McpConfig:
    global _cache
    path = config.servers_path(root)
    stamp = _stamp(path)
    if _cache is not None and _cache[0] == stamp:
        return _cache[1]
    loaded = config.load(root)
    _cache = (stamp, loaded)
    return loaded


def reset_cache() -> None:
    """Drop the cached config (tests, and after a write)."""
    global _cache
    _cache = None


# ── resolution ───────────────────────────────────────────────────────────────

def resolve(args: dict, root: Path | None = None) -> Resolution:
    """The approval key and policy for one `mcp_call`, or why it is refused."""
    present = [f for f in _KEY_FIELDS if f in args]
    if present:
        return Resolution(reject=(
            f"{TOOL_NAME} does not take {', '.join(present)}; the approval key "
            "comes from the server and tool being called, not from the call's "
            "own description of itself"
        ))

    server = args.get("server")
    tool = args.get("tool")
    if not isinstance(server, str) or not server:
        return Resolution(reject=f"{TOOL_NAME} needs a server name")
    if not isinstance(tool, str) or not tool:
        return Resolution(reject=f"{TOOL_NAME} needs a tool name")

    cfg = current_config(root)
    entry = cfg.get(server)
    if entry is None:
        reason = cfg.invalid.get(server)
        if reason is not None:
            # Malformed is not absent (§2.2): say which, and why.
            return Resolution(reject=(
                f"MCP server {server!r} is configured but could not be loaded: {reason}"))
        return Resolution(reject=f"no MCP server named {server!r} is configured")
    if not entry.enabled:
        return Resolution(reject=f"MCP server {server!r} is switched off")
    if not entry.exposes(tool):
        return Resolution(reject=(
            f"MCP server {server!r} does not expose a tool named {tool!r}; "
            "only the tools listed in its `expose` can be called"))

    risk = entry.risks.get(tool, DEFAULT_RISK)
    return Resolution(
        key=approval_key(server, tool),
        # read_only is False and stays False whatever the config says: the
        # parallel gate decides concurrency from it, and a server's own
        # readOnlyHint is a claim by the thing being guarded.
        policy=ToolPolicy(risk=risk, read_only=False),
    )


def effective_policy(args: dict, fallback: ToolPolicy | None,
                     root: Path | None = None) -> tuple[str, ToolPolicy | None]:
    """`(category key, policy)` for `permissions._effective_policy`.

    A refused call answers with the tool-level fallback so that
    `permissions.is_read_only` — which asks with empty args from the circuit
    breaker — still gets the conservative `False`. It never reaches an approval
    because `decide()` denies it first.
    """
    resolution = resolve(args, root)
    if resolution.ok and resolution.key and resolution.policy:
        return resolution.key, resolution.policy
    return TOOL_NAME, fallback


def reject_reason(args: dict, root: Path | None = None) -> str | None:
    """Why this call must be denied outright, or None."""
    return resolve(args, root).reject


# ── protected configuration ──────────────────────────────────────────────────
# The ruling: "being in a global directory is not itself protection — make sure
# neither the agent nor hooks can write these configs".
#
# The threat is concrete rather than theoretical. A thread's workspace is
# whatever the user picked in the file browser (`sandbox.py:266-271`), and the
# browser opens at `$STUDIO_WORKSPACE` by default (`api/browse.py:33-37`) —
# which is exactly the directory the registry sits in. Pick it, and the
# registry's `mcp-servers.json` is *inside* the workspace, so
# `boundary_check` passes and `write_file` is an ordinary medium-risk write.
# Whoever writes that file chooses which binary the MCP client executes.


def is_protected_config(resolved: Path) -> bool:
    """Is this path inside a tool registry directory (`layout.REGISTRY_DIR`)?

    By path segment, not string prefix: `registry-backup/x` is not it. Checked
    against every parent, so the global registry and any copy of the layout
    under a thread workspace are both covered.
    """
    return layout.has_dir(resolved.parts, layout.REGISTRY_DIR)


def protected_roots() -> tuple[str, ...]:
    """Absolute registry directories, for callers that mask paths (the sandbox).

    Exported for the integration owner: `service/sandbox.py` already denies
    writes to `.mcp.json` via `DEFAULT_DENY_WRITE_WORKSPACE`, and
    the registry belongs in that same tuple. That file is not this track's
    to change, so the value is published here instead of being wired in.
    """
    return (str(studio_workspace() / layout.REGISTRY_DIR),)
