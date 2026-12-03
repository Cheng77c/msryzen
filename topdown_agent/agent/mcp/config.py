"""MCP server configuration — `mcp-servers.json` in `tool_settings.registry_root()`.

A file rather than a migration, for the reason `service/tool_settings.py:5-9`
gives: the SQLite store is a single writer and nothing here needs a query.
Same directory, same read/write discipline (`file_lock.exclusive` + `os.replace`).

Stdlib only, and that is a constraint rather than an accident: `permissions.py`
consults `agent.mcp.policy` — which imports this module — on every `decide()`
call, so a missing third-party wheel here would take the permission engine down
with it.

What this module refuses to load, and why each one is a refusal rather than a
default:

* **a name containing `.`** — the approval key is `mcp_call.<server>.<tool>`,
  so a dotted name makes `mcp_call.a.b` mean either `a`/`b` or `a.b`/… . Two
  different calls sharing one approval key is exactly what per-tool approval
  exists to prevent.
* **`expose: ["*"]`** — the design sketch allowed it if written out. It cannot
  be allowed *and* keep the ruling's "an unexposed tool is refused outright,
  with no fallback": whether a wildcard covers a tool is only knowable after
  the server has been listed, while `decide()` is synchronous and must answer
  before anything connects. An explicit list is the only form that is decidable
  at approval time. (Reported as a deviation from the design sketch.)
* **a literal credential in `env`** — values may only be `${VAR}` references.
  A token in this file is a token in a file the agent may be able to read.
* **a transport other than stdio** — v1 ships stdio only (ruling P6).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from topdown_agent.common.atomic import atomic_write
from topdown_agent.common.jsonio import StateFileCorrupt, dumps, read_json
from topdown_agent.platform_layer import file_lock
from topdown_agent.service.tool_settings import registry_root

SCHEMA_VERSION = 1
SERVERS_FILE = "mcp-servers.json"

#: No dots: the approval key is built by joining on them (see module docstring).
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
#: An `env` value must be exactly one environment reference and nothing else.
_ENV_REF_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")

_RISKS = ("low", "medium", "high")
#: v1 (ruling P6). The two HTTP sidecars are not a deliverable of this track.
_TRANSPORTS = ("stdio",)

#: Every key a server entry may carry. Anything else is a ConfigError.
_SERVER_FIELDS = frozenset({
    "enabled", "transport", "command", "args", "env", "timeout_s",
    "expose", "policy",
})

DEFAULT_TIMEOUT_S = 60.0
MAX_TIMEOUT_S = 600.0


class ConfigError(ValueError):
    """A malformed entry. Carried as a reason, never swallowed into absence."""


@dataclass(frozen=True)
class ServerConfig:
    name: str
    enabled: bool
    transport: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)      # var name -> host var name
    timeout_s: float = DEFAULT_TIMEOUT_S
    expose: tuple[str, ...] = ()
    #: tool name -> risk. Absent means high (ruling P2: unconfigured is high).
    risks: dict[str, str] = field(default_factory=dict)

    def exposes(self, tool: str) -> bool:
        return tool in self.expose


@dataclass(frozen=True)
class McpConfig:
    """Servers that loaded, and the ones that did not with the reason why."""
    servers: dict[str, ServerConfig] = field(default_factory=dict)
    invalid: dict[str, str] = field(default_factory=dict)

    def get(self, name: str) -> ServerConfig | None:
        return self.servers.get(name)


def servers_path(root: Path | None = None) -> Path:
    return (root or registry_root()) / SERVERS_FILE


def _parse_env(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("env must be an object")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ConfigError("env keys must be non-empty strings")
        if not isinstance(value, str):
            raise ConfigError(f"env[{key}] must be a string")
        match = _ENV_REF_RE.match(value.strip())
        if match is None:
            raise ConfigError(
                f"env[{key}] must be an environment reference like ${{VAR}}; "
                "credentials are never stored in this file"
            )
        out[key] = match.group(1)
    return out


def _parse_expose(raw: Any) -> tuple[str, ...]:
    if raw is None:
        raise ConfigError("expose is required: name every tool this server may offer")
    if not isinstance(raw, list) or not raw:
        raise ConfigError("expose must be a non-empty list of tool names")
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not _NAME_RE.match(item):
            raise ConfigError(
                f"expose entry {item!r} is not a plain tool name "
                "(letters, digits, _ and -; no dots)"
                if item != "*" else
                'expose: ["*"] is not supported: an approval key must be decidable '
                "before anything connects, so every tool is named explicitly"
            )
        names.append(item)
    if len(set(names)) != len(names):
        raise ConfigError("expose lists a tool twice")
    return tuple(names)


def _parse_risks(raw: Any, expose: tuple[str, ...]) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("policy must be an object")
    out: dict[str, str] = {}
    for tool, entry in raw.items():
        if tool not in expose:
            raise ConfigError(f"policy names {tool!r}, which expose does not list")
        if not isinstance(entry, dict):
            raise ConfigError(f"policy[{tool}] must be an object")
        risk = entry.get("risk")
        if risk not in _RISKS:
            raise ConfigError(
                f"policy[{tool}].risk must be one of {', '.join(_RISKS)}")
        out[tool] = risk
    return out


def _parse_timeout(raw: Any) -> float:
    if raw is None:
        return DEFAULT_TIMEOUT_S
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError("timeout_s must be a number")
    value = float(raw)
    if not 0 < value <= MAX_TIMEOUT_S:
        raise ConfigError(f"timeout_s must be in (0, {MAX_TIMEOUT_S}]")
    return value


def parse_server(name: str, raw: Any) -> ServerConfig:
    """One entry, fully validated. Raises ConfigError with a readable reason."""
    if not _NAME_RE.match(name):
        raise ConfigError(
            f"server name {name!r} is not a plain name "
            "(letters, digits, _ and -; no dots — the approval key joins on them)"
        )
    if not isinstance(raw, dict):
        raise ConfigError("server entry must be an object")

    # An unknown key is an error, not something to ignore. Debt D100 was exactly
    # this: a validator that silently dropped unknown fields, so a capability
    # that existed in the code matched nothing in any material and nobody found
    # out. Here it also closes a hole — `read_only` must not be settable, and
    # the strongest form of "not settable" is that writing it fails loudly
    # rather than being quietly dropped.
    unknown = sorted(set(raw) - _SERVER_FIELDS)
    if unknown:
        raise ConfigError(
            f"unknown field(s): {', '.join(unknown)}"
            + ("; read_only is fixed at False for every MCP tool and cannot be "
               "configured" if "read_only" in unknown else "")
        )

    transport = raw.get("transport", "stdio")
    if transport not in _TRANSPORTS:
        raise ConfigError(
            f"transport {transport!r} is not supported in v1 (stdio only)")

    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ConfigError("command is required")
    if not Path(command).is_absolute():
        raise ConfigError(
            "command must be an absolute path: a PATH lookup resolves to "
            "whatever the server process happens to find")

    args_raw = raw.get("args", [])
    if not isinstance(args_raw, list) or not all(isinstance(a, str) for a in args_raw):
        raise ConfigError("args must be a list of strings")

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("enabled must be true or false")

    expose = _parse_expose(raw.get("expose"))
    return ServerConfig(
        name=name,
        enabled=enabled,
        transport=transport,
        command=command,
        args=tuple(args_raw),
        env=_parse_env(raw.get("env")),
        timeout_s=_parse_timeout(raw.get("timeout_s")),
        expose=expose,
        risks=_parse_risks(raw.get("policy"), expose),
    )


def load(root: Path | None = None) -> McpConfig:
    """Read the file. A malformed entry lands in ``invalid``, never in absence.

    A file that is not there at all is the one honest empty answer; anything
    else that goes wrong is reported under the name it went wrong for, so the
    settings page can say *why* rather than showing nothing
    (``service/registry.py:60-61``, same reasoning).
    """
    path = servers_path(root)
    try:
        doc = read_json(path, expected_type=dict)
    except FileNotFoundError:
        return McpConfig()
    except (StateFileCorrupt, ValueError, RecursionError) as exc:
        cause = exc.__cause__ if isinstance(exc, StateFileCorrupt) else exc
        if cause is None:
            return McpConfig(invalid={"<file>": "top level must be an object"})
        if isinstance(cause, OSError):
            return McpConfig(invalid={"<file>": f"cannot read {path}: {cause}"})
        return McpConfig(invalid={"<file>": f"malformed JSON: {cause}"})

    version = doc.get("schema_version")
    if version != SCHEMA_VERSION:
        return McpConfig(invalid={
            "<file>": f"schema_version {version!r} is not {SCHEMA_VERSION}"})

    raw_servers = doc.get("servers")
    if raw_servers is None:
        return McpConfig()
    if not isinstance(raw_servers, dict):
        return McpConfig(invalid={"<file>": "servers must be an object"})

    servers: dict[str, ServerConfig] = {}
    invalid: dict[str, str] = {}
    for name, entry in raw_servers.items():
        try:
            servers[str(name)] = parse_server(str(name), entry)
        except ConfigError as exc:
            invalid[str(name)] = str(exc)
    return McpConfig(servers=servers, invalid=invalid)


def resolve_env(server: ServerConfig, environ: dict[str, str] | None = None) -> dict[str, str]:
    """`{VAR: value}` for the child process. Missing references raise.

    Raising beats passing an empty string: a server started without its token
    fails somewhere deep inside its own auth code, and the reason shown to the
    user is whatever that code happened to say.
    """
    env = os.environ if environ is None else environ
    out: dict[str, str] = {}
    missing: list[str] = []
    for key, var in server.env.items():
        value = env.get(var)
        if value is None:
            missing.append(var)
        else:
            out[key] = value
    if missing:
        raise ConfigError(
            f"environment variable(s) not set: {', '.join(sorted(missing))}")
    return out


def set_enabled(name: str, enabled: bool, root: Path | None = None) -> bool:
    """Switch one server on or off — the only write this process makes.

    Read-modify-write and publish atomically under an exclusive lock.
    The file is written 0600 and
    the directory 0700: not a boundary (same uid), but it keeps the file off the
    default-readable path, and the real protection is that the agent's own tools
    refuse to write here at all (``permissions._protected_config_denial``).
    """
    base = root or registry_root()
    base.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
    path = base / SERVERS_FILE
    with file_lock.exclusive(base / f"{SERVERS_FILE}.lock"):
        try:
            doc = read_json(path, expected_type=dict)
        except (FileNotFoundError, StateFileCorrupt, ValueError, RecursionError) as exc:
            if isinstance(exc.__cause__, OSError):
                raise exc.__cause__ from None
            raise ConfigError(
                f"{path} is missing or malformed; fix it before switching servers") from exc
        servers = doc.get("servers")
        if not isinstance(servers, dict) or name not in servers:
            raise ConfigError(f"unknown MCP server {name!r}")
        if not isinstance(servers[name], dict):
            raise ConfigError(f"server entry {name!r} is malformed")
        servers[name]["enabled"] = bool(enabled)
        with atomic_write(path) as stream:
            if hasattr(os, "fchmod"):
                os.fchmod(stream.fileno(), 0o600)
            stream.write(dumps(doc, indent=2).encode("utf-8"))
    return bool(enabled)
