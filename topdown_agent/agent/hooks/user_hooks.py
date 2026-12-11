"""User hooks — `hooks.json` in the tool registry, `tool_settings.registry_root()` (M6 §4).

Five events (`agent.hooks.GATE_EVENTS`), one command per hook, run in the same
bwrap sandbox the agent's own `bash` gets. A hook may **refuse** an action; it
may never **permit** one.

What this module is, and what it is deliberately not
----------------------------------------------------
It is an **optional extra check**. It is not a security boundary, and the code
says so in the one place it counts: a hook that times out, crashes, or returns
nonsense does **not** block — the action goes through and a warning is logged
(§4.6, and the M6 P3 ruling that follows from it). So:

* anything that must *never* happen belongs in `agent/permissions.py`, which
  fails closed, not here;
* no wording anywhere may promise that configuring a hook guarantees an
  operation cannot occur — with a best-effort runner that is a false promise;
* a `PostToolUse` block undoes nothing. The tool already ran. All a block does
  there is attach a note to the result the model reads.

Three rules keep a hook from becoming a way to *widen* what the agent may do:

1. **Only `deny` is honoured.** `permissionDecision: "allow"` / `"ask"` are
   ignored with a warning (R8), and `updatedInput` is not supported at all, so
   a hook cannot swap the arguments of a call the user has just approved.
2. **The config lives in the tool registry**, which the agent cannot write:
   `permissions._protected_config_denial` refuses the file-tool route and
   `sandbox.DEFAULT_DENY_WRITE_WORKSPACE` masks the bash route. A per-thread
   workspace copy is never read — that directory *is* agent-writable.
3. **Enabling is a content approval, not a switch.** Approving stores a digest
   of what was approved (the command, the matcher, the timeout, the SHA-256 of
   every script the command names by absolute path, and the sandbox profile it
   will run under), and the digest is re-checked before every single run. Edit
   any of it and the hook stops running until a person approves it again.

Rule 3 is why the switch is not a boolean in the config file. A boolean answers
"did someone turn this on", and that is the wrong question: the command string
can stay byte-identical while the script it calls is replaced underneath it.

Known limits of the pin, written down rather than implied:

* A script named by a **relative** path is not pinned — its absolute location
  depends on the thread workspace, which differs per thread. Use absolute paths.
  `GET /api/extensions/hooks` reports which scripts a hook pins, so "pinned
  nothing" is visible rather than assumed.
* A hook that fetches code at run time cannot be pinned at all, so
  `"network": true` is **refused** here (a deviation from the §4.6 sketch,
  which allowed it): v1 runs every hook offline.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import shlex
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any

from topdown_agent.agent.hooks import (
    BLOCKING_EVENTS,
    CONTEXT_EVENTS,
    GATE_EVENTS,
    TOOL_EVENTS,
    GateContext,
    GateOutcome,
)
from topdown_agent.common.atomic import atomic_write
from topdown_agent.common.jsonio import StateFileCorrupt, dumps, read_json
from topdown_agent.platform_layer import file_lock, proc
from topdown_agent.service import sandbox
from topdown_agent.service.tool_settings import REGISTRY_DIRNAME, registry_root

_log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
HOOKS_FILE = "hooks.json"
TRUST_FILE = "hooks-trust.json"

#: Bumped when anything about *how* a hook is executed changes (the argv the
#: sandbox builds, the payload shape, the protocol). Every stored approval is
#: invalidated by the bump, because the thing the user approved is no longer the
#: thing that would run.
RUNTIME_VERSION = 1

DEFAULT_TIMEOUT_S = 30      # Claude Code's UserPromptSubmit default
MAX_TIMEOUT_S = 600
#: Per stream. A hook talks in a few hundred bytes; past this it is malfunctioning.
MAX_OUTPUT_BYTES = 64 * 1024
#: What one hook may add to the prompt. The cap is the point: this text is
#: written into the model's context every turn the hook fires.
MAX_CONTEXT_CHARS = 8_000
_CHUNK_BYTES = 32 * 1024
_REAP_TIMEOUT_S = 10

_HOOK_FIELDS = frozenset({"type", "command", "timeout", "network"})
_GROUP_FIELDS = frozenset({"matcher", "hooks"})
_DOC_FIELDS = frozenset({"schema_version", "disableAllHooks", "hooks"})


class ConfigError(ValueError):
    """A malformed entry. Carried as a reason, never swallowed into absence."""


# ── configuration ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HookEntry:
    hook_id: str
    event: str
    #: "" = every tool. Matched with `re.fullmatch`, which makes the three forms
    #: the design asks for one rule: `bash`, `bash|write_file`, `mcp_.*`.
    matcher: str
    command: str
    timeout_s: int
    #: Absolute paths the command names that exist as regular files, sorted.
    scripts: tuple[str, ...] = ()

    def matches(self, tool_name: str | None) -> bool:
        if self.event not in TOOL_EVENTS or not self.matcher:
            return True
        if tool_name is None:
            return False
        return re.fullmatch(self.matcher, tool_name) is not None


def hooks_path(root: Path | None = None) -> Path:
    return (root or registry_root()) / HOOKS_FILE


def trust_path(root: Path | None = None) -> Path:
    return (root or registry_root()) / TRUST_FILE


def _referenced_scripts(command: str, *, windows: bool | None = None) -> tuple[str, ...]:
    """Absolute script paths in *command* that exist as regular files, sorted."""
    is_win = (os.name == "nt") if windows is None else windows
    try:
        tokens = shlex.split(command, posix=not is_win)
    except ValueError:
        tokens = command.split()
    found = set()
    for raw in tokens:
        tok = raw[1:-1] if is_win and len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"') else raw
        if not (PureWindowsPath(tok).is_absolute() if is_win else tok.startswith("/")):
            continue
        try:
            if Path(tok).is_file():
                found.add(os.path.realpath(tok))
        except OSError:
            continue
    return tuple(sorted(found))


def _parse_timeout(raw: Any) -> int:
    if raw is None:
        return DEFAULT_TIMEOUT_S
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigError("timeout must be a number of seconds")
    value = int(raw)
    if not 0 < value <= MAX_TIMEOUT_S:
        raise ConfigError(f"timeout must be in (0, {MAX_TIMEOUT_S}]")
    return value


def make_hook_id(event: str, matcher: str, command: str) -> str:
    """Stable across edits of *other* entries, and different after an edit of
    this one — so an edited hook cannot inherit the approval of what it was."""
    digest = hashlib.sha256(f"{event}\x00{matcher}\x00{command}".encode()).hexdigest()
    return f"{event}:{digest[:12]}"


def parse_hook(event: str, matcher: str, raw: Any) -> HookEntry:
    if not isinstance(raw, dict):
        raise ConfigError("a hook must be an object")
    # An unknown key is an error rather than something to drop (the D100
    # lesson): a field that silently means nothing is indistinguishable from a
    # field that works, and here one of them would be a permission claim.
    unknown = sorted(set(raw) - _HOOK_FIELDS)
    if unknown:
        raise ConfigError(f"unknown field(s): {', '.join(unknown)}")
    if raw.get("type") != "command":
        raise ConfigError('type must be "command" (v1 runs nothing else)')
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ConfigError("command is required")
    if raw.get("network", False) is not False:
        raise ConfigError(
            "network must be false: a hook that can fetch code at run time "
            "cannot be pinned by the digest its approval is stored as, so v1 "
            "runs every hook offline"
        )
    return HookEntry(
        hook_id=make_hook_id(event, matcher, command),
        event=event,
        matcher=matcher,
        command=command,
        timeout_s=_parse_timeout(raw.get("timeout")),
        scripts=_referenced_scripts(command),
    )


def _parse_matcher(event: str, raw: Any) -> str:
    if raw is None or raw == "*":
        return ""
    if not isinstance(raw, str):
        raise ConfigError("matcher must be a string")
    if event not in TOOL_EVENTS:
        raise ConfigError(
            f"{event} has no tool name to match, so a matcher here would match "
            "nothing while looking like it matched everything; remove it"
        )
    try:
        re.compile(raw)
    except re.error as exc:
        raise ConfigError(f"matcher is not a valid regular expression: {exc}") from exc
    return raw


@dataclass(frozen=True)
class HooksConfig:
    entries: tuple[HookEntry, ...] = ()
    #: label -> reason. A malformed entry is reported under a label, never as
    #: absence (`service/registry.py:60-61`, same reasoning).
    invalid: dict[str, str] = field(default_factory=dict)
    disable_all: bool = False
    #: hook_id -> approved digest, from the trust file.
    trusted: dict[str, str] = field(default_factory=dict)

    def for_event(self, event: str) -> list[HookEntry]:
        return [e for e in self.entries if e.event == event]

    def get(self, hook_id: str) -> HookEntry | None:
        return next((e for e in self.entries if e.hook_id == hook_id), None)

    def trust_state(self, entry: HookEntry) -> str:
        """`trusted` / `stale` / `unapproved` — and `stale` is not `unapproved`.

        Telling them apart is the whole point of storing a digest: "you turned
        this on and then something changed" is a different message from "nobody
        ever turned this on", and collapsing them would hide the edit.
        """
        stored = self.trusted.get(entry.hook_id)
        if stored is None:
            return "unapproved"
        return "trusted" if stored == digest_of(entry) else "stale"


def parse_document(doc: Any) -> HooksConfig:
    if not isinstance(doc, dict):
        return HooksConfig(invalid={"<file>": "top level must be an object"})
    unknown = sorted(set(doc) - _DOC_FIELDS)
    if unknown:
        return HooksConfig(invalid={"<file>": f"unknown field(s): {', '.join(unknown)}"})
    if doc.get("schema_version") != SCHEMA_VERSION:
        return HooksConfig(invalid={
            "<file>": f"schema_version {doc.get('schema_version')!r} is not {SCHEMA_VERSION}"})
    disable_all = doc.get("disableAllHooks", False)
    if not isinstance(disable_all, bool):
        return HooksConfig(invalid={"<file>": "disableAllHooks must be true or false"})

    raw_hooks = doc.get("hooks")
    if raw_hooks is None:
        return HooksConfig(disable_all=disable_all)
    if not isinstance(raw_hooks, dict):
        return HooksConfig(invalid={"<file>": "hooks must be an object"},
                           disable_all=disable_all)

    entries: list[HookEntry] = []
    invalid: dict[str, str] = {}
    for event, groups in raw_hooks.items():
        if event not in GATE_EVENTS:
            invalid[str(event)] = (
                f"{event!r} is not one of the events this version fires "
                f"({', '.join(GATE_EVENTS)})")
            continue
        if not isinstance(groups, list):
            invalid[str(event)] = "each event maps to a list of matcher groups"
            continue
        for i, group in enumerate(groups):
            label = f"{event}[{i}]"
            try:
                if not isinstance(group, dict):
                    raise ConfigError("a matcher group must be an object")
                unknown_g = sorted(set(group) - _GROUP_FIELDS)
                if unknown_g:
                    raise ConfigError(f"unknown field(s): {', '.join(unknown_g)}")
                matcher = _parse_matcher(event, group.get("matcher"))
                raw_list = group.get("hooks")
                if not isinstance(raw_list, list) or not raw_list:
                    raise ConfigError("hooks must be a non-empty list")
                for j, raw in enumerate(raw_list):
                    try:
                        entries.append(parse_hook(event, matcher, raw))
                    except ConfigError as exc:
                        invalid[f"{label}.hooks[{j}]"] = str(exc)
            except ConfigError as exc:
                invalid[label] = str(exc)
    return HooksConfig(entries=tuple(entries), invalid=invalid, disable_all=disable_all)


def _read_json(path: Path) -> tuple[Any, str | None]:
    try:
        return read_json(path, missing_ok=True, expected_type=dict), None
    except StateFileCorrupt as exc:
        cause = exc.__cause__
        if cause is None:
            return None, "top level must be an object"
        if isinstance(cause, OSError):
            return None, f"cannot read {path}: {cause}"
        return None, f"malformed JSON: {cause}"
    except (ValueError, RecursionError) as exc:
        return None, f"malformed JSON: {exc}"


def _read_trust(root: Path | None = None) -> dict[str, str]:
    doc, err = _read_json(trust_path(root))
    if err is not None:
        # An unreadable trust file means nothing is trusted. Fail-safe in the
        # only direction available: hooks stop running, they do not start.
        _log.warning("hook trust file unusable (%s); no hook will run", err)
        return {}
    if not isinstance(doc, dict):
        return {}
    approved = doc.get("trusted")
    if not isinstance(approved, dict):
        return {}
    return {str(k): str(v.get("digest", "")) for k, v in approved.items()
            if isinstance(v, dict)}


# Parsing is pure, so the only thing worth caching is the file read + parse, and
# the only honest cache key is what the filesystem says changed.
_cache: tuple[Any, HooksConfig] | None = None


def _stat_key(path: Path) -> tuple | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def load(root: Path | None = None) -> HooksConfig:
    """Read both files and merge them. **Blocking — call it in a thread.**"""
    global _cache
    base = root or registry_root()
    key = (str(base), _stat_key(hooks_path(root)), _stat_key(trust_path(root)),
           sandbox.profile())
    if _cache is not None and _cache[0] == key:
        return _cache[1]

    doc, err = _read_json(hooks_path(root))
    if err is not None:
        cfg = HooksConfig(invalid={"<file>": err})
    elif doc is None:
        cfg = HooksConfig()
    else:
        cfg = parse_document(doc)
    if cfg.entries:
        cfg = HooksConfig(entries=cfg.entries, invalid=cfg.invalid,
                          disable_all=cfg.disable_all, trusted=_read_trust(root))
    _cache = (key, cfg)
    return cfg


def reset_cache() -> None:
    global _cache
    _cache = None


# ── trust ────────────────────────────────────────────────────────────────────

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
    except OSError as exc:
        # A script that vanished is a change like any other: the digest moves,
        # so the approval stops matching and the hook stops running.
        return f"unreadable:{exc.errno}"
    return h.hexdigest()


def trust_material(entry: HookEntry) -> dict[str, Any]:
    """Everything the approval is an approval *of*.

    The sandbox profile is in here because `desktop` runs the command as an
    ordinary child of this process with no filesystem isolation at all. A hook
    approved under bwrap is not the same hook when the profile flips.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "runtime_version": RUNTIME_VERSION,
        "sandbox_profile": sandbox.profile(),
        "event": entry.event,
        "matcher": entry.matcher,
        "command": entry.command,
        "timeout_s": entry.timeout_s,
        "scripts": {p: _sha256_file(p) for p in entry.scripts},
    }


def digest_of(entry: HookEntry) -> str:
    blob = json.dumps(trust_material(entry), sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()


def set_enabled(hook_id: str, enabled: bool, root: Path | None = None) -> dict[str, Any]:
    """Approve (or revoke) one hook. **Blocking — call it in a thread.**

    Approving writes the digest of what was approved. Revoking deletes the
    record; there is no "off" state to store, because an absent approval and a
    revoked one mean exactly the same thing to the runner.
    """
    cfg = load(root)
    entry = cfg.get(hook_id)
    if entry is None:
        raise ConfigError(f"unknown hook {hook_id!r}")

    base = root or registry_root()
    base.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(base, 0o700)
    except OSError:
        pass
    path = base / TRUST_FILE
    digest = digest_of(entry) if enabled else ""
    with file_lock.exclusive(base / f"{TRUST_FILE}.lock"):
        try:
            doc = read_json(path, missing_ok=True, expected_type=dict) or {}
        except (StateFileCorrupt, ValueError, RecursionError) as exc:
            cause = exc.__cause__
            if isinstance(cause, OSError):
                raise cause from None
            if isinstance(cause, UnicodeDecodeError):
                raise ConfigError(f"{path} is malformed; fix it before switching hooks") from exc
            doc = {}
        approved = doc.get("trusted")
        if not isinstance(approved, dict):
            approved = {}
        if enabled:
            approved[hook_id] = {
                "digest": digest,
                "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        else:
            approved.pop(hook_id, None)
        doc["schema_version"] = SCHEMA_VERSION
        doc["trusted"] = approved
        with atomic_write(path) as stream:
            if hasattr(os, "fchmod"):
                os.fchmod(stream.fileno(), 0o600)
            stream.write(dumps(doc, indent=2).encode("utf-8"))
    reset_cache()
    return {"id": hook_id, "enabled": bool(enabled), "digest": digest or None}


def unpinned_note(entry: HookEntry) -> str | None:
    """Why this hook's approval may be weaker than it looks, or None.

    Shown in the settings page rather than kept in a docstring: a user deciding
    whether to enable something needs to know what the approval does not cover.
    """
    protected = str(registry_root())
    outside = [p for p in entry.scripts if not p.startswith(protected + os.sep)]
    notes = []
    if not entry.scripts:
        notes.append(
            "命令未引用任何可定位的脚本文件，本次批准只锁定命令文本本身")
    if outside:
        notes.append(
            f"以下脚本不在 {REGISTRY_DIRNAME} 目录内，内容被改动后本钩子将自动停用并需要"
            "重新批准：" + "、".join(outside))
    return "；".join(notes) or None


# ── execution ────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class HookRun:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    #: Set when the command could not be started at all.
    error: str | None = None


async def _read_capped(stream, kill) -> tuple[bytes, bool]:
    """Read one stream up to the cap, killing the command if it overruns.

    Killing from in here rather than after both readers have returned is not a
    tidiness choice. Stop reading a full pipe and the writer blocks in it for
    ever, so the *other* reader never reaches EOF and a runaway command turns
    into a hang that only the timeout ends — measured: `yes` produced an empty
    result and a 30 s stall until the kill moved to this point.
    """
    buf = bytearray()
    while True:
        chunk = await stream.read(_CHUNK_BYTES)
        if not chunk:
            return bytes(buf), False
        buf.extend(chunk)
        if len(buf) > MAX_OUTPUT_BYTES:
            kill()
            return bytes(buf[:MAX_OUTPUT_BYTES]), True


async def _drain(stream) -> None:
    while await stream.read(_CHUNK_BYTES):
        pass


async def _terminate(handle: proc.ProcessHandle) -> None:
    """End a hook that overran — its whole tree — and make sure it is reaped.

    Draining to EOF meanwhile is not optional — `bash_ops._terminate` has the
    measurement: asyncio's `Process.wait()` does not complete while the output
    pipes are still connected, so `kill(); await wait()` deadlocks.
    """
    stop = asyncio.ensure_future(handle.stop())
    with suppress(asyncio.TimeoutError, ValueError):
        await asyncio.wait_for(
            asyncio.gather(_drain(handle.stdout), _drain(handle.stderr)),
            timeout=_REAP_TIMEOUT_S)
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(asyncio.shield(stop), timeout=_REAP_TIMEOUT_S)


def _plan_argv(command: str, workspace: str, empty_dir: str | None,
               thread_id: str | None = None) -> tuple[list[str], list[str]]:
    """The argv, built exactly as the agent's own `bash` builds it.

    Same builder, same arguments — a hook is external code and must not get a
    wider sandbox than the model's shell. The one argument pinned rather than
    passed through is `allow_network=False`.

    Returns the mount points to release afterwards along with it: bwrap creates
    the directories it masks, on the host, and they have to be claimed BEFORE
    the run — once it is over they are indistinguishable from files the command
    itself made (`bash_ops.py:240-243`). Skipping this is what leaves an empty
    `.git` behind and makes every host-side git command say "not a repository".
    """
    if sandbox.is_desktop():
        return sandbox.build_direct_argv(command=command, cwd=workspace), []
    bwrap = sandbox.check_sandbox()
    tmp_dir = sandbox.session_tmp_dir(workspace, thread_id)
    allow_write = [workspace]
    deny_write = list(sandbox.DEFAULT_DENY_WRITE)
    mount_points = sandbox.lease_mount_points(
        allow_write=allow_write, deny_write=deny_write, package_dir=None,
        tmp_dir=tmp_dir,
    )
    try:
        argv = sandbox.build_bwrap_argv(
            bwrap=bwrap,
            command=command,
            allow_write=allow_write,
            deny_read=sandbox.default_deny_read(),
            deny_write=deny_write,
            cwd=workspace,
            unshare_pid=True,
            fresh_proc=sandbox.fresh_proc_mountable(bwrap),
            allow_network=False,
            package_dir=None,
            empty_dir=empty_dir,
            tmp_dir=tmp_dir,
            thread_workspace_root=sandbox.thread_workspace_root(),
        )
        sandbox.lease_tmp_mount_points(mount_points, argv, tmp_dir=tmp_dir,
                                       allow_write=allow_write)
    except BaseException:
        sandbox.release_mount_points(mount_points)
        raise
    return argv, mount_points


async def run_hook_command(
    command: str, *, workspace: str, timeout_s: int, payload: dict[str, Any], thread_id: str | None = None
) -> HookRun:
    """Run one hook and report what happened. Never raises.

    stdout and stderr are kept apart here, unlike `bash_ops.run_sandboxed` which
    merges them: the protocol reads a decision off stdout and a reason off
    stderr, so merging them would make a hook's own debug print look like its
    answer.
    """
    empty_dir = None
    try:
        if not sandbox.is_desktop():
            empty_dir = await sandbox.prepare_empty_dir()
        argv, mount_points = await sandbox.plan_with_mount_cleanup(
            lambda: _plan_argv(command, workspace, empty_dir, thread_id=thread_id))
    except (sandbox.SandboxUnavailable, sandbox.SandboxConfigError, OSError) as exc:
        return HookRun(None, "", "", error=str(exc))

    try:
        spawn_argv, spawn_env = sandbox.spawn_args(argv)
    except OSError as exc:
        await asyncio.to_thread(sandbox.release_mount_points, mount_points)
        return HookRun(None, "", "", error=str(exc))
    try:
        return await _spawn(spawn_argv, payload, timeout_s=timeout_s,
                            env=dict(os.environ) if spawn_env is None else spawn_env,
                            cwd=workspace)
    finally:
        await asyncio.to_thread(sandbox.release_mount_points, mount_points)


async def _spawn(argv: list[str], payload: dict[str, Any], *, timeout_s: int,
                 env: dict[str, str], cwd: str) -> HookRun:
    """One hook as a TASK of `platform_layer.proc`: its own group, so an overrun
    ends everything it started. Closing its stdin after the payload is the
    protocol, not a cancellation: the control channel is a separate one
    (design §3)."""
    blob = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    try:
        handle = await proc.spawn(
            proc.Kind.TASK, argv, env=env, cwd=cwd,
            stdin=proc.PIPE, stdout=proc.PIPE, stderr=proc.PIPE,
            # An overrun is killed, not asked to leave (the old `proc.kill()`).
            kill_grace_seconds=0,
        )
    except OSError as exc:
        return HookRun(None, "", "", error=str(exc))

    stopping: list[asyncio.Future] = []

    def _kill() -> None:
        if not stopping:
            stopping.append(asyncio.ensure_future(handle.stop()))

    async def _pump() -> tuple[bytes, bool, bytes, bool]:
        try:
            handle.stdin.write(blob)
            await handle.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # a hook that ignores its stdin is allowed to
        finally:
            handle.stdin.close()
        (out, out_over), (err, err_over) = await asyncio.gather(
            _read_capped(handle.stdout, _kill), _read_capped(handle.stderr, _kill))
        return out, out_over, err, err_over

    overflow = False
    exit_code: int | None = None
    try:
        out, out_over, err, err_over = await asyncio.wait_for(_pump(), timeout=timeout_s)
        overflow = out_over or err_over
        if overflow:
            await _terminate(handle)
        else:
            try:
                outcome = await asyncio.wait_for(handle.wait(), timeout=_REAP_TIMEOUT_S)
                exit_code = outcome.exit_code
            except asyncio.TimeoutError:
                await _terminate(handle)
    except asyncio.TimeoutError:
        await _terminate(handle)
        return HookRun(None, "", "", timed_out=True)
    if exit_code is None:
        exit_code = handle.returncode

    text_out = out.decode("utf-8", errors="replace")
    text_err = err.decode("utf-8", errors="replace")
    if overflow:
        return HookRun(
            exit_code, text_out, text_err,
            error=f"output exceeded {MAX_OUTPUT_BYTES} bytes and was killed")
    return HookRun(exit_code, text_out, text_err)


def build_payload(ctx: GateContext) -> dict[str, Any]:
    """The JSON one hook reads on stdin (§4.6, field names from Codex)."""
    payload: dict[str, Any] = {
        "session_id": ctx.session_id,
        "thread_id": ctx.thread_id,
        "cwd": ctx.cwd,
        "hook_event_name": ctx.event,
        "permission_mode": ctx.permission_mode,
    }
    if ctx.tool_name is not None:
        payload["tool_name"] = ctx.tool_name
        payload["tool_input"] = ctx.tool_input or {}
        payload["tool_use_id"] = ctx.tool_use_id
    if ctx.event == "PostToolUse":
        payload["tool_response"] = ctx.tool_response
    if ctx.event == "UserPromptSubmit":
        payload["prompt"] = ctx.prompt
    if ctx.event == "Stop":
        payload["stop_hook_active"] = ctx.stop_hook_active
    return payload


# ── the exit-code / JSON protocol (§4.2) ─────────────────────────────────────

def _parse_stdout(stdout: str) -> dict[str, Any] | None:
    text = stdout.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None
    try:
        doc = json.loads(text)
    except json.JSONDecodeError:
        return None
    return doc if isinstance(doc, dict) else None


def interpret(event: str, run: HookRun) -> tuple[GateOutcome, list[str]]:
    """Turn one run into a decision plus the warnings a user must be shown.

    Warnings are returned rather than only logged: "the hook asked for
    something this version refuses" has to reach the settings page, or the user
    keeps a hook that they believe is doing something it is not.
    """
    warnings: list[str] = []
    if run.timed_out:
        # Not a block. A hook that hangs must not be able to freeze the agent by
        # hanging — that is the difference between an extra check and a gate.
        return GateOutcome(), [f"{event} hook timed out; the action was not blocked"]
    if run.error is not None:
        return GateOutcome(), [f"{event} hook could not run: {run.error}"]

    doc = _parse_stdout(run.stdout)
    can_block = event in BLOCKING_EVENTS
    block = False
    reason = ""
    additional = None
    system_message = None

    if doc is not None:
        system_message = doc.get("systemMessage") or None
        if doc.get("continue") is False:
            block, reason = True, str(doc.get("stopReason") or "")
        if doc.get("decision") == "block":
            block, reason = True, str(doc.get("reason") or reason)
        if "updatedInput" in doc:
            warnings.append(
                "updatedInput is not supported: a hook may refuse a call but "
                "never rewrite its arguments")
        spec = doc.get("hookSpecificOutput")
        if isinstance(spec, dict):
            if spec.get("hookEventName") != event:
                warnings.append(
                    f"hookSpecificOutput.hookEventName is "
                    f"{spec.get('hookEventName')!r}, not {event!r}; it was ignored")
            else:
                decision = spec.get("permissionDecision")
                if decision == "deny":
                    block = True
                    reason = str(spec.get("permissionDecisionReason") or reason)
                elif decision in ("allow", "ask"):
                    # R8. A hook may only ever narrow what is allowed; letting
                    # it widen would put the permission engine's key in a file
                    # whose whole purpose is to be edited by hand.
                    warnings.append(
                        f"permissionDecision {decision!r} was ignored: hooks can "
                        "only deny, never grant")
                elif decision is not None:
                    warnings.append(f"unknown permissionDecision {decision!r}")
                if "updatedInput" in spec:
                    warnings.append(
                        "hookSpecificOutput.updatedInput is not supported: a hook "
                        "may refuse a call but never rewrite its arguments")
                ctx_text = spec.get("additionalContext")
                if ctx_text:
                    if event in CONTEXT_EVENTS:
                        additional = str(ctx_text)
                    else:
                        warnings.append(
                            f"additionalContext from a {event} hook was dropped: "
                            "only SessionStart and UserPromptSubmit have a prompt "
                            "left to put it in")
    elif run.exit_code == 0 and run.stdout.strip() and event in CONTEXT_EVENTS:
        # Plain text on a context event is the shorthand both other products
        # accept: whatever it printed becomes context.
        additional = run.stdout.strip()

    if run.exit_code == 2:
        # §4.2: the reason is the JSON's `reason`, and stderr only when there is
        # none. A hook that exits 2 without `decision: "block"` is still
        # blocking — the exit code is the decision, the body is only the words.
        block = True
        reason = (reason or str((doc or {}).get("reason") or "").strip()
                  or run.stderr.strip() or "the hook exited 2 without a reason")
    elif run.exit_code not in (0, 2) and run.exit_code is not None:
        warnings.append(
            f"{event} hook exited {run.exit_code}; the action was not blocked"
            + (f" ({run.stderr.strip()[:200]})" if run.stderr.strip() else ""))
        # Everything it printed goes with it. A hook that failed has not shown
        # that the half of its output we could parse is the half it meant.
        block, additional, system_message = False, None, None

    if block and not can_block:
        warnings.append(
            f"a {event} hook asked to block, but there is nothing to stop at "
            "that point; it was recorded and ignored")
        block = False
    if block and not reason:
        reason = "a hook refused this operation without giving a reason"
    if additional and len(additional) > MAX_CONTEXT_CHARS:
        additional = additional[:MAX_CONTEXT_CHARS] + "\n… [context truncated]"
        warnings.append(
            f"additionalContext was truncated to {MAX_CONTEXT_CHARS} characters")
    return (GateOutcome(block=block, reason=reason, additional_context=additional,
                        system_message=system_message), warnings)


# ── the gates ────────────────────────────────────────────────────────────────

#: hook_id -> {at, exit_code, blocked, warnings}. In this process only: the
#: settings page shows "since the server started", which is true, rather than a
#: persisted history nobody asked for.
_last_run: dict[str, dict[str, Any]] = {}


def last_run(hook_id: str) -> dict[str, Any] | None:
    return _last_run.get(hook_id)


def reset_last_runs_for_tests() -> None:
    _last_run.clear()


def make_gate(event: str):
    """One gate per event; it consults the config on every dispatch.

    Reading the file per dispatch rather than at graph build is what makes the
    settings-page switch take effect now instead of at the next restart — the
    same stance `api/extensions.py` takes for MCP servers.
    """

    async def gate(ctx: GateContext) -> GateOutcome:
        try:
            cfg = await asyncio.to_thread(load)
        except Exception as exc:  # noqa: BLE001
            _log.warning("[%s] hooks config unreadable: %s", event, exc)
            return GateOutcome()
        if cfg.disable_all:
            return GateOutcome()
        entries = [e for e in cfg.for_event(event) if e.matches(ctx.tool_name)]
        if not entries:
            return GateOutcome()
        if not ctx.cwd:
            # No workspace, no sandbox to run in. Refusing to run is the only
            # safe reading; running unsandboxed would hand a hook the whole host.
            _log.warning("[%s] %d hook(s) skipped: the thread has no workspace",
                         event, len(entries))
            return GateOutcome()

        contexts: list[str] = []
        messages: list[str] = []
        for entry in entries:
            state = cfg.trust_state(entry)
            if state != "trusted":
                _log.info("[%s] hook %s skipped (%s)", event, entry.hook_id, state)
                _last_run[entry.hook_id] = {
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "exit_code": None, "blocked": False,
                    "warnings": [f"not run: {state}"],
                }
                continue
            run = await run_hook_command(
                entry.command, workspace=ctx.cwd, thread_id=ctx.thread_id,
                timeout_s=entry.timeout_s, payload=build_payload(ctx))
            outcome, warnings = interpret(event, run)
            _last_run[entry.hook_id] = {
                "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "exit_code": run.exit_code,
                "blocked": outcome.block,
                "warnings": warnings,
            }
            for w in warnings:
                _log.warning("[%s] hook %s: %s", event, entry.hook_id, w)
            if outcome.additional_context:
                contexts.append(outcome.additional_context)
            if outcome.system_message:
                messages.append(outcome.system_message)
            if outcome.block:
                return GateOutcome(
                    block=True, reason=outcome.reason,
                    additional_context="\n\n".join(contexts) or None,
                    system_message="\n".join(messages) or None,
                )
        return GateOutcome(
            additional_context="\n\n".join(contexts) or None,
            system_message="\n".join(messages) or None,
        )

    gate.__name__ = f"user_hook_gate[{event}]"
    return gate
