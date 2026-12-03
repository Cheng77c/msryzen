"""Execution environment for the agent's `bash`, `python_kernel` and `terminal`.

Two deployment profiles, chosen by ``STUDIO_SANDBOX_PROFILE`` (see `profile`).

**`sandbox` (default)** — a bubblewrap sandbox. Design mirrors Claude Code's
@anthropic-ai/sandbox-runtime (vendored under reference/CC-Source/). Three
structural rules:

  writes  → whitelist  (--ro-bind / /  then --bind each allowed path)
  reads   → blacklist  (dirs masked with --tmpfs, files with --ro-bind /dev/null)
  network → always an empty namespace (--unshare-net, unconditional). A
            deployment that turns STUDIO_SANDBOX_ALLOW_NETWORK on does not get
            the host's network: it gets a Unix socket bridged to the host's
            allowlisting proxy, and nothing else. See service/netproxy.py.

**`desktop`** — no bwrap at all: the command is an ordinary child process of the
server (`build_direct_argv`). The product runs on the user's own machine and
computes on it, so there is no second tenant to isolate from, and the isolation
was costing three measured failures: `/tmp` was a per-call tmpfs so a
"clone → build → test" sequence lost its checkout between two commands; the
host's `~/.gitconfig` was readable and pointed git at a proxy port that does not
exist inside an empty network namespace; and a bridged run that failed reported
only `CONNECT tunnel failed, response 502`, which reads as "the internet is
down". What the two profiles still share, because neither is about tenancy:

  environment → the same whitelist either way (`ENV_PASSTHROUGH`). The server
                holds the deployment's API keys in its own environment so it can
                call models; one `env` in a tool-issued command must not collect
                them. `sandbox` enforces it with --clearenv/--setenv, `desktop`
                with `env -i`.
  rules       → `agent/bash_rules.py` judges every command and the permission
                gate asks the user, unchanged. On a desktop that layer is the
                *only* thing between `rm -rf` and the user's real files, so it
                matters more here, not less.
  cwd         → the calling thread's workspace.

Differences beyond "no bwrap": `desktop` shares the host's `/tmp`, its network
(no proxy variables are injected — `network_profile` reports ``"direct"``), and
its `$HOME` configuration, and it masks nothing from reads.

No subprocess is spawned here. The module is side-effect free except for two
deliberate cases: `check_sandbox` probes PATH, and a single process-wide empty
directory is created to mask missing intermediate deny components. Async callers
should pre-create that directory with `await prepare_empty_dir()` — creating it
inline would run os.mkdir on the event loop, which blockbuster flags.
"""
from __future__ import annotations

from . import bounded_walk

import asyncio
import atexit
import contextvars
import functools
import os
import logging
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from topdown_agent.path_bounds import PathBoundsError, is_within, str_within
from topdown_agent.workspace.layout import (DIRS, PRODUCT_DIR, REGISTRY_DIR, bash_deny_write, ensure_dir_nofollow,
                                            ensure_layout, sandbox_layout_mounts, session_scratch_dir)

from . import netproxy, param_decls, sandbox_subagent, seccomp, state_dir_guard


logger = logging.getLogger(__name__)
DEMO_CONFINED_EXECUTION: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "demo_confined_execution", default=None)
HUMAN_APPROVED_EXECUTION: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "human_approved_execution", default=False)


class SandboxUnavailable(RuntimeError):
    """bubblewrap is not installed — the bash tool must refuse to run.

    We never silently fall back to unsandboxed execution: a missing sandbox
    would turn every agent-written script into an unconstrained root shell.
    """


class SandboxConfigError(ValueError):
    """The requested sandbox cannot be built as specified.

    Raised instead of emitting an argv that would look protective without being
    enforceable — the same fail-closed stance as SandboxUnavailable.
    """


def check_deployment_root() -> None:
    """Warn if no credential location in the active deny_read list exists."""
    if (candidates := _active_credential_paths()) and not any(os.path.exists(p) for p in candidates):
        looked = [os.path.relpath(p, DEPLOYMENT_ROOT) if _within(p, [DEPLOYMENT_ROOT]) else p for p in candidates]
        logger.warning(
            "sandbox: no credential file found in active deny_read paths (deployment root %s; "
            "looked for %s). Packaging or state configuration is probably wrong.",
            DEPLOYMENT_ROOT, ", ".join(looked),
        )


def check_sandbox() -> str:
    """Return the bwrap binary path, or raise SandboxUnavailable."""
    path = shutil.which("bwrap")
    if path is None:
        raise SandboxUnavailable(
            "bubblewrap (bwrap) is not installed — the bash tool cannot run "
            "without a filesystem sandbox. Install it with "
            "`apt-get install bubblewrap` or `yum install bubblewrap`."
        )
    return path


@functools.lru_cache(maxsize=None)
def fresh_proc_mountable(bwrap: str) -> bool:
    """Whether bwrap can mount a fresh /proc inside a new PID namespace here.

    An unprivileged container refuses it ("Can't mount proc on /newroot/proc:
    Operation not permitted"), while `--unshare-pid` on its own still works.
    Probed once per process; any failure to probe reads as "no". Blocking:
    call it from a worker thread.
    """
    if not bwrap:
        return False
    try:
        r = subprocess.run(
            [bwrap, "--unshare-user", "--unshare-pid", "--ro-bind", "/", "/",
             "--proc", "/proc", "--", "/bin/true"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


# Paths that must never be writable, regardless of configuration.
#
# Copied from Claude Code's sandbox-runtime (sandbox-utils.js DANGEROUS_FILES +
# getDangerousDirectories, plus linux-sandbox-utils.js's .git/hooks and the
# allowGitConfig=false branch that also denies .git/config).
#
# The shared property is NOT "contains secrets" — it is "writing this grants
# code execution later":
#   shell rc files   → executed by the next shell
#   .gitconfig       → core.fsmonitor / core.sshCommand run on the next git op
#   .git/config      → same, plus malicious remote URLs
#   .git/hooks       → executed by the next git op
#   .mcp.json        → spawns arbitrary MCP servers
#   .claude/*        → injects commands / agents into this very system
# Split by where the threat actually lives, which also halves the mount points
# bwrap materialises in the user's workspace:
#
#   HOME group      — bash/zsh/git read these from $HOME, never from the current
#                     directory, and $HOME is already read-only under
#                     --ro-bind / /. Anchoring them per workspace protected
#                     nothing while littering the host with 8 stray files.
#   WORKSPACE group — editors and tools genuinely read these per project
#                     directory, so they must be denied in every writable root.
DEFAULT_DENY_WRITE_HOME: tuple[str, ...] = (
    "~/.bashrc", "~/.bash_profile", "~/.zshrc", "~/.zprofile", "~/.profile",
    "~/.gitconfig", "~/.gitmodules", "~/.ripgreprc",
)

DEFAULT_DENY_WRITE_WORKSPACE: tuple[str, ...] = (
    ".mcp.json", ".vscode", ".idea", ".claude/commands", ".claude/agents",
    # Tool registry lives under $STUDIO_WORKSPACE; block sandbox writes so
    # bash cannot edit MCP servers (file tools refuse in permissions.py).
    REGISTRY_DIR,
    ".git/hooks", ".git/config",
)

# Mount.RO layout dirs (state/memory/artifacts, incl. bash-output) stay
# read-only to block name squatting and forged tool/run records.
DEFAULT_DENY_WRITE: tuple[str, ...] = DEFAULT_DENY_WRITE_HOME + DEFAULT_DENY_WRITE_WORKSPACE + tuple(
    d for d in bash_deny_write() if d not in DEFAULT_DENY_WRITE_WORKSPACE)

# Root of the deployment tree (…/topdown_agent/service/sandbox.py → repo root).
# Credential files live here, NOT in the per-thread workspace, so they must be
# named by absolute path: anchoring them to a writable root pointed the mask at
# a file that never exists and left the real one readable.
DEPLOYMENT_ROOT: str = str(Path(__file__).resolve().parents[2])

# The platform's own source, masked from reads.
#
# Not a secret — a reasoning failure. An agent that can read this repository
# reads it instead of the data: one MS-GF+ session spent 80 of its 101 tool
# calls paging through source (tool-layer handoff §6), and what it read was a
# *stale checkout* sitting next to the running one, so it then wrote code
# against an interface that no longer existed. Masking the tree is the only
# thing that makes "look at the data" the cheapest available move.
#
# Bare names resolve against DEPLOYMENT_ROOT (see `_expand_deny_read`).
DEFAULT_DENY_READ_SOURCE: tuple[str, ...] = (
    "topdown_agent", "tests", "agent-chat-ui", "scripts",
)

# Credential files, and configuration files that redirect a program somewhere
# the sandbox did not choose. `~/.curlrc` is the second kind and was the live
# one: this host's contains `proxy=http://ga.dp.tech:8118`, and `--ro-bind / /`
# plus a forwarded HOME made it hijack every curl inside the sandbox.
DEFAULT_DENY_READ_CREDENTIALS: tuple[str, ...] = (
    "~/.claude", "~/.ssh", "~/.aws", "~/.gnupg", "~/.kube", "~/.docker",
    "~/.config/gh", "~/.config/gcloud",
    "~/.curlrc", "~/.netrc", "~/.git-credentials",
    "~/.npmrc", "~/.pypirc", "~/.condarc", "~/.pip",
)

# Credential-bearing paths masked from reads. Unlike DEFAULT_DENY_WRITE this is
# deployment-dependent (Claude Code leaves it user-configurable), so callers may
# extend it.
# Shell startup files. `--clearenv` wipes the inherited environment and the
# sandbox runs `bash -c`, which reads none of these — so the default path was
# never leaking. But nothing stopped a command from reading them itself: one
# `bash -lc 'env'`, or a plain `source ~/.bashrc`, and every `export` in the
# host's rc is back. That is not hypothetical here — this host's ~/.bashrc
# exports GPUGEEK_API_KEY, DEEPSEEK_API_KEY, LLM_API_KEY, ANTHROPIC_AUTH_TOKEN,
# FIRECRAWL_API_KEY and BRM_TOKEN, i.e. exactly what the env wipe exists to
# keep away from a customer's agent. Denying the files closes the hole for
# every way in, rather than for the one shell we happen to spawn.
DEFAULT_DENY_READ_SHELL_RC: tuple[str, ...] = (
    "~/.bashrc", "~/.bash_profile", "~/.bash_login", "~/.profile",
    "~/.zshrc", "~/.zprofile", "~/.zshenv", "~/.zlogin",
)

# Under the masked source, the one directory written for the agent to read:
# the built-in skills. A skill lists its scripts by absolute path and says to
# run them with bash; masked, every such call failed "No such file" and forced
# callers to reimplement matchers instead. Bound back read-only after the masks.
#
# Also the sandbox-only `sitecustomize` (see `build_bwrap_argv`), which has to
# be readable for the interpreter to import it.
PYTHON_HOOK_DIR = os.path.join(DEPLOYMENT_ROOT, "topdown_agent", "service", "pyhooks")
READ_BACK_UNDER_MASKS: tuple[str, ...] = (
    os.path.join(DEPLOYMENT_ROOT, "topdown_agent", "skills"),
    PYTHON_HOOK_DIR,
)

DEFAULT_DENY_READ: tuple[str, ...] = (
    os.path.join(DEPLOYMENT_ROOT, ".env.studio"),
    os.path.join(DEPLOYMENT_ROOT, "config", "models.yaml"),
    os.path.join(DEPLOYMENT_ROOT, "secrets", "models"),
    *DEFAULT_DENY_READ_SOURCE, *DEFAULT_DENY_READ_CREDENTIALS, *DEFAULT_DENY_READ_SHELL_RC,
)

# Whatever else this host wants masked, comma-separated absolute paths.
#
# This is where the *other checkouts of this repository* belong. Masking the
# deployment's own tree (DEFAULT_DENY_READ_SOURCE) does nothing about the stale
# worktree sitting next to it, and that stale worktree is what one MS-GF+
# session actually read — 80 of its 101 tool calls — before writing code against
# an interface that no longer existed. Five such paths used to be hard-coded
# here as `/root/c2-wt`, `/root/c2-logs`, `/root/tl-wt`, `/root/tl-e2e`,
# `/root/tl-logs`. They were wrong twice over: meaningless on any other machine,
# and already stale on this one — the worktrees moved to /share/jubao a day
# after they were written, and nothing masked the new location.
#
# A path that does not exist is skipped, so an over-broad list costs nothing;
# an over-broad list that swallows the *data* does, so name checkout roots, not
# their parents (`/share/jubao/c2-wt`, never `/share/jubao`).
_DENY_READ_EXTRA_VAR = "STUDIO_SANDBOX_DENY_READ_EXTRA"
# JSON-array paths use the same resolution as deny-read extras. Only existing
# files and directories in the current workspace are considered.
_READONLY_EXTRA_VAR = "STUDIO_SANDBOX_READONLY_EXTRA"
# Count actual binds, including a second bind for the workspace /tmp alias.
_READONLY_EXTRA_MOUNT_LIMIT = 500


def _configured_path_list(reader, var_name: str) -> tuple[str, ...]:
    from pydantic import ValidationError

    try:
        raw = reader()
    except ValidationError as exc:
        raise SandboxConfigError(f"{var_name} must be a JSON array of strings: {exc}") from exc
    return tuple(dict.fromkeys(p.strip() for p in raw if p.strip()))


def deny_read_extra() -> tuple[str, ...]:
    """The deployment's own deny-read entries, in order, deduped."""
    from topdown_agent.config import settings

    return _configured_path_list(settings.studio_sandbox_deny_read_extra, _DENY_READ_EXTRA_VAR)


def readonly_extra() -> tuple[str, ...]:
    """Deployment-selected read-only paths, in order and deduplicated."""
    from topdown_agent.config import settings

    return _configured_path_list(settings.studio_sandbox_readonly_extra, _READONLY_EXTRA_VAR)


def _secrets_env_file() -> str | None:
    """Return normalized SECRETS_ENV_FILE path when set, without reading the file."""
    from topdown_agent.config import settings

    raw = (settings.secret_env("SECRETS_ENV_FILE") or "").strip()
    return os.path.abspath(os.path.expanduser(raw)) if raw else None


def product_secret_paths() -> list[str]:
    """Runtime product secrets, backups, SECRETS_ENV_FILE, and DBs (index 0 stays <state_dir>/secrets/models)."""
    from topdown_agent.runtime.state_db import state_dir, studio_db_path
    from topdown_agent.agent.review_snapshot import storage_directories as review_snapshot_directories

    sdir, db = state_dir(), Path(studio_db_path())
    try:
        review_dirs = [str(path) for path in review_snapshot_directories()]
    except (OSError, ValueError) as exc:
        logger.warning("review snapshot path unavailable (%s)", type(exc).__name__)
        review_dirs = [str(db.parent / "completion_reviews")]
    return [
        str(sdir / "secrets" / "models"), str(sdir / "config" / "models.yaml"), str(sdir / "backups"),
        *review_dirs, os.path.join(DEPLOYMENT_ROOT, ".env.studio"),
        os.path.join(DEPLOYMENT_ROOT, "config", "models.yaml"), os.path.join(DEPLOYMENT_ROOT, "secrets", "models"),
        *([p] if (p := _secrets_env_file()) else ()),
        *(str(db.with_name(n + s)) for n in (db.name, "checkpoints.db") for s in ("", "-wal", "-shm", "-journal")),
    ]


def default_deny_read() -> list[str]:
    """What a sandbox built right now should mask: the built-ins, this product's
    own secrets, plus the deployment's. Callers want this, not DEFAULT_DENY_READ
    on its own."""
    return list(dict.fromkeys([*DEFAULT_DENY_READ, *product_secret_paths(), *deny_read_extra()]))

_ORIG_SECRETS_FUNCS = (product_secret_paths, default_deny_read)


def _active_credential_paths() -> list[str]:
    """Active credential paths from DEPLOYMENT_ROOT, <state_dir>, and SECRETS_ENV_FILE."""
    from topdown_agent.config import settings
    if (product_secret_paths, default_deny_read) != _ORIG_SECRETS_FUNCS:
        skip = set(_expand_deny_read([*DEFAULT_DENY_READ_SOURCE, *DEFAULT_DENY_READ_CREDENTIALS,
                                      *DEFAULT_DENY_READ_SHELL_RC, *deny_read_extra(),
                                      str(settings.studio_state_dir() / "backups")]))
        return [p for p in _expand_deny_read(default_deny_read()) if p not in skip]
    return list(dict.fromkeys([*(e for e in DEFAULT_DENY_READ if e.startswith(DEPLOYMENT_ROOT)),
                               str((sdir := settings.studio_state_dir()) / "secrets" / "models"),
                               str(sdir / "config" / "models.yaml"),
                               *([p] if (p := _secrets_env_file()) else ())]))


def state_dir_secret_ancestors(
    *, include_lexical: bool = False, writable_roots: tuple[str | Path | None, ...] = (),
    session_roots: tuple[str | Path | None, ...] = (),
    include_configured: bool = True, symlink_error: type[Exception] | None = None,
) -> list[str]:
    """Secret ancestor dirs from secrets up to configured/passed writable roots."""
    from topdown_agent.config import settings
    from topdown_agent.runtime.state_db import state_dir

    s_root, secrets = state_dir(), product_secret_paths()
    tw_root = thread_workspace_root() if settings.has_thread_workspace_root() else None
    plan = state_dir_guard.writable_state_roots(
        *writable_roots, studio_ws=settings.studio_workspace() if include_configured else None,
        thread_ws_root=tw_root, shared_names=THREAD_WORKSPACE_SHARED, session_roots=session_roots,
    )
    if symlink_error is not None and (lnk := state_dir_guard.find_writable_state_symlink(s_root, secrets, plan)):
        state_dir_guard.warn_if_symlink(lnk, context="sandbox")
        raise symlink_error(f"refused symlinked secret ancestor: {lnk}")
    return state_dir_guard.secret_ancestor_dirs(s_root, secrets, include_lexical=include_lexical, writable_roots=plan)


def core_protected_set(writable_roots: tuple[str | Path | None, ...] = ()) -> set[str]:
    """Build the core protected set combining default deny-read entries and secret ancestors."""
    exp = _expand_deny_read([*DEFAULT_DENY_READ, *product_secret_paths()])
    return state_dir_guard.core_protected_set(exp, state_dir_secret_ancestors(writable_roots=writable_roots))


def protected_with_state_ancestors(
    protected: tuple[str, ...] | None, raw_default: list[str] | None = None, *,
    roots: tuple[str | Path | None, ...] = (), session: tuple[str | Path | None, ...] = (),
    err: type[Exception] | None = None,
) -> tuple[str, ...]:
    """Assemble base protected paths, refusing symlinked writable secret ancestors."""
    anc = state_dir_secret_ancestors(
        writable_roots=roots, session_roots=session, symlink_error=err if protected is None or protected else None,
    )
    raw = _expand_deny_read(default_deny_read()) if protected is None and raw_default is None else (raw_default or ())
    return state_dir_guard.protected_with_ancestors(protected, raw, anc)


# The directory per-thread workspaces live under.
#
# A thread's workspace is whatever the user picked in the WorkspaceBadge, so
# "the root minus my own directory" has no structural rule behind it — nothing
# guarantees the workspace is even a child of STUDIO_WORKSPACE. A deployment
# that keeps them together can say so here, and then one thread's shell stops
# being able to read every other thread's data. Defaults to STUDIO_WORKSPACE,
# which is where the API puts everything it creates itself.
_THREAD_WS_ROOT_VAR = "STUDIO_THREAD_WORKSPACE_ROOT"

# Directories under that root that belong to every thread rather than to one:
# the upload target (api/uploads.py) and the shared reference data.
# Masking the root without binding these back would break workflows that read them.
THREAD_WORKSPACE_SHARED: tuple[str, ...] = (
    "uploads", "baselines",
)


def thread_workspace_root() -> str | None:
    """The root to mask, or None when this deployment has not named one."""
    raw = (os.environ.get(_THREAD_WS_ROOT_VAR)
           or os.environ.get("STUDIO_WORKSPACE") or "").strip()
    return raw or None


def _norm(p: str) -> str:
    return str(Path(os.path.expanduser(p)).resolve())


def masked_thread_workspace(path: str, own_workspace: str) -> bool:
    """Would the bash sandbox of the thread at *own_workspace* hide *path*
    as another thread's workspace? The same rule as the mask in
    `build_bwrap_argv`: everything under `thread_workspace_root()` except the
    shared directories (THREAD_WORKSPACE_SHARED) and the thread's own
    workspace. Callers outside the sandbox (the file tools on the sandbox
    profile) use this so both doors agree on what "another thread's data" is.
    """
    root = thread_workspace_root()
    if not root:
        return False
    root_n, target, own = _norm(root), _norm(path), _norm(own_workspace)
    if not _within(target, [root_n]) or _within(target, [own]):
        return False
    # An ancestor of our own workspace (the root itself included) is masked too:
    # listing it would name every other thread's folder.
    return not any(_within(target, [os.path.join(root_n, name)])
                   for name in THREAD_WORKSPACE_SHARED)


_EMPTY_DIR: str | None = None


def _empty_dir() -> str:
    """The shared empty directory used to mask missing intermediate components.

    Cached, so a process creates at most one. Prefer `prepare_empty_dir()` from
    async code: this synchronous path calls os.mkdir, which blockbuster reports
    as a blocking call when it happens on the event loop.
    """
    global _EMPTY_DIR
    if _EMPTY_DIR is None:
        _EMPTY_DIR = tempfile.mkdtemp(prefix="td-sandbox-empty-")
        atexit.register(cleanup_empty_dir)
    return _EMPTY_DIR


async def prepare_empty_dir() -> str:
    """Create the shared empty directory off the event loop.

    Mirrors the existing convention in service.py, which wraps tempfile.mkdtemp
    in asyncio.to_thread for exactly this reason. Call once at startup so
    `build_bwrap_argv` only ever reads the cached value.
    """
    return await asyncio.to_thread(_empty_dir)


def cleanup_empty_dir() -> None:
    """Remove the shared empty directory, if one was created."""
    global _EMPTY_DIR
    if _EMPTY_DIR is not None:
        shutil.rmtree(_EMPTY_DIR, ignore_errors=True)
        _EMPTY_DIR = None


def _expand_deny_write(entries: list[str], roots: list[str]) -> list[str]:
    """Resolve deny-WRITE entries to absolute paths.

    A *relative* entry (".bashrc", ".git/hooks") means "that name directly
    under each writable root", so it expands once per root. Resolving it
    against the server process cwd instead — as this module first did — pinned
    the deny to a path that was neither the workspace nor $HOME, protecting
    nothing. Entries that are already absolute or "~"-rooted are taken as-is.
    """
    out: list[str] = []
    for raw in entries:
        if raw.startswith(("/", "~")):
            out.append(_norm_keep_link(raw))
            continue
        for root in roots:
            # Reject a symlink on any component BETWEEN the root and the leaf.
            # _norm_keep_link only preserves the final component, so an ancestor
            # link (".claude -> realdir") silently relocated the mount and left
            # the denied name replaceable — the same hole the leaf check
            # refuses. Scanning starts *inside* the already-resolved root, so a
            # symlink on the root's own path (/home -> /data/home) is never
            # rejected; doing so would fail every sandbox build.
            current = root
            for part in raw.split(os.sep)[:-1]:
                current = os.path.join(current, part)
                if os.path.islink(current):
                    raise SandboxConfigError(
                        f"deny-write path crosses a symlink and cannot be "
                        f"enforced: {current} (from {raw!r}) — remove or "
                        "replace the link before running the sandbox."
                    )
            out.append(_norm_keep_link(os.path.join(root, raw)))
    return list(dict.fromkeys(out))  # dedupe, preserve order


def _expand_deny_read(entries: list[str]) -> list[str]:
    """Resolve deny-READ entries to absolute paths.

    Deliberately NOT symmetric with `_expand_deny_write`. A write deny is only
    meaningful inside a writable root, because `--ro-bind / /` already makes
    everything else read-only. A read mask is meaningful *everywhere*, since
    that same read-only root leaves the whole filesystem readable — masking is
    the only read protection there is.

    Reusing the write expansion here anchored credential files to the workspace,
    where they never exist, so the deployment copies stayed readable. A bare
    name is therefore resolved against DEPLOYMENT_ROOT, not against a root.
    """
    out: list[str] = []
    for raw in entries:
        if raw.startswith(("/", "~")):
            out.append(_norm(raw))
        else:
            out.append(_norm(os.path.join(DEPLOYMENT_ROOT, raw)))
    return list(dict.fromkeys(out))


def _first_nonexistent_component(path: str) -> str:
    """Return the shallowest component of `path` that does not exist yet, or
    `path` itself when every component exists (mirrors Claude Code's
    findFirstNonExistentComponent)."""
    current = ""
    for part in path.split(os.sep):
        if not part:
            continue
        current = current + os.sep + part
        if not os.path.exists(current):
            return current
    return path


# Placeholder source meaning "the shared read-only empty directory". Kept
# symbolic so the mount plan below stays a pure function: resolving it eagerly
# would create a temp dir, which is exactly the mkdir-on-the-event-loop that
# `prepare_empty_dir` exists to avoid.
_EMPTY_SOURCE = "\0empty-dir"
# The registry is a directory and must remain visible while a lease is active.
_REGISTRY_DIR_SOURCE = "\0registry-dir"


def _deny_write_mounts(deny_write: list[str], allowed: list[str]) -> dict[str, str]:
    """Plan the deny-write binds as an ordered target -> source mapping.

    A path that does not exist yet still needs a mount: the sandboxed process is
    exactly the party that would create it (".vscode/settings.json" is absent in
    a fresh workspace, which is precisely when it matters).

    Targets are collected into a dict first so overlapping entries (".git" and
    ".git/hooks") resolve the same way regardless of list order: a directory
    mask always beats /dev/null, because /dev/null would turn the component into
    a file and break every tool that traverses it.
    """
    hooks = state_dir_guard.DenyMountHooks(
        within=_within, file_ancestor=_file_ancestor,
        first_missing=_first_nonexistent_component, registry_dir=REGISTRY_DIR,
        registry_source=_REGISTRY_DIR_SOURCE, empty_source=_EMPTY_SOURCE, error_cls=SandboxConfigError,
    )
    mounts = state_dir_guard.plan_deny_mounts(
        _expand_deny_write(deny_write, allowed), allowed,
        state_dir_secret_ancestors(writable_roots=tuple(allowed), include_configured=False) if deny_write else (),
        hooks,
    )
    # Another sandbox in this process may already own an intermediate stub.
    # Keep masking that same intermediate name while its leases are live.
    with _lease_lock:
        adjusted: dict[str, str] = {}
        for target, source in mounts.items():
            for owned, owned_source in _lease_sources.items():
                if owned_source is None:
                    continue
                if target == owned or (owned_source in (_EMPTY_SOURCE, _REGISTRY_DIR_SOURCE)
                                       and _within(target, [owned])):
                    current = os.lstat(owned)
                    if (current.st_dev, current.st_ino) != _lease_identity[owned]:
                        raise SandboxConfigError(f"sandbox mount point changed: {owned}")
                    target, source = owned, owned_source
                    break
            adjusted[target] = source
        return adjusted


def bwrap_mount_points(
    *, allow_write: list[str], deny_write: list[str], package_dir: str | None = None,
) -> list[str]:
    """Paths bwrap will materialise on the HOST for the same configuration.

    bwrap creates a mount point for every bind target that does not exist yet,
    and those writes go through to the real workspace — a run leaves behind an
    empty `.git/` (which makes host-side git report "not a git repository"),
    `.claude/`, and empty `.mcp.json` / `.vscode` / `.idea` files. Mirrors
    Claude Code's bwrapMountPoints; feed the result to `cleanup_mount_points`
    once the sandboxed process has exited.

    Must be called BEFORE running bwrap — afterwards the paths exist and are
    indistinguishable from the user's own files.
    """
    # Must see exactly the writable roots the argv builder sees. bwrap anchors a
    # bare deny-write name to every one of them, so a package dir missing here
    # would leave an empty .git/.claude behind in the shared directory on every
    # single run, with nothing ever reclaiming them.
    if package_dir is not None:
        allow_write = list(allow_write) + [package_dir]
    allowed = [_norm(p) for p in allow_write]
    return [t for t in _deny_write_mounts(deny_write, allowed) if not os.path.exists(t)]


def cleanup_mount_points(paths: list[str]) -> None:
    """Remove leftover bwrap mount points, and nothing else.

    Only a still-empty file or directory is removed: between bwrap exiting and
    this running, the name may have been replaced by real content, and deleting
    a user's `.git` would be far worse than leaving a stray empty one. Symlinks
    are skipped outright — following one would delete an unrelated file.
    """
    for p in paths:
        try:
            if os.path.islink(p):
                continue
            if os.path.isdir(p):
                os.rmdir(p)  # refuses a non-empty directory by itself
            elif os.path.isfile(p) and os.path.getsize(p) == 0:
                os.unlink(p)
        except OSError:
            continue  # already gone, non-empty, or not ours to remove


# ── mount-point ownership ────────────────────────────────────────────────────
#
# A writable bind needs real mount points while it is active. Create missing
# ones ourselves, record their identities, and remove only those same empty names
# after the last lease. Existing empty user files are never treated as stubs.
_leases: dict[str, int] = {}
_lease_identity: dict[str, tuple[int, int]] = {}
_lease_sources: dict[str, str | None] = {}
_lease_lock = threading.RLock()


def _unescape_mountinfo(field: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def mounted_paths() -> set[str]:
    """Every mount point in every mount namespace this process can read.

    One mountinfo per namespace, not per process (~4 ms on this host). A
    sandbox whose root is `--ro-bind / /` reports host paths unchanged.
    """
    points: set[str] = set()
    seen: set[str] = set()
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            ns = os.readlink(f"/proc/{pid}/ns/mnt")
            if ns in seen:
                continue
            seen.add(ns)
            with open(f"/proc/{pid}/mountinfo", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.split(" ", 5)
                    if len(parts) > 4:
                        points.add(_unescape_mountinfo(parts[4]))
        except OSError:
            continue
    return points


def _layout_active(deny_write: list[str]) -> bool:
    return any(entry in deny_write for entry in bash_deny_write())


def _layout_mounts(workspace_roots: list[str], deny_write: list[str], tmp_dir: str | None, norm_fn):
    if not _layout_active(deny_write):
        return [], [], []
    try:
        return sandbox_layout_mounts(workspace_roots, tmp_dir, norm_fn)
    except ValueError as exc:
        raise SandboxConfigError(str(exc)) from exc


def _append_deny_write_binds(argv: list[str], deny_mounts: dict[str, str], ro_prods: list[str], empty: str) -> None:
    for p in ro_prods:
        argv += ["--ro-bind", p, p]
    for target, source in deny_mounts.items():
        if any(is_within(p, target) for p in ro_prods) and not os.path.exists(target):
            continue
        if source == _EMPTY_SOURCE:
            source = empty
        elif source == _REGISTRY_DIR_SOURCE:
            source = target if os.path.isdir(target) else empty
        argv += ["--ro-bind", source, target]


def _append_layout_rebinds(argv: list[str], rw_subs, scratch_pairs, tmp_dir: str | None, bind_fds,
                           used_fds: set[int] | None = None) -> None:
    for sub in rw_subs:
        argv += ["--bind", sub, sub]
    for scratch_parent, session_tmp in scratch_pairs:
        argv += ["--tmpfs", scratch_parent]
        if session_tmp is not None and bind_fds is not None and tmp_dir is not None:
            fd = sandbox_subagent.take_bind_fd(bind_fds, sandbox_subagent.rebind_key(tmp_dir), used_fds)
            argv += ["--bind-fd", str(fd), session_tmp]
        elif session_tmp is not None:
            argv += ["--bind", session_tmp, session_tmp]


def _lease_layout_and_tmp(allowed, deny_write, tmp_dir, candidates) -> None:
    try:
        if allowed and _layout_active(deny_write):
            ensure_layout(allowed[0])
        if tmp_dir is None:
            return
        if os.path.islink(tmp_dir):
            raise SandboxConfigError(f"sandbox temp directory is a symlink: {tmp_dir}")
        if allowed and _within(_norm_keep_link(tmp_dir), [allowed[0]]):
            ensure_dir_nofollow(allowed[0], os.path.dirname(_norm_keep_link(tmp_dir)))
        candidates[_norm(tmp_dir)] = None
    except (ValueError, OSError) as exc:
        raise SandboxConfigError(str(exc)) from exc


def _unlink_demo_links(workspace: str, *, always: bool = False) -> None:
    from topdown_agent.runtime.demo_presets import break_demo_hardlinks, unlink_demo_if_managed

    (break_demo_hardlinks if always else unlink_demo_if_managed)(workspace)


def lease_mount_points(
    *, allow_write: list[str], deny_write: list[str], package_dir: str | None = None, tmp_dir: str | None = None,
) -> list[str]:
    """Create and lease missing mount points before building the sandbox."""
    demo_plan = DEMO_CONFINED_EXECUTION.get()
    if isinstance(demo_plan, dict):
        return lease_demo_mount_points(demo_plan, deny_write)
    allow_write, package_dir = sandbox_subagent.prepare_lease_inputs(allow_write, package_dir, _norm)
    if package_dir is not None:
        allow_write = list(allow_write) + [package_dir]
    allowed = [_norm(p) for p in allow_write]
    for original, resolved in zip(allow_write, allowed):
        if not os.path.isdir(resolved):
            raise SandboxConfigError(f"allow_write path does not exist or is not a directory: {original}")
    claimed: list[str] = []
    with _lease_lock:
        if allowed:
            _unlink_demo_links(allowed[0])
        candidates = _deny_write_mounts(deny_write, allowed)
        _lease_layout_and_tmp(allowed, deny_write, tmp_dir, candidates)
        try:
            for path, source in candidates.items():
                _claim_mount_point(path, source, claimed)
        except BaseException:
            release_mount_points(claimed)
            raise
    return claimed


def _claim_mount_point(path: str, source: str | None, claimed: list[str]) -> None:
    """Claim an owned path once for this lease; leave existing user paths alone."""
    if path in claimed:
        return
    if path in _leases:
        info = os.lstat(path)
        if (info.st_dev, info.st_ino) != _lease_identity[path]:
            raise SandboxConfigError(f"sandbox mount point changed: {path}")
    else:
        try:
            if source is None or source in (_EMPTY_SOURCE, _REGISTRY_DIR_SOURCE):
                os.mkdir(path)
            else:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
                os.close(fd)
        except FileExistsError:
            return
        info = os.lstat(path)
        _lease_identity[path] = (info.st_dev, info.st_ino)
        _lease_sources[path] = source
    _leases[path] = _leases.get(path, 0) + 1
    claimed.append(path)


def lease_tmp_mount_points(
    claimed: list[str], argv: list[str], *, tmp_dir: str | None, allow_write: list[str],
    package_dir: str | None = None,
) -> None:
    """Own the mount targets bwrap would otherwise create under the /tmp bind."""
    if tmp_dir is None:
        return
    confined = isinstance(claimed, DemoMountPoints) and tmp_dir in claimed.fds
    roots = allow_write + ([package_dir] if package_dir else [])
    if not confined:
        roots = [_norm(p) for p in roots]
    active_roots: list[str] = []
    inner = seccomp.detach(argv)
    tmp_root = tmp_dir if confined else _norm(tmp_dir)
    with _lease_lock:
        for i, option in enumerate(inner):
            if option == "--":
                break
            if option in ("--bind", "--ro-bind") and i + 2 < len(inner):
                source, target = inner[i + 1:i + 3]
                is_dir = os.path.isdir(source)
            elif option in ("--bind-fd", "--ro-bind-fd") and i + 2 < len(inner):
                source, target = inner[i + 1:i + 3]
                is_dir = stat.S_ISDIR(os.fstat(int(source)).st_mode)
            elif option == "--tmpfs" and i + 1 < len(inner):
                target, is_dir = inner[i + 1], True
            else:
                continue
            target = os.path.normpath(target)
            in_tmp = str_within("/tmp", target) if confined else _within(target, ["/tmp"])
            covered = (any(str_within(root, target) for root in active_roots) if confined
                       else _within(target, active_roots))
            if target != "/tmp" and in_tmp and not covered:
                relative = os.path.relpath(target, "/tmp")
                parts = Path(relative).parts
                current = tmp_root
                for index, part in enumerate(parts):
                    current = os.path.join(current, part)
                    directory = index < len(parts) - 1 or is_dir
                    if confined:
                        claim_demo_mount_point(claimed.fds[tmp_dir], tmp_root, current,
                                               None if directory else "/dev/null", claimed)
                    else:
                        if os.path.islink(current):
                            raise SandboxConfigError(f"sandbox temp mount crosses a symlink: {current}")
                        _claim_mount_point(current, None if directory else "/dev/null", claimed)
            if option in ("--bind", "--bind-fd") and target in roots:
                active_roots.append(target)


def release_mount_points(paths: list[str]) -> None:
    """Give back a lease; remove what no live sandbox still uses.

    Only a still-empty file or directory is removed (see
    `cleanup_mount_points`), deepest first so a stub inside `.claude` goes
    before `.claude`, and nothing another mount namespace still has mounted.
    Blocking: call from a worker thread.
    """
    close_demo_mount_fds(paths)
    parents = getattr(paths, "parents", {})
    try:
        with _lease_lock:
            free: list[tuple[str, tuple[int, int], str | None]] = []
            for path in dict.fromkeys(paths):
                if path not in _leases:
                    continue
                left = _leases[path] - 1
                if left > 0:
                    _leases[path] = left
                else:
                    _leases.pop(path)
                    free.append((path, _lease_identity.pop(path), _lease_sources.pop(path)))
            if not free:
                return
            live = mounted_paths()
            for path, identity, source in sorted(free, key=lambda item: item[0].count(os.sep), reverse=True):
                if path in live:
                    continue
                try:
                    parent = parents.get(path)
                    info = (os.stat(parent[1], dir_fd=parent[0], follow_symlinks=False)
                            if parent else os.lstat(path))
                    if (info.st_dev, info.st_ino) != identity:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        os.rmdir(parent[1], dir_fd=parent[0]) if parent else os.rmdir(path)
                    elif stat.S_ISREG(info.st_mode) and info.st_size == 0:
                        os.unlink(parent[1], dir_fd=parent[0]) if parent else os.unlink(path)
                except OSError:
                    continue
    finally:
        for parent_fd, _ in parents.values():
            os.close(parent_fd)
        parents.clear()


async def plan_with_mount_cleanup(planner, *, inventory: bool = False):
    """If planning is cancelled, wait for its worker and release its lease."""
    worker = bounded_walk.to_thread(planner) if inventory else asyncio.to_thread(planner)
    task = asyncio.create_task(worker)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        try:
            _, paths = task.result()
        except BaseException:
            pass  # the planner releases its own lease on failure
        else:
            cleanup = asyncio.create_task(asyncio.to_thread(release_mount_points, paths))
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    continue
            cleanup.result()
        raise


def _file_ancestor(path: str) -> str | None:
    """The deepest existing ancestor of `path` that is not a directory, if any.

    Its existence means nothing under it can ever be created, so it — not the
    unreachable path below it — is what has to be locked down.
    """
    current = Path(path).parent
    while True:
        if current.exists():
            return None if current.is_dir() else str(current)
        if current == current.parent:
            return None
        current = current.parent


def _norm_keep_link(p: str) -> str:
    """Normalise a deny target without following a final symlink.

    `_norm` fully resolves, which silently relocated the mount from the denied
    *name* onto whatever it pointed at — leaving the name free to be deleted and
    recreated, and locking an unrelated file instead. The parent is still
    resolved so containment checks stay correct.
    """
    expanded = os.path.expanduser(p)
    parent = Path(expanded).parent.resolve()
    return str(parent / Path(expanded).name)


_COVERING_NOTED: set[str] = set()


def _note_covering_deny(entry: str, roots: list[str]) -> None:
    """Log, once per entry, that a deny-read entry sits above a writable root."""
    if entry in _COVERING_NOTED:
        return
    _COVERING_NOTED.add(entry)
    logger.warning(
        "sandbox: deny-read entry %s contains the writable root(s) %s; it is "
        "masked before they are bound, so they stay readable and writable and "
        "the rest of it stays hidden", entry, ", ".join(roots))


def _within(path: str, roots: list[str]) -> bool:
    # rstrip the separator before re-appending it: for the root allowlist "/"
    # a naive `r + os.sep` yields "//", which never prefix-matches, so every
    # deny would be skipped exactly when the allowlist is widest.
    return any(
        path == r or path.startswith(r.rstrip(os.sep) + os.sep) for r in roots
    )


_SHARED_NON_STATE_DIRS: frozenset[str] = frozenset({
    "/", "/bin", "/boot", "/dev", "/etc", "/home", "/lib", "/lib64",
    "/media", "/mnt", "/opt", "/proc", "/root", "/run", "/sbin",
    "/share", "/srv", "/sys", "/tmp", "/usr", "/var", "/var/tmp",
})


def _dedicated_state_dir(
    deny_read_paths: list[str],
    *,
    protected_paths: list[str | None],
    restore_roots: list[str] = (),
    unrestorable_paths: list[str | None] = (),
) -> str | None:
    """Return resolved state dir when product state paths in *deny_read_paths*
    can safely collapse into one directory-level ``--tmpfs`` mask.

    A protected path inside the state dir normally forbids the collapse (the
    mask would bury it). *restore_roots* are directories the caller binds back
    over the mask (writable roots, the thread-workspace root) before anything
    else is mounted there: a protected path strictly inside one of them
    survives, unless it is also in *unrestorable_paths* (mounts applied before
    the roots are bound, whose sources would vanish under the mask).
    """
    from topdown_agent.runtime import state_db

    root = os.path.expanduser(str(state_db.state_dir()))
    if not os.path.isabs(root):
        return None
    db_path = Path(os.path.expanduser(state_db.studio_db_path()))
    state_dir = _norm(root)
    if not os.path.isdir(state_dir):
        return None
    shared = set(_SHARED_NON_STATE_DIRS)
    for directory in (str(Path.home()), tempfile.gettempdir(), DEPLOYMENT_ROOT):
        if directory:
            shared.add(_norm(directory))
    if state_dir in shared:
        return None
    restore = [_norm(r) for r in restore_roots if r]
    restore = [r for r in restore if r != state_dir and _within(r, [state_dir])]
    for path in unrestorable_paths:
        if path and _within(_norm(path), [state_dir]):
            return None
    for path in protected_paths:
        if not path:
            continue
        normed = _norm(path)
        if _within(normed, [state_dir]) and not _within(normed, restore):
            return None
    state_candidates = {
        _norm(str(Path(root) / "secrets" / "models")),
        _norm(str(Path(root) / "config" / "models.yaml")), _norm(str(Path(root) / "backups")),
        _norm(str(db_path.parent / "completion_reviews")),
        *(
            _norm(str(db_path.with_name(name + suffix)))
            for name in (db_path.name, "checkpoints.db")
            for suffix in ("", "-wal", "-shm", "-journal")
        ),
    }
    if not any(p in state_candidates for p in deny_read_paths):
        return None
    return state_dir


def _collapse_dedicated_state_dir(
    deny_read_paths: list[str],
    *,
    protected_paths: list[str | None],
    restore_roots: list[str] = (),
    unrestorable_paths: list[str | None] = (),
) -> list[str]:
    """Replace per-file state DB / journal masks under a dedicated state
    directory with a single directory-level mask.
    """
    state_dir = _dedicated_state_dir(
        deny_read_paths, protected_paths=protected_paths,
        restore_roots=restore_roots, unrestorable_paths=unrestorable_paths)
    if state_dir is None:
        return deny_read_paths
    # Entries inside a directory the caller binds back over the mask (the
    # session workspace, the shared directories) keep their own mask: the
    # directory mask is gone there, so they must be applied again after the
    # rebind, one by one. Layouts not collapsed here keep every per-file mask.
    # Residual risk, deliberate: such an entry is masked only if it exists when
    # the argv is built; it is a deployer-configured, long-lived path, and a
    # transient file listed there could still race (as before this change).
    # The residual known gap is the same as before: a read-only /tmp mount whose
    # source lies inside the state dir falls back to per-file masks (see
    # unrestorable_paths) and keeps the original existence-check race.
    restore = [_norm(r) for r in restore_roots if r]
    restore = [r for r in restore if r != state_dir and _within(r, [state_dir])]
    collapsed: list[str] = []
    inserted = False
    for p in deny_read_paths:
        if _within(p, [state_dir]) and _within(p, restore):
            collapsed.append(p)
        elif _within(p, [state_dir]):
            if not inserted:
                collapsed.append(state_dir)
                inserted = True
        else:
            collapsed.append(p)
    return collapsed


def _readonly_extra_mounts(roots: list[str], tmp_dir: str | None = None) -> list[tuple[str, str]]:
    """Plan read-only binds for deployment-selected paths inside the workspace."""
    extra_entries = readonly_extra()
    if not extra_entries:
        return []
    roots = [_norm(root) for root in roots]
    tmp_root = _norm(tmp_dir) if tmp_dir is not None else None
    mounts: list[tuple[str, str]] = []
    seen: set[str] = set()
    omitted = 0
    limit_reached = False
    for raw in extra_entries:
        try:
            path = _expand_deny_read([raw])[0]
            if not _within(path, roots):
                logger.warning("sandbox: read-only extra path %r is outside the workspace; ignored", raw)
                continue
            if not (os.path.isfile(path) or os.path.isdir(path)):
                logger.warning("sandbox: read-only extra path %r does not exist or is not a file or directory; ignored", raw)
                continue
        except (OSError, RuntimeError, ValueError) as exc:
            logger.warning("sandbox: read-only extra path %r cannot be resolved; ignored: %s", raw, exc)
            continue
        if path in seen:
            continue
        seen.add(path)
        entry_mounts = [(path, path)]
        if tmp_root and _within(path, [tmp_root]):
            alias = os.path.normpath(os.path.join('/tmp', os.path.relpath(path, tmp_root)))
            if alias != path:
                entry_mounts.append((path, alias))
        elif tmp_root and os.path.isdir(path) and _within(tmp_root, [path]):
            entry_mounts.append((tmp_root, '/tmp'))
        if limit_reached or len(mounts) + len(entry_mounts) > _READONLY_EXTRA_MOUNT_LIMIT:
            limit_reached = True
            omitted += 1
            continue
        mounts.extend(entry_mounts)
    if omitted:
        logger.warning("sandbox: read-only extra mount limit %d reached; %d paths not mounted",
                       _READONLY_EXTRA_MOUNT_LIMIT, omitted)
    return mounts


# ── deployment profile ───────────────────────────────────────────────────────
#
# The product is a desktop workbench: it is installed on the user's machine and
# computes on it. Everything bwrap buys — a filesystem another tenant cannot
# reach, an empty network namespace, a per-call /tmp — is priced for a shared
# server, and on a single-user desktop it is paid for with capability the user
# already has by definition. Rather than weaken the sandbox for everyone, the
# deployment says which shape it is.
_PROFILE_VAR = "STUDIO_SANDBOX_PROFILE"
PROFILE_SANDBOX = "sandbox"
PROFILE_DESKTOP = "desktop"

# The only variables a tool-issued command inherits, in EITHER profile.
#
# A whitelist, not a blacklist of `*_API_KEY`-shaped names. The server's own
# environment is where the deployment's credentials live (this one carries
# ANTIGRAVITY_API_KEY, DEEPSEEK_API_KEY, LUNA_API_KEY, SILICONFLOW_API_KEY,
# GPUGEEK_API_KEY, BOHRIUM_API_KEY, LANGSMITH_API_KEY, BRM_TOKEN, LLM_API_KEY,
# STUDIO_DB_PATH …), it has to, and it grows by one every time a provider is
# added. A blacklist is a list that has to be edited in lockstep with that
# growth, and every miss is silent and total — one `env` collects everything.
# A whitelist fails the other way: a variable nobody thought about is absent,
# and absent is a failure the agent can see and report.
# PIP_INDEX_URL / PIP_EXTRA_INDEX_URL / PIP_TRUSTED_HOST: the package index is a
# deployment decision (which mirror the egress allow-list admits), made through
# the service's environment — not through the host user's pip.conf, which the
# sandbox no longer reads (see PIP_CONFIG_FILE below).
ENV_PASSTHROUGH: tuple[str, ...] = ("PATH", "HOME", "LANG", "LC_ALL",
                                    "PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL",
                                    "PIP_TRUSTED_HOST")


def profile() -> str:
    """``"sandbox"`` (default) or ``"desktop"`` — how commands are executed.

    Only the exact word ``desktop`` turns the sandbox off, for the same reason
    `network_allowed` only accepts its unambiguous values: a typo in a
    deployment file must not silently drop the isolation.
    """
    raw = os.environ.get(_PROFILE_VAR, "").strip().lower()
    return PROFILE_DESKTOP if raw == PROFILE_DESKTOP else PROFILE_SANDBOX


def is_desktop() -> bool:
    """Whether commands run directly on this machine rather than under bwrap."""
    return profile() == PROFILE_DESKTOP


# Fixed desktop PATH (never inherited): system dirs, preceded only by a private dir of python/python3
# links to the bundled interpreter (skill scripts need its numpy/pandas; the env bin would shadow tools).
_SYSTEM_BIN = ("/usr/local/sbin", "/usr/local/bin", "/usr/sbin", "/usr/bin", "/sbin", "/bin")
DESKTOP_PATH = os.pathsep.join(_SYSTEM_BIN)


def _confirm(name: str) -> str:
    """The launcher's absolute path, looked up once at start-up in the system
    directories only. Never a bare name: if it is missing, the conventional
    path is returned and the exec fails with a readable OSError."""
    for d in _SYSTEM_BIN:
        candidate = os.path.join(d, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return f"/usr/bin/{name}"


# The programs the desktop chain starts before the command's own bash takes
# over: [prlimit … --] env -i … bash --norc --noprofile -c <command>.
LAUNCHERS: dict[str, str] = {name: _confirm(name) for name in ("env", "bash", "prlimit")}


def _desktop_python_bin() -> str | None:
    from topdown_agent.config import settings
    from topdown_agent.platform_layer.launcher_posix import check_private_dir_mode
    if (cand := settings.studio_desktop_python_bin()) is None:
        return None
    ok, reason = check_private_dir_mode(cand)
    if not ok:
        logger.warning("sandbox: ignoring STUDIO_DESKTOP_PYTHON_BIN (%s)", reason)
    return str(cand) if ok else None


def _path_for(workspace: str) -> str:
    ws, py_bin = os.path.realpath(workspace), _desktop_python_bin()
    keep = [d for d in ((py_bin, *_SYSTEM_BIN) if py_bin else _SYSTEM_BIN)
            if os.path.realpath(d) != ws and not os.path.realpath(d).startswith(ws + os.sep)]
    return os.pathsep.join(keep)


def spawn_args(argv: list[str]) -> tuple[list[str], dict[str, str] | None]:
    """What to hand create_subprocess_exec for a command in the current profile.

    Sandbox profile: the argv as built and ``None`` (inherit) — unchanged.
    Desktop profile: the FIRST exec already gets the sanitized
    environment, and a bare launcher name at argv[0] (the `prlimit` the quota
    prefix adds) is replaced by its start-up-confirmed absolute path. Before
    this, `env`/`prlimit` were found through the service's inherited PATH and
    the fixed `PATH=` in the argv took effect one exec too late.
    """
    if not is_desktop():
        return argv, None
    argv = list(argv)
    if argv and not os.path.isabs(argv[0]):
        if argv[0] not in LAUNCHERS:
            raise FileNotFoundError(f"{argv[0]!r} is not a confirmed desktop launcher")
        argv[0] = LAUNCHERS[argv[0]]
    env = {name: (DESKTOP_PATH if name == "PATH" else os.environ[name])
           for name in ENV_PASSTHROUGH if name == "PATH" or name in os.environ}
    return argv, env


def build_direct_argv(*, command: str, cwd: str) -> list[str]:
    """Build the argv for one command in the `desktop` profile.

    The counterpart of `build_bwrap_argv`, and deliberately the same *kind* of
    object: the whole execution environment is expressed in the argv, so a
    caller spawns it with no extra keywords and a test can read what the command
    will get by looking at a list of strings.

    `env -i` is what carries the environment whitelist here; `--clearenv` plus
    `--setenv` is what carries the identical list under bwrap. Nothing else is
    set: no CURL_HOME, no MPLCONFIGDIR, no XDG_CACHE_HOME, no proxy variables.
    Those exist in the sandbox profile only because the read-only root makes
    `$HOME` unwritable and the host's `~/.curlrc` reachable-but-wrong; on the
    user's own machine `$HOME` is writable and the host's configuration is the
    configuration the command should be using — that is the whole point of the
    profile (it is what makes git's `http.proxy` work here and not there).

    `--norc --noprofile` is not stylistic: without it `env -i` is undone one
    process later. Measured on this host — a shell rc that ends in
    `export DEEPSEEK_API_KEY=… / BRM_TOKEN=… / FIRECRAWL_API_KEY=…` put all of
    them back into an environment that had just been cleared, so `env` in an
    agent-issued command listed credentials the whitelist had already removed.
    Sourcing an rc file is also the wrong thing on its own terms: these commands
    are not a login session, and an rc that prompts, `cd`s or exits would make
    every tool call inherit it.
    """
    argv = [LAUNCHERS["env"], "-i", f"--chdir={_norm(cwd)}"]
    for name in ENV_PASSTHROUGH:
        value = _path_for(cwd) if name == "PATH" else os.environ.get(name)
        if value is not None:
            argv.append(f"{name}={value}")
    argv += [LAUNCHERS["bash"], "--norc", "--noprofile", "-c", command]
    return argv


_NETWORK_SWITCH = "STUDIO_SANDBOX_ALLOW_NETWORK"
_TRUTHY = frozenset({"1", "true", "yes", "on"})


def network_allowed() -> bool:
    """Whether this deployment bridges sandboxed commands to the proxy.

    Off unless explicitly turned on, and the only accepted values are the
    unambiguous ones — a typo must not silently open the sandbox.

    The switch no longer means "share the host's network namespace"; that
    reading is what made it unusable in a customer deployment, because the
    host's loopback carries the agent server, Postgres and viewer-TD. On means
    "bind in the proxy socket": the namespace stays empty, egress goes through
    the allowlist in service/netproxy.py, and nothing on 127.0.0.1 is reachable.
    Whether the deployment actually *has* a proxy is a separate question —
    `network_profile` answers both together.
    """
    return os.environ.get(_NETWORK_SWITCH, "").strip().lower() in _TRUTHY


def network_profile() -> str:
    """`"direct"`, `"proxied"` or `"off"` — the egress a command gets right now.

    The shared signal m8-a's bash rules read (design §12.3): a rule that
    declares `network: true` has to fall back to "deny, because this deployment
    has no egress" rather than approving a command that would silently fail.
    `web_fetch` reads the same value before it leaves.

    `"direct"` is the desktop profile: the command uses the machine's own
    network, so there is no allowlist to check and no proxy to be pointed at.
    """
    if is_desktop():
        return "direct"
    return "proxied" if (network_allowed() and netproxy.proxy_socket()) else "off"


_PKG_DIR_VAR = "STUDIO_SANDBOX_PKG_DIR"


def package_dir() -> str | None:
    """A writable package directory shared by every thread, or None.

    Without it `pip install` has nowhere to land: /opt/mamba and $HOME/.local
    are both under the read-only root, and --target inside a workspace dies
    with that workspace — per-thread by construction, which is the opposite of
    what a shared analysis environment wants.

    What turning it on changes, semantically: this is the one writable path
    that outlives a thread and is visible to all of them. A package installed
    from one conversation is imported by every later one. That is the point,
    and it is also the risk — there is no per-thread isolation left for
    anything that lands here, and two sandboxes installing the same package at
    the same moment can interleave, because pip takes no lock on --target.
    Point it at a directory that holds nothing else.
    """
    raw = os.environ.get(_PKG_DIR_VAR, "").strip()
    return raw or None


def session_package_dir(workspace: str, shared: str | None) -> str | None:
    if shared is None:
        return None
    from topdown_agent.path_bounds import is_within
    from topdown_agent.runtime.demo_sessions import is_demo_workspace

    if is_demo_workspace(workspace) is not False:
        root = Path(workspace).resolve()
        local = root / ".studio-packages"
        if not is_within(root, local):
            raise SandboxConfigError("session package directory must be inside the workspace")
        return str(local)
    return shared


def package_dir_for_workspace(workspace: str) -> str | None:
    return session_package_dir(workspace, package_dir())


def session_tmp_dir(workspace: str, thread_id: str | None) -> str | None:
    """Resolve the session scratch directory, wrapping invalid identifiers as SandboxConfigError."""
    try:
        return session_scratch_dir(workspace, thread_id)
    except PathBoundsError as exc:
        raise SandboxConfigError(str(exc)) from exc


def shell_writable_mounts(
    workspace: str, shared: str | None, package_resolver=None, *,
    thread_id: str | None = None,
):
    resolver = package_resolver or session_package_dir
    pkg_dir = sandbox_subagent.shell_package_dir(workspace, shared, resolver, _norm)
    return [workspace], session_tmp_dir(workspace, thread_id), pkg_dir


def demo_writable_mount_plan(
    workspace: str, shared: str | None, package_resolver=None, *, thread_id: str | None = None,
) -> dict:
    allow_write, tmp_dir, pkg_dir = shell_writable_mounts(workspace, shared, package_resolver, thread_id=thread_id)
    root = _norm(workspace)
    allowed = [root if path == workspace else _norm(path) for path in allow_write]
    temporary = _norm(tmp_dir) if tmp_dir is not None else None
    package = _norm(pkg_dir) if pkg_dir is not None else None
    paths = [*allowed, *(path for path in (temporary, package) if path is not None)]
    if not allowed or root not in allowed or not all(str_within(root, path) for path in paths):
        raise SandboxConfigError("demo session writable mounts must remain inside its workspace")
    identities = {}
    for path in paths:
        try:
            info = os.stat(path)
        except FileNotFoundError:
            identities[path] = None
        else:
            if not stat.S_ISDIR(info.st_mode):
                raise SandboxConfigError("demo session mount is not a directory")
            identities[path] = [info.st_dev, info.st_ino]
    if identities[root] is None:
        raise SandboxConfigError("demo session workspace is unavailable")
    _unlink_demo_links(root, always=True)
    return {"workspace": root, "allow_write": allowed, "tmp_dir": temporary,
            "package_dir": package, "identities": identities}


def require_demo_execution_plan(workspace: str) -> dict | None:
    plan = DEMO_CONFINED_EXECUTION.get()
    if plan is not None:
        if not isinstance(plan, dict) or not plan:
            raise SandboxConfigError("a demo session requires an approved mount plan")
        return plan
    # An explicitly scoped automatic execution must carry its plan. An
    # unscoped internal call or a human-approved call uses the normal sandbox.
    if (DEMO_CONFINED_EXECUTION in contextvars.copy_context()
            and not HUMAN_APPROVED_EXECUTION.get()):
        raise SandboxConfigError("a demo session requires an approved mount plan")
    return None


def validate_demo_mount_plan(
    plan: dict, workspace: str, shared: str | None, package_resolver=None, *,
    thread_id: str | None = None,
) -> None:
    try:
        root = plan["workspace"]
        allowed = plan["allow_write"]
        temporary, package = plan["tmp_dir"], plan["package_dir"]
        identities = plan["identities"]
        if (not isinstance(root, str) or not isinstance(allowed, list)
                or not all(isinstance(path, str) for path in allowed)
                or any(path is not None and not isinstance(path, str) for path in (temporary, package))
                or not isinstance(identities, dict)):
            raise ValueError
        paths = set(allowed + [path for path in (temporary, package) if path is not None])
        if root not in allowed or set(identities) != paths or identities.get(root) is None:
            raise ValueError
        if any(identity is not None and (not isinstance(identity, list) or len(identity) != 2
                                         or not all(isinstance(value, int) for value in identity))
               for identity in identities.values()):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise SandboxConfigError("demo session approved mount plan is incomplete") from None
    current = demo_writable_mount_plan(workspace, shared, package_resolver, thread_id=thread_id)
    for key in ("workspace", "allow_write", "tmp_dir", "package_dir"):
        if current[key] != plan[key]:
            raise SandboxConfigError("demo session writable mounts changed after approval")
    for path, identity in plan["identities"].items():
        if identity is not None and current["identities"].get(path) != identity:
            raise SandboxConfigError("demo session writable directory changed after approval")


class DemoMountPoints(list):
    def __init__(self, paths: list[str], fds: dict[str | tuple[str, str], int]):
        super().__init__(paths)
        self.fds = fds
        self.parents: dict[str, tuple[int, str]] = {}


def _demo_directory_flags() -> int:
    return getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_demo_root(plan: dict) -> int:
    root_fd = os.open("/", _demo_directory_flags())
    try:
        for component in Path(plan["workspace"]).parts[1:]:
            next_fd = os.open(component, _demo_directory_flags(), dir_fd=root_fd)
            os.close(root_fd)
            root_fd = next_fd
        info = os.fstat(root_fd)
        if [info.st_dev, info.st_ino] != plan["identities"][plan["workspace"]]:
            raise SandboxConfigError("demo session workspace changed after approval")
        return root_fd
    except BaseException:
        os.close(root_fd)
        raise


def _open_demo_descendant(root_fd: int, root: str, path: str, *, create: bool = False) -> int:
    components = Path(path).relative_to(root).parts
    current_fd = os.dup(root_fd)
    try:
        for component in components:
            if create:
                try:
                    os.mkdir(component, dir_fd=current_fd)
                except FileExistsError:
                    pass
            next_fd = os.open(component, _demo_directory_flags(), dir_fd=current_fd)
            os.close(current_fd)
            current_fd = next_fd
        return current_fd
    except BaseException:
        os.close(current_fd)
        raise


def prepare_demo_package_dir(plan: dict) -> None:
    root_fd = _open_demo_root(plan)
    try:
        package_fd = _open_demo_descendant(root_fd, plan["workspace"], plan["package_dir"], create=True)
        try:
            info = os.fstat(package_fd)
            identity = plan["identities"][plan["package_dir"]]
            if identity is not None and [info.st_dev, info.st_ino] != identity:
                raise SandboxConfigError("demo session package directory changed after approval")
            try:
                os.mkdir("R", dir_fd=package_fd)
            except FileExistsError:
                pass
            library_fd = os.open("R", _demo_directory_flags(), dir_fd=package_fd)
            os.close(library_fd)
        finally:
            os.close(package_fd)
    finally:
        os.close(root_fd)


def claim_demo_mount_point(root_fd: int, root: str, path: str, source: str | None,
                           claimed: DemoMountPoints) -> None:
    if path in claimed:
        return
    relative = Path(path).relative_to(root)
    if not relative.parts:
        raise SandboxConfigError("demo session mount target must be inside its workspace")
    parent_fd = _open_demo_descendant(root_fd, root, str(Path(path).parent))
    name = relative.parts[-1]
    try:
        if path in _leases:
            info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            if (info.st_dev, info.st_ino) != _lease_identity[path]:
                raise SandboxConfigError(f"sandbox mount point changed: {path}")
        else:
            try:
                if source is None or source in (_EMPTY_SOURCE, _REGISTRY_DIR_SOURCE):
                    os.mkdir(name, dir_fd=parent_fd)
                else:
                    fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                                 0o444, dir_fd=parent_fd)
                    os.close(fd)
            except FileExistsError:
                info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
                if stat.S_ISLNK(info.st_mode):
                    raise SandboxConfigError(f"sandbox mount point changed: {path}")
                return
            info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            _lease_identity[path] = (info.st_dev, info.st_ino)
            _lease_sources[path] = source
        _leases[path] = _leases.get(path, 0) + 1
        claimed.append(path)
        claimed.parents[path] = (os.dup(parent_fd), name)
    finally:
        os.close(parent_fd)


def _ensure_demo_layout(root_fd: int, workspace: str) -> None:
    for entry in DIRS:
        fd = _open_demo_descendant(root_fd, workspace, os.path.join(workspace, PRODUCT_DIR, entry.rel), create=True)
        os.close(fd)


def lease_demo_mount_points(plan: dict, deny_write: list[str]) -> DemoMountPoints:
    root_fd = _open_demo_root(plan)
    claimed = DemoMountPoints([], {})
    try:
        roots = list(plan["allow_write"])
        if plan["package_dir"] is not None:
            roots.append(plan["package_dir"])
        with _lease_lock:
            _unlink_demo_links(plan["workspace"], always=True)
            if _layout_active(deny_write):
                _ensure_demo_layout(root_fd, plan["workspace"])
            candidates = _deny_write_mounts(deny_write, roots)
            if plan["tmp_dir"] is not None:
                parent_fd = _open_demo_descendant(
                    root_fd, plan["workspace"], str(Path(plan["tmp_dir"]).parent), create=True)
                os.close(parent_fd)
                candidates[plan["tmp_dir"]] = None
            for path, source in candidates.items():
                claim_demo_mount_point(root_fd, plan["workspace"], path, source, claimed)
        return claimed
    except BaseException:
        release_mount_points(claimed)
        raise
    finally:
        os.close(root_fd)


def close_demo_mount_fds(paths: list[str]) -> None:
    fds = getattr(paths, "fds", {})
    for fd in fds.values():
        os.close(fd)
    fds.clear()


def _dup_above_seccomp(fd: int) -> int:
    import fcntl
    return fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, seccomp.SECCOMP_FD + 1)


def pin_demo_mounts(plan: dict, mount_points: list[str]) -> DemoMountPoints:
    opened: dict[str | tuple[str, str], int] = {}
    try:
        root_fd = _open_demo_root(plan)
        opened[plan["workspace"]] = root_fd
        for path, identity in plan["identities"].items():
            fd = opened[path] if path in opened else _open_demo_descendant(root_fd, plan["workspace"], path)
            opened[path] = fd
            info = os.fstat(fd)
            if identity is not None and [info.st_dev, info.st_ino] != identity:
                raise SandboxConfigError("demo session writable directory changed after approval")
        for key, fd in list(opened.items()):
            if fd <= seccomp.SECCOMP_FD:
                replacement = _dup_above_seccomp(fd)
                os.close(fd)
                opened[key] = replacement
        if (tmp_dir := plan.get("tmp_dir")) is not None and tmp_dir in opened:
            opened[sandbox_subagent.rebind_key(tmp_dir)] = _dup_above_seccomp(opened[tmp_dir])
        if isinstance(mount_points, DemoMountPoints):
            mount_points.fds.update(opened)
            return mount_points
        return DemoMountPoints(mount_points, opened)
    except BaseException:
        for fd in opened.values():
            os.close(fd)
        raise


def workspace_writable_mounts_only(workspace: str, allow_write: list[str],
                                   tmp_dir: str | None, package_dir: str | None) -> bool:
    roots = [*allow_write, *(path for path in (tmp_dir, package_dir) if path is not None)]
    return (bool(allow_write)
            and any(is_within(path, workspace) and is_within(workspace, path) for path in allow_write)
            and all(is_within(workspace, path) for path in roots))


def require_demo_writable_mounts(workspace: str, allow_write: list[str],
                                 tmp_dir: str | None, package_dir: str | None) -> None:
    from topdown_agent.runtime.demo_sessions import is_demo_workspace

    if ((DEMO_CONFINED_EXECUTION.get() or is_demo_workspace(workspace) is not False)
            and not workspace_writable_mounts_only(workspace, allow_write, tmp_dir, package_dir)):
        raise SandboxConfigError("demo session writable mounts must remain inside its workspace")


def build_bwrap_argv(
    *,
    bwrap: str,
    command: str,
    allow_write: list[str],
    deny_read: list[str],
    deny_write: list[str],
    cwd: str,
    unshare_pid: bool = False,
    fresh_proc: bool = True,
    allow_network: bool = False,
    package_dir: str | None = None,
    empty_dir: str | None = None,
    tmp_dir: str | None = None,
    thread_workspace_root: str | None = None,
    bind_fds: dict[str | tuple[str, str], int] | None = None,
) -> list[str]:
    """Build the full bwrap argv for one sandboxed shell command.

    Ordering matters throughout:
      * `--unshare-user` must come first. Without a user namespace there is no
        CAP_SYS_ADMIN inside a Kubernetes pod and every later --unshare/--bind
        fails with EPERM.
      * `--ro-bind / /` must precede the write allowlist.
      * `--dev /dev` must follow the read-only root, or the root bind masks it.
        Without it CPython refuses to start ("Python runtime state:
        preinitialized") because --ro-bind / / leaves /dev/null read-only.
      * `--proc /proc` must likewise follow the read-only root, for the same
        reason — placed before it, the root bind masks the fresh procfs and PID
        isolation silently degrades. Only the `--unshare-pid` flag stays in the
        leading flag group; the mount itself is deferred.

    Deny entries are resolved by two deliberately asymmetric rules — see
    `_expand_deny_write` and `_expand_deny_read`. In short: a bare deny-WRITE
    name is anchored to each writable root, while a bare deny-READ name is
    anchored to DEPLOYMENT_ROOT. Anchoring reads to the writable roots is what
    previously left the deployment credentials readable, so do not "unify" them.

    `allow_network` asks for the proxy bridge, not for the host's network: the
    namespace is unshared either way. It is honoured only when the deployment
    actually has a live proxy socket (`netproxy.proxy_socket`); otherwise the
    command runs offline and a warning says so. This parameter is the seam the
    per-command rules plug into: the caller passes
    `network_allowed() and bash_rules.needs_network(command)` once m8-a lands,
    and nothing else in this module has to change.

    `thread_workspace_root` is covered with a tmpfs before the write allowlist
    is bound, so a thread sees its own workspace and the shared directories
    under that root and nothing of any other thread's. Omitted = no mask, which
    is the old behaviour: every workspace on the host stays readable.

    `tmp_dir` is bind-mounted at /tmp, so programs find a writable temp dir
    where they look for one by default. It is per-workspace on purpose: temp
    files must neither outlive the thread nor be visible to another one. None
    substitutes a private tmpfs.

    `empty_dir` is the read-only directory bind-mounted over a missing
    *intermediate* deny component, and the empty CURL_HOME. Pass one explicitly
    to keep the argv fully deterministic (tests do); otherwise a process-wide
    one is created lazily, which is the only impurity in this function.

    The returned argv starts with bwrap unless a seccomp filter applies, in
    which case a `/bin/sh -c 'exec "$@" 9<"$0"'` preamble opens the filter on
    the descriptor bwrap reads and execs bwrap in place. `seccomp.detach`
    recovers the bwrap argv.

    `unshare_pid` puts the command in its own PID namespace, so everything it
    started ends when the sandbox does — without it a timed-out `find /` kept
    running as an orphan. `fresh_proc` mounts a new /proc to match; an
    unprivileged container cannot (`fresh_proc_mountable`), and then the
    read-only root's host /proc stays visible, which is inconsistent with the
    namespace but does not weaken the lifecycle guarantee.
    """
    workspace_roots = list(allow_write)
    allow_write, package_dir = sandbox_subagent.prepare_build_inputs(allow_write, package_dir, _norm)
    normalize_mount = (lambda path: path) if bind_fds is not None else _norm
    allowed = [normalize_mount(p) for p in allow_write]
    for original, resolved in zip(allow_write, allowed):
        if bind_fds is None and not os.path.isdir(resolved):
            # bwrap would abort with "Can't find source path", a message that
            # does not survive the tool wrapper.
            raise SandboxConfigError(
                f"allow_write path does not exist or is not a directory: {original}"
            )

    # A bridged run needs a live proxy socket. Asked for one and there is none
    # → the run goes ahead offline rather than with the host's network: the
    # switch is a request, the socket is the capability.
    proxy_sock = netproxy.proxy_socket() if allow_network else None
    if allow_network and proxy_sock is None:
        logger.warning(
            "sandbox: network was requested but %s names no live proxy socket "
            "— this command runs with no network access",
            netproxy.ENV_PROXY_SOCKET)
    bridged = proxy_sock is not None
    filter_path = seccomp.profile_path(seccomp.profile_for(network=bridged))

    argv = [bwrap, "--unshare-user", "--new-session", "--die-with-parent"]
    if unshare_pid:
        # Namespace flag only — the matching `--proc /proc` mount goes after the
        # read-only root below, or the root bind masks it.
        argv += ["--unshare-pid"]
    # Unconditional. bwrap has no per-domain policy, so the old opt-in could
    # only drop this flag and share the *host's* namespace — which put the
    # agent server, Postgres and viewer-TD one `curl localhost` away. Egress is
    # bridged in over a Unix socket below instead, where a policy can sit.
    argv += ["--unshare-net"]
    argv += seccomp.bwrap_args(filter_path)

    # ── environment: wipe, then restore a vetted allowlist ───────────────
    # Masking credential files on disk is not enough on its own: the server
    # process has already loaded .env.studio / config/models.yaml into its own
    # environment, and bwrap inherits it verbatim, so `env | grep -i key`
    # would sidestep the entire read blacklist. This lives in the builder
    # rather than at the call site so the sandbox boundary is fully described
    # by this one function.
    argv += ["--clearenv"]
    # The host's TMPDIR is never forwarded, and no TMPDIR is set either: /tmp
    # itself is made writable below, which is what R wanted all along and what
    # wine cannot survive an alternative to (see the `--bind … /tmp` comment).
    # The host's own proxy variables are never forwarded: they describe the
    # host's egress topology, and the sandbox's proxy is not the host's. When
    # a run is bridged, `sandbox_env_args` sets its own pointing at the
    # in-sandbox forwarder.
    for name in ENV_PASSTHROUGH:
        value = os.environ.get(name)
        if value is not None:
            argv += ["--setenv", name, value]
    if bridged:
        argv += netproxy.sandbox_env_args()
    # curl reads $CURL_HOME/.curlrc before $HOME/.curlrc, and this host's
    # $HOME/.curlrc says `proxy=http://ga.dp.tech:8118` — under `--ro-bind / /`
    # plus a forwarded HOME that hijacked every curl in the sandbox. The file
    # is masked by DEFAULT_DENY_READ as well; this is the half that also works
    # when a caller passes its own deny list.
    empty = empty_dir or _empty_dir()
    argv += ["--setenv", "CURL_HOME", empty]
    # The same shape for pip: $HOME/.config/pip/pip.conf of the host user names
    # that user's own mirror, which the sandbox's allow-listed egress may refuse
    # (a 403 on every install). /dev/null is pip's documented way to ignore all
    # configuration files; an index the deployment wants is passed through as
    # PIP_INDEX_URL (ENV_PASSTHROUGH), and with none pip uses its default.
    argv += ["--setenv", "PIP_CONFIG_FILE", os.devnull]
    if package_dir is not None:
        # A user base, deliberately NOT `pip --target` + PYTHONPATH. --target
        # does not consult what is already installed: it resolves the whole
        # dependency tree into the destination, so one `pip install pingouin`
        # (204 KB) landed 524 MB across 68 packages — pandas 3.0.5 shadowing the
        # system's 2.3.3, numpy 2.5.2 shadowing 1.26.4 — and PYTHONPATH put all
        # of it ahead of site-packages for every thread at once. --user reuses
        # the preinstalled stack and lands 18 MB for the same command. It also
        # needs no PYTHONPATH: site adds the user site-packages by itself.
        argv += ["--setenv", "PYTHONUSERBASE", normalize_mount(package_dir)]
        # So that a plain `pip install X` goes there without the agent having to
        # remember a flag. (A deployment running inside a virtualenv would have
        # to drop this: pip refuses --user there.)
        argv += ["--setenv", "PIP_USER", "1"]
        # The same door for R. Without it install.packages() targets the site
        # library under the read-only root and fails, so the agent could set up
        # its own Python environment but not its R one — an asymmetry with no
        # reason behind it other than that R predates PYTHONUSERBASE.
        argv += ["--setenv", "R_LIBS_USER", os.path.join(normalize_mount(package_dir), "R")]
    # matplotlib is named here, which is a compromise: this module otherwise
    # knows nothing about what runs inside it. It earns the exception by
    # writing its cache to $HOME/.config, which the read-only root makes
    # unwritable — so every single call rebuilds the font cache into a
    # throwaway temp dir before drawing anything. Anchored to the shared
    # package dir when there is one, so the rebuild happens once per
    # deployment rather than once per thread.
    cache_root = sandbox_subagent.cache_root(package_dir, cwd, normalize_mount)
    argv += ["--setenv", "MPLCONFIGDIR", os.path.join(cache_root, ".mplconfig")]
    # The start-up hook that notes empty plot panels at the end of a tool result
    # (pyhooks/sitecustomize.py). Inert unless the script imports matplotlib.
    if os.path.isfile(os.path.join(PYTHON_HOOK_DIR, "sitecustomize.py")):
        argv += ["--setenv", "PYTHONPATH", normalize_mount(PYTHON_HOOK_DIR)]
        # The parameter echo's declarations (param_decls): one JSON value per
        # command, built from the skills in scope for this workspace.
        decls_json = param_decls.declarations_json()
        if decls_json:
            argv += ["--setenv", "TD_PARAM_DECLS", decls_json]
    # Same disease, wider cure: fontconfig looks in $XDG_CACHE_HOME/fontconfig
    # then $HOME/.cache, both read-only here, so every R plot printed
    # "No writable cache directories". XDG_CACHE_HOME covers fontconfig and
    # every other tool that follows the spec, and a cache is by definition
    # rebuildable — unlike XDG_CONFIG_HOME, which would hide the host's real
    # user configuration from tools that legitimately read it.
    argv += ["--setenv", "XDG_CACHE_HOME", os.path.join(cache_root, ".cache")]

    # ── writes: read-only root, then a writable /dev, then the allowlist ──
    argv += ["--ro-bind", "/", "/"]
    argv += ["--dev", "/dev"]
    if unshare_pid and fresh_proc:
        argv += ["--proc", "/proc"]
    # A writable /tmp, not a TMPDIR pointing elsewhere. The read-only root left
    # /tmp unwritable, and the first fix for that — TMPDIR=<workspace>/.tmp —
    # made every real wine program abort at startup: this host's wine-9.0 dies
    # the moment TMPDIR exists in its environment, whatever it is set to
    # (reproduced with no sandbox at all; `TMPDIR= wine cmd /c ver` is enough).
    # Mounting the same per-workspace directory *at* /tmp gives R its writable
    # temp dir, leaves wine alone, and additionally stops the host's own /tmp
    # from being readable in here — which `--ro-bind / /` otherwise allows.
    # Placed before the write allowlist so a workspace that lives under /tmp is
    # still bound back over it. No tmp_dir (tests, and any caller that has not
    # created one) gets a private tmpfs rather than the host's /tmp.
    used_bind_fds: set[int] = set()
    if tmp_dir is not None:
        if bind_fds is not None:
            argv += ["--bind-fd", str(sandbox_subagent.take_bind_fd(bind_fds, tmp_dir, used_bind_fds)), "/tmp"]
        else:
            argv += ["--bind", _norm(tmp_dir), "/tmp"]
    else:
        argv += ["--tmpfs", "/tmp"]
    # Masks that sit above a writable root go in before the write allowlist, so
    # the allowlist binds the root back over them. Applied shallowest first: a
    # deeper mask laid down before a shallower one would be buried by it.
    pre_masks: list[tuple[int, int, list[str]]] = []
    # The other threads' workspaces. Two mount points, not one per sibling: a
    # deployment with a hundred threads would otherwise emit a hundred masks.
    if thread_workspace_root and os.path.isdir(thread_workspace_root):
        ws_root = _norm(thread_workspace_root)
        block = ["--tmpfs", ws_root]
        for name in THREAD_WORKSPACE_SHARED:
            shared = os.path.join(ws_root, name)
            if os.path.isdir(shared):
                block += ["--ro-bind", shared, shared]
        pre_masks.append((ws_root.count(os.sep), 0, block))
    # A deny-read directory that is the workspace or one of its ancestors
    # (e.g. a workspace living under a denied log directory).
    # Masked after the allowlist like every other deny, it buried the workspace
    # and bwrap died with "Can't chdir"; every bash and python_kernel call in
    # that thread failed. Masked here instead, its other contents stay hidden
    # and only the writable root comes back.
    deny_read_paths = _expand_deny_read(deny_read)
    readonly_mounts = _readonly_extra_mounts(workspace_roots, tmp_dir)
    # NOTE: Keep module helper ref before thread_workspace_root param shadows it.
    configured_thread_root = globals()["thread_workspace_root"]()
    # The dedicated state directory (job DB and its companions) is masked as a
    # whole, here, so the mask goes down before the writable roots are bound
    # back through it. Masking its files one by one needed an existence check
    # that raced SQLite's short-lived -journal, and never covered a companion
    # file created after this argv was built.
    ws_block_root = (_norm(thread_workspace_root)
                     if thread_workspace_root and os.path.isdir(thread_workspace_root)
                     else None)
    before_collapse = set(deny_read_paths)
    deny_read_paths = _collapse_dedicated_state_dir(
        deny_read_paths,
        protected_paths=[
            *allowed,
            *workspace_roots,
            cwd,
            tmp_dir,
            package_dir,
            os.environ.get("STUDIO_WORKSPACE"),
            thread_workspace_root,
            configured_thread_root,
            DEPLOYMENT_ROOT,
            *READ_BACK_UNDER_MASKS,
            *(src for src, _ in readonly_mounts),
            *(tgt for _, tgt in readonly_mounts),
            *(p for p in readonly_extra() if os.path.isabs(os.path.expanduser(p))),
            bwrap,
            empty,
            proxy_sock,
            sys.prefix,
            sys.base_prefix,
            sys.executable,
        ],
        restore_roots=[*(_norm(a) for a in allowed), *([ws_block_root] if ws_block_root else [])],
        # A read-only bind onto /tmp is applied before the workspace binds.
        unrestorable_paths=[src for src, tgt in readonly_mounts if tgt == '/tmp'],
    )
    collapsed_dirs = set(deny_read_paths) - before_collapse
    covering = {p for p in deny_read_paths
                if os.path.isdir(p) and (
                    any(_within(a, [p]) for a in allowed)
                    or (p in collapsed_dirs and (
                        any(_within(_norm(a), [p]) for a in allowed)
                        or (ws_block_root is not None and _within(ws_block_root, [p]))))
                )}
    for p in sorted(covering):
        _note_covering_deny(p, [a for a in allowed if _within(a, [p])])
        pre_masks.append((p.count(os.sep), 1, ["--tmpfs", p]))
    for _depth, _order, fragment in sorted(pre_masks, key=lambda m: (m[0], m[1])):
        argv += fragment
    if bridged:
        # Before the deny-read masks below on purpose: they cover the
        # deployment tree with a tmpfs, and the forwarder script lives in it.
        # bwrap applies operations in order, so binding it here keeps the copy
        # at /run/td/bridge.py after its source disappears.
        argv += netproxy.sandbox_mount_args(proxy_sock)
    # A read-only /tmp bind must precede workspace binds under /tmp, so it
    # cannot cover the workspace mount that follows it.
    for source, target in readonly_mounts:
        if target == '/tmp':
            argv += ["--ro-bind", source, target]
    ro_prods, rw_subs, scratch_pairs = _layout_mounts(workspace_roots, deny_write, tmp_dir, normalize_mount)
    plan = sandbox_subagent.WorkspaceMountPlan(
        ro_prods=ro_prods, rw_subs=rw_subs, deny_mounts=_deny_write_mounts(deny_write, allowed),
        scratch_pairs=scratch_pairs, tmp_dir=tmp_dir, empty=empty,
        append_deny=_append_deny_write_binds, append_rebinds=_append_layout_rebinds, used_fds=used_bind_fds,
    )
    sandbox_subagent.append_workspace_mounts(argv, allowed, bind_fds, plan)
    for source, target in readonly_mounts:
        if target != '/tmp':
            argv += ["--ro-bind", source, target]

    # ── deny-read: dirs masked with tmpfs, files with /dev/null ──────────
    #    Missing paths are skipped: a missing file holds no secret (deny-write blocks its creation).
    #    Except creatable storage dirs (review snapshots, <state_dir>/backups): a persistent sandbox
    #    mounts --tmpfs over them up front so later host writes never show under the live view.
    #    backups only when its state dir already is a real directory (never create parents here). No _within filter.
    from topdown_agent.agent.review_snapshot import creatable_storage_directories
    from topdown_agent.runtime.state_db import state_dir as _state_dir
    _bk = [_sd / "backups"] if (_sd := _state_dir()).is_dir() and not _sd.is_symlink() else []
    creatable = {v for d in (*creatable_storage_directories(_allow_cwd=True), *_bk)
                 for v in (str(d), os.path.realpath(d))}
    secret_anc = state_dir_secret_ancestors(
        writable_roots=tuple(allowed), include_configured=False,
        symlink_error=SandboxConfigError if not deny_write and deny_read else None,
    ) if deny_read else ()
    ro_dirs = ({p for p in (*secret_anc, *(_norm(s) for s in product_secret_paths())) if _within(p, allowed)}
               if deny_write and deny_read else set())
    read_backs = [p for p in READ_BACK_UNDER_MASKS if os.path.isdir(p) and _within(p, deny_read_paths)]
    state_dir_guard.append_deny_read_masks(
        argv, (p for p in deny_read_paths if p not in covering), creatable, ro_dirs, empty, read_backs=read_backs,
    )
    for p in read_backs:
        argv += ["--ro-bind", p, p]

    # The forwarder is started by the same shell that runs the command, so its
    # exit status is still the command's (the prelude only ever reports into
    # stderr) and it dies with the sandbox's PID namespace.
    prelude = netproxy.bridge_prelude() if bridged else ""
    argv += ["--chdir", normalize_mount(cwd), "--", "bash", "-c", prelude + command]
    return seccomp.attach(argv, filter_path)


# Surface a mis-derived deployment root at import time rather than never.
check_deployment_root()
