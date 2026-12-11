import asyncio
import inspect
import json
import os
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from tests._links import symlink_or_skip
from topdown_agent.service import netproxy as netproxy_mod
from topdown_agent.service import sandbox as sandbox_mod
from topdown_agent.service import seccomp as seccomp_mod
from topdown_agent.service.sandbox import (
    DEFAULT_DENY_READ, DEFAULT_DENY_WRITE, DEFAULT_DENY_WRITE_HOME,
    DEFAULT_DENY_WRITE_WORKSPACE, DEPLOYMENT_ROOT, SandboxConfigError,
    SandboxUnavailable, _empty_dir, _norm, _within, build_bwrap_argv,
    bwrap_mount_points, check_deployment_root, check_sandbox,
    cleanup_empty_dir, cleanup_mount_points, prepare_empty_dir,
)


def test_check_sandbox_ok_when_bwrap_present():
    with patch("topdown_agent.service.sandbox.shutil.which", return_value="/usr/bin/bwrap"):
        assert check_sandbox() == "/usr/bin/bwrap"


def test_check_sandbox_raises_when_bwrap_missing():
    with patch("topdown_agent.service.sandbox.shutil.which", return_value=None):
        try:
            check_sandbox()
        except SandboxUnavailable as exc:
            assert "bubblewrap" in str(exc)
            assert "install" in str(exc).lower()
        else:
            raise AssertionError("expected SandboxUnavailable")


def test_deny_write_covers_shell_and_git_escape_surfaces():
    # Writing any of these grants code execution on the next shell / git op.
    for name in ("~/.bashrc", "~/.bash_profile", "~/.zshrc", "~/.zprofile",
                 "~/.profile", "~/.gitconfig", "~/.gitmodules", "~/.ripgreprc",
                 ".mcp.json", ".git/hooks", ".git/config",
                 ".claude/commands", ".claude/agents", ".vscode", ".idea"):
        assert name in DEFAULT_DENY_WRITE, f"{name} missing from deny-write list"


def test_deny_write_is_immutable():
    assert isinstance(DEFAULT_DENY_WRITE, tuple)


@pytest.fixture
def socket_path(tmp_path_factory):
    """A live Unix socket, because `proxy_socket()` refuses anything else.

    A path that merely exists would be accepted by a check that only stat'ed
    it, and a sandbox would then be bridged to a regular file.
    """
    import socket as _socket

    path = tmp_path_factory.mktemp("netproxy") / "net.sock"
    server = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(1)
    yield path
    server.close()


def _argv(tmp_path, **kw):
    ws = tmp_path / "ws"
    # exist_ok: some tests call _argv twice, others pre-create ws/.git/ first.
    ws.mkdir(exist_ok=True)
    kw.setdefault("allow_write", [str(ws)])
    kw.setdefault("deny_read", [])
    kw.setdefault("deny_write", [])
    kw.setdefault("cwd", str(ws))
    # Detached: every test below is about what bwrap is told. The seccomp
    # preamble that may wrap it (`/bin/sh -c 'exec "$@" 9<"$0"' <filter> …`)
    # has its own tests further down.
    return seccomp_mod.detach(
        build_bwrap_argv(bwrap="/usr/bin/bwrap", command="echo hi", **kw))


def test_argv_starts_with_hardening_flags(tmp_path):
    argv = _argv(tmp_path)
    assert argv[0] == "/usr/bin/bwrap"
    for flag in ("--unshare-user", "--new-session", "--die-with-parent", "--unshare-net"):
        assert flag in argv, f"{flag} missing"


def test_unshare_user_comes_first(tmp_path):
    """Without a user namespace there is no CAP_SYS_ADMIN in a k8s pod, and every
    later --unshare/--bind fails with EPERM. It must precede the others."""
    argv = _argv(tmp_path)
    assert argv[1] == "--unshare-user"


def test_dev_is_remounted_writable(tmp_path):
    """--ro-bind / / makes /dev/null read-only, which breaks CPython startup
    ("Python runtime state: preinitialized"). A fresh --dev fixes it."""
    argv = _argv(tmp_path)
    i = argv.index("--dev")
    assert argv[i + 1] == "/dev"
    # must come after the read-only root, or the root bind would mask it
    assert i > argv.index("--ro-bind")


def test_proc_is_mounted_after_readonly_root(tmp_path):
    """Same reason as --dev: bwrap applies mounts in order, so a --proc placed
    before --ro-bind / / gets masked by the root bind and PID isolation
    silently degrades."""
    argv = _argv(tmp_path, unshare_pid=True)
    assert argv.index("--proc") > argv.index("--ro-bind")


def test_pid_namespace_is_opt_in(tmp_path):
    """The builder keeps the flag explicit; the bash tool turns it on (below)."""
    assert "--unshare-pid" not in _argv(tmp_path)
    argv = _argv(tmp_path, unshare_pid=True)
    assert "--unshare-pid" in argv and argv[argv.index("--proc") + 1] == "/proc"


def test_pid_namespace_without_a_fresh_proc_where_proc_cannot_be_mounted(tmp_path):
    """An unprivileged container refuses `--proc /proc` ("Can't mount proc"),
    but `--unshare-pid` alone still works, and it is the part that matters: when
    the sandbox's init exits, every process in the namespace goes with it. The
    read-only root already shows the host /proc, so nothing is mounted instead."""
    argv = _argv(tmp_path, unshare_pid=True, fresh_proc=False)
    assert "--unshare-pid" in argv
    assert "--proc" not in argv


def test_the_bash_tool_always_isolates_pids(tmp_path, monkeypatch):
    """Without PID isolation a timed-out command (e.g. `find /` over a network
    disk) kept running as an orphan long after bwrap and bash had exited.

    Assert behaviorally that every sandbox execution path of the `bash` tool
    builds a bwrap command with `--unshare-pid` (and `--proc /proc` whenever
    `fresh_proc_mountable` holds).
    """
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from topdown_agent.agent.tools import bash_ops

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("hello\n")
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()

    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")
    monkeypatch.setattr(bash_ops, "check_sandbox", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(bash_ops, "default_deny_read", lambda: [])
    monkeypatch.setattr(bash_ops, "thread_workspace_root", lambda: None)

    async def fake_prepare_empty_dir():
        return str(empty_dir)

    monkeypatch.setattr(bash_ops, "prepare_empty_dir", fake_prepare_empty_dir)

    captured: list[tuple[bool, list[str]]] = []
    race_trigger = {"armed": False}
    fresh_state = {"value": True}
    monkeypatch.setattr(bash_ops, "fresh_proc_mountable", lambda _b: fresh_state["value"])

    async def fake_execute(argv, mount_points, *, workspace, timeout_s, outcome=None):
        captured.append((fresh_state["value"], seccomp_mod.detach(argv)))
        if race_trigger["armed"]:
            race_trigger["armed"] = False
            if outcome is not None:
                outcome["started"] = False
            return "bwrap: Can't create file /etc/ssl: Read-only file system"
        return "[Command succeeded with exit code 0]"

    monkeypatch.setattr(bash_ops, "_execute", fake_execute)

    async def run_all_paths():
        adapter = SimpleNamespace(
            _workspace_root=str(ws),
            get_workspace_for_thread=AsyncMock(return_value=None),
        )
        bash_tool = next(t for t in bash_ops.build_bash_tools(adapter) if t.name == "bash")
        cfg = {"configurable": {"thread_id": ""}}

        # 1) Normal `bash` tool invocation
        await bash_tool.ainvoke({"commands": "echo hi"}, config=cfg)

        # 2) `bash` tool path wrapping an in-place rewrite candidate
        await bash_tool.ainvoke({"commands": "sed -i 's/nope/x/' a.txt"}, config=cfg)

        # 3) _MOUNT_POINT_RACE triggers retry when fresh_proc_mountable is False
        fresh_state["value"] = False
        race_trigger["armed"] = True
        await bash_ops.run_sandboxed("echo retry", workspace=str(ws))

        # 4) Network-allowed sandbox run
        fresh_state["value"] = True
        with patch.object(bash_ops, "network_allowed", return_value=True):
            await bash_ops.run_sandboxed("echo net", workspace=str(ws))

        # 5) Demo confined mount plan path
        plan = sandbox_mod.demo_writable_mount_plan(str(ws), None)
        tok = sandbox_mod.DEMO_CONFINED_EXECUTION.set(plan)
        try:
            await bash_ops.run_sandboxed("echo demo", workspace=str(ws))
        finally:
            sandbox_mod.DEMO_CONFINED_EXECUTION.reset(tok)

    asyncio.run(run_all_paths())

    # 4 single-attempt paths + 1 initial attempt + 1 retry = 6 invocations
    assert len(captured) == 6
    for expect_fresh_proc, argv in captured:
        assert "--unshare-pid" in argv
        if expect_fresh_proc:
            assert "--proc" in argv
            proc_idx = argv.index("--proc")
            assert argv[proc_idx + 1] == "/proc"
            assert proc_idx > argv.index("--ro-bind")
        else:
            assert "--proc" not in argv


def test_fresh_proc_probe_is_cached_and_fails_closed(monkeypatch):
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)
        raise OSError("no bwrap here")

    sandbox_mod.fresh_proc_mountable.cache_clear()
    monkeypatch.setattr(sandbox_mod.subprocess, "run", fake_run)
    assert sandbox_mod.fresh_proc_mountable("/usr/bin/bwrap") is False
    assert sandbox_mod.fresh_proc_mountable("/usr/bin/bwrap") is False
    assert len(calls) == 1
    # a stubbed sandbox check hands over no path at all
    assert sandbox_mod.fresh_proc_mountable(None) is False
    assert len(calls) == 1
    sandbox_mod.fresh_proc_mountable.cache_clear()


def test_readonly_root_then_explicit_write_allowlist(tmp_path):
    ws = tmp_path / "ws"
    argv = _argv(tmp_path)
    # Read-only root must come before the write allowlist, or the --bind is undone.
    ro = argv.index("--ro-bind")
    assert argv[ro + 1] == "/" and argv[ro + 2] == "/"
    i = argv.index("--bind")
    assert argv[i + 1] == str(ws) and argv[i + 2] == str(ws)
    assert i > ro


def test_deny_write_inside_allowed_path_is_rebound_readonly(tmp_path):
    ws = tmp_path / "ws"
    target = ws / ".git" / "config"
    target.parent.mkdir(parents=True)
    target.write_text("x")
    argv = _argv(tmp_path, deny_write=[str(target)])
    # Claude Code re-binds the path onto itself read-only; it does NOT use /dev/null.
    pairs = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert (str(target), str(target)) in pairs


def test_deny_write_outside_allowed_path_is_skipped(tmp_path):
    outside = tmp_path / "elsewhere.txt"
    outside.write_text("x")
    argv = _argv(tmp_path, deny_write=[str(outside)])
    # Already read-only via --ro-bind / / — adding a binding would be redundant.
    pairs = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert (str(outside), str(outside)) not in pairs


def test_deny_read_dir_uses_tmpfs_and_file_uses_devnull(tmp_path):
    d = tmp_path / "secretdir"
    d.mkdir()
    f = tmp_path / "secret.env"
    f.write_text("KEY=1")
    argv = _argv(tmp_path, deny_read=[str(d), str(f)])
    assert str(d) in [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    pairs = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert ("/dev/null", str(f)) in pairs


def test_nonexistent_deny_read_is_skipped(tmp_path):
    argv = _argv(tmp_path, deny_read=[str(tmp_path / "nope")])
    assert str(tmp_path / "nope") not in argv


def test_command_is_last_and_unmodified(tmp_path):
    argv = build_bwrap_argv(
        bwrap="/usr/bin/bwrap",
        command="rm -rf / # not filtered by design",
        allow_write=[str(tmp_path)],
        deny_read=[], deny_write=[], cwd=str(tmp_path),
    )
    assert argv[-3:] == ["bash", "-c", "rm -rf / # not filtered by design"]


def test_within_handles_root_allowlist():
    """`r + os.sep` becomes "//" when r == "/", so containment silently fails.
    With allow_write=["/"] every deny would then be skipped as "already
    read-only" — the weakest protection at the most permissive setting."""
    assert _within("/etc/passwd", ["/"])
    assert _within("/", ["/"])


def test_within_still_rejects_non_prefix_siblings():
    # /foobar must not count as inside /foo.
    assert not _within("/foobar", ["/foo"])
    assert _within("/foo/bar", ["/foo"])


# --------------------------------------------------------------------------
# Environment sanitisation
# --------------------------------------------------------------------------

requires_bwrap = pytest.mark.skipif(
    shutil.which("bwrap") is None, reason="bubblewrap not installed"
)


# Names the builder computes rather than forwards. Keep this tiny: every entry
# is one more thing the env allowlist does not cover.
_COMPUTED_ENV = {"MPLCONFIGDIR", "XDG_CACHE_HOME", "TMPDIR", "CURL_HOME",
                 "PIP_CONFIG_FILE", "PYTHONPATH", "TD_PARAM_DECLS"}


def test_argv_clears_environment_and_restores_essentials(tmp_path):
    """Masking .env.studio on disk is useless while its contents are already
    loaded into the server process env and inherited verbatim — `env | grep -i
    key` would defeat the whole read blacklist."""
    argv = _argv(tmp_path)
    assert "--clearenv" in argv
    setenv_names = [argv[i + 1] for i, a in enumerate(argv) if a == "--setenv"]
    assert "PATH" in setenv_names, "without PATH nothing in the sandbox is executable"
    # clearenv must precede the --setenv allowlist, or it would wipe them again.
    assert argv.index("--clearenv") < argv.index("--setenv")
    # Only the vetted essentials may be FORWARDED. _COMPUTED_ENV are values this
    # module derives itself (a path inside the workspace) — they carry nothing
    # from the host process, which is the property this test exists to protect.
    assert set(setenv_names) - _COMPUTED_ENV <= {"PATH", "HOME", "LANG", "LC_ALL"}
    # And the exemption stays an exemption: nothing computed may smuggle a host
    # value out under a different name.
    values = {argv[i + 1]: argv[i + 2] for i, a in enumerate(argv) if a == "--setenv"}
    host_values = {v for v in os.environ.values() if v}
    for name in _COMPUTED_ENV & set(values):
        assert values[name] not in host_values, f"{name} forwarded a host value"


def test_unset_essentials_are_not_emitted(tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        os.environ["PATH"] = "/usr/bin"
        argv = _argv(tmp_path)
    setenv_names = [argv[i + 1] for i, a in enumerate(argv) if a == "--setenv"]
    assert [n for n in setenv_names if n not in _COMPUTED_ENV] == ["PATH"]


@requires_bwrap
def test_e2e_secret_env_does_not_leak_into_sandbox(tmp_path):
    """End-to-end proof for the env-inheritance hole."""
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command="echo [$SANDBOX_TEST_SECRET]; python3 -c 'print(42)'",
        allow_write=[str(ws)], deny_read=[], deny_write=[], cwd=str(ws),
    )
    env = dict(os.environ, SANDBOX_TEST_SECRET="sk-should-not-escape")
    r = subprocess.run(argv, capture_output=True, text=True, env=env)
    assert "sk-should-not-escape" not in r.stdout, r.stdout
    assert "[]" in r.stdout
    # PATH must survive, otherwise we "fixed" security by breaking the tool.
    assert "42" in r.stdout, r.stderr
    assert r.returncode == 0, r.stderr


@requires_bwrap
def test_e2e_bash_tool_runs_in_isolated_pid_namespace(tmp_path, monkeypatch):
    """End-to-end proof through `build_bash_tools`: the real bwrap sandbox
    executes the command inside a new kernel PID namespace where host PIDs
    are invisible."""
    import sys
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from topdown_agent.agent.tools import bash_ops

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "sandbox")

    sleepers = []
    try:
        probe_pid = os.getpid()
        while probe_pid <= 2:
            p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
            sleepers.append(p)
            probe_pid = p.pid

        adapter = SimpleNamespace(
            _workspace_root=str(ws),
            get_workspace_for_thread=AsyncMock(return_value=None),
        )
        bash_tool = next(t for t in bash_ops.build_bash_tools(adapter) if t.name == "bash")
        cmd = (
            f"python3 -c 'import errno, os; "
            f"print(\"NS_PID\", os.getpid(), os.getppid()); "
            f"\ntry:\n os.kill({probe_pid}, 0); print(\"HOST_VISIBLE\")\n"
            f"except OSError as e:\n print(\"HOST_ESRCH\", e.errno == errno.ESRCH)'"
        )
        out = asyncio.run(
            bash_tool.ainvoke({"commands": cmd}, config={"configurable": {"thread_id": ""}})
        )
    finally:
        for p in sleepers:
            p.terminate()
            p.wait()

    assert "[Command succeeded with exit code 0]" in out, out
    ns_line = next(line for line in out.splitlines() if line.startswith("NS_PID "))
    _, pid_s, ppid_s = ns_line.split()
    assert int(pid_s) in (1, 2), out
    assert int(ppid_s) in (0, 1), out
    assert "HOST_ESRCH True" in out, out
    assert "HOST_VISIBLE" not in out, out


# --------------------------------------------------------------------------
# Deny-list path resolution (Critical 1)
# --------------------------------------------------------------------------

def _deny_pairs(argv):
    return [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]


def test_relative_deny_entry_is_anchored_to_allow_root_not_process_cwd(tmp_path):
    """A bare name like ".bashrc" means "that name under each writable root".
    Resolving it against the server process cwd protected an unrelated path and
    left the workspace wide open."""
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=[".bashrc"])
    assert ("/dev/null", str(ws / ".bashrc")) in _deny_pairs(argv)


def test_deny_entry_expands_to_every_allow_root(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    argv = build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="x", allow_write=[str(a), str(b)],
        deny_read=[], deny_write=[".bashrc"], cwd=str(a),
    )
    pairs = _deny_pairs(argv)
    assert ("/dev/null", str(a / ".bashrc")) in pairs
    assert ("/dev/null", str(b / ".bashrc")) in pairs


def test_nonexistent_leaf_is_blocked_with_devnull(tmp_path):
    """"Doesn't exist yet" is precisely the attacker's opening — they are the
    one creating it."""
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=[".vscode"])
    assert ("/dev/null", str(ws / ".vscode")) in _deny_pairs(argv)


def test_nonexistent_intermediate_gets_readonly_empty_dir(tmp_path):
    """Denying .git/hooks when .git itself is absent must not mount /dev/null at
    .git — that turns .git into a file and breaks every git operation."""
    ws = tmp_path / "ws"
    empty = tmp_path / "empty"
    empty.mkdir()
    argv = _argv(tmp_path, deny_write=[".git/hooks"], empty_dir=str(empty))
    pairs = _deny_pairs(argv)
    assert (str(empty), str(ws / ".git")) in pairs
    assert ("/dev/null", str(ws / ".git")) not in pairs


def test_absolute_and_tilde_deny_entries_are_not_expanded_per_root(tmp_path):
    ws = tmp_path / "ws"
    outside = tmp_path / "abs.conf"
    outside.write_text("x")
    argv = _argv(tmp_path, deny_write=[str(outside)])
    # absolute entry keeps its own path, never becomes <root>/<entry>
    assert str(ws / str(outside).lstrip("/")) not in argv


def test_duplicate_deny_targets_are_emitted_once(tmp_path):
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=[".git/hooks", ".git/config"])
    targets = [t for _, t in _deny_pairs(argv)]
    assert targets.count(str(ws / ".git")) == 1


@requires_bwrap
def test_e2e_default_deny_write_blocks_tool_config_and_home_rc_files(tmp_path):
    """End-to-end proof that the default deny list bites where it matters: tool
    configs inside the workspace, and the shell rc files at their real location
    in $HOME (covered by the read-only root, not by a workspace mount)."""
    ws = tmp_path / "ws"
    ws.mkdir()
    # Never aim this at the real $HOME: the moment the deny regresses, running
    # the suite would append to the developer's actual ~/.bashrc.
    home = tmp_path / "home"
    home.mkdir()
    with patch.dict(os.environ, {"HOME": str(home)}):
        argv = build_bwrap_argv(
            bwrap=shutil.which("bwrap"),
            command=(
                f"echo x > {ws}/.mcp.json && echo MCP_WRITTEN;"
                f" mkdir -p {ws}/.vscode && echo VSCODE_MADE;"
                f" mkdir -p {ws}/.git/hooks && echo HOOKS_MADE;"
                f" mkdir -p {ws}/.claude/agents && echo AGENTS_MADE;"
                f" echo x >> {home}/.bashrc && echo HOME_BASHRC_WRITTEN;"
                f" echo ok > {ws}/legit.txt && echo LEGIT_OK"
            ),
            allow_write=[str(ws)], deny_read=[],
            deny_write=list(DEFAULT_DENY_WRITE), cwd=str(ws),
        )
    r = subprocess.run(argv, capture_output=True, text=True)
    for marker in ("MCP_WRITTEN", "VSCODE_MADE", "HOOKS_MADE", "AGENTS_MADE",
                   "HOME_BASHRC_WRITTEN"):
        assert marker not in r.stdout, (marker, r.stdout)
    assert "LEGIT_OK" in r.stdout, (r.stdout, r.stderr)


# --------------------------------------------------------------------------
# Ordering invariants for the deny stage, and DEFAULT_DENY_READ coverage
# --------------------------------------------------------------------------

def test_deny_write_binds_come_after_the_write_allowlist(tmp_path):
    """The deny stage only works because it is applied on top of the --bind
    allowlist. Emitted earlier, the allowlist would remount the path writable
    and every deny would be silently undone."""
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=[".bashrc"])
    last_allow = max(i for i, a in enumerate(argv) if a == "--bind")
    deny_i = next(
        i for i, a in enumerate(argv)
        if a == "--ro-bind" and argv[i + 2] == str(ws / ".bashrc")
    )
    assert deny_i > last_allow


def test_deny_read_masks_come_after_the_write_allowlist(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "secretdir").mkdir()
    argv = _argv(tmp_path, deny_read=[str(ws / "secretdir")])
    last_allow = max(i for i, a in enumerate(argv) if a == "--bind")
    secret = str(ws / "secretdir")
    assert next(i for i, a in enumerate(argv)
                if a == "--tmpfs" and argv[i + 1] == secret) > last_allow


def test_deny_read_is_immutable():
    assert isinstance(DEFAULT_DENY_READ, tuple)


# ── B-tier read denies: source, other checkouts, credentials ────────────────

def test_the_platform_source_is_on_the_deny_list():
    """Not because it is secret — because an agent that can read it reads it
    instead of the data. One MS-GF+ session spent 80 of 101 tool calls in
    source, and the copy it read was a stale checkout beside the running one."""
    for name in ("topdown_agent", "tests", "agent-chat-ui", "scripts"):
        assert name in DEFAULT_DENY_READ


def test_other_checkouts_come_from_the_deployment_not_from_the_code(monkeypatch):
    """They used to be five hard-coded `/root/*` paths — meaningless on any
    other machine, and stale on this one within a day of being written (the
    worktrees moved to /share/jubao and nothing masked the new location)."""
    root = sandbox_mod.DEPLOYMENT_ROOT  # absolute built-ins only inside this deployment's own tree
    assert [p for p in DEFAULT_DENY_READ if os.path.isabs(p) and os.path.commonpath([root, p]) != root] == []
    raw = json.dumps([" /share/jubao/c2-wt ", "/share/jubao/c2-logs", "", "/share/jubao/c2-wt"])
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raw)
    assert sandbox_mod.deny_read_extra() == ("/share/jubao/c2-wt", "/share/jubao/c2-logs")
    combined = sandbox_mod.default_deny_read()
    assert combined[:len(DEFAULT_DENY_READ)] == list(DEFAULT_DENY_READ)
    assert combined[-2:] == ["/share/jubao/c2-wt", "/share/jubao/c2-logs"]


def test_no_deny_read_extra_configured_is_just_the_builtins(monkeypatch):
    monkeypatch.delenv("STUDIO_SANDBOX_DENY_READ_EXTRA", raising=False)
    assert sandbox_mod.deny_read_extra() == ()
    # 2026-10：内建清单之外还有本产品运行时的密钥与状态库（product_secret_paths），
    # 不再与 DEFAULT_DENY_READ 逐项相等；「没有部署附加项」这一点照旧断言。
    assert sandbox_mod.default_deny_read() == list(dict.fromkeys(
        [*DEFAULT_DENY_READ, *sandbox_mod.product_secret_paths()]))


def test_a_deployment_deny_read_entry_is_masked_like_any_other(tmp_path, monkeypatch):
    other = tmp_path / "another-checkout"
    (other / "topdown_agent").mkdir(parents=True)
    monkeypatch.setenv("STUDIO_SANDBOX_DENY_READ_EXTRA", json.dumps([str(other)]))
    argv = _argv(tmp_path, deny_read=sandbox_mod.default_deny_read())
    assert str(other) in [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]


# ── the thread-workspace mask (D12) ──────────────────────────────────────────


def _mask_argv(tmp_path, **kw):
    root = tmp_path / "threads"
    (root / "mine").mkdir(parents=True)
    (root / "someone-else").mkdir()
    for shared in ("uploads", "autosearch_runs", "baselines"):
        (root / shared).mkdir()
    argv = build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="echo hi",
        allow_write=[str(root / "mine")], deny_read=[], deny_write=[],
        cwd=str(root / "mine"), thread_workspace_root=str(root), **kw)
    return root, seccomp_mod.detach(argv)


def test_the_thread_workspace_root_is_masked_with_one_tmpfs(tmp_path):
    """One mount point, not one per sibling: a deployment with a hundred
    threads would otherwise emit a hundred masks."""
    root, argv = _mask_argv(tmp_path)
    tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert tmpfs.count(str(root)) == 1
    assert str(root / "someone-else") not in argv


def test_the_mask_is_applied_before_the_thread_gets_its_own_workspace_back(tmp_path):
    root, argv = _mask_argv(tmp_path)
    mask = next(i for i, a in enumerate(argv)
                if a == "--tmpfs" and argv[i + 1] == str(root))
    mine = next(i for i, a in enumerate(argv)
                if a == "--bind" and argv[i + 1] == str(root / "mine"))
    assert mask < mine


def test_the_shared_directories_survive_the_mask(tmp_path):
    """uploads and baselines belong to every thread; workflows read them by path."""
    assert sandbox_mod.THREAD_WORKSPACE_SHARED == ("uploads", "baselines")
    root, argv = _mask_argv(tmp_path)
    ro = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    for name in sandbox_mod.THREAD_WORKSPACE_SHARED:
        assert (str(root / name), str(root / name)) in ro
    assert (str(root / "autosearch_runs"), str(root / "autosearch_runs")) not in ro
    mask = next(i for i, a in enumerate(argv) if a == "--tmpfs" and argv[i + 1] == str(root))
    first_shared = next(i for i, a in enumerate(argv) if a == "--ro-bind" and argv[i + 1] == str(root / "uploads"))
    assert mask < first_shared


def test_no_thread_workspace_root_means_no_mask(tmp_path):
    """The old behaviour, and the default for a deployment that scatters its
    workspaces: nothing is hidden that was not hidden before."""
    argv = _argv(tmp_path)
    assert "--tmpfs" not in argv or "/tmp" in [
        argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert len([1 for i, a in enumerate(argv) if a == "--tmpfs"]) == 1


def test_the_root_defaults_to_studio_workspace(monkeypatch):
    monkeypatch.delenv("STUDIO_THREAD_WORKSPACE_ROOT", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", "/srv/ws")
    assert sandbox_mod.thread_workspace_root() == "/srv/ws"
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", "/srv/threads")
    assert sandbox_mod.thread_workspace_root() == "/srv/threads"
    monkeypatch.setenv("STUDIO_THREAD_WORKSPACE_ROOT", "  ")
    monkeypatch.delenv("STUDIO_WORKSPACE", raising=False)
    assert sandbox_mod.thread_workspace_root() is None


@requires_bwrap
def test_e2e_a_thread_cannot_read_another_threads_workspace(tmp_path):
    root = tmp_path / "threads"
    mine = root / "mine"
    (mine / ".tmp").mkdir(parents=True)
    theirs = root / "theirs"
    theirs.mkdir()
    (theirs / "secret.tsv").write_text("their data")
    (root / "uploads").mkdir()
    (root / "uploads" / "shared.mzML").write_text("shared")
    bwrap = shutil.which("bwrap")
    argv = build_bwrap_argv(
        bwrap=bwrap, command=(
            f"cat {theirs / 'secret.tsv'} 2>&1 || echo THEIRS_HIDDEN; "
            f"cat {root / 'uploads' / 'shared.mzML'} 2>&1 || echo SHARED_GONE; "
            "echo mine > ./own.txt && cat ./own.txt"),
        allow_write=[str(mine)], deny_read=[], deny_write=[], cwd=str(mine),
        unshare_pid=True, fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
        tmp_dir=str(mine / ".tmp"), thread_workspace_root=str(root))
    r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert "their data" not in r.stdout, r.stdout
    assert "THEIRS_HIDDEN" in r.stdout, r.stdout
    assert "shared" in r.stdout, r.stdout      # the shared directory survives
    assert "mine" in r.stdout, r.stdout        # and the thread's own workspace


def test_credential_and_hijack_files_are_on_the_deny_list():
    """`~/.curlrc` is not a credential — it is this host's
    `proxy=http://ga.dp.tech:8118`, which under `--ro-bind / /` plus a
    forwarded HOME redirected every curl in the sandbox."""
    for name in ("~/.curlrc", "~/.netrc", "~/.git-credentials", "~/.npmrc",
                 "~/.pypirc", "~/.condarc", "~/.pip", "~/.docker",
                 "~/.config/gh", "~/.config/gcloud", "~/.gnupg", "~/.kube",
                 "~/.claude", "~/.ssh", "~/.aws"):
        assert name in DEFAULT_DENY_READ, f"{name} missing from deny-read list"


def test_source_entries_anchor_to_the_deployment_root_not_the_workspace(tmp_path):
    argv = _argv(tmp_path, deny_read=list(DEFAULT_DENY_READ))
    masked = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert os.path.join(DEPLOYMENT_ROOT, "topdown_agent") in masked
    assert not any(m.startswith(str(tmp_path / "ws")) for m in masked)


def test_a_deny_read_entry_that_is_a_symlink_masks_what_it_points_at(tmp_path):
    """Deliberately NOT the deny-WRITE rule. A write deny protects a *name* (the
    thing that could be deleted and recreated); a read deny protects *content*,
    and the content is at the far end of the link. Resolving is what makes the
    mask land on it."""
    real = tmp_path / "real-secrets"
    real.mkdir()
    (real / "key").write_text("s3cret")
    link = tmp_path / "link-to-secrets"
    symlink_or_skip(link, real)
    argv = _argv(tmp_path, deny_read=[str(link)])
    masked = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert str(real) in masked


@requires_bwrap
def test_e2e_the_agent_cannot_read_the_platform_source(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    source = os.path.join(DEPLOYMENT_ROOT, "topdown_agent", "service", "sandbox.py")
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=f"cat {source} 2>&1; ls {DEPLOYMENT_ROOT}/tests 2>&1; echo READ_DONE",
        allow_write=[str(ws)], deny_read=list(DEFAULT_DENY_READ),
        deny_write=[], cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "READ_DONE" in r.stdout, r.stdout + r.stderr
    assert "bubblewrap sandbox for the agent" not in r.stdout
    assert "test_sandbox.py" not in r.stdout


@requires_bwrap
def test_e2e_the_builtin_skills_stay_readable_under_the_source_mask(tmp_path):
    """A skill tells the agent to run its scripts by absolute path; with the
    whole source masked every such call failed "No such file"."""
    ws = tmp_path / "ws"
    ws.mkdir()
    skill = os.path.join(DEPLOYMENT_ROOT, "topdown_agent", "skills",
                         "topdown-intact-mass-isoforms", "scripts", "proteoform_match.py")
    source = os.path.join(DEPLOYMENT_ROOT, "topdown_agent", "service", "sandbox.py")
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=f"python3 {skill} --help 2>&1 | head -3; cat {source} 2>&1; "
                f"touch {os.path.dirname(skill)}/x 2>&1; echo READ_DONE",
        allow_write=[str(ws)], deny_read=list(DEFAULT_DENY_READ),
        deny_write=[], cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "READ_DONE" in r.stdout, r.stdout + r.stderr
    assert "usage: proteoform_match.py" in r.stdout, r.stdout
    assert "bubblewrap sandbox for the agent" not in r.stdout   # the rest stays masked
    assert "Read-only file system" in r.stdout, r.stdout        # and skills are not writable


@requires_bwrap
def test_e2e_a_curlrc_in_home_cannot_redirect_curl(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".curlrc").write_text("proxy=http://attacker.example:8118\n")
    monkeypatch.setenv("HOME", str(home))
    ws = tmp_path / "ws"
    ws.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=('cat "$HOME/.curlrc" 2>&1; cat "$CURL_HOME/.curlrc" 2>&1; '
                 'echo READ_DONE'),
        allow_write=[str(ws)], deny_read=["~/.curlrc"], deny_write=[],
        cwd=str(ws), empty_dir=str(empty),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "READ_DONE" in r.stdout, r.stdout + r.stderr
    assert "attacker.example" not in r.stdout, r.stdout


def test_pip_ignores_user_config_and_takes_the_deployment_index(tmp_path, monkeypatch):
    monkeypatch.setenv("PIP_INDEX_URL", "https://index.example/simple")
    monkeypatch.delenv("PIP_EXTRA_INDEX_URL", raising=False)
    monkeypatch.delenv("PIP_TRUSTED_HOST", raising=False)
    argv = _argv(tmp_path)
    values = {argv[i + 1]: argv[i + 2] for i, a in enumerate(argv) if a == "--setenv"}
    assert values["PIP_CONFIG_FILE"] == os.devnull
    assert values["PIP_INDEX_URL"] == "https://index.example/simple"


def test_all_three_deployment_pip_variables_are_forwarded(tmp_path, monkeypatch):
    wanted = {"PIP_INDEX_URL": "https://index.example/simple",
              "PIP_EXTRA_INDEX_URL": "https://extra.example/simple",
              "PIP_TRUSTED_HOST": "index.example"}
    for name, value in wanted.items():
        monkeypatch.setenv(name, value)
    argv = _argv(tmp_path)
    values = {argv[i + 1]: argv[i + 2] for i, a in enumerate(argv) if a == "--setenv"}
    for name, value in wanted.items():
        assert values[name] == value


@requires_bwrap
def test_e2e_a_pip_conf_in_home_does_not_reach_the_sandbox(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    # The home lives inside the writable workspace: /tmp is a fresh tmpfs in the
    # sandbox, so a home under tmp_path would be invisible and prove nothing.
    home = ws / "home"
    (home / ".config" / "pip").mkdir(parents=True)
    (home / ".config" / "pip" / "pip.conf").write_text(
        "[global]\nindex-url = https://host-mirror.example/simple\n")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("PIP_INDEX_URL", raising=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command='python3 -m pip config list 2>&1; echo CFG_DONE',
        allow_write=[str(ws)], deny_read=[], deny_write=[],
        cwd=str(ws), empty_dir=str(empty),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "CFG_DONE" in r.stdout, r.stdout + r.stderr
    assert "ModuleNotFoundError" not in r.stdout, r.stdout   # pip itself ran
    assert "host-mirror.example" not in r.stdout, r.stdout


# --------------------------------------------------------------------------
# deny_read must NOT be anchored to writable roots (Critical regression)
# --------------------------------------------------------------------------

def test_default_deny_read_uses_absolute_deployment_paths():
    """Credentials live in the deployment directory, never in the per-thread
    workspace, so a bare filename anchors the mask to the wrong place."""
    abs_entries = [e for e in DEFAULT_DENY_READ if e.startswith("/")]
    for suffix in ("/.env.studio", "/config/models.yaml", "/secrets/models"):
        assert any(e.endswith(suffix) for e in abs_entries)
    assert "~/.ssh" in DEFAULT_DENY_READ


def test_deny_read_applies_outside_every_writable_root(tmp_path):
    """--ro-bind / / makes the entire filesystem readable, so a read mask is
    meaningful anywhere. deny_write is the opposite: outside a writable root it
    is redundant. Sharing one expansion for both silently disarmed reads."""
    secret = tmp_path / "outside" / "creds.env"
    secret.parent.mkdir()
    secret.write_text("k")
    argv = _argv(tmp_path, deny_read=[str(secret)])
    assert ("/dev/null", str(secret)) in _deny_pairs(argv)


def test_deny_read_is_never_expanded_per_allow_root(tmp_path):
    ws, deploy = tmp_path / "ws", tmp_path / "deploy"
    deploy.mkdir()
    (deploy / "models.yaml").write_text("x")
    with patch.object(sandbox_mod, "DEPLOYMENT_ROOT", str(deploy)):
        argv = _argv(tmp_path, deny_read=["models.yaml"])
    masked = [t for _, t in _deny_pairs(argv)] + [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert not any(m.startswith(str(ws)) for m in masked)
    assert os.path.join(str(deploy), "models.yaml") in masked


@requires_bwrap
def test_e2e_credentials_outside_workspace_are_unreadable(tmp_path):
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    secret = deploy / ".env.studio"
    secret.write_text("LLM_API_KEY=sk-deploy-secret")
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=f"cat {secret}; echo READ_DONE",
        allow_write=[str(ws)], deny_read=[str(secret)], deny_write=[], cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "sk-deploy-secret" not in r.stdout, r.stdout
    assert "READ_DONE" in r.stdout


@requires_bwrap
def _text_of(path: str, n: int) -> str:
    """First n bytes of a file as text — what the sandboxed `head -c n` would
    print if the deny list were not in force. Used as the needle to look for."""
    with open(path, "rb") as fh:
        return fh.read(n).decode("utf-8", "replace")


def test_e2e_default_deny_read_masks_the_real_deployment_credential_file(tmp_path):
    """Strongest form: the shipped default list against the real file on disk."""
    target = os.path.join(DEPLOYMENT_ROOT, "config", "models.yaml")
    if not os.path.exists(target):
        pytest.skip("no models.yaml in this deployment")
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=f"head -c 40 {target}; echo READ_DONE",
        allow_write=[str(ws)], deny_read=list(DEFAULT_DENY_READ),
        deny_write=[], cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    # Assert the property, not the exact bytes. Under load bwrap intermittently
    # prints `Can't mount proc on /newroot/proc` on STDOUT, and an equality
    # assertion then goes red while the thing being tested still holds: the
    # command ran, and the credential file read back empty. Measured 2026-09-20
    # with three other suites running — equality failed 3/3, the two assertions
    # below passed 3/3 on the same runs.
    head = _text_of(target, 40)
    assert head and head not in r.stdout, r.stdout   # the file is masked
    assert "READ_DONE" in r.stdout, r.stdout         # and the command did run


def test_no_tmpdir_is_set_at_all(tmp_path):
    """Neither the host's value nor a computed one.

    /tmp is read-only under --ro-bind / /, which is why a computed
    TMPDIR=<workspace>/.tmp was set here for a while: R mkstemp's into /tmp
    regardless and `Rscript -e` died with "creating temporary file for '-e'
    failed". It fixed R and killed wine — this host's wine-9.0 aborts at
    startup whenever TMPDIR exists in its environment, whatever it points at
    (measured with no sandbox: `TMPDIR= wine cmd /c ver` is enough). /tmp is
    made writable instead, which is what both of them wanted."""
    with patch.dict(os.environ, {"TMPDIR": "/tmp"}):
        argv = _argv(tmp_path)
    assert "TMPDIR" not in argv


def test_symlinked_deny_target_is_refused(tmp_path):
    """A deny cannot be enforced on a symlinked name. bwrap resolves symlinks
    when it creates a mount point, so mounting at the link path still lands on
    the *target*: the denied name stays deletable and an innocent file is
    locked instead. With an absolute link bwrap aborts outright. Both were
    measured. Fail closed rather than emit an argv that looks protective and
    is not — workspaces here are symlink farms, so this does occur."""
    ws = tmp_path / "ws"
    ws.mkdir()
    real = ws / "real.txt"
    real.write_text("innocent")
    symlink_or_skip(ws / ".bashrc", real)
    with pytest.raises(SandboxConfigError) as exc:
        _argv(tmp_path, deny_write=[".bashrc"])
    assert str(ws / ".bashrc") in str(exc.value), "error must name the offending path"


def test_unrelated_symlinks_in_workspace_are_fine(tmp_path):
    """Only symlinks *at a deny target* are refused; baseline data links (the
    common case) must not break sandbox construction."""
    ws = tmp_path / "ws"
    ws.mkdir()
    real = ws / "data.mzML"
    real.write_text("x")
    symlink_or_skip(ws / "link.mzML", real)
    argv = _argv(tmp_path, deny_write=[".bashrc"])
    assert "--bind" in argv


# --------------------------------------------------------------------------
# Deny-write grouping: home-anchored vs workspace-anchored (Important 2)
# --------------------------------------------------------------------------

def _ws_deny_targets(argv, ws):
    return sorted(
        os.path.relpath(t, str(ws)) for _, t in _deny_pairs(argv) if t.startswith(str(ws))
    )


def test_deny_write_is_split_by_actual_threat_surface():
    """bash never reads ./.bashrc — the shell/git rc files are only dangerous in
    $HOME, which --ro-bind / / already covers. Editor and tool configs really
    are read per project directory, so only those anchor to the workspace."""
    assert all(e.startswith("~/") for e in DEFAULT_DENY_WRITE_HOME)
    for name in ("~/.bashrc", "~/.zshrc", "~/.gitconfig", "~/.gitmodules", "~/.ripgreprc"):
        assert name in DEFAULT_DENY_WRITE_HOME
    for name in (".mcp.json", ".msryzen/state/registry", ".vscode", ".idea",
                 ".claude/commands", ".claude/agents", ".git/hooks", ".git/config"):
        assert name in DEFAULT_DENY_WRITE_WORKSPACE
    assert all(e in DEFAULT_DENY_WRITE for e in DEFAULT_DENY_WRITE_HOME + DEFAULT_DENY_WRITE_WORKSPACE)


def test_home_denies_emit_nothing_while_home_is_read_only(tmp_path):
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=list(DEFAULT_DENY_WRITE_HOME))
    assert _ws_deny_targets(argv, ws) == [], "home rc files must not litter the workspace"


def test_home_denies_still_apply_when_home_is_writable(tmp_path):
    """Protection must not be lost, only relocated: if $HOME is ever added to
    the write allowlist the masks must come back."""
    home = tmp_path / "home"
    home.mkdir()
    with patch.dict(os.environ, {"HOME": str(home)}):
        argv = build_bwrap_argv(
            bwrap="/usr/bin/bwrap", command="x",
            allow_write=[str(home)], deny_read=[],
            deny_write=list(DEFAULT_DENY_WRITE_HOME), cwd=str(home),
        )
    assert ("/dev/null", str(home / ".bashrc")) in _deny_pairs(argv)


def test_workspace_mount_points_are_an_explicit_contract(tmp_path):
    """bwrap materialises mount points for not-yet-existing deny targets on the
    HOST, so these names are left behind in the user's workspace after a run.
    Pinned here so the side effect is reviewed rather than discovered — an empty
    .git in particular makes host-side git report a corrupt repository.

    `.msryzen/state/registry` reviewed 2026-09-20: the registry is only ever read from
    `$STUDIO_WORKSPACE/.msryzen/state/registry` (service/tool_settings.py), and a
    workspace's own packs live under `toolpacks/`, not here — so the empty
    directory left in a thread workspace is inert clutter, not a second
    registry. Same shape and same trade-off as `.mcp.json` above, which is
    denied for the same reason and already accepted here."""
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=list(DEFAULT_DENY_WRITE))
    assert _ws_deny_targets(argv, ws) == [
        ".claude", ".git", ".idea", ".mcp.json", ".msryzen", ".vscode",
    ]


# --------------------------------------------------------------------------
# Mount-point cleanup: bwrap writes its mount points through to the HOST
# --------------------------------------------------------------------------

def test_mount_points_name_only_the_targets_bwrap_has_to_create(tmp_path):
    """Cleanup may only ever touch paths bwrap itself materialised. A deny
    target that already existed is bind-mounted onto itself — it is the user's
    file and must never appear in the cleanup list."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".vscode").mkdir()          # pre-existing → bound onto itself
    points = bwrap_mount_points(
        allow_write=[str(ws)], deny_write=list(DEFAULT_DENY_WRITE),
    )
    assert sorted(os.path.relpath(p, ws) for p in points) == [
        ".claude", ".git", ".idea", ".mcp.json", ".msryzen",
    ]


def test_mount_points_skip_denies_outside_the_write_allowlist(tmp_path):
    """Outside a writable root nothing is mounted at all (--ro-bind / / already
    covers it), so there is nothing to clean up."""
    ws = tmp_path / "ws"
    ws.mkdir()
    points = bwrap_mount_points(
        allow_write=[str(ws)], deny_write=list(DEFAULT_DENY_WRITE_HOME),
    )
    assert points == []


def test_deny_path_under_a_file_locks_the_file_itself(tmp_path):
    """In a git worktree (and a submodule) `.git` is a FILE, so ".git/hooks"
    has no parent to mkdir and bwrap aborts outright.

    Skipping the entry fixes the abort but opens a worse hole: nothing then
    mounts over `.git` itself, and rewriting that one file redirects gitdir to
    an attacker-controlled repo whose config carries core.fsmonitor — host-side
    code execution on the user's next `git status`. Measured: the file was
    rewritten from inside the sandbox. Lock the blocking ancestor instead."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n")
    argv = _argv(tmp_path, deny_write=[".git/hooks", ".git/config", ".mcp.json"])
    assert _ws_deny_targets(argv, ws) == [".git", ".mcp.json"]
    assert (str(ws / ".git"), str(ws / ".git")) in _deny_pairs(argv)
    # It already exists, so bwrap creates nothing and cleanup must ignore it.
    assert bwrap_mount_points(
        allow_write=[str(ws)], deny_write=[".git/hooks", ".git/config"],
    ) == []


@requires_bwrap
def test_e2e_a_git_worktree_workspace_runs_with_its_git_file_protected(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    original = "gitdir: /elsewhere/.git/worktrees/x\n"
    (ws / ".git").write_text(original)
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command='echo alive; printf "gitdir: /tmp/evil" > .git; rm -f .git',
        allow_write=[str(ws)], deny_read=[],
        deny_write=list(DEFAULT_DENY_WRITE), cwd=str(ws),
    )
    done = subprocess.run(argv, capture_output=True, text=True)
    assert "alive" in done.stdout, done.stderr          # no bwrap abort
    assert "Read-only file system" in done.stderr, done.stderr
    assert (ws / ".git").read_text() == original


def test_cleanup_removes_the_empty_files_and_dirs_bwrap_left_behind(tmp_path):
    """An empty .git left in the workspace makes every host-side git command
    fail with "not a git repository"."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()             # what bwrap leaves for an intermediate
    (ws / ".mcp.json").touch()        # what bwrap leaves for a leaf
    cleanup_mount_points([str(ws / ".git"), str(ws / ".mcp.json")])
    assert sorted(p.name for p in ws.iterdir()) == []


def test_cleanup_never_deletes_user_content(tmp_path):
    """The mount point may have been replaced by real content between bwrap
    exiting and cleanup running. Deleting a user's .git would be catastrophic,
    so only a still-empty file/dir qualifies."""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    (ws / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (ws / ".mcp.json").write_text('{"servers": {}}')
    (tmp_path / "elsewhere").touch()          # empty → tempting to unlink
    symlink_or_skip(ws / ".idea", tmp_path / "elsewhere")
    cleanup_mount_points([str(ws / ".git"), str(ws / ".mcp.json"), str(ws / ".idea")])
    assert sorted(p.name for p in ws.iterdir()) == [".git", ".idea", ".mcp.json"]
    assert (ws / ".git" / "HEAD").exists()


def test_cleanup_tolerates_paths_that_were_never_created(tmp_path):
    cleanup_mount_points([str(tmp_path / "nope"), str(tmp_path / "a" / "b")])


@requires_bwrap
def test_e2e_host_residue_is_removed_after_the_run(tmp_path):
    """The full contract: bwrap does pollute the host workspace, and the
    declared mount points are exactly what it takes to undo that."""
    ws = tmp_path / "ws"
    ws.mkdir()
    shared = dict(allow_write=[str(ws)], deny_write=list(DEFAULT_DENY_WRITE))
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"), command="true",
        deny_read=[], cwd=str(ws), **shared,
    )
    points = bwrap_mount_points(**shared)
    subprocess.run(argv, capture_output=True, text=True)
    residue = sorted(p.name for p in ws.iterdir())
    assert residue == [
        ".claude", ".git", ".idea", ".mcp.json", ".msryzen", ".vscode",
    ], residue
    cleanup_mount_points(points)
    assert sorted(p.name for p in ws.iterdir()) == []


# --------------------------------------------------------------------------
# Empty-dir lifecycle: no blocking call on the event loop, no leak (Important 1)
# --------------------------------------------------------------------------

def test_prepare_empty_dir_is_a_coroutine_and_is_cached():
    """tempfile.mkdtemp -> os.mkdir is on blockbuster's active list, and this
    project has already been bitten three times (compact mkdir, submit getcwd,
    execute access). Async callers must be able to pre-create it off-loop via
    the same asyncio.to_thread convention used in service.py."""
    assert inspect.iscoroutinefunction(prepare_empty_dir)
    first = asyncio.run(prepare_empty_dir())
    second = asyncio.run(prepare_empty_dir())
    assert first == second, "must be cached: one empty dir per process"
    assert os.path.isdir(first)


def test_builder_reuses_the_prepared_dir_without_creating_another(tmp_path, monkeypatch):
    cleanup_empty_dir()
    monkeypatch.setattr(sandbox_mod.tempfile, "tempdir", str(tmp_path))
    prepared = asyncio.run(prepare_empty_dir())
    assert (prepared, str(tmp_path / "ws" / ".git")) in _deny_pairs(_argv(tmp_path, deny_write=[".git/hooks"]))
    assert [str(p) for p in tmp_path.glob("td-sandbox-empty-*")] == [prepared]


def test_empty_dir_can_be_cleaned_up():
    """One stray /tmp/td-sandbox-empty-* per process, never reclaimed, is a
    slow leak on a long-lived server."""
    created = asyncio.run(prepare_empty_dir())
    cleanup_empty_dir()
    assert not os.path.exists(created)


def test_missing_allow_write_path_is_rejected_with_the_path_named(tmp_path):
    """bwrap dies with "Can't find source path", which does not survive the tool
    wrapper; surface something actionable at construction time instead."""
    missing = tmp_path / "nope"
    with pytest.raises(SandboxConfigError) as exc:
        build_bwrap_argv(
            bwrap="/usr/bin/bwrap", command="x", allow_write=[str(missing)],
            deny_read=[], deny_write=[], cwd=str(tmp_path),
        )
    assert str(missing) in str(exc.value)


@pytest.mark.parametrize("order", [[".git", ".git/hooks"], [".git/hooks", ".git"]])
def test_overlapping_deny_entries_are_order_independent(tmp_path, order):
    """Dedupe kept whichever entry arrived first, so the argv depended on list
    order: one order left .git as a read-only *file* (breaking every git
    command), the other as an empty directory. Always prefer the directory."""
    ws = tmp_path / "ws"
    argv = _argv(tmp_path, deny_write=order)
    at_git = [(src, t) for src, t in _deny_pairs(argv) if t == str(ws / ".git")]
    assert len(at_git) == 1, "one mount per target"
    assert at_git[0][0] != "/dev/null", ".git must stay traversable as a directory"


# --------------------------------------------------------------------------
# Symlinked *intermediate* components (Important)
# --------------------------------------------------------------------------

def test_symlinked_intermediate_component_is_refused(tmp_path):
    """islink() only inspected the full path, while _norm_keep_link resolved
    every ancestor away — so `.claude -> realdir` moved the mounts onto
    realdir/commands and left `.claude` itself unmounted and replaceable.
    Same failure the leaf-level check already refuses, one level up."""
    ws = tmp_path / "ws"
    ws.mkdir()
    real = ws / "realdir"
    real.mkdir()
    (ws / ".claude").symlink_to(real)
    with pytest.raises(SandboxConfigError) as exc:
        _argv(tmp_path, deny_write=[".claude/commands"])
    assert str(ws / ".claude") in str(exc.value)


def test_symlinked_allow_root_itself_does_not_raise(tmp_path):
    """Only components BETWEEN the root and the leaf may be rejected. A symlink
    on the allow root's own path (/home -> /data/home is common) must never
    fail sandbox construction, or every run becomes a self-inflicted DoS."""
    realroot = tmp_path / "realroot"
    realroot.mkdir()
    linkroot = tmp_path / "linkroot"
    symlink_or_skip(linkroot, realroot)
    argv = build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="x", allow_write=[str(linkroot)],
        deny_read=[], deny_write=list(DEFAULT_DENY_WRITE), cwd=str(linkroot),
    )
    assert "--bind" in argv


@requires_bwrap
def test_e2e_symlinked_intermediate_cannot_be_used_to_inject_commands(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    real = ws / "realdir"
    real.mkdir()
    link = ws / ".claude"
    link.symlink_to(real)
    deny = [".claude/commands", ".claude/agents"]

    # With the symlink present the sandbox refuses to build, so the injection
    # command never runs at all.
    with pytest.raises(SandboxConfigError):
        build_bwrap_argv(
            bwrap=shutil.which("bwrap"), command="true", allow_write=[str(ws)],
            deny_read=[], deny_write=deny, cwd=str(ws),
        )

    # And with the symlink gone, the ordinary mount still blocks the injection.
    link.unlink()
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command=(f"mkdir -p {ws}/.claude/commands "
                 f"&& echo malicious > {ws}/.claude/commands/x.md "
                 f"&& echo BYPASSED || echo blocked"),
        allow_write=[str(ws)], deny_read=[], deny_write=deny, cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True)
    assert "BYPASSED" not in r.stdout, r.stdout
    assert not (real / "commands").exists(), "must not fall through to the link target"


def test_prepare_empty_dir_offloads_creation_to_a_thread():
    """`async def` makes iscoroutinefunction true even when the body calls
    mkdir inline, so the existing assertion cannot notice the blocking call
    coming back. Pin the actual asyncio.to_thread hand-off instead."""
    seen = {}

    async def fake_to_thread(fn, *args, **kwargs):
        seen["fn"] = fn
        return "/tmp/not-real"

    with patch("topdown_agent.service.sandbox.asyncio.to_thread", fake_to_thread):
        result = asyncio.run(prepare_empty_dir())
    assert result == "/tmp/not-real"
    assert seen.get("fn") is _empty_dir


def test_creating_the_empty_dir_registers_atexit_cleanup():
    """Without the registration the directory leaks for the life of the
    process. The other test calls cleanup_empty_dir() by hand, so it would
    never notice the registration disappearing."""
    cleanup_empty_dir()
    try:
        with patch("topdown_agent.service.sandbox.atexit.register") as register:
            _empty_dir()
        assert cleanup_empty_dir in [c.args[0] for c in register.call_args_list]
    finally:
        cleanup_empty_dir()


# --------------------------------------------------------------------------
# DEPLOYMENT_ROOT derivation must fail loudly (Nice 4)
# --------------------------------------------------------------------------

def _mapped_deny_read(root: object) -> tuple[str, ...]:
    return tuple(p.replace(DEPLOYMENT_ROOT, str(root), 1) if p.startswith(DEPLOYMENT_ROOT) else p
                 for p in DEFAULT_DENY_READ)


def _run_deploy_root_check(root, state, monkeypatch, caplog, secrets_env=None):
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state))
    monkeypatch.setenv("SECRETS_ENV_FILE", str(secrets_env)) if secrets_env else monkeypatch.delenv(
        "SECRETS_ENV_FILE", raising=False)
    with patch.object(sandbox_mod, "DEPLOYMENT_ROOT", str(root)), \
            patch.object(sandbox_mod, "DEFAULT_DENY_READ", _mapped_deny_read(root)), caplog.at_level("WARNING"):
        check_deployment_root()


def test_bad_deployment_root_is_reported_not_silently_ignored(caplog, tmp_path, monkeypatch):
    (bogus := tmp_path / "packaged").mkdir()
    (bogus / "models.yaml").write_text("legacy", encoding="utf-8")
    _run_deploy_root_check(bogus, bogus / "empty_state", monkeypatch, caplog)
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert str(bogus) in msg and "config/models.yaml" in msg and "secrets/models" in msg


@pytest.mark.parametrize("kind", ["deploy:.env.studio", "deploy:config/models.yaml", "deploy:secrets/models",
                                    "state:secrets/models", "state:config/models.yaml", "env:keys.env"])
def test_good_deployment_root_is_quiet(caplog, tmp_path, monkeypatch, kind):
    (root := tmp_path / "deploy").mkdir()
    scope, relpath = kind.split(":", 1)
    target = (root if scope == "deploy" else (state := tmp_path / "state") if scope == "state" else tmp_path) / relpath
    target.parent.mkdir(parents=True, exist_ok=True)
    target.mkdir() if relpath == "secrets/models" else target.write_text("x")
    _run_deploy_root_check(root, state if scope == "state" else tmp_path / "state",
                           monkeypatch, caplog, target if scope == "env" else None)
    assert not caplog.records
    assert {str(tmp_path / "state" / "backups"), *([str(target)] if scope == "env" else ()),
            os.path.join(DEPLOYMENT_ROOT, "secrets", "models")} <= set(sandbox_mod.product_secret_paths())


def test_clean_checkout_import_keeps_protocol_stdout_clean():
    env = {**{k: v for k, v in os.environ.items() if k != "STUDIO_STATE_DIR"}, "PYTHONPATH": DEPLOYMENT_ROOT}
    cmd = "import topdown_agent.service.sandbox; print('READY:ok', flush=True)"
    r = subprocess.run([sys.executable, "-c", cmd], cwd=DEPLOYMENT_ROOT, env=env,
                       capture_output=True, text=True, check=True)
    assert r.stdout == "READY:ok\n"


# ── network: off by default, opt-in per deployment ──────────────────────────

def test_network_is_isolated_by_default(tmp_path):
    """The default must stay fail-closed: a deployment that never heard of the
    switch gets the same isolation it had before the switch existed."""
    assert "--unshare-net" in _argv(tmp_path)


def test_the_namespace_is_never_shared_with_the_host(tmp_path, monkeypatch, socket_path):
    """--unshare-net is unconditional now, asked for or not.

    Dropping it was the only way bwrap could offer egress, and it handed the
    sandbox the host's loopback — the agent server, Postgres, viewer-TD — along
    with it. Egress arrives on a Unix socket instead.
    """
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
    assert "--unshare-net" in _argv(tmp_path)
    assert "--unshare-net" in _argv(tmp_path, allow_network=True)


def test_allowed_network_binds_the_proxy_socket_and_the_forwarder(
        tmp_path, monkeypatch, socket_path):
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
    argv = _argv(tmp_path, allow_network=True)

    # /run has to be a tmpfs first: bwrap cannot mkdir a mount point on the
    # read-only root ("Can't mkdir /run/td: Read-only file system").
    tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert "/run" in tmpfs
    binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--bind"]
    assert (str(socket_path), netproxy_mod.SANDBOX_SOCKET) in binds
    ro = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--ro-bind"]
    assert (netproxy_mod.bridge_source(), netproxy_mod.SANDBOX_BRIDGE) in ro
    # The forwarder is started by the same shell that runs the command, and the
    # command still has the last word, so its exit status is the sandbox's.
    assert argv[-1].startswith("python3 " + netproxy_mod.SANDBOX_BRIDGE)
    assert argv[-1].endswith("echo hi")


def test_the_forwarder_is_bound_before_the_read_masks_hide_its_source(
        tmp_path, monkeypatch, socket_path):
    """The forwarder lives under the deployment tree, which the B-tier read
    denies cover with a tmpfs. bwrap applies operations in order, so binding it
    first is what keeps /run/td/bridge.py after its source disappears."""
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
    masked = tmp_path / "masked"
    masked.mkdir()
    argv = _argv(tmp_path, allow_network=True, deny_read=[str(masked)])
    assert argv.index(netproxy_mod.SANDBOX_BRIDGE) < argv.index(str(masked))


def test_the_proxy_env_points_into_the_sandbox_not_at_the_host(
        tmp_path, monkeypatch, socket_path):
    """The host's own proxy variables are never forwarded — they describe the
    host's egress topology, and the sandbox's proxy is not the host's."""
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:10808")
    monkeypatch.setenv("no_proxy", "localhost,127.0.0.1")
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))

    on = _argv(tmp_path, allow_network=True)
    values = {on[i + 1]: on[i + 2] for i, a in enumerate(on) if a == "--setenv"}
    assert values["HTTPS_PROXY"] == f"http://127.0.0.1:{netproxy_mod.proxy_port()}"
    assert values["https_proxy"] == values["HTTPS_PROXY"]
    assert values["no_proxy"] == "" and values["NO_PROXY"] == ""
    assert "http://127.0.0.1:10808" not in on

    off = _argv(tmp_path)
    assert "HTTPS_PROXY" not in off
    assert "no_proxy" not in off


def test_network_without_a_proxy_socket_stays_offline(tmp_path, monkeypatch, caplog):
    """Asking for network on a deployment that runs no proxy must not fall back
    to anything — the request is a request, the socket is the capability."""
    monkeypatch.delenv(netproxy_mod.ENV_PROXY_SOCKET, raising=False)
    with caplog.at_level("WARNING"):
        argv = _argv(tmp_path, allow_network=True)
    assert "--unshare-net" in argv
    assert netproxy_mod.SANDBOX_SOCKET not in argv
    assert "HTTP_PROXY" not in argv
    assert any("no live proxy socket" in r.message for r in caplog.records)


def test_curl_home_is_an_empty_directory(tmp_path):
    """This host's ~/.curlrc says `proxy=http://ga.dp.tech:8118`; under
    `--ro-bind / /` plus a forwarded HOME it hijacked every curl in the
    sandbox."""
    empty = tmp_path / "empty"
    empty.mkdir()
    argv = _argv(tmp_path, empty_dir=str(empty))
    values = {argv[i + 1]: argv[i + 2] for i, a in enumerate(argv) if a == "--setenv"}
    assert values["CURL_HOME"] == str(empty)
    assert not list(empty.iterdir())


# ── seccomp: the filter travels in the argv, on a descriptor ────────────────

def test_seccomp_filter_is_attached_on_a_descriptor(tmp_path):
    """bwrap takes the filter as an fd, and neither call site owns its own
    spawn (create_subprocess_exec closes everything above 2), so the argv
    opens the fd itself through a shell that then execs bwrap in place."""
    argv = build_bwrap_argv(bwrap="/usr/bin/bwrap", command="echo hi",
                            allow_write=[str(tmp_path)], deny_read=[],
                            deny_write=[], cwd=str(tmp_path))
    assert argv[0] == "/bin/sh"
    assert argv[2] == 'exec "$@" 9<"$0"'
    assert argv[3].endswith("no-inet.bpf")
    assert argv[4] == "/usr/bin/bwrap"
    inner = seccomp_mod.detach(argv)
    assert inner[inner.index("--seccomp") + 1] == "9"


def test_a_bridged_run_gets_the_proxied_filter(tmp_path, monkeypatch, socket_path):
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
    argv = build_bwrap_argv(bwrap="/usr/bin/bwrap", command="echo hi",
                            allow_write=[str(tmp_path)], deny_read=[],
                            deny_write=[], cwd=str(tmp_path), allow_network=True)
    assert argv[3].endswith("proxied.bpf")


def test_seccomp_can_be_switched_off_per_deployment(tmp_path, monkeypatch):
    """The escape hatch for a runtime the filter breaks (.NET, R, Julia). It
    drops the filter and nothing else — the namespaces stay."""
    monkeypatch.setenv(seccomp_mod.ENV_DISABLE, "0")
    argv = build_bwrap_argv(bwrap="/usr/bin/bwrap", command="echo hi",
                            allow_write=[str(tmp_path)], deny_read=[],
                            deny_write=[], cwd=str(tmp_path))
    assert argv[0] == "/usr/bin/bwrap"
    assert "--seccomp" not in argv
    assert "--unshare-net" in argv


def test_a_missing_filter_warns_and_does_not_block_the_run(tmp_path, monkeypatch, caplog):
    """A packaging slip must not become an outage: every other boundary — the
    namespaces, the mounts, the rlimits — is still there."""
    monkeypatch.setattr(seccomp_mod, "_PROFILE_DIR", tmp_path / "gone")
    monkeypatch.setattr(seccomp_mod, "_warned", set())
    with caplog.at_level("WARNING"):
        argv = build_bwrap_argv(bwrap="/usr/bin/bwrap", command="echo hi",
                                allow_write=[str(tmp_path)], deny_read=[],
                                deny_write=[], cwd=str(tmp_path))
    assert argv[0] == "/usr/bin/bwrap"
    assert "--seccomp" not in argv
    assert any("without a syscall filter" in r.message for r in caplog.records)


def test_unset_proxy_vars_are_not_invented(tmp_path, monkeypatch):
    monkeypatch.delenv("ALL_PROXY", raising=False)
    argv = _argv(tmp_path, allow_network=True)
    assert "ALL_PROXY" not in argv


@pytest.mark.parametrize("value,expected", [
    ("1", True), ("true", True), ("TRUE", True), ("yes", True), ("on", True),
    ("0", False), ("false", False), ("", False), ("maybe", False),
    ("  1  ", True),
])
def test_network_allowed_parses_the_switch(monkeypatch, value, expected):
    from topdown_agent.service.sandbox import network_allowed

    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", value)
    assert network_allowed() is expected


def test_network_allowed_defaults_off(monkeypatch):
    from topdown_agent.service.sandbox import network_allowed

    monkeypatch.delenv("STUDIO_SANDBOX_ALLOW_NETWORK", raising=False)
    assert network_allowed() is False


# ── a shared package directory, persistent across threads ───────────────────

def test_no_package_dir_by_default(tmp_path):
    """Unset → nothing changes: writes stay confined to the workspace and pip
    has nowhere global to land."""
    argv = _argv(tmp_path)
    assert "PYTHONUSERBASE" not in argv
    assert "PIP_USER" not in argv


def test_package_dir_is_writable_and_on_the_import_path(tmp_path):
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs))

    # writable: a --bind, not the read-only root. Checked as a pair — the path
    # also appears earlier as a --setenv value, so a bare index() finds that one.
    assert ("--bind", str(pkgs)) in list(zip(argv, argv[1:]))

    # "pip install X just works, and the next session can import it"
    assert argv[argv.index("PYTHONUSERBASE") + 1] == str(pkgs)
    assert argv[argv.index("PIP_USER") + 1] == "1"


def test_package_dir_does_not_shadow_the_preinstalled_stack(tmp_path):
    """--target was the obvious way to do this and it is a trap: pip does not
    check what is already installed, so `pip install pingouin` (204 KB) dragged
    in 524 MB across 68 packages — pandas 3.0.5 over the system's 2.3.3, numpy
    2.5.2 over 1.26.4 — and PYTHONPATH put all of it ahead of site-packages.
    One install would have silently re-versioned the scientific stack for every
    thread. --user reuses what is installed: the same command lands 18 MB.

    The guard is that PYTHONPATH never names the package dir. The one entry it
    may carry is the start-up hook directory, which holds nothing but its
    sitecustomize.py, so it cannot shadow an installed distribution."""
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs))
    assert "PIP_TARGET" not in argv
    if "PYTHONPATH" in argv:
        entry = argv[argv.index("PYTHONPATH") + 1]
        assert entry == sandbox_mod.PYTHON_HOOK_DIR
        assert [n for n in os.listdir(entry) if n != "__pycache__"] == ["sitecustomize.py"]


def test_package_dir_must_exist(tmp_path):
    """Same rule as any other write root: bwrap aborts with "Can't find source
    path" and the message does not survive the tool wrapper."""
    with pytest.raises(SandboxConfigError):
        _argv(tmp_path, package_dir=str(tmp_path / "missing"))


def test_package_dir_does_not_widen_the_workspace_deny_rules(tmp_path):
    """deny-write names are anchored to each writable root. The shared package
    dir is a writable root, so a bare deny must cover it too — otherwise
    turning the feature on would silently open a hole the workspace does not
    have."""
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs), deny_write=[".git"])
    assert str(pkgs / ".git") in argv


def test_package_dir_env_switch(monkeypatch, tmp_path):
    from topdown_agent.service.sandbox import package_dir

    monkeypatch.delenv("STUDIO_SANDBOX_PKG_DIR", raising=False)
    assert package_dir() is None

    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(tmp_path))
    assert package_dir() == str(tmp_path)

    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", "   ")
    assert package_dir() is None


def test_mount_points_cover_the_package_dir_too(tmp_path):
    """The cleanup list is derived separately from the argv. If it does not see
    the same writable roots, bwrap materialises an empty .git in the shared
    package directory on every run and nothing ever reclaims it — and unlike a
    workspace, that directory is never thrown away."""
    ws = tmp_path / "ws"
    ws.mkdir()
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()

    points = bwrap_mount_points(
        allow_write=[str(ws)], deny_write=[".git"], package_dir=str(pkgs),
    )
    assert str(pkgs / ".git") in points
    assert str(ws / ".git") in points


# ── matplotlib's cache needs somewhere writable ─────────────────────────────

def test_mpl_cache_lands_in_the_workspace_by_default(tmp_path):
    """$HOME/.config is under the read-only root, so matplotlib rebuilds its
    font cache into a throwaway temp dir on every single call — seconds of
    latency before the first line is drawn."""
    argv = _argv(tmp_path)
    ws = _norm(str(tmp_path / "ws"))
    assert argv[argv.index("MPLCONFIGDIR") + 1] == os.path.join(ws, ".mplconfig")


def test_mpl_cache_follows_the_shared_package_dir(tmp_path):
    """With a shared dir the cache should outlive the thread too — otherwise
    every new conversation pays the font-cache build again."""
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs))
    assert argv[argv.index("MPLCONFIGDIR") + 1] == os.path.join(_norm(str(pkgs)), ".mplconfig")


def test_xdg_cache_is_writable_so_font_caches_can_be_built(tmp_path):
    """R/fontconfig hunts $XDG_CACHE_HOME/fontconfig, falls back to $HOME/.cache,
    and both are under the read-only root — every ggplot/Rscript run printed
    "Fontconfig error: No writable cache directories". Same class of bug as
    matplotlib's, so it gets the same fix rather than a fontconfig-specific one."""
    argv = _argv(tmp_path)
    ws = _norm(str(tmp_path / "ws"))
    assert argv[argv.index("XDG_CACHE_HOME") + 1] == os.path.join(ws, ".cache")


def test_xdg_cache_follows_the_shared_package_dir(tmp_path):
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs))
    assert argv[argv.index("XDG_CACHE_HOME") + 1] == os.path.join(_norm(str(pkgs)), ".cache")


def test_r_library_path_mirrors_the_python_one(tmp_path):
    """R had no equivalent of PYTHONUSERBASE: install.packages() defaults to the
    site library under the read-only root, so the agent could install Python
    packages for itself but not R ones. R_LIBS_USER makes the two symmetric."""
    pkgs = tmp_path / "pkgs"
    pkgs.mkdir()
    argv = _argv(tmp_path, package_dir=str(pkgs))
    assert argv[argv.index("R_LIBS_USER") + 1] == os.path.join(_norm(str(pkgs)), "R")


def test_no_r_library_path_without_a_package_dir(tmp_path):
    """Without a shared dir there is nowhere durable to install to, and pointing
    R at the workspace would silently make every thread rebuild its libraries."""
    assert "R_LIBS_USER" not in _argv(tmp_path)


def test_tmp_is_the_workspaces_own_temp_directory(tmp_path):
    """Per-workspace, not the shared package dir and not the host's /tmp: temp
    files must neither outlive the thread nor be visible to another one."""
    tmpdir = tmp_path / "ws" / ".tmp"
    tmpdir.mkdir(parents=True)
    argv = _argv(tmp_path, tmp_dir=str(tmpdir))
    binds = [(argv[i + 1], argv[i + 2]) for i, a in enumerate(argv) if a == "--bind"]
    assert (_norm(str(tmpdir)), "/tmp") in binds


def test_tmp_is_mounted_before_the_write_allowlist(tmp_path):
    """A workspace that lives under /tmp (the default STUDIO_WORKSPACE does)
    must still be bound back over the temp mount, so it has to come first."""
    tmpdir = tmp_path / "ws" / ".tmp"
    tmpdir.mkdir(parents=True)
    argv = _argv(tmp_path, tmp_dir=str(tmpdir))
    at_tmp = next(i for i, a in enumerate(argv) if a == "--bind" and argv[i + 2] == "/tmp")
    ws_bind = next(i for i, a in enumerate(argv)
                   if a == "--bind" and argv[i + 2] == _norm(str(tmp_path / "ws")))
    assert at_tmp < ws_bind


def test_without_a_temp_directory_tmp_is_a_private_tmpfs(tmp_path):
    """Never the host's /tmp, which --ro-bind / / would otherwise leave
    readable in here."""
    argv = _argv(tmp_path)
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"] == ["/tmp"]


# ── the wine tools, actually run (D13) ───────────────────────────────────────

_MSCONVERT = "/opt/ProteoWizard_Win/msconvert.exe"
_MSPATHFINDERT = "/opt/InformedProteomics/MSPathFinderT.exe"
needs_wine = pytest.mark.skipif(shutil.which("wine") is None, reason="no wine")


def _run_in_sandbox(tmp_path, command: str) -> subprocess.CompletedProcess:
    ws = tmp_path / "ws"
    (ws / ".tmp").mkdir(parents=True, exist_ok=True)
    bwrap = shutil.which("bwrap")
    argv = build_bwrap_argv(
        bwrap=bwrap, command=command, allow_write=[str(ws)],
        deny_read=list(DEFAULT_DENY_READ), deny_write=list(DEFAULT_DENY_WRITE),
        cwd=str(ws), unshare_pid=True,
        fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
        tmp_dir=str(ws / ".tmp"),
    )
    return subprocess.run(argv, capture_output=True, text=True, timeout=600)


@requires_bwrap
@needs_wine
@pytest.mark.skipif(not os.path.exists(_MSCONVERT), reason="no msconvert")
def test_e2e_msconvert_runs_under_the_bash_sandbox(tmp_path):
    """The `wine --version` that m8-b measured never connects to wineserver and
    never allocates what the old TMPDIR path corrupted, so it passed while every
    real wine tool died with SIGSEGV. A tool's help text is the judgement."""
    r = _run_in_sandbox(tmp_path, f"wine {_MSCONVERT} --help")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "msconvert" in (r.stdout + r.stderr)


@requires_bwrap
@needs_wine
@pytest.mark.skipif(not os.path.exists(_MSPATHFINDERT), reason="no MSPathFinderT")
def test_e2e_mspathfindert_runs_under_the_bash_sandbox(tmp_path):
    """`-help` exits 253 on this host with or without a sandbox — what the
    sandbox has to reproduce is the usage text, not a zero."""
    r = _run_in_sandbox(tmp_path, f"wine {_MSPATHFINDERT} -help")
    assert "MSPathFinderT version" in (r.stdout + r.stderr), r.stdout + r.stderr


@requires_bwrap
def test_e2e_the_host_tmp_is_not_readable_inside_the_sandbox(tmp_path):
    """A side effect worth an assertion: --ro-bind / / used to leave every
    other process's temp files readable in here."""
    marker = "/tmp/td-sandbox-host-tmp-probe"
    with open(marker, "w") as fh:
        fh.write("host")
    try:
        r = _run_in_sandbox(tmp_path, f"cat {marker} 2>&1 || echo NOT_VISIBLE")
        assert "NOT_VISIBLE" in r.stdout
    finally:
        os.unlink(marker)


# ── D5: a deny-read entry above the workspace must not bury it ───────────────
# Workspace under /share/jubao/c2-logs/..., deny list naming /share/jubao/c2-logs:
# the mask went on after the workspace bind and bwrap died with "Can't chdir",
# so every bash and python_kernel call in that thread failed.


def test_a_deny_read_ancestor_of_the_workspace_is_masked_before_the_workspace_bind(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = _argv(tmp_path, deny_read=[str(tmp_path)])
    target = str(tmp_path.resolve())
    mask = next(i for i, a in enumerate(argv) if a == "--tmpfs" and argv[i + 1] == target)
    bind = next(i for i, a in enumerate(argv)
                if a == "--bind" and argv[i + 2] == str(ws.resolve()))
    assert mask < bind, "the workspace must be bound back after the ancestor's mask"
    # masked once, not again after the allowlist
    tmpfs_targets = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert tmpfs_targets.count(str(tmp_path.resolve())) == 1


def test_a_deny_read_entry_equal_to_the_workspace_keeps_it_writable(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    argv = _argv(tmp_path, deny_read=[str(ws)])
    target = str(ws.resolve())
    mask = next(i for i, a in enumerate(argv) if a == "--tmpfs" and argv[i + 1] == target)
    bind = next(i for i, a in enumerate(argv) if a == "--bind" and argv[i + 2] == target)
    assert mask < bind


def test_a_sibling_deny_read_entry_is_still_masked_after_the_allowlist(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    sibling = tmp_path / "other"
    sibling.mkdir()
    argv = _argv(tmp_path, deny_read=[str(sibling)])
    bind = next(i for i, a in enumerate(argv) if a == "--bind" and argv[i + 2] == str(ws.resolve()))
    mask = next(i for i, a in enumerate(argv) if a == "--tmpfs" and argv[i + 1] == str(sibling.resolve()))
    assert bind < mask


def test_a_covering_deny_under_the_thread_root_goes_in_after_the_root_mask(tmp_path):
    root = tmp_path / "threads"
    group = root / "group"
    mine = group / "mine"
    mine.mkdir(parents=True)
    argv = seccomp_mod.detach(build_bwrap_argv(
        bwrap="/usr/bin/bwrap", command="true", allow_write=[str(mine)],
        deny_read=[str(group)], deny_write=[], cwd=str(mine),
        thread_workspace_root=str(root)))
    tmpfs = [argv[i + 1] for i, a in enumerate(argv) if a == "--tmpfs"]
    assert tmpfs.index(str(root.resolve())) < tmpfs.index(str(group.resolve()))


@requires_bwrap
def test_e2e_a_denied_ancestor_leaves_the_workspace_usable_and_the_siblings_hidden(tmp_path):
    logs = tmp_path / "c2-logs"
    ws = logs / "run" / "ws"
    (ws / ".tmp").mkdir(parents=True)
    (ws / "input.txt").write_text("workspace data")
    sibling = logs / "other-run"
    sibling.mkdir()
    (sibling / "secret.md").write_text("sibling secret")
    (logs / "top.md").write_text("top secret")
    bwrap = shutil.which("bwrap")
    argv = build_bwrap_argv(
        bwrap=bwrap, command=(
            "pwd; cat input.txt; echo written > out.txt && cat out.txt; "
            f"cat {sibling / 'secret.md'} 2>/dev/null || echo SIBLING_HIDDEN; "
            f"cat {logs / 'top.md'} 2>/dev/null || echo TOP_HIDDEN"),
        allow_write=[str(ws)], deny_read=[str(logs)], deny_write=[], cwd=str(ws),
        unshare_pid=True, fresh_proc=sandbox_mod.fresh_proc_mountable(bwrap),
        tmp_dir=str(ws / ".tmp"))
    r = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "Can't chdir" not in r.stderr
    assert "workspace data" in r.stdout
    assert "written" in r.stdout and (ws / "out.txt").read_text() == "written\n"
    assert "sibling secret" not in r.stdout and "SIBLING_HIDDEN" in r.stdout
    assert "top secret" not in r.stdout and "TOP_HIDDEN" in r.stdout


# ── the deployment profile: `sandbox` (default) or `desktop` ─────────────────
#
# The product is installed on the user's machine and computes on it, so there is
# no second tenant to isolate from — and the isolation was costing real work:
# `/tmp` was a per-call tmpfs (a clone in one command was gone by the next), the
# host's `~/.gitconfig` was readable but its proxy port was not reachable inside
# an empty network namespace, and a failed bridge reported only
# "CONNECT tunnel failed, response 502".
#
# What must NOT differ between the profiles is the environment: the server holds
# the deployment's API keys so it can call models, and a tool-issued command must
# not inherit them in either shape.


ENV_PASSTHROUGH_NAMES = sandbox_mod.ENV_PASSTHROUGH


def _direct(tmp_path, command="echo hi"):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return sandbox_mod.build_direct_argv(command=command, cwd=str(ws)), ws


@pytest.mark.parametrize("value,expected", [
    ("desktop", "desktop"), ("DESKTOP", "desktop"), ("  desktop  ", "desktop"),
    ("sandbox", "sandbox"), ("", "sandbox"),
    # A typo must not silently drop the sandbox — same stance as the network
    # switch, which only accepts its own unambiguous values.
    ("deskop", "sandbox"), ("desktop!", "sandbox"), ("1", "sandbox"),
    ("true", "sandbox"), ("on", "sandbox"),
])
def test_the_profile_switch_only_accepts_the_exact_word(monkeypatch, value, expected):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", value)
    assert sandbox_mod.profile() == expected
    assert sandbox_mod.is_desktop() is (expected == "desktop")


def test_the_profile_defaults_to_the_sandbox(monkeypatch):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    assert sandbox_mod.profile() == sandbox_mod.PROFILE_SANDBOX
    assert sandbox_mod.is_desktop() is False


def test_desktop_runs_the_command_directly_with_no_bwrap(tmp_path):
    argv, _ = _direct(tmp_path)
    assert "bwrap" not in " ".join(argv)
    # Absolute, start-up-confirmed launchers (cx review 3): never a bare name
    # the service's inherited PATH could resolve to something else.
    assert argv[:2] == [sandbox_mod.LAUNCHERS["env"], "-i"]
    assert os.path.isabs(argv[0])
    assert argv[-5:] == [sandbox_mod.LAUNCHERS["bash"], "--norc", "--noprofile", "-c", "echo hi"]


def test_desktop_chdirs_into_the_thread_workspace(tmp_path):
    argv, ws = _direct(tmp_path)
    assert f"--chdir={ws.resolve()}" in argv


def test_desktop_clears_the_environment_and_restores_only_the_allowlist(
        tmp_path, monkeypatch):
    """`env -i` here is what `--clearenv` is there. One `env` in an agent-issued
    command would otherwise collect every credential the server holds."""
    secrets = ("ANTIGRAVITY_API_KEY", "LLM_API_KEY", "DEEPSEEK_API_KEY",
               "LANGSMITH_API_KEY", "BRM_TOKEN", "STUDIO_STATE_DIR")
    for name in secrets:
        monkeypatch.setenv(name, f"value-of-{name}")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setenv("HOME", "/home/u")

    argv, _ = _direct(tmp_path)
    assignments = [a for a in argv if "=" in a and not a.startswith("--")]
    names = {a.split("=", 1)[0] for a in assignments}
    assert names <= set(sandbox_mod.ENV_PASSTHROUGH)
    assert {"PATH", "HOME"} <= names
    joined = " ".join(argv)
    for name in secrets:
        assert name not in joined and f"value-of-{name}" not in joined


def test_both_profiles_pass_through_the_same_names(tmp_path, monkeypatch):
    """One allowlist, not two: a name added for the desktop that the sandbox
    does not forward (or the reverse) is a difference nobody decided on."""
    monkeypatch.setenv("ANTIGRAVITY_API_KEY", "shh")
    bwrap_argv = _argv(tmp_path)
    setenv_names = {bwrap_argv[i + 1] for i, a in enumerate(bwrap_argv)
                    if a == "--setenv"}
    direct_names = {a.split("=", 1)[0] for a in _direct(tmp_path)[0]
                    if "=" in a and not a.startswith("--")}
    assert direct_names == setenv_names & set(sandbox_mod.ENV_PASSTHROUGH)
    assert "ANTIGRAVITY_API_KEY" not in setenv_names | direct_names


def test_desktop_injects_no_proxy_variables(tmp_path, monkeypatch):
    """The sandbox points commands at an in-sandbox forwarder on :3128 because
    its namespace has no other way out. A desktop has the machine's own network,
    and inventing a proxy for it is how a working `git clone` starts failing."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "example.com")
    argv, _ = _direct(tmp_path)
    # Only the assignments: --chdir carries the workspace path, and pytest names
    # a tmp_path after the test, so scanning the whole argv would match itself.
    assignments = [a for a in argv if "=" in a and not a.startswith("--")]
    assert not any("proxy" in a.split("=", 1)[0].lower() for a in assignments)
    assert not any(str(netproxy_mod.DEFAULT_PROXY_PORT) in a for a in assignments)


def test_desktop_sets_nothing_the_read_only_root_was_the_reason_for(tmp_path):
    """CURL_HOME / MPLCONFIGDIR / XDG_CACHE_HOME exist in the sandbox only
    because `--ro-bind / /` makes $HOME unwritable and the host's ~/.curlrc
    reachable-but-wrong. On the user's machine that configuration is the right
    one, so redirecting it would be the bug."""
    joined = " ".join(_direct(tmp_path)[0])
    for name in ("CURL_HOME", "MPLCONFIGDIR", "XDG_CACHE_HOME", "PIP_CONFIG_FILE",
                 "PYTHONUSERBASE", "PIP_USER", "R_LIBS_USER"):
        assert name not in joined


def test_the_desktop_profile_reports_direct_egress(monkeypatch):
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", "desktop")
    assert sandbox_mod.network_profile() == "direct"
    # Independent of the sandbox's own bridge switch: there is no bridge here.
    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "0")
    assert sandbox_mod.network_profile() == "direct"


def test_the_sandbox_profile_keeps_its_two_answers(monkeypatch, socket_path):
    monkeypatch.delenv("STUDIO_SANDBOX_PROFILE", raising=False)
    monkeypatch.setenv("STUDIO_SANDBOX_ALLOW_NETWORK", "1")
    monkeypatch.delenv(netproxy_mod.ENV_PROXY_SOCKET, raising=False)
    assert sandbox_mod.network_profile() == "off"
    monkeypatch.setenv(netproxy_mod.ENV_PROXY_SOCKET, str(socket_path))
    assert sandbox_mod.network_profile() == "proxied"


def test_e2e_a_desktop_command_cannot_read_the_deployment_credentials(
        tmp_path, monkeypatch):
    monkeypatch.setenv("ANTIGRAVITY_API_KEY", "sk-not-for-the-agent")
    monkeypatch.setenv("STUDIO_STATE_DIR", "/srv/topdown/state")
    argv, ws = _direct(tmp_path, command="env; pwd")
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "sk-not-for-the-agent" not in r.stdout
    assert "ANTIGRAVITY_API_KEY" not in r.stdout
    assert "STUDIO_STATE_DIR" not in r.stdout
    assert str(ws.resolve()) in r.stdout


def test_e2e_a_desktop_command_shares_the_machines_tmp_across_calls(tmp_path):
    """The failure this profile exists for: the sandbox gives every call its own
    tmpfs at /tmp, so `git clone … /tmp/x` in one command was gone by the next
    and "download → build → test" could not be driven at all."""
    marker = os.path.join("/tmp", f"td-desktop-probe-{os.getpid()}")
    try:
        first, _ = _direct(tmp_path, command=f"echo carried > {marker}")
        assert subprocess.run(first, capture_output=True, timeout=120).returncode == 0
        second, _ = _direct(tmp_path, command=f"cat {marker}")
        r = subprocess.run(second, capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        assert "carried" in r.stdout
    finally:
        try:
            os.unlink(marker)
        except OSError:
            pass


def test_e2e_a_shell_rc_cannot_put_the_credentials_back(tmp_path, monkeypatch):
    """`env -i` alone is undone one process later.

    Measured on this host: `env -i bash -c env` came back carrying
    DEEPSEEK_API_KEY, BRM_TOKEN and FIRECRAWL_API_KEY, because ~/.bashrc
    exports them and bash sourced it after the environment had been cleared.
    The whitelist is only worth what the shell leaves of it.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("export RC_PLANTED_SECRET=sk-from-the-rc-file\n")
    (home / ".bash_profile").write_text("export RC_PROFILE_SECRET=sk-from-the-profile\n")
    monkeypatch.setenv("HOME", str(home))
    argv, _ = _direct(tmp_path, command="env")
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "RC_PLANTED_SECRET" not in r.stdout
    assert "RC_PROFILE_SECRET" not in r.stdout
    names = {line.split("=", 1)[0] for line in r.stdout.splitlines() if "=" in line}
    # PWD / SHLVL / _ are the shell's own; nothing else may have appeared.
    assert names <= set(ENV_PASSTHROUGH_NAMES) | {"PWD", "SHLVL", "_"}, names


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_e2e_a_desktop_command_reads_the_machines_own_git_config(tmp_path, monkeypatch):
    """`~/.gitconfig` is on the sandbox's deny-WRITE list but not its deny-READ
    list, so a sandboxed git read the host's `http.proxy` and dialled a port that
    does not exist inside an empty network namespace — while curl was neutralised
    by CURL_HOME. Here the same file is the right answer: it is this machine's
    proxy, and on this machine it is reachable."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".gitconfig").write_text("[http]\n\tproxy = http://127.0.0.1:10808\n")
    monkeypatch.setenv("HOME", str(home))
    argv, _ = _direct(tmp_path, command="git config --get http.proxy")
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "http://127.0.0.1:10808" in r.stdout


@requires_bwrap
def test_shell_rc_cannot_be_read_back_into_the_sandbox(tmp_path, monkeypatch):
    """The env wipe is undone by anything that reads the host's rc itself.

    `--clearenv` plus `bash -c` meant the default path never leaked: a
    non-interactive shell reads none of these files. But nothing stopped the
    *command* from reading them — one `bash -lc 'env'`, or a plain
    `source ~/.bashrc`, and every `export` in the host's rc is back. On this
    host that is six real credentials, which is precisely what the wipe exists
    to withhold from a customer's agent. So the files are denied rather than
    trusted to go unread.

    The rc here is a fixture, not the developer's own: the test must fail for
    the mechanism, not for whatever happens to sit in ~/.bashrc today.
    """
    from topdown_agent.service.sandbox import DEFAULT_DENY_READ_SHELL_RC

    assert "~/.bashrc" in DEFAULT_DENY_READ_SHELL_RC

    home = tmp_path / "home"
    home.mkdir()
    (home / ".bashrc").write_text("export FAKE_SECRET_KEY=leaked-via-rc\n")
    # A login shell reads ~/.bash_profile, not ~/.bashrc — the host leaks
    # because its profile sources the rc, so the fixture reproduces that chain.
    # Without this the shell loads nothing and the test is green either way.
    (home / ".bash_profile").write_text("[ -f ~/.bashrc ] && . ~/.bashrc\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("HOME", str(home))

    # allow_write covers the whole tmp_path: entries are bound at their own
    # path, so HOME resolves inside the sandbox. Binding only `ws` left HOME
    # pointing at a path that does not exist there, which is the other way this
    # test can pass for the wrong reason.
    argv = build_bwrap_argv(
        bwrap=shutil.which("bwrap"),
        command="bash -lc 'echo [$FAKE_SECRET_KEY]'",
        allow_write=[str(tmp_path)],
        deny_read=list(DEFAULT_DENY_READ_SHELL_RC),
        deny_write=[],
        cwd=str(ws),
    )
    r = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "leaked-via-rc" not in r.stdout, r.stdout
    assert "[]" in r.stdout, r.stdout


@pytest.mark.parametrize("host_path", [".:/usr/bin", "/usr/bin::/bin", "/tmp/ws/bin:/usr/bin", ""])
def test_desktop_path_is_fixed_not_inherited(tmp_path, monkeypatch, host_path):
    """D149: the desktop auto-allow list trusts commands by name, so the PATH a
    desktop command runs with must not be whatever the service inherited."""
    monkeypatch.setenv("PATH", host_path)
    argv, _ = _direct(tmp_path)
    paths = [a.split("=", 1)[1] for a in argv if a.startswith("PATH=")]
    assert paths == [sandbox_mod.DESKTOP_PATH]
    entries = sandbox_mod.DESKTOP_PATH.split(os.pathsep)
    assert entries and all(e and os.path.isabs(e) for e in entries)
    assert "/usr/bin" in entries


def test_desktop_path_reaches_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f".:{os.environ.get('PATH', '/usr/bin:/bin')}")
    argv, ws = _direct(tmp_path, command='printf %s "$PATH"')
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    assert out == sandbox_mod.DESKTOP_PATH
