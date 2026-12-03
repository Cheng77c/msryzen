import asyncio
import json
import shlex
import sqlite3
from pathlib import Path

import pytest

from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation
from tests.agent.tools.test_demo_toolpack_registry import draft, register, sessions, snapshot
from topdown_agent.agent import goal, permissions
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import netproxy, sandbox, tool_settings


def _lookup_error(*args, **kwargs):
    raise sqlite3.OperationalError("synthetic database read failure")


def _fail_lookup(monkeypatch, stage):
    if stage == "thread":
        monkeypatch.setattr(sqlite3, "connect", _lookup_error)
    else:
        monkeypatch.setattr(demo_sessions, "_find", _lookup_error)


@pytest.mark.asyncio
async def test_approved_combination_keeps_package_mount_inside_copy(demo_installation, tmp_path, monkeypatch):
    workspace, _, script = demo_installation
    shared = tmp_path / "shared-packages"
    shared.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    temp = workspace / ".tmp"
    temp.mkdir()
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared))
    source = 'import os; getattr(__builtins__, "open")(os.environ["PYTHONUSERBASE"] + "/marker.txt", "w").write("x")'
    command = f"python3 {shlex.quote(str(script))} --help && python3 -c {shlex.quote(source)}"
    decision, approval = _review(command, workspace)
    assert decision.behavior == "ask" and approval == "approve"
    monkeypatch.setattr(demo_sessions, "_find", _lookup_error)
    chosen = sandbox.package_dir_for_workspace(str(workspace))
    Path(chosen).mkdir(parents=True, exist_ok=True)
    argv = sandbox.build_bwrap_argv(
        bwrap="/synthetic/bwrap", command=command, allow_write=[str(workspace)],
        deny_read=[], deny_write=[], cwd=str(workspace), fresh_proc=False,
        allow_network=False, package_dir=chosen, empty_dir=str(empty), tmp_dir=str(temp),
    )
    assert Path(chosen).is_relative_to(workspace)
    assert ["--bind", str(shared), str(shared)] not in [argv[i:i + 3] for i in range(len(argv) - 2)]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["bash", "kernel"])
async def test_sandbox_launch_uses_local_packages_after_lookup_error(demo_installation, tmp_path, monkeypatch, kind):
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import kernel_host

    workspace, _, _ = demo_installation
    shared = tmp_path / "shared-packages"
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared))
    monkeypatch.setattr(demo_sessions, "_find", _lookup_error)
    module = bash_ops if kind == "bash" else kernel_host
    seen = {}

    async def prepare():
        return str(tmp_path / "empty")

    async def execute(*args, **kwargs):
        return "done"

    async def with_limits(argv, *args):
        return argv

    def plan(**kwargs):
        seen.update(kwargs)
        return ["/bin/true"]

    monkeypatch.setattr(module, "is_desktop", lambda: False)
    monkeypatch.setattr(module, "check_sandbox", lambda: "/synthetic/bwrap")
    monkeypatch.setattr(module, "prepare_empty_dir", prepare)
    monkeypatch.setattr(module, "build_bwrap_argv", plan)
    monkeypatch.setattr(module, "lease_mount_points", lambda **kwargs: [])
    monkeypatch.setattr(module, "fresh_proc_mountable", lambda bwrap: False)
    monkeypatch.setattr(module, "default_deny_read", lambda: [])
    monkeypatch.setattr(module, "thread_workspace_root", lambda: None)
    monkeypatch.setattr(module, "network_allowed", lambda: False)
    if kind == "bash":
        monkeypatch.setattr(module, "_execute", execute)
        await module.run_sandboxed("echo ready", workspace=str(workspace))
    else:
        monkeypatch.setattr(module, "_with_limits", with_limits)
        await module.build_sandbox_argv("echo ready", workspace=str(workspace),
                                        limits_key="test", limits_default={})
    assert Path(seen["package_dir"]).is_relative_to(workspace)
    assert not shared.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["thread", "workspace"])
async def test_lookup_error_does_not_fall_back_to_goal_approval(demo_installation, monkeypatch, stage):
    workspace, _, _ = demo_installation
    await asyncio.to_thread(goal.create, "demo-session", "Synthetic objective")
    _fail_lookup(monkeypatch, stage)
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False,
                           tool="python_kernel", args={"code": "print(1)"},
                           workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_run_ownership_lookup_error_does_not_auto_approve(demo_installation, monkeypatch):
    workspace, _, _ = demo_installation
    await asyncio.to_thread(goal.create, "demo-session", "Synthetic objective")
    monkeypatch.setattr(demo_sessions, "owns_run", _lookup_error)
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"id": "synthetic-run"},
                           workspace_root=str(workspace)) is None


def test_missing_identity_database_keeps_ordinary_goal_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    goal.create("unknown-session", "Synthetic objective", demo=True)
    assert goal.review_ask("unknown-session", "high_risk_auto", unsandboxed=False,
                           tool="python_kernel", args={"code": "print(1)"},
                           workspace_root=str(tmp_path)) == "approve"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["thread", "workspace"])
async def test_lookup_error_requires_confirmation_for_existing_bash_grant(demo_installation, monkeypatch, stage):
    workspace, _, _ = demo_installation
    command = "python3 - <<'PYCODE'\nprint(1)\nPYCODE"
    _fail_lookup(monkeypatch, stage)
    decision = permissions.decide("bash", {"commands": command},
        {"approval_mode": "auto", "approved_categories": [], "elevated_paths": []},
        workspace_root=str(workspace), thread_id="demo-session")
    assert decision.behavior == "ask"


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["thread", "workspace"])
async def test_registration_lookup_error_preserves_global_registry(sessions, monkeypatch, stage):
    studio, workspaces = sessions
    workspace = workspaces["demo-one"]
    global_root = tool_settings.registry_root()
    global_root.mkdir(parents=True)
    (global_root / "sentinel.txt").write_text("unchanged", encoding="utf-8")
    before = snapshot(global_root)
    draft(workspace, "local-pack", "Local pack")
    _fail_lookup(monkeypatch, stage)
    result = await register(workspaces, "demo-one", "local-pack")
    assert not result["ok"], result
    assert result["error_code"] == "PATH_OUT_OF_SCOPE" and "unavailable" in result["message"]
    assert snapshot(global_root) == before


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["known", "unknown"])
async def test_package_directory_cannot_resolve_outside_copy(demo_installation, tmp_path, monkeypatch, stage):
    workspace, _, _ = demo_installation
    shared = tmp_path / "shared-packages"
    shared.mkdir()
    outside = tmp_path / "other-packages"
    outside.mkdir()
    (workspace / ".studio-packages").symlink_to(outside, target_is_directory=True)
    if stage == "unknown":
        monkeypatch.setattr(demo_sessions, "_find", _lookup_error)
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.session_package_dir(str(workspace), str(shared))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["bash", "kernel"])
async def test_sandbox_launch_refuses_external_package_link(demo_installation, tmp_path, monkeypatch, kind):
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import kernel_host

    workspace, _, _ = demo_installation
    outside = tmp_path / "other-packages"
    outside.mkdir()
    (workspace / ".studio-packages").symlink_to(outside, target_is_directory=True)
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(tmp_path / "shared"))
    monkeypatch.setattr(demo_sessions, "_find", _lookup_error)
    module = bash_ops if kind == "bash" else kernel_host

    async def prepare():
        return str(tmp_path / "empty")

    async def execute(*args, **kwargs):
        return "executed"

    monkeypatch.setattr(module, "is_desktop", lambda: False)
    monkeypatch.setattr(module, "check_sandbox", lambda: "/synthetic/bwrap")
    monkeypatch.setattr(module, "prepare_empty_dir", prepare)
    monkeypatch.setattr(module, "build_bwrap_argv", lambda **kwargs: ["/bin/true"])
    monkeypatch.setattr(module, "lease_mount_points", lambda **kwargs: [])
    monkeypatch.setattr(module, "fresh_proc_mountable", lambda bwrap: False)
    monkeypatch.setattr(module, "default_deny_read", lambda: [])
    monkeypatch.setattr(module, "thread_workspace_root", lambda: None)
    monkeypatch.setattr(module, "network_allowed", lambda: False)
    if kind == "bash":
        monkeypatch.setattr(module, "_execute", execute)
        result = await module.run_sandboxed("echo ready", workspace=str(workspace))
        assert json.loads(result)["error_code"] == "SANDBOX_UNAVAILABLE", result
    else:
        with pytest.raises(kernel_host.SandboxSpawnError):
            await module.build_sandbox_argv("echo ready", workspace=str(workspace),
                                            limits_key="test", limits_default={})
    assert not (outside / "R").exists()


@pytest.mark.asyncio
async def test_lookup_error_preserves_network_namespace_and_proxy_policy(demo_installation, tmp_path, monkeypatch):
    workspace, _, _ = demo_installation
    shared = tmp_path / "shared-packages"
    shared.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    local = Path(sandbox.session_package_dir(str(workspace), str(shared)))
    local.mkdir()
    monkeypatch.setattr(netproxy, "proxy_socket", lambda: "/synthetic/proxy.sock")

    def build(package):
        return sandbox.build_bwrap_argv(
            bwrap="/synthetic/bwrap", command="echo ready", allow_write=[str(workspace)],
            deny_read=[], deny_write=[], cwd=str(workspace), fresh_proc=False,
            allow_network=True, package_dir=str(package), empty_dir=str(empty),
        )

    before = build(local)
    monkeypatch.setattr(demo_sessions, "_find", _lookup_error)
    chosen = Path(sandbox.session_package_dir(str(workspace), str(shared)))
    chosen.mkdir(parents=True, exist_ok=True)
    after = build(chosen)
    for argv in (before, after):
        assert "--unshare-net" in argv
        assert ["--bind", "/synthetic/proxy.sock", netproxy.SANDBOX_SOCKET] in [
            argv[i:i + 3] for i in range(len(argv) - 2)]
        assert ["--setenv", "NO_PROXY", ""] in [argv[i:i + 3] for i in range(len(argv) - 2)]

    policy = netproxy.NetworkPolicy(enabled=True, allow=("allowed.example",))
    assert policy.decide("allowed.example")[0]
    assert not policy.decide("other.example")[0]

    class Policy:
        def current(self):
            return policy

    class Writer:
        def __init__(self):
            self.output = bytearray()
            self.closed = False

        def write(self, data):
            self.output.extend(data)

        def is_closing(self):
            return self.closed

        def close(self):
            self.closed = True

    reader = asyncio.StreamReader()
    reader.feed_data(b"CONNECT other.example:443 HTTP/1.1\r\n\r\n")
    reader.feed_eof()
    writer = Writer()
    await netproxy.ProxyServer(Policy()).handle(reader, writer)
    assert b"403 Forbidden" in writer.output
    assert chosen.is_relative_to(workspace)
