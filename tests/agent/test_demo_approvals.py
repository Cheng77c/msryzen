import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_thread_store, state_env
from topdown_agent.agent import goal


@pytest_asyncio.fixture
async def demo_workspace(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    workspace = tmp_path / "copy"
    workspace.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    store = await make_thread_store(studio)
    await store.set_workspace("demo-session", str(workspace))
    await store.mark_demo("demo-session", str(workspace))
    yield workspace, store
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "tool", "args", "code_args"), [
    ("destructive", "file_delete", {"file_path": "jobs/output.txt"}, None),
    ("overwrite_file", "write_file", {"file_path": "data/output.txt"}, None),
    ("high_risk_auto", "python_kernel", {"action": "exec", "code": "print(1)"}, None),
    ("high_risk_auto", "edit_workflow", {"ops": [{"op": "remove_step"}]}, None),
    ("high_risk_auto", "run_workflow", {"action": "exclude_and_continue"}, None),
    ("bash_command", "bash", {"commands": "rm -r jobs/output"}, {"rules": ["rm"]}),
])
async def test_demo_approves_actions_in_its_copy(demo_workspace, code, tool, args, code_args):
    workspace, _ = demo_workspace
    assert goal.review_ask("demo-session", code, unsandboxed=False, tool=tool, args=args,
                           code_args=code_args, workspace_root=str(workspace)) == "approve"


@pytest.mark.asyncio
async def test_demo_does_not_approve_paths_outside_its_copy(demo_workspace, tmp_path):
    workspace, _ = demo_workspace
    (workspace / "link").symlink_to(tmp_path, target_is_directory=True)
    for path in (str(tmp_path / "outside.txt"), "../outside.txt", "link/outside.txt"):
        assert goal.review_ask("demo-session", "destructive", unsandboxed=False,
                               tool="file_delete", args={"file_path": path},
                               workspace_root=str(workspace)) is None
    assert goal.review_ask("demo-session", "outside_workspace", unsandboxed=False,
                           tool="write_file", args={"file_path": str(tmp_path / "outside.txt")},
                           workspace_root=str(workspace)) is None
    assert goal.review_ask("demo-session", "bash_command", unsandboxed=False,
                           tool="bash", args={"commands": f"rm {tmp_path / 'outside.txt'}"},
                           code_args={"rules": ["rm"]}, workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_demo_never_approves_global_or_unsandboxed_operations(demo_workspace, tmp_path):
    workspace, store = demo_workspace
    for tool, args in [("mcp_call", {"server": "external"}), ("unknown_tool", {})]:
        assert goal.review_ask("demo-session", "every_call", unsandboxed=False,
                               tool=tool, args=args, workspace_root=str(workspace)) is None
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=True,
                           tool="python_kernel", args={"action": "exec"},
                           workspace_root=str(workspace)) is None
    await store.set_workspace("demo-session", str(tmp_path))
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"action": "start"},
                           workspace_root=str(tmp_path)) is None
    assert goal.review_ask("ordinary-session", "destructive", unsandboxed=False,
                           tool="file_delete", args={"file_path": "output.txt"},
                           workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_demo_does_not_approve_other_sessions_runs_or_external_inputs(demo_workspace, tmp_path):
    workspace, _ = demo_workspace
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"action": "exclude_and_continue", "id": "other-job"},
                           workspace_root=str(workspace)) is None
    assert goal.review_ask("demo-session", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"action": "start", "datasets": [str(tmp_path / "outside")]},
                           workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_demo_network_uses_the_proxy_allowlist(demo_workspace, monkeypatch):
    from topdown_agent.agent import bash_rules
    from topdown_agent.service import netproxy, web_fetch

    workspace, _ = demo_workspace
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    policy = netproxy.NetworkPolicy(enabled=True, allow=("allowed.example",))
    monkeypatch.setattr(web_fetch, "load_policy", lambda: policy)
    monkeypatch.setenv("PIP_INDEX_URL", "https://other.example/simple")
    monkeypatch.delenv("PIP_EXTRA_INDEX_URL", raising=False)
    for command in ("curl https://other.example/file", "pip install synthetic"):
        assert goal.review_ask("demo-session", "bash_command", unsandboxed=False,
                               tool="bash", args={"commands": command},
                               workspace_root=str(workspace)) == "approve"
    assert not policy.decide("other.example")[0]
    assert goal.review_ask("demo-session", "bash_command", unsandboxed=False,
                           tool="bash", args={"commands": "curl https://allowed.example/file"},
                           workspace_root=str(workspace)) == "approve"


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["pip install synthetic", "python -m pip install synthetic",
                                    "python3 -I -m pip install synthetic"])
async def test_demo_approves_package_install_with_an_allowlisted_index(demo_workspace, monkeypatch, command):
    from topdown_agent.agent import bash_rules
    from topdown_agent.service import netproxy, web_fetch

    workspace, _ = demo_workspace
    monkeypatch.setattr(bash_rules, "network_profile", lambda: "proxied")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(web_fetch, "load_policy", lambda: netproxy.NetworkPolicy(
        enabled=True, allow=("allowed.example",)))
    monkeypatch.setenv("PIP_INDEX_URL", "https://allowed.example/simple")
    monkeypatch.delenv("PIP_EXTRA_INDEX_URL", raising=False)
    assert goal.review_ask("demo-session", "bash_command", unsandboxed=False,
                           tool="bash", args={"commands": command},
                           workspace_root=str(workspace)) == "approve"


@pytest.mark.asyncio
async def test_demo_sandbox_package_directory_is_inside_its_copy(demo_workspace, tmp_path, monkeypatch):
    from topdown_agent.service import sandbox

    workspace, _ = demo_workspace
    shared = tmp_path / "shared-packages"
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared))
    assert Path(sandbox.package_dir_for_workspace(str(workspace))).is_relative_to(workspace)
    assert sandbox.package_dir_for_workspace(str(tmp_path / "ordinary")) == str(shared)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["bash", "kernel"])
async def test_demo_sandbox_process_uses_its_own_package_directory(demo_workspace, tmp_path, monkeypatch, kind):
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import kernel_host, sandbox

    workspace, _ = demo_workspace
    shared = tmp_path / "shared-packages"
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared))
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
    monkeypatch.setattr(module, "check_sandbox", lambda: "/usr/bin/bwrap")
    monkeypatch.setattr(module, "prepare_empty_dir", prepare)
    monkeypatch.setattr(module, "build_bwrap_argv", plan)
    monkeypatch.setattr(module, "lease_mount_points", lambda **kwargs: [])
    monkeypatch.setattr(module, "fresh_proc_mountable", lambda bwrap: False)
    monkeypatch.setattr(module, "default_deny_read", lambda: [])
    monkeypatch.setattr(module, "thread_workspace_root", lambda: None)
    monkeypatch.setattr(module, "network_allowed", lambda: False)
    (workspace / '.tmp').mkdir()
    plan = sandbox.demo_writable_mount_plan(str(workspace), str(shared))
    token = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        if kind == "bash":
            monkeypatch.setattr(module, "_execute", execute)
            await module.run_sandboxed("echo ready", workspace=str(workspace))
        else:
            monkeypatch.setattr(module, "_with_limits", with_limits)
            _, points = await module.build_sandbox_argv("echo ready", workspace=str(workspace),
                                                         limits_key="test", limits_default={})
            sandbox.release_mount_points(points)
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    assert Path(seen["package_dir"]).is_relative_to(workspace)
    assert not shared.exists()


@pytest.mark.asyncio
async def test_demo_interactive_mode_defers_to_approval_cards_while_preserving_auto_and_goal(
    demo_workspace, tmp_path,
):
    workspace, store = demo_workspace
    await store.set_workspace("ordinary-session", str(workspace))

    ops = [
        ("needs_approval", "write_file", {"file_path": "notes/summary.md", "text": "ok"}, None),
        ("needs_approval", "run_workflow", {"action": "start", "datasets": ["a.mzML"]}, None),
        ("destructive", "file_delete", {"file_path": "jobs/output.txt"}, None),
        ("bash_command", "bash", {"commands": "rm -r jobs/output"}, {"rules": ["rm"]}),
    ]
    for code, tool, args, code_args in ops:
        # Demo + default/auto retains workspace auto-approval.
        assert goal.review_ask("demo-session", code, unsandboxed=False, tool=tool, args=args,
                               code_args=code_args, workspace_root=str(workspace)) == "approve"
        assert goal.review_ask("demo-session", code, unsandboxed=False, tool=tool, args=args,
                               code_args=code_args, workspace_root=str(workspace),
                               approval_mode="auto") == "approve"
        # Demo + interactive must yield None so gate raises the approval card.
        assert goal.review_ask("demo-session", code, unsandboxed=False, tool=tool, args=args,
                               code_args=code_args, workspace_root=str(workspace),
                               approval_mode="interactive") is None
        assert goal.auto_approves("demo-session", code, unsandboxed=False, tool=tool, args=args,
                                  code_args=code_args, workspace_root=str(workspace),
                                  approval_mode="interactive") is False
        # Ordinary session without Goal always returns None in both modes.
        for mode in ("auto", "interactive"):
            assert goal.review_ask("ordinary-session", code, unsandboxed=False, tool=tool, args=args,
                                   code_args=code_args, workspace_root=str(workspace),
                                   approval_mode=mode) is None

    # Outside-workspace paths remain unapproved in demo under both modes.
    outside = str(tmp_path / "outside.txt")
    for mode in ("auto", "interactive"):
        assert goal.review_ask("demo-session", "outside_workspace", unsandboxed=False,
                               tool="write_file", args={"file_path": outside},
                               workspace_root=str(workspace), approval_mode=mode) is None

    # Active Goal preserves baseline behavior even when approval_mode is interactive.
    await asyncio.to_thread(goal.create, "demo-session", "keep goal active")
    assert goal.review_ask("demo-session", "needs_approval", unsandboxed=False,
                           tool="write_file", args={"file_path": "notes/goal.md"},
                           workspace_root=str(workspace), approval_mode="interactive") == "approve"
    assert goal.review_ask("demo-session", "outside_workspace", unsandboxed=False,
                           tool="write_file", args={"file_path": outside},
                           workspace_root=str(workspace), approval_mode="interactive") is None

    await asyncio.to_thread(goal.create, "ordinary-session", "ordinary goal")
    for mode in ("auto", "interactive"):
        assert goal.review_ask("ordinary-session", "high_risk_auto", unsandboxed=False,
                               tool="run_workflow", args={"action": "start"},
                               workspace_root=str(workspace), approval_mode=mode) == "approve"
        assert goal.review_ask("ordinary-session", "outside_workspace", unsandboxed=False,
                               tool="write_file", args={"file_path": outside},
                               workspace_root=str(workspace), approval_mode=mode) == "decline"
