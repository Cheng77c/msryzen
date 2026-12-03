import json
import pytest

from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation
from tests.agent.test_bash_danger_corpus import CORPUS
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.tools import bash_ops
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import kernel_host, sandbox


@pytest.mark.asyncio
@pytest.mark.parametrize("tool,args,grants", [
    ("bash", {"commands": "pwd"}, []),
    ("bash", {"commands": "pwd"}, ["tool:bash"]),
    ("terminal", {"action": "open", "command": "pwd"}, ["op:terminal.open"]),
    ("terminal", {"action": "write", "session_id": "sample", "text": "echo ok"}, []),
])
async def test_unknown_identity_never_allows(demo_installation, monkeypatch, tool, args, grants):
    workspace, _, _ = demo_installation
    monkeypatch.setattr(goal, "is_demo", lambda _thread: None)
    state = {"approval_mode": "auto", "approved_categories": grants, "elevated_paths": []}
    result = permissions.decide(tool, args, state, workspace_root=str(workspace), thread_id="demo-session")
    assert result.behavior in {"ask", "deny"}
    assert goal.review_ask("demo-session", result.code, unsandboxed=False, tool=tool,
                           args=args, workspace_root=str(workspace)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("identity", [True, None], ids=["demo", "unknown"])
@pytest.mark.parametrize("tool", ["bash", "terminal"])
async def test_missing_plan_cannot_use_direct_execution(tmp_path, monkeypatch, identity, tool):
    monkeypatch.setattr(demo_sessions, "is_demo_workspace", lambda _workspace: identity)
    module = bash_ops if tool == "bash" else kernel_host
    monkeypatch.setattr(module, "is_desktop", lambda: True)
    called = []
    monkeypatch.setattr(module, "build_direct_argv", lambda **kwargs: called.append(kwargs) or ["/bin/true"])
    token = sandbox.DEMO_CONFINED_EXECUTION.set(None)
    try:
        if tool == "bash":
            result = await bash_ops.run_sandboxed("pwd", workspace=str(tmp_path))
            assert json.loads(result)["error_code"] == "DEMO_PLAN_REQUIRED", result
        else:
            with pytest.raises(kernel_host.SandboxSpawnError):
                await kernel_host.build_sandbox_argv("pwd", workspace=str(tmp_path),
                                                     limits_key="test", limits_default={})
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    assert not called


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
@pytest.mark.parametrize('identity', [True, None], ids=['demo', 'unknown'])
async def test_missing_plan_cannot_start_sandbox_execution(tmp_path, monkeypatch, identity, tool):
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda _workspace: identity)
    module = bash_ops if tool == 'bash' else kernel_host
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    checked = []

    def check():
        checked.append(True)
        raise AssertionError('a missing plan must be refused before preparation')

    monkeypatch.setattr(module, 'check_sandbox', check)
    token = sandbox.DEMO_CONFINED_EXECUTION.set(None)
    try:
        if tool == 'bash':
            result = await bash_ops.run_sandboxed('pwd', workspace=str(tmp_path))
            assert json.loads(result)['error_code'] == 'DEMO_PLAN_REQUIRED', result
        else:
            with pytest.raises(kernel_host.SandboxSpawnError):
                await kernel_host.build_sandbox_argv('pwd', workspace=str(tmp_path),
                                                     limits_key='test', limits_default={})
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    assert not checked


@pytest.mark.asyncio
@pytest.mark.parametrize("command", [
    "python3 -c \"p='/outside/' + 'result.txt'; open(p, 'w').write('x')\"",
    "python3 -c \"from pathlib import Path; p=Path('/outside') / 'result.txt'; p.write_text('x')\"",
    "python3 -c \"import os; base=os.path.join('sample', '.run'); print(base.replace('/.run', ''))\"",
])
async def test_demo_approval_does_not_classify_inline_paths(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, _review_ans = _review(command, workspace)
    assert decision.behavior == "allow"
    assert isinstance(decision.demo_sandbox_plan, dict)
    review = goal.review_ask("demo-session", "bash_command", unsandboxed=False, tool="bash",
                             args={"commands": command}, workspace_root=str(workspace))
    assert isinstance(review, goal.DemoSandboxApproval)


@pytest.mark.asyncio
@pytest.mark.parametrize('case,command,expected', CORPUS, ids=[case for case, _, _ in CORPUS])
async def test_demo_does_not_auto_approve_the_existing_command_corpus(demo_installation, case, command, expected):
    workspace, _, _ = demo_installation
    decision, review = _review(command, workspace)
    assert decision.behavior == 'deny' or (decision.behavior == 'ask' and review is None), case


@pytest.mark.parametrize('fault', ['missing-root', 'root-unidentified', 'extra-identity', 'missing-field'])
def test_incomplete_mount_plan_is_refused(tmp_path, fault):
    plan = sandbox.demo_writable_mount_plan(str(tmp_path), None)
    if fault == 'missing-root':
        del plan['identities'][str(tmp_path)]
    elif fault == 'root-unidentified':
        plan['identities'][str(tmp_path)] = None
    elif fault == 'extra-identity':
        plan['identities'][str(tmp_path / 'unapproved')] = None
    else:
        del plan['allow_write']
    with pytest.raises(sandbox.SandboxConfigError):
        sandbox.validate_demo_mount_plan(plan, str(tmp_path), None)
