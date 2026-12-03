import pytest

from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation
from topdown_agent.agent import goal


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    "bash -c 'printf hello'",
    "eval 'printf hello'",
    'git clean -n',
    'git reset --hard HEAD^',
])
async def test_sandboxed_demo_allows_non_corpus_commands(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, review = _review(command, workspace)
    assert decision.behavior == 'allow' or isinstance(review, goal.DemoSandboxApproval), (decision, review)


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    "bash -c 'printf hello'",
    "eval 'printf hello'",
    'git clean -n',
    'git reset --hard HEAD^',
])
async def test_demo_terminal_open_reviews_non_corpus_commands(demo_installation, command):
    workspace, _, _ = demo_installation
    response = goal.review_ask('demo-session', 'high_risk_auto', unsandboxed=False,
                               tool='terminal', args={'action': 'open', 'command': command},
                               workspace_root=str(workspace))
    assert isinstance(response, goal.DemoSandboxApproval)


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    "bash -c 'printf hello'",
    "eval 'printf hello'",
    'git clean -n',
    'git reset --hard HEAD^',
])
async def test_ordinary_session_keeps_existing_command_review(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, review = _review(command, workspace, 'ordinary-session')
    assert decision.behavior == 'ask'
    assert review is None


@pytest.mark.asyncio
@pytest.mark.parametrize('condition', ['unknown-identity', 'unsandboxed', 'no-plan', 'other-workspace'])
async def test_demo_command_review_requires_the_execution_conditions(demo_installation, monkeypatch, condition):
    workspace, _, _ = demo_installation
    if condition == 'unknown-identity':
        monkeypatch.setattr(goal, 'is_demo', lambda _thread: None)
    if condition == 'no-plan':
        monkeypatch.setattr(goal, '_demo_workspace_mount_plan', lambda _workspace, **_kw: None)
    result = goal.review_ask('demo-session', 'bash_command', unsandboxed=condition == 'unsandboxed',
                             tool='bash', args={'commands': "bash -c 'printf hello'"},
                             workspace_root=str(workspace.parent if condition == 'other-workspace' else workspace))
    assert result is None
