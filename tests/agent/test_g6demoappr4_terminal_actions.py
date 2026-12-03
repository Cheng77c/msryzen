import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.tools import terminal
from topdown_agent.service import sandbox


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['read', 'close'])
@pytest.mark.parametrize('propagate_plan', [False, True], ids=['gate-plan', 'plan-control'])
async def test_demo_terminal_read_and_close_work_after_approval(tmp_path, monkeypatch, action, propagate_plan):
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=SimpleNamespace(root=tmp_path)))
    monkeypatch.setattr(terminal, '_settle', AsyncMock())
    monkeypatch.setattr(terminal, '_close_session', AsyncMock())
    monkeypatch.setattr(terminal, '_render', lambda *_args: 'READ_OK')
    monkeypatch.setattr(sandbox, 'package_dir', lambda: None)
    plan = (sandbox.demo_writable_mount_plan(str(tmp_path), None, lambda *_: None, thread_id='demo-test')
            if hasattr(sandbox, 'demo_writable_mount_plan') else None)
    buffer = MagicMock()
    buffer.take.return_value = ''
    session = SimpleNamespace(session_id='t-owned', running=True, last_used=0,
                              workspace=str(tmp_path), proc=SimpleNamespace(returncode=0),
                              demo_plan=plan, buffer=buffer)
    monkeypatch.setitem(terminal._sessions, 'demo-test', {'t-owned': session})
    args = {'action': action, 'session_id': 't-owned'}
    decision = permissions.decide('terminal', args, {'approval_mode': 'auto'},
                                  workspace_root=str(tmp_path), thread_id='demo-test')
    assert decision.behavior == 'allow'
    assert getattr(decision, 'demo_sandbox_plan', None) is None
    token = (sandbox.DEMO_CONFINED_EXECUTION.set(plan if propagate_plan else getattr(decision, 'demo_sandbox_plan', None))
             if hasattr(sandbox, 'DEMO_CONFINED_EXECUTION') else None)
    try:
        tool = terminal.build_terminal_tools(MagicMock())[0]
        result = await tool.ainvoke(args, {'configurable': {'thread_id': 'demo-test'}})
    finally:
        if token is not None:
            sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    assert '"error_code"' not in result, result
    if action == 'read':
        assert result == 'READ_OK'
    else:
        terminal._close_session.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['read', 'close'])
@pytest.mark.parametrize(('condition', 'expected'), [
    ('other-thread', 'No terminal session'),
    ('missing-plan', 'terminal session has no approved mount plan'),
    ('different-workspace', 'writable mounts changed after approval'),
    ('replaced-workspace', 'writable directory changed after approval'),
])
async def test_demo_terminal_actions_require_the_owned_approved_session(
        tmp_path, monkeypatch, action, condition, expected):
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    other = tmp_path / 'other'
    other.mkdir()
    plan_root = other if condition == 'different-workspace' else workspace
    plan = sandbox.demo_writable_mount_plan(str(plan_root), None, lambda *_: None, thread_id='demo-test')
    if condition == 'missing-plan':
        plan = None
    if condition == 'replaced-workspace':
        workspace.rename(tmp_path / 'previous-workspace')
        workspace.mkdir()

    monkeypatch.setattr(goal, 'is_demo', lambda _thread: True)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(sandbox, 'package_dir', lambda: None)
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=SimpleNamespace(root=workspace)))
    monkeypatch.setattr(terminal, '_settle', AsyncMock())
    monkeypatch.setattr(terminal, '_close_session', AsyncMock())
    monkeypatch.setattr(terminal, '_render', MagicMock(return_value='READ_OK'))
    session = SimpleNamespace(session_id='t-owned', workspace=str(plan_root), demo_plan=plan,
                              running=True, last_used=123, proc=SimpleNamespace(returncode=0),
                              buffer=MagicMock())
    owner = 'another-session' if condition == 'other-thread' else 'demo-test'
    monkeypatch.setitem(terminal._sessions, owner, {'t-owned': session})
    token = sandbox.DEMO_CONFINED_EXECUTION.set(None)
    try:
        tool = terminal.build_terminal_tools(MagicMock())[0]
        result = await tool.ainvoke({'action': action, 'session_id': 't-owned'},
                                    {'configurable': {'thread_id': 'demo-test'}})
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    body = json.loads(result)
    assert body['error_code'] in {'SESSION_NOT_FOUND', 'DEMO_PLAN_REQUIRED'} and expected in body['message']
    assert terminal._sessions[owner]['t-owned'] is session
    assert session.last_used == 123
    terminal._settle.assert_not_awaited()
    terminal._close_session.assert_not_awaited()
    terminal._render.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['open', 'write'])
async def test_demo_terminal_open_and_write_still_require_a_current_plan(tmp_path, monkeypatch, action):
    monkeypatch.setattr(goal, 'is_demo', lambda _thread: True)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=SimpleNamespace(root=tmp_path)))
    token = sandbox.DEMO_CONFINED_EXECUTION.set(None)
    try:
        tool = terminal.build_terminal_tools(MagicMock())[0]
        result = await tool.ainvoke({'action': action, 'session_id': 't-owned',
                                    'command': 'pwd', 'text': 'hello'},
                                    {'configurable': {'thread_id': 'demo-test'}})
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(token)
    body = json.loads(result)
    assert body['error_code'] == 'DEMO_PLAN_REQUIRED'
    assert body['message'] == 'A demo session needs an approved mount plan.'
