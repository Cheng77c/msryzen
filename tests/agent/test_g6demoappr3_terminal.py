import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.agent.test_demo_builtin_skill_approvals import demo_installation
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import find_tools, terminal
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox
from topdown_agent.workspace import Workspace


@pytest.mark.asyncio
async def test_terminal_write_with_extra_command_still_requires_human(demo_installation):
    workspace, _, _ = demo_installation
    args = {'action': 'write', 'session_id': 't-review', 'command': 'pwd', 'text': 'rm -rf "$PWD"'}
    state = {'approval_mode': 'auto', 'approved_categories': [], 'elevated_paths': []}
    gate = permissions.decide('terminal', args, state, workspace_root=str(workspace), thread_id='demo-session')
    assert gate.behavior == 'ask'
    review = goal.review_ask('demo-session', gate.code, unsandboxed=False, tool='terminal',
                             args=args, workspace_root=str(workspace))
    assert review is None, f'terminal.write was auto-approved: {review}'


@pytest.mark.asyncio
async def test_terminal_extra_command_does_not_send_text_without_human(setup_graph, tmp_path, monkeypatch):
    read_fd, write_fd = os.pipe()
    session = SimpleNamespace(running=True, master_fd=write_fd, last_used=0)
    monkeypatch.setitem(terminal._sessions, 'demo-session', {'t-review': session})
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    monkeypatch.setattr(terminal, '_render', lambda *args: 'simulated terminal')
    async def settle(*args, **kwargs):
        return None
    monkeypatch.setattr(terminal, '_settle', settle)
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    args = {'action': 'write', 'session_id': 't-review', 'command': 'pwd', 'text': 'rm -rf "$PWD"'}
    model = ScriptedModel([call('terminal', args, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    try:
        await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
        os.set_blocking(read_fd, False)
        try:
            data = os.read(read_fd, 4096)
        except BlockingIOError:
            data = b''
        assert data == b'', f'unapproved_terminal_text={data!r}'
    finally:
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.asyncio
async def test_terminal_write_never_enters_automatic_review(setup_graph, tmp_path, monkeypatch):
    seen = []
    original = goal.review_ask

    def record(*args, **kwargs):
        seen.append(kwargs.get('tool'))
        return original(*args, **kwargs)

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(goal, 'review_ask', record)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    model = ScriptedModel([call('terminal', {'action': 'write', 'session_id': 'sample', 'text': 'echo ok'}, 'call'),
                           AIMessage(content='Done.')], decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    config = {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100}
    await graph.ainvoke(state(), config)
    assert not seen
    assert (await graph.aget_state(config)).values['pending_approval']['params']['text'] == 'echo ok'


@pytest.mark.asyncio
@pytest.mark.parametrize('changed', [False, True])
async def test_terminal_human_approval_is_bound_to_the_displayed_text(setup_graph, tmp_path, monkeypatch, changed):
    read_fd, write_fd = os.pipe()
    session = SimpleNamespace(running=True, master_fd=write_fd, last_used=0, workspace=str(tmp_path),
                              demo_plan=sandbox.demo_writable_mount_plan(str(tmp_path), None, thread_id='demo-session'))
    monkeypatch.setitem(terminal._sessions, 'demo-session', {'t-review': session})
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    monkeypatch.setattr(terminal, '_render', lambda *args: 'simulated terminal')
    async def settle(*args, **kwargs):
        return None
    monkeypatch.setattr(terminal, '_settle', settle)
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    args = {'action': 'write', 'session_id': 't-review', 'command': 'pwd', 'text': 'echo reviewed'}
    model = ScriptedModel([call('terminal', args, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    config = {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100}
    try:
        await graph.ainvoke(state(), config)
        pending = (await graph.aget_state(config)).values['pending_approval']
        assert pending['params']['text'] == 'echo reviewed'
        edits = {'text': 'echo different'} if changed else {}
        await graph.ainvoke(Command(resume={'approved': True, 'approval_id': pending['approval_id'],
                                            'confirmed_params': edits}), config)
        os.set_blocking(read_fd, False)
        try:
            data = os.read(read_fd, 4096)
        except BlockingIOError:
            data = b''
        assert data == (b'' if changed else b'echo reviewed\n')
    finally:
        os.close(read_fd)
        os.close(write_fd)
