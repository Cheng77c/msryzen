import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import bash_rules, goal
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import bash_ops, find_tools, terminal
from topdown_agent.service import kernel_host, sandbox
from topdown_agent.workspace import Workspace


@pytest.mark.asyncio
@pytest.mark.parametrize('identity', [True, None], ids=['demo', 'unknown'])
@pytest.mark.parametrize('tool_name', ['bash', 'terminal'])
async def test_human_approval_runs_without_a_plan(setup_graph, tmp_path, monkeypatch, identity, tool_name):
    monkeypatch.setattr(goal, 'is_demo', lambda _thread: identity)
    monkeypatch.setattr(goal, 'load', lambda _thread: None)
    monkeypatch.setattr(goal, '_demo_session_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    workspace = Workspace(str(tmp_path))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=workspace)
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=workspace))
    monkeypatch.setattr(terminal, '_settle', AsyncMock())
    monkeypatch.setattr(terminal, '_render', lambda *_args: 'terminal completed')
    run = AsyncMock(return_value='shell completed')
    monkeypatch.setattr(bash_ops, 'run_sandboxed', run)
    read_fd, write_fd = os.pipe()
    session = SimpleNamespace(running=True, master_fd=write_fd, last_used=0,
                              workspace=str(tmp_path), demo_plan=None, human_approved=True)
    monkeypatch.setitem(terminal._sessions, 'demo-session', {'t-owned': session})
    args = ({'commands': 'pwd'} if tool_name == 'bash'
            else {'action': 'write', 'session_id': 't-owned', 'text': 'echo approved'})
    tools = (bash_ops.build_bash_tools(setup_graph.adapter) if tool_name == 'bash'
             else terminal.build_terminal_tools(setup_graph.adapter))
    model = ScriptedModel([call(tool_name, args, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, tools, setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    config = {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100}
    try:
        await graph.ainvoke(state(), config)
        pending = (await graph.aget_state(config)).values['pending_approval']
        assert pending and pending.get('demo_sandbox_plan') is None
        assert run.await_count == 0
        os.set_blocking(read_fd, False)
        with pytest.raises(BlockingIOError):
            os.read(read_fd, 4096)
        await graph.ainvoke(Command(resume={'approved': True, 'approval_id': pending['approval_id']}), config)
        if tool_name == 'bash':
            run.assert_awaited_once()
        else:
            assert os.read(read_fd, 4096) == b'echo approved\n'
    finally:
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.asyncio
async def test_human_approved_terminal_open_can_be_read(setup_graph, tmp_path, monkeypatch):
    monkeypatch.setattr(goal, 'is_demo', lambda _thread: True)
    monkeypatch.setattr(goal, 'load', lambda _thread: None)
    monkeypatch.setattr(goal, '_demo_session_plan', lambda *args, **kwargs: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    workspace = Workspace(str(tmp_path))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=workspace)
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=workspace))
    monkeypatch.setattr(terminal, '_sessions', {})
    monkeypatch.setattr(terminal, '_make_pty', os.pipe)
    monkeypatch.setattr(terminal, '_settle', AsyncMock())
    monkeypatch.setattr(kernel_host, 'build_sandbox_argv', AsyncMock(return_value=(['/bin/true'], [])))
    monkeypatch.setattr(kernel_host, 'kill_process_tree', AsyncMock())
    monkeypatch.setattr(sandbox, 'spawn_args', lambda argv: (argv, None))
    monkeypatch.setattr(terminal.asyncio, 'create_subprocess_exec',
                        AsyncMock(return_value=SimpleNamespace(returncode=None)))
    tool = terminal.build_terminal_tools(setup_graph.adapter)[0]
    model = ScriptedModel([call('terminal', {'action': 'open', 'command': 'bash'}, 'call'),
                           AIMessage(content='Done.')], decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, [tool], setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    config = {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100}
    try:
        await graph.ainvoke(state(), config)
        pending = (await graph.aget_state(config)).values['pending_approval']
        assert pending and pending.get('demo_sandbox_plan') is None
        await graph.ainvoke(Command(resume={'approved': True, 'approval_id': pending['approval_id']}), config)
        [session] = terminal._sessions['demo-session'].values()
        assert session.human_approved
        result = await tool.ainvoke({'action': 'read', 'session_id': session.session_id}, config)
        assert not result.startswith('Error:'), result
    finally:
        await terminal.shutdown_all()
