from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import bash_rules, goal
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import find_tools, terminal
from topdown_agent.service import sandbox
from topdown_agent.workspace import Workspace


@pytest.mark.asyncio
@pytest.mark.parametrize('action', ['read', 'close'])
async def test_demo_terminal_action_through_graph(setup_graph, tmp_path, monkeypatch, action):
    monkeypatch.setattr(goal, 'is_demo', lambda _thread: True)
    monkeypatch.setattr(goal, 'load', lambda _thread: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(sandbox, 'package_dir', lambda: None)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    monkeypatch.setattr(terminal, '_settle', AsyncMock())
    monkeypatch.setattr(terminal, '_close_session', AsyncMock())
    monkeypatch.setattr(terminal, '_render', lambda *_args: 'READ_OK')
    workspace = Workspace(str(tmp_path))
    monkeypatch.setattr(terminal, '_resolve_workspace', AsyncMock(return_value=workspace))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=workspace)
    plan = (sandbox.demo_writable_mount_plan(str(tmp_path), None, lambda *_: None, thread_id='demo-session')
            if hasattr(sandbox, 'demo_writable_mount_plan') else None)
    buffer = MagicMock()
    buffer.take.return_value = ''
    session = SimpleNamespace(session_id='t-owned', running=True, last_used=0,
                              workspace=str(tmp_path), proc=SimpleNamespace(returncode=0),
                              demo_plan=plan, buffer=buffer)
    monkeypatch.setitem(terminal._sessions, 'demo-session', {'t-owned': session})
    model = ScriptedModel([call('terminal', {'action': action, 'session_id': 't-owned'}, 'call'),
                           AIMessage(content='Done.')], decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    result = await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    outputs = [str(msg.content) for msg in result['messages'] if msg.type == 'tool']
    assert len(outputs) == 1, outputs
    if action == 'read':
        assert outputs[0] == 'READ_OK'
        terminal._settle.assert_awaited_once()
        terminal._close_session.assert_not_awaited()
    else:
        assert '已关闭' in outputs[0]
        terminal._close_session.assert_awaited_once_with(session)
