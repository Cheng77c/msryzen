import asyncio
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.helpers.request_scope import build_test_graph
from tests.helpers.state import make_thread_store
from topdown_agent.agent import bash_rules, goal
from topdown_agent.agent.tools import bash_ops, find_tools, terminal
from topdown_agent.service import kernel_host
from topdown_agent.workspace import Workspace, WorkspaceResolver


@pytest.mark.asyncio
async def test_unknown_identity_bash_mode_change_never_reaches_direct_execution(setup_graph, tmp_path, monkeypatch):
    from topdown_agent.agent import graph as graph_module
    phase = {'gate_passed': False}
    direct = []
    original_decide = graph_module.decide

    def decide_then_change(tool_name, *args, **kwargs):
        result = original_decide(tool_name, *args, **kwargs)
        if tool_name == 'bash' and result.behavior == 'allow':
            phase['gate_passed'] = True
        return result

    def direct_argv(**kwargs):
        direct.append(kwargs)
        return ['/bin/true']

    async def execute(*args, **kwargs):
        return 'simulated execution'

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: None)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(graph_module, 'decide', decide_then_change)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: phase['gate_passed'])
    monkeypatch.setattr(bash_ops, 'is_desktop', lambda: phase['gate_passed'])
    monkeypatch.setattr(bash_ops, 'build_direct_argv', direct_argv)
    monkeypatch.setattr(bash_ops, '_execute', execute)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    model = ScriptedModel([call('bash', {'commands': 'pwd'}, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = build_test_graph(model, bash_ops.build_bash_tools(setup_graph.adapter), setup_graph.adapter)
    await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert not direct, f'direct_argv={direct}'


@pytest.mark.asyncio
async def test_unknown_identity_terminal_grant_mode_change_never_reaches_direct_execution(setup_graph, tmp_path, monkeypatch):
    phase = {'changed': False}
    direct = []

    async def resolve_workspace(adapter, config):
        phase['changed'] = True
        return Workspace(str(tmp_path))

    def direct_argv(**kwargs):
        direct.append(kwargs)
        return ['/bin/true']

    async def with_limits(argv, *args):
        return argv

    def stop_before_spawn():
        raise OSError('test stops before process creation')

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: None)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: phase['changed'])
    monkeypatch.setattr(kernel_host, 'is_desktop', lambda: phase['changed'])
    monkeypatch.setattr(terminal, '_resolve_workspace', resolve_workspace)
    monkeypatch.setattr(terminal, '_make_pty', stop_before_spawn)
    monkeypatch.setattr(kernel_host, 'build_direct_argv', direct_argv)
    monkeypatch.setattr(kernel_host, '_with_limits', with_limits)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    model = ScriptedModel([call('terminal', {'action': 'open', 'command': 'pwd'}, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = build_test_graph(model, terminal.build_terminal_tools(setup_graph.adapter), setup_graph.adapter)
    await graph.ainvoke(state(approved_categories=['op:terminal.open']),
                        {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert not direct, f'direct_argv={direct}'


@pytest.mark.asyncio
async def test_identity_becoming_unknown_after_gate_cannot_run_bash(setup_graph, tmp_path, monkeypatch):
    phase = {'unknown': False}
    called = []

    async def resolve_workspace(adapter, config):
        phase['unknown'] = True
        return Workspace(str(tmp_path))

    async def execute(*args, **kwargs):
        called.append(args)
        return 'executed'

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: None if phase['unknown'] else False)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(bash_ops, '_resolve_workspace', resolve_workspace)
    monkeypatch.setattr(bash_ops, 'run_sandboxed', execute)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))
    model = ScriptedModel([call('bash', {'commands': 'pwd'}, 'call'), AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = build_test_graph(model, bash_ops.build_bash_tools(setup_graph.adapter), setup_graph.adapter)
    await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert phase['unknown']
    assert not called


@pytest.mark.asyncio
async def test_demo_interactive_mode_emits_approval_card_and_preserves_sandbox(
    setup_graph, tmp_path, monkeypatch,
):
    from langgraph.types import Command
    from topdown_agent.agent.tools.file_ops import build_file_tools
    from topdown_agent.service import sandbox

    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / '.tmp').mkdir()
    (tmp_path / 'state').mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('STUDIO_SANDBOX_PKG_DIR', str(tmp_path / 'shared-pkgs'))
    store = await make_thread_store(tmp_path)
    try:
        await store.set_workspace('demo-session', str(ws))
        await store.mark_demo('demo-session', str(ws))

        sandbox_plans = []

        async def fake_bash(command, **kwargs):
            sandbox_plans.append(sandbox.DEMO_CONFINED_EXECUTION.get())
            return 'ran'

        monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
        monkeypatch.setattr(bash_ops, 'is_desktop', lambda: False)
        monkeypatch.setattr(bash_ops, 'run_sandboxed', fake_bash)
        monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
        setup_graph.adapter._resolver = WorkspaceResolver(store)
        setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))

        tools = build_file_tools(setup_graph.adapter) + bash_ops.build_bash_tools(setup_graph.adapter)
        cfg = {'configurable': {'thread_id': 'demo-session', 'ui_lang': 'en'}, 'recursion_limit': 100}

        # Interactive mode: write_file inside workspace must pause with an approval card first.
        model = ScriptedModel(
            [call('write_file', {'file_path': 'out/note.txt', 'text': 'hello'}, 'wf-1'), AIMessage(content='Done.')],
            decision('complete', remaining=[], next_step=''),
        )
        compiled = build_test_graph(model, tools, setup_graph.adapter)
        await compiled.ainvoke(state(approval_mode='interactive'), cfg)
        snap = await compiled.aget_state(cfg)
        assert snap.next == ('await_approval',), f'expected approval card, got {snap.next}'
        assert not (ws / 'out/note.txt').exists()
        pending = snap.values['pending_approval']
        await compiled.ainvoke(Command(resume={'approved': True, 'approval_id': pending['approval_id']}), cfg)
        assert (ws / 'out/note.txt').read_text(encoding='utf-8') == 'hello'

        # Interactive mode: write-disk bash inside workspace must pause AND preserve DEMO_CONFINED_EXECUTION on approve.
        model2 = ScriptedModel(
            [call('bash', {'commands': 'rm out/note.txt'}, 'sh-1'), AIMessage(content='Removed.')],
            decision('complete', remaining=[], next_step=''),
        )
        compiled2 = build_test_graph(model2, tools, setup_graph.adapter)
        cfg2 = {'configurable': {'thread_id': 'demo-session', 'ui_lang': 'en'}, 'recursion_limit': 100}
        await compiled2.ainvoke(state(approval_mode='interactive'), cfg2)
        snap2 = await compiled2.aget_state(cfg2)
        assert snap2.next == ('await_approval',), f'expected approval card, got {snap2.next}'
        pending2 = snap2.values['pending_approval']
        assert pending2.get('demo_sandbox_plan') is not None
        await compiled2.ainvoke(Command(resume={'approved': True, 'approval_id': pending2['approval_id']}), cfg2)
        assert sandbox_plans and sandbox_plans[-1] is not None

        # Active Goal: preserves baseline demo auto-approval even if approval_mode='interactive'.
        await asyncio.to_thread(goal.create, 'demo-session', 'active goal')
        model3 = ScriptedModel(
            [call('write_file', {'file_path': 'out/goal.txt', 'text': 'g'}, 'wf-goal'), AIMessage(content='Done.')],
            decision('complete', remaining=[], next_step=''),
        )
        compiled3 = build_test_graph(model3, tools, setup_graph.adapter)
        cfg3 = {'configurable': {'thread_id': 'demo-session', 'ui_lang': 'en'}, 'recursion_limit': 100}
        await compiled3.ainvoke(state(approval_mode='interactive'), cfg3)
        snap3 = await compiled3.aget_state(cfg3)
        assert snap3.next == ()
        assert (ws / 'out/goal.txt').read_text(encoding='utf-8') == 'g'
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_demo_mid_session_switch_auto_to_interactive_takes_effect_immediately(
    setup_graph, tmp_path, monkeypatch,
):
    from langchain_core.messages import HumanMessage
    from langgraph.types import Command
    from topdown_agent.agent.tools.file_ops import build_file_tools

    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / '.tmp').mkdir()
    (tmp_path / 'state').mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('STUDIO_SANDBOX_PKG_DIR', str(tmp_path / 'shared-pkgs'))
    store = await make_thread_store(tmp_path)
    try:
        await store.set_workspace('demo-mid-switch', str(ws))
        await store.mark_demo('demo-mid-switch', str(ws))

        monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
        monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
        setup_graph.adapter._resolver = WorkspaceResolver(store)
        setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))

        tools = build_file_tools(setup_graph.adapter)
        outside = str(tmp_path / 'outside-switch.txt')
        model = ScriptedModel(
            [
                call('write_file', {'file_path': 'out/auto.txt', 'text': 'auto'}, 'wf-a'),
                AIMessage(content='Wrote auto.txt.'),
                call('write_file', {'file_path': outside, 'text': 'ext'}, 'wf-ext'),
                AIMessage(content='Done outside.'),
                call('write_file', {'file_path': 'out/interactive.txt', 'text': 'inter'}, 'wf-i'),
                AIMessage(content='Wrote interactive.txt.'),
            ],
            decision('complete', remaining=[], next_step=''),
        )
        compiled = build_test_graph(model, tools, setup_graph.adapter)
        cfg = {'configurable': {'thread_id': 'demo-mid-switch', 'ui_lang': 'en'}, 'recursion_limit': 100}

        # Turn 1 (auto): inside workspace executes immediately without card.
        await compiled.ainvoke(state(approval_mode='auto', messages=[HumanMessage(id='m1', content='write auto')]), cfg)
        snap1 = await compiled.aget_state(cfg)
        assert snap1.next == ()
        assert (ws / 'out/auto.txt').read_text(encoding='utf-8') == 'auto'

        # Turn 2 (auto): outside-workspace path still triggers approval card even in auto mode.
        await compiled.ainvoke(state(approval_mode='auto', messages=[HumanMessage(id='m2', content='write outside')]), cfg)
        snap2 = await compiled.aget_state(cfg)
        assert snap2.next == ('await_approval',)
        await compiled.ainvoke(
            Command(resume={'approved': False, 'reason': 'denied', 'approval_id': snap2.values['pending_approval']['approval_id']}),
            cfg,
        )

        # Turn 3 (switch mid-session to interactive): next workspace operation triggers approval card immediately.
        await compiled.ainvoke(
            state(approval_mode='interactive', messages=[HumanMessage(id='m3', content='write interactive')]),
            cfg,
        )
        snap3 = await compiled.aget_state(cfg)
        assert snap3.next == ('await_approval',), f'expected approval card after switching to interactive, got {snap3.next}'
        assert not (ws / 'out/interactive.txt').exists()
        await compiled.ainvoke(
            Command(resume={'approved': True, 'approval_id': snap3.values['pending_approval']['approval_id']}),
            cfg,
        )
        assert (ws / 'out/interactive.txt').read_text(encoding='utf-8') == 'inter'
    finally:
        await store.close()


@pytest.mark.asyncio
async def test_p1_3_pending_approval_cleared_after_interrupted_turn_and_never_auto_executes(
    setup_graph, tmp_path, monkeypatch,
):
    """P1-3: new user turns must never remain trapped by stale pending_approval or auto-execute unapproved ops."""
    from langchain_core.messages import HumanMessage
    from langgraph.types import Command
    from topdown_agent.agent.tools.file_ops import build_file_tools

    ws = tmp_path / 'ws'
    ws.mkdir()
    (ws / '.tmp').mkdir()
    (tmp_path / 'state').mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv('STUDIO_SANDBOX_PKG_DIR', str(tmp_path / 'shared-pkgs'))
    store = await make_thread_store(tmp_path)
    try:
        for tid in ('demo-p1-3-newmsg', 'demo-p1-3-updatestate'):
            await store.set_workspace(tid, str(ws))
            await store.mark_demo(tid, str(ws))
        monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
        monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
        setup_graph.adapter._resolver = WorkspaceResolver(store)
        setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(ws)))
        tools = build_file_tools(setup_graph.adapter)

        # Case A: real pending approval card open -> user sends new HumanMessage without clicking card.
        # Turn 2 warns without auto-executing/quietly dropping, and clears pending_approval so Turn 3 recovers.
        model_a = ScriptedModel(
            [
                call('write_file', {'file_path': 'out/guarded.txt', 'text': 'secret'}, 'wf-1'),
                AIMessage(content='1+1 equals 2.'),
                AIMessage(content='2+2 equals 4.'),
            ],
            decision('complete', remaining=[], next_step=''),
        )
        compiled_a = build_test_graph(model_a, tools, setup_graph.adapter)
        cfg_a = {'configurable': {'thread_id': 'demo-p1-3-newmsg', 'ui_lang': 'zh'}, 'recursion_limit': 100}
        await compiled_a.ainvoke(
            state(approval_mode='interactive', messages=[HumanMessage(id='a1', content='write guarded.txt')]),
            cfg_a,
        )
        snap_a1 = await compiled_a.aget_state(cfg_a)
        assert snap_a1.next == ('await_approval',)
        assert not (ws / 'out/guarded.txt').exists()

        res_a2 = await compiled_a.ainvoke({'messages': [HumanMessage(id='a2', content='1+1等于几')]}, cfg_a)
        snap_a2 = await compiled_a.aget_state(cfg_a)
        assert not (ws / 'out/guarded.txt').exists()
        # Ordinary chat delivers the model's own reply; it is not replaced by a waiting note.
        assert str(res_a2['messages'][-1].content) == '1+1 equals 2.'
        assert snap_a2.values.get('pending_approval') is None

        res_a3 = await compiled_a.ainvoke({'messages': [HumanMessage(id='a3', content='2+2等于几')]}, cfg_a)
        snap_a3 = await compiled_a.aget_state(cfg_a)
        assert '待批准的操作尚未执行' not in str(res_a3['messages'][-1].content)
        assert res_a3['messages'][-1].content == '2+2 equals 4.'
        assert snap_a3.values.get('pending_approval') is None
        assert not (ws / 'out/guarded.txt').exists()

        # Case B: direct aupdate_state(auto) wipes interrupt -> Turn 3 recovers cleanly & executes under auto.
        model_b = ScriptedModel(
            [
                call('write_file', {'file_path': 'out/first.txt', 'text': '1'}, 'wf-b1'),
                AIMessage(content='Normal reply B2.'),
                call('write_file', {'file_path': 'out/after_auto.txt', 'text': 'ok'}, 'wf-b3'),
                AIMessage(content='Wrote after_auto.txt.'),
            ],
            decision('complete', remaining=[], next_step=''),
        )
        compiled_b = build_test_graph(model_b, tools, setup_graph.adapter)
        cfg_b = {'configurable': {'thread_id': 'demo-p1-3-updatestate', 'ui_lang': 'en'}, 'recursion_limit': 100}
        await compiled_b.ainvoke(
            state(approval_mode='interactive', messages=[HumanMessage(id='b1', content='write first.txt')]),
            cfg_b,
        )
        snap_b1 = await compiled_b.aget_state(cfg_b)
        assert snap_b1.next == ('await_approval',)
        ap_id = snap_b1.values['pending_approval']['approval_id']
        await compiled_b.aupdate_state(cfg_b, {'approval_mode': 'auto'})
        await compiled_b.ainvoke(Command(resume={'approved': True, 'approval_id': ap_id}), cfg_b)
        assert not (ws / 'out/first.txt').exists()

        await compiled_b.ainvoke({'messages': [HumanMessage(id='b2', content='hello')]}, cfg_b)
        snap_b2 = await compiled_b.aget_state(cfg_b)
        assert snap_b2.values.get('pending_approval') is None
        assert not (ws / 'out/first.txt').exists()

        res_b3 = await compiled_b.ainvoke({'messages': [HumanMessage(id='b3', content='write after_auto.txt')]}, cfg_b)
        snap_b3 = await compiled_b.aget_state(cfg_b)
        assert snap_b3.next == ()
        assert (ws / 'out/after_auto.txt').read_text(encoding='utf-8') == 'ok'
        assert not (ws / 'out/first.txt').exists()
        assert 'not been executed' not in str(res_b3['messages'][-1].content)
    finally:
        await store.close()
