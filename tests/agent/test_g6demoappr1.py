import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.service import netproxy, sandbox, web_fetch


SCENARIOS = [
    "python3 -c \"base='sample/.run'; print(base.replace('/.run', ''))\"",
    "cp tools/comet/comet.params comet.params && "
    "python3 -c \"p='comet.params'; s=open(p).read()"
    ".replace('/some/path/db.fasta', 'DATABASE_PLACEHOLDER')"
    ".replace('decoy_prefix = DECOY_', 'decoy_prefix = rev_'); "
    "open(p, 'w').write(s)\"",
    "java -jar tools/msgfplus/MSGFPlus.jar -h | sed -n '30,120p'; "
    "ls -l /usr/bin/java; find . -maxdepth 2 -type f | head -20",
]


@pytest.mark.asyncio
@pytest.mark.parametrize('command', SCENARIOS, ids=['string-replace', 'copy-parameters', 'java-help'])
async def test_demo_sandbox_scenarios_are_approved_without_changing_ordinary_sessions(
        demo_installation, command):
    workspace, _, _ = demo_installation
    ordinary, _ordinary_review = _review(command, workspace, 'ordinary-session')
    assert ordinary.behavior == 'allow'
    assert ordinary.demo_sandbox_plan is None
    decision, _review_ans = _review(command, workspace)
    assert decision.behavior == 'allow'
    assert isinstance(decision.demo_sandbox_plan, dict)


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    "python3 -c \"from pathlib import Path; p='result.txt'; Path(p).write_text('ok')\"",
    "python3 -c \"import os; open(os.path.join('results', 'result.txt'), 'w').write('ok')\"",
    "Rscript -e 'target <- \"result.csv\"; write.csv(data, target)'",
])
async def test_demo_approves_computed_local_write_paths(demo_installation, command):
    workspace, _, _ = demo_installation
    ordinary, _ordinary_review = _review(command, workspace, 'ordinary-session')
    assert ordinary.behavior == 'allow'
    assert ordinary.demo_sandbox_plan is None
    decision, _review_ans = _review(command, workspace)
    assert decision.behavior == 'allow'
    assert isinstance(decision.demo_sandbox_plan, dict)


@pytest.mark.asyncio
async def test_demo_rejects_an_extra_writable_package_mount(demo_installation, tmp_path, monkeypatch):
    workspace, _, _ = demo_installation
    extra = tmp_path / 'shared-packages'
    extra.mkdir()
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: str(extra))
    decision, review = _review('rm result.txt', workspace)
    assert decision.behavior == 'ask'
    assert review is None


@pytest.mark.asyncio
async def test_demo_rejects_a_temporary_mount_pointing_outside(demo_installation, tmp_path):
    workspace, _, _ = demo_installation
    outside = tmp_path / 'outside-tmp'
    outside.mkdir()
    (workspace / '.msryzen' / 'scratch').mkdir(parents=True, exist_ok=True)
    (workspace / '.msryzen' / 'scratch' / 'demo-session').symlink_to(outside, target_is_directory=True)
    decision, review = _review('rm result.txt', workspace)
    assert decision.behavior == 'ask'
    assert review is None


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['bash', 'terminal'])
async def test_changed_mount_plan_is_refused_before_sandbox_execution(
        demo_installation, tmp_path, monkeypatch, kind):
    from topdown_agent.agent.tools import bash_ops
    from topdown_agent.service import kernel_host

    workspace, _, _ = demo_installation
    decision, review = _review('rm result.txt', workspace)
    assert decision.behavior == 'ask'
    assert review == 'approve'
    extra = tmp_path / 'shared-packages'
    extra.mkdir()
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: str(extra))
    monkeypatch.setattr(kernel_host, 'session_package_dir', lambda workspace, shared: str(extra))
    module = bash_ops if kind == 'bash' else kernel_host
    built = []

    async def prepare():
        return str(tmp_path)

    async def execute(*args, **kwargs):
        return 'executed'

    async def with_limits(argv, *args):
        return argv

    def build(**kwargs):
        built.append(kwargs)
        return ['/bin/true']

    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(module, 'build_bwrap_argv', build)
    monkeypatch.setattr(module, 'lease_mount_points', lambda **kwargs: [])
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda bwrap: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)
    if kind == 'bash':
        monkeypatch.setattr(module, '_execute', execute)
        result = await module.run_sandboxed('rm result.txt', workspace=str(workspace))
        assert json.loads(result)['error_code'] == 'SANDBOX_UNAVAILABLE', result
    else:
        monkeypatch.setattr(module, '_with_limits', with_limits)
        with pytest.raises(kernel_host.SandboxSpawnError):
            await module.build_sandbox_argv('rm result.txt', workspace=str(workspace),
                                            limits_key='test', limits_default={})
    assert built == []
    assert not (extra / 'R').exists()


@pytest.mark.asyncio
async def test_demo_keeps_confirmation_for_unsandboxed_or_unknown_identity(demo_installation, monkeypatch):
    workspace, _, _ = demo_installation
    args = {'commands': SCENARIOS[0]}
    assert goal.review_ask('demo-session', 'bash_command', unsandboxed=True, tool='bash',
                           args=args, workspace_root=str(workspace)) is None
    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: None)
    assert goal.review_ask('demo-session', 'bash_command', unsandboxed=False, tool='bash',
                           args=args, workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_demo_network_is_limited_by_the_proxy_allowlist(demo_installation, monkeypatch):
    workspace, _, _ = demo_installation
    monkeypatch.setattr(bash_rules, 'network_profile', lambda: 'proxied')
    policy = netproxy.NetworkPolicy(enabled=True, allow=('allowed.example',))
    monkeypatch.setattr(web_fetch, 'load_policy', lambda: policy)
    decision, review = _review('curl https://other.example/file', workspace)
    assert decision.behavior in {'ask', 'deny'}
    assert review == 'approve'
    assert not policy.decide('other.example')[0]


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    'rm -rf .',
    'rm -rf "$PWD"',
    'rm -rf "$TARGET"',
])
async def test_demo_does_not_approve_removing_its_workspace_root(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, review = _review(command, workspace)
    assert decision.behavior in {'ask', 'deny'}
    assert review is None


@pytest.mark.asyncio
async def test_demo_does_not_approve_deleting_workspace_with_file_tool(demo_installation):
    workspace, _, _ = demo_installation
    assert goal.review_ask('demo-session', 'destructive', unsandboxed=False,
                           tool='file_delete', args={'file_path': '.'},
                           workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_demo_preserves_existing_refusal(demo_installation):
    workspace, _, _ = demo_installation
    state = {'approval_mode': 'auto', 'approved_categories': [], 'elevated_paths': []}
    decision = permissions.decide('bash', {'commands': 'rm -rf /'}, state,
                                  workspace_root=str(workspace), thread_id='demo-session')
    assert decision.behavior == 'deny'
    decision, review = _review(f'rm {Path(workspace).parent / "outside.txt"}', workspace)
    assert decision.behavior in {'ask', 'deny'}
    assert review is None


@pytest.mark.asyncio
@pytest.mark.parametrize('command', [
    'git reset --hard',
    'git clean -fdx',
    'eval "$CMD"',
    'bash -c "$CMD"',
])
async def test_demo_does_not_auto_approve_restricted_command_corpus(demo_installation, command):
    workspace, _, _ = demo_installation
    decision, review = _review(command, workspace)
    assert decision.behavior in {'ask', 'deny'}
    assert review is None


@pytest.mark.asyncio
@pytest.mark.parametrize('condition', ['workspace-root', 'extra-mount'])
async def test_existing_bash_grant_keeps_demo_boundaries(demo_installation, tmp_path, monkeypatch, condition):
    workspace, _, _ = demo_installation
    command = 'rm -rf .' if condition == 'workspace-root' else 'rm result.txt'
    if condition == 'extra-mount':
        extra = tmp_path / 'shared-packages'
        extra.mkdir()
        monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: str(extra))
    state = {'approval_mode': 'auto', 'approved_categories': ['tool:bash'], 'elevated_paths': []}
    decision = permissions.decide('bash', {'commands': command}, state,
                                  workspace_root=str(workspace), thread_id='demo-session')
    assert decision.behavior in {'ask', 'deny'}
    if decision.behavior == 'ask':
        assert goal.review_ask('demo-session', decision.code, unsandboxed=False, tool='bash',
                               args={'commands': command}, code_args=decision.code_args,
                               workspace_root=str(workspace)) is None


@pytest.mark.asyncio
async def test_existing_bash_grant_does_not_bypass_network_allowlist(demo_installation, monkeypatch):
    workspace, _, _ = demo_installation
    monkeypatch.setattr(bash_rules, 'network_profile', lambda: 'proxied')
    policy = netproxy.NetworkPolicy(enabled=True, allow=('allowed.example',))
    monkeypatch.setattr(web_fetch, 'load_policy', lambda: policy)
    command = 'curl https://other.example/file'
    state = {'approval_mode': 'auto', 'approved_categories': ['tool:bash'], 'elevated_paths': []}
    decision = permissions.decide('bash', {'commands': command}, state,
                                  workspace_root=str(workspace), thread_id='demo-session')
    assert not policy.decide('other.example')[0]
    if decision.behavior == 'ask':
        assert goal.review_ask('demo-session', decision.code, unsandboxed=False, tool='bash',
                               args={'commands': command}, code_args=decision.code_args,
                               workspace_root=str(workspace)) == 'approve'
    else:
        assert decision.behavior == 'allow' and decision.demo_sandbox_plan


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
@pytest.mark.parametrize('condition', ['extra-mount', 'unsandboxed'])
async def test_autoapproval_keeps_mount_boundaries_if_session_identity_changes(
        setup_graph, tmp_path, monkeypatch, tool, condition):
    from unittest.mock import AsyncMock

    from topdown_agent.agent.graph import build_agent_graph
    from topdown_agent.agent.tools import bash_ops, find_tools, terminal
    from topdown_agent.runtime import demo_sessions
    from topdown_agent.service import kernel_host
    from topdown_agent.workspace import Workspace

    extra = tmp_path.parent / f'{tmp_path.name}-shared-packages'
    extra.mkdir()
    phase = {'executing': False}
    built = []

    async def prepare():
        phase['executing'] = True
        return str(tmp_path)

    async def execute(*args, **kwargs):
        return 'executed'

    async def with_limits(argv, *args):
        return argv

    def build(**kwargs):
        built.append(kwargs)
        return ['/bin/true']

    def no_pty():
        raise RuntimeError('unexpected sandbox construction')

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: False)
    def resolver(workspace, shared):
        return str(extra) if phase['executing'] and condition == 'extra-mount' else None

    monkeypatch.setattr(sandbox, 'session_package_dir', resolver)
    monkeypatch.setattr(kernel_host, 'session_package_dir', resolver)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    module = bash_ops if tool == 'bash' else kernel_host
    monkeypatch.setattr(module, 'is_desktop', lambda: condition == 'unsandboxed')
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(module, 'build_bwrap_argv', build)
    monkeypatch.setattr(module, 'lease_mount_points', lambda **kwargs: [])
    monkeypatch.setattr(module, 'lease_tmp_mount_points', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda bwrap: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)
    if tool == 'bash':
        monkeypatch.setattr(module, '_execute', execute)
    else:
        monkeypatch.setattr(module, '_with_limits', with_limits)
        monkeypatch.setattr(terminal, '_make_pty', no_pty)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))

    arguments = ({'commands': 'rm result.txt'} if tool == 'bash'
                 else {'action': 'open', 'command': 'python3 -c "print(1)"'})
    tools = (bash_ops.build_bash_tools(setup_graph.adapter) if tool == 'bash'
             else terminal.build_terminal_tools(setup_graph.adapter))
    model = ScriptedModel([call(tool, arguments, 'tool-call'),
                           AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, tools, setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    result = await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'},
                                           'recursion_limit': 100})
    messages = [message for message in result['messages'] if message.type == 'tool']
    assert len(messages) == 1, (result.get('pending_approval'),
                                [message.type for message in result['messages']])
    assert json.loads(messages[0].content)['ok'] is False and messages[0].status == 'error', messages[0]
    assert built == []
    assert not (extra / 'R').exists()
