from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import ScriptedModel, call, decision, setup_graph, state
from tests.agent.test_demo_builtin_skill_approvals import _review, demo_installation
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.tools import bash_ops, find_tools
from topdown_agent.runtime import demo_sessions
from topdown_agent.service import sandbox
from topdown_agent.workspace import Workspace


@pytest.mark.asyncio
async def test_approval_remains_bound_to_original_workspace(setup_graph, tmp_path, monkeypatch):
    approved = tmp_path / 'approved'
    later = tmp_path / 'later'
    approved.mkdir()
    later.mkdir()
    phase = {'approved': False}
    plans = []

    async def current_workspace(thread_id):
        return Workspace(str(later if phase['approved'] else approved))

    original_review = goal.review_ask

    def review_then_change(*args, **kwargs):
        result = original_review(*args, **kwargs)
        if result == 'approve':
            phase['approved'] = True
        return result

    async def prepare():
        return str(tmp_path)

    async def execute(*args, **kwargs):
        return 'simulated execution'

    def build(**kwargs):
        plans.append(kwargs)
        return ['/bin/true']

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(goal, 'review_ask', review_then_change)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(approved))
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: False)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(bash_ops, 'is_desktop', lambda: False)
    monkeypatch.setattr(bash_ops, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(bash_ops, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(bash_ops, 'build_bwrap_argv', build)
    monkeypatch.setattr(bash_ops, 'lease_mount_points', lambda **kwargs: [])
    monkeypatch.setattr(bash_ops, 'lease_tmp_mount_points', lambda *args, **kwargs: None)
    monkeypatch.setattr(bash_ops, 'fresh_proc_mountable', lambda bwrap: False)
    monkeypatch.setattr(bash_ops, 'default_deny_read', lambda: [])
    monkeypatch.setattr(bash_ops, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(bash_ops, 'network_allowed', lambda: False)
    monkeypatch.setattr(bash_ops, '_execute', execute)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(side_effect=current_workspace)

    tools = bash_ops.build_bash_tools(setup_graph.adapter)
    model = ScriptedModel([call('bash', {'commands': 'rm result.txt'}, 'tool-call'),
                           AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, tools, setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    await graph.ainvoke(state(), {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert phase['approved']
    assert not plans, f'approved={approved}, actual_allow_write={[plan["allow_write"] for plan in plans]}'


@pytest.mark.asyncio
async def test_granted_bash_does_not_execute_after_mode_change(setup_graph, tmp_path, monkeypatch):
    from topdown_agent.agent import graph as graph_module

    phase = {'gated': False}
    direct = []
    original_decide = graph_module.decide

    def decide_then_change(tool_name, *args, **kwargs):
        result = original_decide(tool_name, *args, **kwargs)
        if tool_name == 'bash' and result.behavior == 'allow':
            phase['gated'] = True
        return result

    def direct_argv(**kwargs):
        direct.append(kwargs)
        return ['/bin/true']

    async def execute(*args, **kwargs):
        return 'simulated execution'

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(graph_module, 'decide', decide_then_change)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: False)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: phase['gated'])
    monkeypatch.setattr(bash_ops, 'is_desktop', lambda: phase['gated'])
    monkeypatch.setattr(bash_ops, 'build_direct_argv', direct_argv)
    monkeypatch.setattr(bash_ops, '_execute', execute)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))

    tools = bash_ops.build_bash_tools(setup_graph.adapter)
    model = ScriptedModel([call('bash', {'commands': 'rm result.txt'}, 'tool-call'),
                           AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, tools, setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    await graph.ainvoke(state(approved_categories=['tool:bash']),
                        {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert phase['gated']
    assert not direct, f'direct_execution_plans={direct}'


@pytest.mark.asyncio
async def test_granted_terminal_does_not_execute_after_mode_change(setup_graph, tmp_path, monkeypatch):
    from topdown_agent.agent import graph as graph_module
    from topdown_agent.agent.tools import terminal
    from topdown_agent.service import kernel_host

    phase = {'gated': False}
    direct = []
    original_decide = graph_module.decide

    def decide_then_change(tool_name, *args, **kwargs):
        result = original_decide(tool_name, *args, **kwargs)
        if tool_name == 'terminal' and result.behavior == 'allow':
            phase['gated'] = True
        return result

    def direct_argv(**kwargs):
        direct.append(kwargs)
        return ['/bin/true']

    async def with_limits(argv, *args):
        return argv

    def no_pty():
        raise RuntimeError('unexpected terminal start')

    monkeypatch.setattr(goal, 'is_demo', lambda thread_id: True)
    monkeypatch.setattr(goal, 'load', lambda thread_id: None)
    monkeypatch.setattr(graph_module, 'decide', decide_then_change)
    monkeypatch.setattr(demo_sessions, 'workspace_for_thread', lambda thread_id: str(tmp_path))
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: False)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(bash_rules, 'unsandboxed', lambda: False)
    monkeypatch.setattr(kernel_host, 'is_desktop', lambda: phase['gated'])
    monkeypatch.setattr(kernel_host, 'build_direct_argv', direct_argv)
    monkeypatch.setattr(kernel_host, '_with_limits', with_limits)
    monkeypatch.setattr(terminal, '_make_pty', no_pty)
    monkeypatch.setattr(find_tools, '_search', lambda *args, **kwargs: ([], 0))
    setup_graph.adapter.get_workspace_for_thread = AsyncMock(return_value=Workspace(str(tmp_path)))

    tools = terminal.build_terminal_tools(setup_graph.adapter)
    model = ScriptedModel([call('terminal', {'action': 'open', 'command': 'bash'}, 'tool-call'),
                           AIMessage(content='Done.')],
                          decision('complete', remaining=[], next_step=''))
    graph = compile_test_graph(
        build_agent_graph(model, tools, setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    await graph.ainvoke(state(approved_categories=['op:terminal.open']),
                        {'configurable': {'thread_id': 'demo-session'}, 'recursion_limit': 100})
    assert phase['gated']
    assert not direct, f'direct_execution_plans={direct}'




@pytest.mark.asyncio
async def test_terminal_input_keeps_workspace_root_guard(demo_installation):
    workspace, _, _ = demo_installation
    permission_state = {'approval_mode': 'auto', 'approved_categories': [], 'elevated_paths': []}
    opening = {'action': 'open', 'command': 'bash'}
    decision_open = permissions.decide('terminal', opening, permission_state,
                                       workspace_root=str(workspace), thread_id='demo-session')
    assert decision_open.behavior == 'allow'
    assert isinstance(decision_open.demo_sandbox_plan, dict)
    rm_open = permissions.decide('terminal', {'action': 'open', 'command': 'rm -rf build'},
                                 permission_state, workspace_root=str(workspace), thread_id='demo-session')
    assert rm_open.behavior == 'ask'
    writing = {'action': 'write', 'session_id': 'sample', 'text': 'rm -rf "$PWD"'}
    decision_write = permissions.decide('terminal', writing, permission_state,
                                        workspace_root=str(workspace), thread_id='demo-session')
    assert decision_write.behavior in {'ask', 'deny'}, f'terminal.write={decision_write.behavior}'

@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
async def test_temporary_mount_remains_confined_during_plan(tmp_path, monkeypatch, tool):
    from topdown_agent.service import kernel_host, seccomp

    workspace = tmp_path / 'workspace'
    outside = tmp_path / 'outside'
    workspace.mkdir()
    outside.mkdir()
    temporary = workspace / '.msryzen/scratch/demo-session'
    temporary.mkdir(parents=True)
    module = bash_ops if tool == 'bash' else kernel_host
    real_lease = sandbox.lease_mount_points
    plans = []

    async def prepare():
        return str(tmp_path)

    async def execute(argv, *args, **kwargs):
        plans.append(seccomp.detach(argv))
        return 'simulated execution'

    async def with_limits(argv, *args):
        return argv

    def lease_then_change(**kwargs):
        claimed = real_lease(**kwargs)
        temporary.rename(workspace / 'previous-tmp')
        temporary.symlink_to(outside, target_is_directory=True)
        return claimed

    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: True)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(kernel_host, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(module, 'DEFAULT_DENY_WRITE', ())
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(module, 'lease_mount_points', lease_then_change)
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda bwrap: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)
    if tool == 'bash':
        monkeypatch.setattr(module, '_execute', execute)
        monkeypatch.setattr(module, '_is_bwrap', lambda argv: False)
    else:
        monkeypatch.setattr(module, '_with_limits', with_limits)

    allow_write, temp_root, package_root = sandbox.shell_writable_mounts(
        str(workspace), None, thread_id='demo-session')
    assert sandbox.workspace_writable_mounts_only(str(workspace), allow_write, temp_root, package_root)
    make_plan = getattr(sandbox, 'demo_writable_mount_plan', None)
    marker = sandbox.DEMO_CONFINED_EXECUTION.set(
        make_plan(str(workspace), None, thread_id='demo-session') if make_plan else True)
    try:
        if tool == 'bash':
            await module.run_sandboxed('printf ok', workspace=str(workspace), thread_id='demo-session')
        else:
            try:
                argv, _ = await module.build_sandbox_argv('printf ok', workspace=str(workspace),
                                                           limits_key='review', limits_default={},
                                                           thread_id='demo-session')
            except kernel_host.SandboxSpawnError:
                pass
            else:
                plans.append(seccomp.detach(argv))
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(marker)
    outside_bind = ['--bind', str(outside), '/tmp']
    assert all(outside_bind != argv[index:index + 3]
               for argv in plans for index in range(len(argv) - 2)), f'unexpected_bind={outside_bind}'


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
async def test_mount_target_stays_approved_if_replaced_after_planning(tmp_path, monkeypatch, tool):
    import os
    from topdown_agent.service import kernel_host, seccomp

    workspace = tmp_path / 'workspace'
    outside = tmp_path / 'outside'
    workspace.mkdir()
    outside.mkdir()
    temporary = workspace / '.msryzen/scratch/demo-session'
    temporary.mkdir(parents=True)
    info = temporary.stat()
    approved_identity = (info.st_dev, info.st_ino)
    module = bash_ops if tool == 'bash' else kernel_host
    real_tmp_lease = sandbox.lease_tmp_mount_points
    actual_identity = []

    async def prepare():
        return str(tmp_path)

    async def with_limits(argv, *args):
        return argv

    def change_after_plan(*args, **kwargs):
        real_tmp_lease(*args, **kwargs)
        temporary.rename(workspace / 'previous-tmp')
        temporary.symlink_to(outside, target_is_directory=True)

    def capture(argv):
        inner = seccomp.detach(argv)
        index = next(index for index, value in enumerate(inner)
                     if value in {'--bind', '--bind-fd'} and inner[index + 2] == '/tmp')
        info = (os.fstat(int(inner[index + 1])) if inner[index] == '--bind-fd'
                else os.stat(inner[index + 1]))
        actual_identity.append((info.st_dev, info.st_ino))

    async def execute(argv, *args, **kwargs):
        capture(argv)
        return 'simulated execution'

    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: True)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(kernel_host, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(module, 'DEFAULT_DENY_WRITE', ())
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(module, 'lease_tmp_mount_points', change_after_plan)
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda bwrap: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)
    if tool == 'bash':
        monkeypatch.setattr(module, '_execute', execute)
        monkeypatch.setattr(module, '_is_bwrap', lambda argv: False)
    else:
        monkeypatch.setattr(module, '_with_limits', with_limits)

    make_plan = getattr(sandbox, 'demo_writable_mount_plan', None)
    marker = sandbox.DEMO_CONFINED_EXECUTION.set(
        make_plan(str(workspace), None, thread_id='demo-session') if make_plan else True)
    try:
        if tool == 'bash':
            await module.run_sandboxed('printf ok', workspace=str(workspace), thread_id='demo-session')
        else:
            argv, mount_points = await module.build_sandbox_argv(
                'printf ok', workspace=str(workspace), limits_key='review', limits_default={},
                thread_id='demo-session')
            try:
                capture(argv)
            finally:
                sandbox.release_mount_points(mount_points)
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(marker)
    assert actual_identity == [approved_identity]


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
async def test_package_preparation_does_not_follow_changed_path(tmp_path, monkeypatch, tool):
    import os
    from topdown_agent.service import kernel_host

    workspace = tmp_path / 'workspace'
    outside = tmp_path / 'outside'
    workspace.mkdir()
    outside.mkdir()
    packages = workspace / '.studio-packages'
    packages.mkdir()
    module = bash_ops if tool == 'bash' else kernel_host
    original_validate = sandbox.validate_demo_mount_plan
    original_makedirs = os.makedirs
    attempted = []
    changed = []

    async def prepare():
        return str(tmp_path)

    def resolve_package(root, shared):
        return str(packages)

    def validate_then_change(*args, **kwargs):
        original_validate(*args, **kwargs)
        if not changed:
            packages.rename(workspace / 'previous-packages')
            packages.symlink_to(outside, target_is_directory=True)
            changed.append(True)

    def track_makedirs(path, *args, **kwargs):
        if outside in Path(path).resolve().parents:
            attempted.append(str(path))
            raise OSError('package path changed')
        return original_makedirs(path, *args, **kwargs)

    from pathlib import Path

    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: True)
    monkeypatch.setattr(sandbox, 'session_package_dir', resolve_package)
    monkeypatch.setattr(kernel_host, 'session_package_dir', resolve_package)
    monkeypatch.setattr(module, 'package_dir', lambda: '/shared-packages')
    monkeypatch.setattr(module, 'validate_demo_mount_plan', validate_then_change)
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(os, 'makedirs', track_makedirs)
    marker = sandbox.DEMO_CONFINED_EXECUTION.set(
        sandbox.demo_writable_mount_plan(str(workspace), '/shared-packages'))
    try:
        if tool == 'bash':
            await module.run_sandboxed('printf ok', workspace=str(workspace))
        else:
            try:
                await module.build_sandbox_argv('printf ok', workspace=str(workspace),
                                                limits_key='review', limits_default={})
            except kernel_host.SandboxSpawnError:
                pass
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(marker)
    assert changed
    assert not attempted
    assert list(outside.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('tool', ['bash', 'terminal'])
async def test_mount_preparation_stays_in_approved_workspace(tmp_path, monkeypatch, tool):
    from pathlib import Path
    from topdown_agent.service import kernel_host

    workspace = tmp_path / 'workspace'
    outside = tmp_path / 'outside'
    workspace.mkdir()
    outside.mkdir()
    (workspace / '.tmp').mkdir()
    module = bash_ops if tool == 'bash' else kernel_host
    original_deny_mounts = sandbox._deny_write_mounts
    original_claim = sandbox._claim_mount_point
    changed = []
    attempted = []

    async def prepare():
        return str(tmp_path)

    def change_during_lease(*args, **kwargs):
        candidates = original_deny_mounts(*args, **kwargs)
        if not changed:
            workspace.rename(tmp_path / 'previous-workspace')
            workspace.symlink_to(outside, target_is_directory=True)
            changed.append(True)
        return candidates

    def track_claim(path, *args, **kwargs):
        resolved = Path(path).resolve()
        if resolved == outside or outside in resolved.parents:
            attempted.append(path)
            raise OSError('workspace path changed')
        return original_claim(path, *args, **kwargs)

    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda workspace: True)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(kernel_host, 'session_package_dir', lambda workspace, shared: None)
    monkeypatch.setattr(sandbox, '_deny_write_mounts', change_during_lease)
    monkeypatch.setattr(sandbox, '_claim_mount_point', track_claim)
    monkeypatch.setattr(module, 'DEFAULT_DENY_WRITE', ('.protected-target',))
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    marker = sandbox.DEMO_CONFINED_EXECUTION.set(sandbox.demo_writable_mount_plan(str(workspace), None))
    try:
        if tool == 'bash':
            await module.run_sandboxed('printf ok', workspace=str(workspace))
        else:
            try:
                await module.build_sandbox_argv('printf ok', workspace=str(workspace),
                                                limits_key='review', limits_default={})
            except kernel_host.SandboxSpawnError:
                pass
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(marker)
    assert changed
    assert not attempted
    assert list(outside.iterdir()) == []


def _detach_inner_bwrap(argv):
    import os

    from topdown_agent.service import seccomp

    for idx, tok in enumerate(argv):
        if tok == '/bin/sh' or os.path.basename(tok).startswith('bwrap'):
            return seccomp.detach(argv[idx:])
    return seccomp.detach(argv)


def _bind_fd_triples(argv):
    inner = _detach_inner_bwrap(argv)
    return [
        (inner[i], int(inner[i + 1]), inner[i + 2])
        for i in range(max(0, len(inner) - 2))
        if inner[i] in {'--bind-fd', '--ro-bind-fd'}
    ]


def _setup_demo_caller_stubs(monkeypatch, module, tmp_path):
    async def prepare():
        return str(tmp_path / 'empty')

    (tmp_path / 'empty').mkdir(exist_ok=True)
    monkeypatch.setattr(demo_sessions, 'is_demo_workspace', lambda _ws: True)
    monkeypatch.setattr(sandbox, 'session_package_dir', lambda _ws, _sh: None)
    if hasattr(module, 'session_package_dir'):
        monkeypatch.setattr(module, 'session_package_dir', lambda _ws, _sh: None)
    monkeypatch.setattr(module, 'package_dir', lambda: None)
    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/usr/bin/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', prepare)
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda _b: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)


class _StubStream:
    async def read(self, _n=-1):
        return b''


class _StubProc:
    def __init__(self):
        self.returncode = 0
        self.stdout = _StubStream()

    async def wait(self):
        return 0

    def kill(self):
        return None


@pytest.mark.asyncio
@pytest.mark.parametrize('caller', ['bash', 'bash_takeover', 'terminal', 'kernel_host'])
async def test_demo_session_uses_distinct_bind_fds_across_callers(tmp_path, monkeypatch, caller):
    import os

    from topdown_agent.agent.tools import terminal
    from topdown_agent.service import kernel_host, seccomp

    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    module = bash_ops if caller in {'bash', 'bash_takeover'} else kernel_host
    _setup_demo_caller_stubs(monkeypatch, module, tmp_path)
    recorded = {}

    async def capture_spawn(*spawn_argv, **kwargs):
        pass_fds = tuple(kwargs.get('pass_fds') or ())
        recorded['argv'] = list(spawn_argv)
        recorded['pass_fds'] = pass_fds
        recorded['fstats'] = {fd: (st.st_dev, st.st_ino) for fd in pass_fds if (st := os.fstat(fd))}
        return _StubProc()

    plan = sandbox.demo_writable_mount_plan(str(workspace), None, thread_id='demo-session')
    marker = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        if caller == 'bash':
            monkeypatch.setattr(bash_ops.asyncio, 'create_subprocess_exec', capture_spawn)
            await bash_ops.run_sandboxed('printf ok', workspace=str(workspace), thread_id='demo-session')
        elif caller == 'bash_takeover':
            env = await bash_ops._prepare_exec_env('printf ok', str(workspace), 'demo-session')
            attempt = await bash_ops._make_bash_attempt('printf ok', env, 30)
            try:
                recorded['argv'] = attempt.spawn_argv
                recorded['pass_fds'] = tuple(attempt.pass_fds)
                recorded['fstats'] = {
                    fd: (st.st_dev, st.st_ino) for fd in attempt.pass_fds if (st := os.fstat(fd))
                }
            finally:
                sandbox.release_mount_points(attempt.mount_points)
        elif caller == 'terminal':
            r_fd, w_fd = os.pipe()
            monkeypatch.setattr(terminal, '_make_pty', lambda: (r_fd, w_fd))
            monkeypatch.setattr(terminal.asyncio, 'create_subprocess_exec', capture_spawn)
            monkeypatch.setattr(terminal.asyncio.get_running_loop(), 'connect_read_pipe', AsyncMock(
                return_value=(type('T', (), {'close': lambda self: None})(), None)))
            session = await terminal._spawn('bash', str(workspace), thread_id='demo-session')
            await terminal._close_session(session)
        else:
            argv, mount_points = await kernel_host.build_sandbox_argv(
                'printf ok', workspace=str(workspace), limits_key='k', limits_default={}, thread_id='demo-session')
            try:
                fds = tuple(mount_points.fds.values())
                recorded['argv'] = argv
                recorded['pass_fds'] = fds
                recorded['fstats'] = {fd: (st.st_dev, st.st_ino) for fd in fds if (st := os.fstat(fd))}
            finally:
                sandbox.release_mount_points(mount_points)
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(marker)

    triples = _bind_fd_triples(recorded['argv'])
    fds = [fd for _, fd, _ in triples]
    assert len(fds) == len(set(fds)), f'{caller} reused bind fd: {triples}'
    assert all(fd > seccomp.SECCOMP_FD for fd in fds)
    assert set(fds) <= set(recorded['pass_fds'])
    by_target = {target: fd for _, fd, target in triples}
    assert '/tmp' in by_target and plan['tmp_dir'] in by_target
    assert by_target['/tmp'] != by_target[plan['tmp_dir']]
    assert recorded['fstats'][by_target['/tmp']] == recorded['fstats'][by_target[plan['tmp_dir']]]


def test_non_demo_bwrap_argv_keeps_plain_binds_with_scratch(tmp_path):
    from topdown_agent.workspace import layout

    ws = tmp_path / 'ws'
    ws.mkdir()
    layout.ensure_layout(ws)
    tmp_dir = sandbox.session_tmp_dir(str(ws), 'plain-session')
    assert tmp_dir is not None
    argv = _detach_inner_bwrap(sandbox.build_bwrap_argv(
        bwrap='/usr/bin/bwrap',
        command='true',
        allow_write=[str(ws)],
        deny_read=[],
        deny_write=list(sandbox.DEFAULT_DENY_WRITE),
        cwd=str(ws),
        tmp_dir=tmp_dir,
        bind_fds=None,
    ))
    assert '--bind-fd' not in argv and '--ro-bind-fd' not in argv
    binds = {(argv[i + 1], argv[i + 2]) for i in range(len(argv) - 2) if argv[i] == '--bind'}
    assert (str(tmp_dir), '/tmp') in binds
    assert (str(tmp_dir), str(tmp_dir)) in binds
