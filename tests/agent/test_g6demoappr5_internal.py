from unittest.mock import AsyncMock

import pytest

from tests.agent.test_demo_builtin_skill_approvals import demo_installation
from topdown_agent.agent.tools import bash_ops
from topdown_agent.service import kernel_host


def _stub_sandbox(monkeypatch, module, tmp_path):
    seen = {}

    def build(**kwargs):
        seen.update(kwargs)
        return ['/bin/true']

    monkeypatch.setattr(module, 'is_desktop', lambda: False)
    monkeypatch.setattr(module, 'check_sandbox', lambda: '/synthetic/bwrap')
    monkeypatch.setattr(module, 'prepare_empty_dir', AsyncMock(return_value=str(tmp_path / 'empty')))
    monkeypatch.setattr(module, 'build_bwrap_argv', build)
    monkeypatch.setattr(module, 'lease_mount_points', lambda **kwargs: [])
    monkeypatch.setattr(module, 'lease_tmp_mount_points', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'fresh_proc_mountable', lambda _bwrap: False)
    monkeypatch.setattr(module, 'default_deny_read', lambda: [])
    monkeypatch.setattr(module, 'thread_workspace_root', lambda: None)
    monkeypatch.setattr(module, 'network_allowed', lambda: False)
    if module is bash_ops:
        monkeypatch.setattr(module, '_execute', AsyncMock(return_value='completed'))
    else:
        async def with_limits(argv, *args):
            return argv
        monkeypatch.setattr(module, '_with_limits', with_limits)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['bash', 'kernel'])
async def test_internal_demo_sandbox_uses_workspace_packages(demo_installation, tmp_path, monkeypatch, kind):
    workspace, _, _ = demo_installation
    shared = tmp_path / 'shared-packages'
    monkeypatch.setenv('STUDIO_SANDBOX_PKG_DIR', str(shared))
    module = bash_ops if kind == 'bash' else kernel_host
    seen = _stub_sandbox(monkeypatch, module, tmp_path)
    if kind == 'bash':
        assert await module.run_sandboxed('echo ready', workspace=str(workspace)) == 'completed'
    else:
        argv, _ = await module.build_sandbox_argv('echo ready', workspace=str(workspace),
                                                   limits_key='test', limits_default={})
        assert argv == ['/bin/true']
    assert seen['package_dir'] == str(workspace / '.studio-packages')
    assert not shared.exists()


@pytest.mark.asyncio
async def test_internal_kernel_plan_does_not_block_event_loop(demo_installation, tmp_path, monkeypatch):
    workspace, _, _ = demo_installation
    _stub_sandbox(monkeypatch, kernel_host, tmp_path)
    queue = pytest.importorskip('langgraph_runtime_inmem.queue')
    bb = queue._enable_blockbuster()
    try:
        argv, _ = await kernel_host.build_sandbox_argv('echo ready', workspace=str(workspace),
                                                        limits_key='test', limits_default={})
    finally:
        bb.deactivate()
    assert argv == ['/bin/true']
