import pytest

from tests.agent.tools.test_demo_toolpack_registry import draft, register, sessions
from topdown_agent.service import tool_settings


@pytest.mark.asyncio
async def test_demo_deployment_keeps_global_registration_read_only(sessions, monkeypatch):
    studio, workspaces = sessions
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', str(studio / 'presets.json'))
    draft(workspaces['ordinary'], 'ordinary-pack', 'Ordinary pack')

    result = await register(workspaces, 'ordinary', 'ordinary-pack')

    assert not result['ok']
    assert not (tool_settings.user_packs_dir() / 'ordinary-pack').exists()
    assert (workspaces['ordinary'] / '.msryzen' / 'toolpacks' / 'ordinary-pack').is_dir()

    draft(workspaces['demo-one'], 'local-pack', 'Local pack')
    local = await register(workspaces, 'demo-one', 'local-pack')
    assert local['ok']
    assert not (tool_settings.user_packs_dir() / 'local-pack').exists()
