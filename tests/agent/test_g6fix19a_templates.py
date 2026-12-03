import pytest

from tests.agent.test_edit_workflow import adapter, _edit, _tab, _two_step_tab


@pytest.mark.asyncio
async def test_demo_deployment_refuses_saving_global_templates(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv('TOPDOWN_TEMPLATES_DIR', str(tmp_path / 'templates'))
    tab_id = await _two_step_tab(adapter)
    before = await _tab(adapter, tab_id)
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', str(tmp_path / 'presets.json'))

    result = await _edit(adapter, [
        {'op': 'set_params', 'step_id': 'deconv', 'params': {'max_charge': 25}},
        {'op': 'save_template', 'template_id': 'saved-chain'},
    ], tab_id)

    assert not result['ok']
    assert not (tmp_path / 'templates' / 'user' / 'saved-chain.yaml').exists()
    assert await _tab(adapter, tab_id) == before
