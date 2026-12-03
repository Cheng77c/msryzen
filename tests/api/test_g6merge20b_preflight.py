"""HTTP preflight distinguishes an unchecked contract from an error."""
from dataclasses import replace

from tests.api.conftest import select_workspace_for_test
from topdown_agent.service.specs import TOOL_SPECS


def test_preflight_http_accepts_undeclared_input_slots(api_client, monkeypatch, tmp_path):
    monkeypatch.setitem(TOOL_SPECS, 'sage', replace(TOOL_SPECS['sage'], inputs=(), input_roles=()))
    select_workspace_for_test(api_client, "input-slots", tmp_path)
    raw = tmp_path / 'sample.mzML'
    raw.write_text('<mzML></mzML>\n')
    result = api_client.post('/dag/preflight', json={
        "thread_id": "input-slots",
        'steps': [{'step_id': 'search', 'tool': 'sage'}], 'edges': [], 'raw_paths': [str(raw)],
    })
    assert result.status_code == 200, result.json().get('errors')
    report = result.json()
    assert report['valid'] is True and report['checked'] is False
    assert any(item['code'] == 'INPUT_ROLES_UNDECLARED' for item in report['warnings'])
