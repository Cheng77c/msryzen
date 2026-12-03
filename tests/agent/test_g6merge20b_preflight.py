"""An unchecked input contract stays eligible for a warned run card."""
from dataclasses import replace

import pytest

from tests.agent.test_edit_workflow import TID, _edit, adapter  # noqa: F401
from topdown_agent.agent.approval import build_run_workflow_approval
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.asyncio
async def test_undeclared_input_slots_produce_a_warned_run_card(adapter, monkeypatch, tmp_path):
    monkeypatch.setitem(TOOL_SPECS, 'sage', replace(TOOL_SPECS['sage'], inputs=(), input_roles=()))
    raw = tmp_path / 'sample.mzML'
    fasta = tmp_path / 'input.fasta'
    raw.write_text('<mzML/>\n')
    fasta.write_text('>sample\nPEPTIDE\n')
    edited = await _edit(adapter, [{'op': 'add_step', 'step_id': 'search', 'tool': 'sage'}])
    assert edited['ok']
    tab = edited['data']['tab_id']
    card, error = await build_run_workflow_approval(adapter, {'tab_id': tab, 'datasets': [str(raw), str(fasta)]},
                                                     TID, 'approval-1')
    assert error is None
    assert card and card['action'] == 'run_workflow'
    assert any(item['code'] == 'INPUT_ROLES_UNDECLARED' for item in card['runner']['semantic_warnings'])
    assert card['runner']['execution_plan']['unchecked_inputs']
    preflight = edited['data']['preflight']
    assert preflight['valid'] is True and preflight['checked'] is False
    assert edited['data']['ready_to_run'] is True
    assert 'not fully checked' in edited['message']
