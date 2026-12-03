"""Public scope preview, approval and submission agree with and without a sample selection."""

import pytest
from tests.api.conftest import api_client
from tests.api.test_p07_submit_refusals import _thread
from tests.api.test_sample_manifests_api import _make, _import, _tab


@pytest.mark.parametrize('selected', [False, True])
def test_public_preview_and_approval_keep_implicit_database(api_client, selected):
    tid = 'rv-sel-public-scope'
    ws = _thread(api_client, tid)
    _make(api_client, ws)
    fasta = ws / 'target.fasta'
    fasta.write_text('>P1\nPEPTIDEK\n')
    m = _import(api_client, ws).json()
    _tab(api_client, tid, {'manifest_id': m['manifest_id'], 'version': 1})
    binding = {'from': 'workflow.raw'}
    if selected:
        binding['sample_keys'] = ['B2']
    steps = [{'step_id': 'db', 'tool': 'philosopher-database'},
             {'step_id': 'search', 'tool': 'msfragger-closed', 'params': {'database_path': str(fasta)}, 'inputs': {'spectra': binding}}]
    got = api_client.get('/graph-docs', params={'thread_id': tid}).json()
    doc = got['doc']
    doc['tabs'][0]['steps'] = steps
    saved = api_client.put('/graph-docs', json={'thread_id': tid, 'doc': doc, 'base_version': got['version']})
    assert saved.status_code == 200, saved.text

    async def inspect():
        from topdown_agent.api.dag import _get_adapter
        from topdown_agent.agent.approval import build_run_workflow_approval
        from topdown_agent.runtime.plan_run import RunRequest, plan_run
        a = _get_adapter()
        preview = await a.preview_scoped_run([], [], thread_id=tid, panel='bottom-up',
            tab_id='tab-1', target_step_id='search', scope='to_target')
        plan = await plan_run(a, RunRequest(thread_id=tid, panel='bottom-up', tab_id='tab-1',
            steps=[], edges=[], raw_paths=[], fasta_path=str(fasta),
            target_step_id='search', scope='to_target'), submitting=True)
        card, error = await build_run_workflow_approval(a, {'action': 'start', 'scope': 'to_target',
            'step_id': 'search', 'tab_id': 'tab-1', 'datasets': [str(fasta)]}, tid, 'rv-scope')
        return preview, plan.report(), [s['step_id'] for s in plan.graph.steps], card, error
    preview, report, planned, card, error = api_client.portal.call(inspect)
    print('PUBLIC_PREVIEW', preview)
    print('FULL_PLAN', report)
    print('EXECUTION_STEPS', planned)
    print('APPROVAL_CARD', card, 'ERROR', error)
    assert report['valid'] and planned == ['db', 'search'], report
    assert error is None and card is not None
    assert {'preview': [s['step_id'] for s in preview['run']],
            'approval': [s['id'] for s in card['runner']['steps']]} == {
            'preview': ['db', 'search'], 'approval': ['db', 'search']}
    assert [s['step_id'] for s in preview['steps']] == planned
    assert preview['skipped'] == []
    assert preview['dependencies'] == [('db', 'search')]
    assert card['runner']['execution_plan'] == report['execution_plan']
    assert report['execution_plan']['implicit_dependencies'] == [{
        'from': 'db', 'to': 'search', 'wiring': 'database_injection',
        'reason': 'the target+decoy FASTA db produces is injected at run time',
    }]
