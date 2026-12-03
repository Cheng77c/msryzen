"""DESIGN §1.4 A/B/C: exercise the route, including historical/legacy inputs."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from topdown_agent.api import trees
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service import registry


@pytest.fixture
def status(monkeypatch):
    store = SimpleNamespace(**{name: AsyncMock(return_value=value) for name, value in {
        'get_graph_doc': {'tabs': []}, 'list_nodes_by_job_group': [],
        'list_latest_nodes_by_tab': [], 'get_tab_run_by_group': None,
        'get_run': None, 'list_tab_runs': [], 'latest_run_for_tab': None,
        'get_decisions': [], 'get_run_plan': {}, 'get_root_thread': 't',
        # what the earlier route (test_dag_tab_status_fix3's legacy_route) still calls
        'get_dag_tab_run_by_group': None, 'list_dag_tab_runs': [],
    }.items()})
    monkeypatch.setattr(trees, 'get_job_store', lambda: store)
    monkeypatch.setattr(trees, '_workspace_for', AsyncMock(return_value='matrix'))
    monkeypatch.setattr(registry, 'view', lambda _: registry.RegistryView({}, {}))
    monkeypatch.setattr(trees, 'get_job_manager', lambda: SimpleNamespace(_service=None))

    def nodes(*states):
        result = [NodeFact(node_id=f'n{i}', root_id='r', parent_node_id=None, job_group_id='g',
                          tool='demo', status=s, submitted_at='2026-01-01',
                          metadata={'workflow_step_id': f's{i}', 'tab_id': 'tab'}) for i, s in enumerate(states)]
        store.list_latest_nodes_by_tab.return_value = result
        store.list_nodes_by_job_group.return_value = result
        return result

    def run(state):
        row = {'run_id': 'r', 'job_group_id': 'g', 'state': state, 'rev': 7, 'thread_id': 't', 'tab_id': 'tab', 'panel': 'bottom-up'}
        store.latest_run_for_tab.return_value = row
        store.get_run.return_value = row
        return row

    async def read(**kwargs):
        response = await trees.dag_tab_status('t', 'tab', **kwargs)
        assert response.status_code == 200
        assert 'etag' not in response.headers
        return json.loads(response.body)

    return store, nodes, run, read


@pytest.mark.asyncio
@pytest.mark.parametrize('case,raw,node_states,expected', [
    ('A2', None, [], 'idle'), ('A3-active', None, ['PENDING'], 'running'),
    ('A3-failed', None, ['FAILED'], 'failed'), ('A3-done', None, ['COMPLETED'], 'completed'),
    ('A4', 'QUEUED', [], 'queued'), ('A5', 'RUNNING', ['RUNNING'], 'running'),
    ('A6-gap', 'RUNNING', [], 'running'), ('A11-interrupted', 'INTERRUPTED', ['COMPLETED'], 'interrupted'),
    ('A7', 'CANCEL_REQUESTED', [], 'cancelling'), ('A8', 'NEEDS_DECISION', ['FAILED'], 'needs_decision'),
    ('A9', 'COMPLETED', ['FAILED'], 'completed'), ('A10', 'FAILED', ['FAILED'], 'failed'),
    ('A11', 'CANCELLED', [], 'cancelled'), ('A12', 'FUTURE', [], 'unknown'),
])
async def test_table_a(status, case, raw, node_states, expected):
    store, nodes, run, read = status
    nodes(*node_states)
    if raw:
        run(raw)
    body = await read()
    assert body['tab_state'] == expected
    assert body['rev'] == body['registry_rev']
    assert len(body['state_rev']) == 16
    if raw:
        assert body['run']['state'] == raw  # legacy raw word is never normalised
        assert body['run']['rev'] == 7
        assert body['run']['source'] == 'run_table'
    elif node_states:
        assert body['source'] == 'nodes'  # legacy run=null must stay null
        assert body['run'] is None
    if case == 'A9':
        assert body['inconsistent'] is True
    if case == 'A11-interrupted':
        assert body['run_summary']['status'] == 'interrupted'
    if case == 'A12':
        assert body['raw'] == 'FUTURE'
    if case == 'A8':
        assert body['run']['decision'] == {'pass': 1, 'failed_count': 0}


@pytest.mark.asyncio
async def test_a1_closed(status):
    store, nodes, run, read = status
    store.get_graph_doc.return_value = {'tabs': [{'tab_id': 'tab', 'panel': 'bottom-up', 'closed_at': 'now'}]}
    nodes('RUNNING')
    run('RUNNING')
    body = await read()
    assert body['tab_state'] == 'closed' and body['tab_closed'] is True
    assert body['steps'] == {} and body['run'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('raw,states,expected', [(None, [], 'idle'), (None, ['COMPLETED'], 'completed'), ('QUEUED', [], 'queued')])
async def test_a13_history(status, raw, states, expected):
    store, nodes, run, read = status
    nodes(*states)
    if raw:
        run(raw)
    body = await read(job_group_id='g')
    assert body['tab_state'] == expected
    store.list_latest_nodes_by_tab.assert_not_awaited()
    store.latest_run_for_tab.assert_not_awaited()


@pytest.mark.asyncio
async def test_a15_errors_match_authoritative_run(status):
    store, _, run, read = status
    run('RUNNING')
    store.get_tab_run_by_group.return_value = {'thread_id': 't', 'tab_id': 'tab', 'panel': 'bottom-up', 'step_errors': {'right': {'status': 'SKIPPED'}}}
    body = await read()
    assert body['steps']['right']['state'] == 'skipped'
    assert 'wrong' not in body['steps']
    store.get_tab_run_by_group.assert_awaited_once_with(
        'g', thread_id='t', tab_id='tab', panel='bottom-up')


@pytest.mark.asyncio
@pytest.mark.parametrize('case,raw,expected', [('B4', 'DRAFT', 'not_run'), ('B5', 'PENDING', 'queued'),
    ('B6', 'RUNNING', 'running'), ('B7', 'CANCEL_REQUESTED', 'cancelling'),
    ('B8', 'COMPLETED', 'completed'), ('B9', 'FAILED', 'failed'), ('B10', 'CANCELLED', 'cancelled'),
    ('B11-detached-unknown', 'DETACHED', 'unknown'), ('B12', 'DATASET', None), ('B13', 'ALIEN', 'unknown')])
async def test_table_b_nodes(status, case, raw, expected):
    _, nodes, _, read = status
    n = nodes(raw)[0]
    n.metadata.update({'queued': True, 'stale_reasons': [{'code': 'changed'}], 'reused_from': 'old'})
    body = await read()
    if expected is None:
        assert body['steps'] == {} and body['tab_state'] == 'idle'
    else:
        step = body['steps']['s0']
        assert step['state'] == expected
        assert step['status'] == raw
        assert step['reused'] is True
        if case == 'B8':
            assert step['stale'] is True
        if case in ('B11-detached-unknown', 'B13'):
            assert step['raw'] == raw


@pytest.mark.asyncio
@pytest.mark.parametrize('case,raw,expected', [('B1', None, 'not_run'), ('B2', 'SUBMIT_FAILED', 'failed'),
    ('B3', 'SKIPPED', 'skipped'), ('B13b', 'FUTURE', 'unknown')])
async def test_table_b_unplaced(status, case, raw, expected):
    store, _, run, read = status
    store.get_graph_doc.return_value = {'tabs': [{'tab_id': 'tab', 'panel': 'bottom-up', 'steps': [{'step_id': 's'}]}]}
    if raw:
        run('FAILED')
        store.get_tab_run_by_group.return_value = {'thread_id': 't', 'tab_id': 'tab', 'panel': 'bottom-up', 'step_errors': {'s': {'status': raw, 'error': 'why'}}}
    body = await read()
    if case == 'B1':
        assert body['steps'] == {}
        assert body['draft_steps']['s']['state'] == expected
        assert body['tab_state'] == 'idle'
    else:
        assert body['steps']['s']['state'] == expected
    if raw:
        assert body['steps']['s']['status'] == raw
        assert body['steps']['s']['reason'] == 'why'


@pytest.mark.asyncio
async def test_b14_new_refusal_beats_old_node(status):
    store, nodes, run, read = status
    nodes('COMPLETED')
    run('FAILED')
    store.get_tab_run_by_group.return_value = {'thread_id': 't', 'tab_id': 'tab', 'panel': 'bottom-up', 'submitted_at': '2026-02-01',
        'step_errors': {'s0': {'status': 'SUBMIT_FAILED', 'error': 'new'}}}
    body = await read()
    assert body['steps']['s0']['state'] == 'failed'
    assert body['steps']['s0']['node_id'] is None


@pytest.mark.asyncio
@pytest.mark.parametrize('case,states,expected', [('C1-running', ['RUNNING', 'FAILED'], 'running'),
    ('C1-queued', ['PENDING', 'COMPLETED'], 'running'), ('C2', ['COMPLETED', 'COMPLETED'], 'completed'),
    ('C3', ['COMPLETED', 'FAILED'], 'failed'), ('C4', ['COMPLETED'], 'partial')])
async def test_table_c(status, case, states, expected):
    store, nodes, run, read = status
    for i, n in enumerate(nodes(*states)):
        n.metadata['workflow_step_id'] = f's[{chr(65+i)}]'
    if case == 'C4':
        run('RUNNING')
        store.get_run_plan.return_value = {'steps': [{'step_id': 's', 'map_over': 'samples'}], 'samples': {'enabled': ['A', 'B', 'C']}}
    body = await read()
    # Keep legacy keys: group normalisation is added to each shard entry, never a fake node.
    assert sorted(body['steps']) == [f's[{chr(65+i)}]' for i in range(len(states))]
    for step in body['steps'].values():
        assert step['state'] == expected
        counts = step['shards']
        assert counts == {'total': 3 if case == 'C4' else len(states), 'total_known': case == 'C4',
            'completed': states.count('COMPLETED'), 'failed': states.count('FAILED'),
            'running': states.count('RUNNING'), 'queued': states.count('PENDING'), 'cancelled': 0}


@pytest.mark.asyncio
async def test_excluded_shards_do_not_fail_or_count(status):
    store, nodes, run, read = status
    for n, key in zip(nodes('COMPLETED', 'FAILED'), ['A', 'B']):
        n.metadata['workflow_step_id'] = f's[{key}]'
    run('COMPLETED')
    store.get_decisions.return_value = [{'kind': 'decided', 'payload': {'exclude': ['B']}}]
    body = await read()
    assert body['tab_state'] == 'completed' and not body.get('inconsistent')
    assert body['steps']['s[A]']['shards']['total'] == 1
    assert body['steps']['s[A]']['shards']['failed'] == 0
    assert body['steps']['s[B]']['status'] == 'FAILED'


@pytest.mark.asyncio
async def test_state_rev_normalised_content_only(status):
    store, nodes, run, read = status
    n = nodes('COMPLETED')[0]
    row = run('COMPLETED')
    before = await read()
    n.output_files = ['new.tsv']
    n.node_id = 'replacement'
    n.metadata['stale_reasons'] = [{'code': 'changed'}]
    after = await read()
    assert before['state_rev'] == after['state_rev']
    assert after['steps']['s0']['output_files'] == ['new.tsv']
    row['rev'] += 1
    assert (await read())['state_rev'] != before['state_rev']
    n.status = 'FAILED'
    assert (await read())['state_rev'] != after['state_rev']


@pytest.mark.asyncio
async def test_database_error_is_not_idle(status):
    store, _, _, read = status
    store.latest_run_for_tab.side_effect = RuntimeError('database broken')
    with pytest.raises(RuntimeError, match='database broken'):
        await read()


@pytest.mark.asyncio
async def test_b13b_draft_error_is_not_a_not_run_placeholder(status):
    store, _, run, read = status
    run('FAILED')
    store.get_tab_run_by_group.return_value = {'thread_id': 't', 'tab_id': 'tab', 'panel': 'bottom-up', 'step_errors': {'s': {'status': 'DRAFT'}}}
    body = await read()
    assert body['steps']['s']['state'] == 'unknown'
    assert body['steps']['s']['raw'] == 'DRAFT'


@pytest.mark.asyncio
async def test_exclusion_uses_sample_identity_not_only_shard_label(status):
    store, nodes, run, read = status
    for n, label, sample in zip(nodes('COMPLETED', 'FAILED'), ['file1', 'file2'], ['A', 'B']):
        n.metadata.update({'workflow_step_id': f's[{label}]', 'sample_key': sample})
    run('COMPLETED')
    store.get_decisions.return_value = [{'kind': 'decided', 'payload': {'exclude': ['B']}}]
    body = await read()
    assert not body.get('inconsistent')
    assert body['steps']['s[file1]']['shards']['failed'] == 0
    assert body['steps']['s[file1]']['shards']['total'] == 1
