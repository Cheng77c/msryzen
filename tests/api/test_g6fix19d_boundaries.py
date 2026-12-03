import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.api.test_demo_examples import ORDINARY, examples
from topdown_agent.api.thread_gate import ThreadWriteGate


@pytest.fixture
def boundary_client(examples):
    app = FastAPI()

    @app.api_route('/{path:path}', methods=['POST', 'DELETE'])
    async def accept_write(path: str):
        return {'reached': path}

    app.add_middleware(ThreadWriteGate)
    with TestClient(app) as client:
        yield client


def seed_nodes(examples, nodes, runs=()):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact, NodeRun

    client, _, _, _ = examples
    store = get_job_store()

    async def seed():
        await store.ensure_lineage_root('ordinary-root', '/synthetic/input.mzML', thread_id=ORDINARY)
        for node_id, parent, output in nodes:
            await store.insert_node(NodeFact(
                node_id=node_id, root_id='ordinary-root', parent_node_id=parent,
                job_group_id=None, tool='synthetic', params={}, status='DRAFT',
                output_dir=str(output) if output else None,
            ))
        for node_id, output in runs:
            await store.insert_node_run(NodeRun(
                run_id=f'{node_id}-run', node_id=node_id, version=1, params={},
                status='COMPLETED', output_dir=str(output),
            ))

    client.portal.call(seed)
    return store


def delete_request(client, route, node_id='selected', *, cascade=False, others=()):
    if route == 'single':
        return client.delete(f'/nodes/{node_id}', params={'thread_id': ORDINARY, 'cascade': str(cascade).lower()})
    return client.post('/nodes/batch/delete', json={
        'thread_id': ORDINARY, 'node_ids': [*others, node_id], 'cascade': cascade,
    })


def run_request(client, route, node_id='selected'):
    body = {'thread_id': ORDINARY}
    if route == 'batch':
        return client.post('/nodes/batch/run', json={**body, 'node_ids': [node_id]})
    suffix = 'run' if route == 'single' else 'run-to-target'
    return client.post(f'/drafts/{node_id}/{suffix}', json=body)


@pytest.mark.parametrize('ending', ['', '/'])
@pytest.mark.parametrize('has_examples', [True, False])
def test_project_writes_leave_sidebar_and_read_roots_unchanged(examples, monkeypatch, ending, has_examples):
    from topdown_agent.api.deps import allowed_read_roots

    client, config, data, _ = examples
    existing = config.parent / 'registered'
    proposed = config.parent / 'proposed'
    existing.mkdir()
    proposed.mkdir()
    monkeypatch.delenv('STUDIO_DEMO_PRESETS')
    assert client.post('/projects', json={'path': str(existing)}).status_code == 201
    if not has_examples:
        data['presets'] = [item for item in data['presets'] if item.get('kind') != 'example']
        config.write_text(json.dumps(data), encoding='utf-8')
    def listed():
        # The demo-mode listing is scoped to the owner's threads (X-SIDE4): read the table with the mode off.
        monkeypatch.delenv('STUDIO_DEMO_PRESETS')
        try:
            return client.get('/projects')
        finally:
            monkeypatch.setenv('STUDIO_DEMO_PRESETS', str(config))

    monkeypatch.setenv('STUDIO_DEMO_PRESETS', str(config))

    before = listed()
    assert before.status_code == 200 and before.json()[0]['path'] == str(existing.resolve())
    roots = client.portal.call(allowed_read_roots)
    add = client.post(f'/projects{ending}', json={'path': str(proposed)})
    remove = client.delete(f'/projects{ending}', params={'path': str(existing)})
    assert add.status_code == remove.status_code == 403
    assert add.json()['code'] == remove.json()['code'] == 'DEMO_SETTINGS_READ_ONLY'
    after = listed()
    assert after.status_code == 200 and after.json() == before.json()
    assert client.portal.call(allowed_read_roots) == roots


@pytest.mark.parametrize('ending', ['', '/'])
def test_empty_demo_setting_keeps_project_writes_read_only(examples, monkeypatch, ending):
    from topdown_agent.api.deps import allowed_read_roots

    client, config, _, _ = examples
    existing = config.parent / 'registered'
    proposed = config.parent / 'proposed'
    existing.mkdir()
    proposed.mkdir()
    monkeypatch.delenv('STUDIO_DEMO_PRESETS')
    assert client.post('/projects', json={'path': str(existing)}).status_code == 201
    before = client.get('/projects')
    assert before.status_code == 200 and before.json()[0]['path'] == str(existing.resolve())
    roots = client.portal.call(allowed_read_roots)
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', '')
    add = client.post(f'/projects{ending}', json={'path': str(proposed)})
    remove = client.delete(f'/projects{ending}', params={'path': str(existing)})
    assert add.status_code == remove.status_code == 403
    assert add.json()['code'] == remove.json()['code'] == 'DEMO_SETTINGS_READ_ONLY'
    after = client.get('/projects')
    assert after.status_code == 200 and after.json() == before.json()
    assert client.portal.call(allowed_read_roots) == roots
    assert client.put('/permissions-settings', json={}).status_code == 403


@pytest.mark.parametrize('route', ['single', 'batch'])
@pytest.mark.parametrize('relation', ['same', 'inside', 'parent', 'link'])
def test_delete_checks_resolved_output_overlap(examples, boundary_client, route, relation):
    _, config, _, _ = examples
    root = config.parent / 'example-workspace'
    link = config.parent / 'example-link'
    link.symlink_to(root, target_is_directory=True)
    output = {'same': root, 'inside': root / 'result', 'parent': root.parent, 'link': link / 'result'}[relation]
    seed_nodes(examples, [('selected', None, output)])
    response = delete_request(boundary_client, route)
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'


@pytest.mark.parametrize('route', ['single', 'batch'])
@pytest.mark.parametrize('source', ['child', 'descendant', 'run', 'descendant_run'])
def test_delete_checks_descendants_and_run_outputs(examples, boundary_client, route, source):
    _, config, _, _ = examples
    regular = config.parent / 'ordinary-workspace' / 'result'
    example = config.parent / 'example-workspace' / 'result'
    nodes = [('selected', None, regular),
             ('child', 'selected', example if source == 'child' else regular),
             ('descendant', 'child', example if source == 'descendant' else regular)]
    runs = [('selected' if source == 'run' else 'descendant', example)] if source.endswith('run') else []
    seed_nodes(examples, nodes, runs)
    response = delete_request(boundary_client, route, cascade=True)
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'
    if source != 'run':
        assert delete_request(boundary_client, route, cascade=False).status_code == 200


def test_batch_delete_checks_all_nodes_before_deleting(examples):
    client, config, _, _ = examples
    regular = config.parent / 'ordinary-workspace' / 'result'
    example = config.parent / 'example-workspace' / 'result'
    for path in (regular, example):
        path.mkdir()
        (path / 'result.txt').write_text('kept', encoding='utf-8')
    store = seed_nodes(examples, [('first', None, regular), ('selected', None, example)])
    response = delete_request(client, 'batch', others=('first',))
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'
    assert (regular / 'result.txt').exists() and (example / 'result.txt').exists()
    assert client.portal.call(store.get_node, 'first') and client.portal.call(store.get_node, 'selected')
    assert delete_request(client, 'single', node_id='first').status_code == 200
    assert not regular.exists() and (example / 'result.txt').exists()


@pytest.mark.parametrize('route', ['single', 'target', 'batch'])
def test_run_checks_existing_target_output(examples, boundary_client, route):
    from tests.api.test_drafts import _seed_parent_completed

    client, config, _, _ = examples
    example = config.parent / 'example-workspace' / 'result'
    seed_nodes(examples, [('selected', None, example)])
    response = run_request(boundary_client, route)
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'
    _seed_parent_completed(client, 'regular-parent')
    draft = client.post('/drafts', json={
        'parent_node_id': 'regular-parent', 'tool': 'topfd', 'params': {'max_charge': 30},
        'output_dir': str(config.parent / 'ordinary-workspace' / 'output'), 'thread_id': ORDINARY,
        'input_specs': [{'path': '/out/regular-parent/f.mzML', 'input_type': 'primary', 'name': 'spectrum'}],
    })
    assert draft.status_code == 201, draft.text
    ordinary = run_request(client, route, draft.json()['node_id'])
    assert ordinary.status_code == 202, ordinary.text


@pytest.mark.parametrize('operation', ['delete', 'run'])
def test_batch_checks_numeric_node_identifiers(examples, boundary_client, operation):
    _, config, _, _ = examples
    seed_nodes(examples, [('19', None, config.parent / 'example-workspace' / 'result')])
    response = boundary_client.post(f'/nodes/batch/{operation}', json={'node_ids': [19], 'thread_id': ORDINARY})
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'


@pytest.mark.parametrize('route', ['target', 'batch'])
def test_run_checks_draft_chain_output(examples, boundary_client, route):
    _, config, _, _ = examples
    regular = config.parent / 'ordinary-workspace' / 'result'
    example = config.parent / 'example-workspace' / 'result'
    seed_nodes(examples, [('parent', None, example), ('selected', 'parent', regular)])
    response = run_request(boundary_client, route)
    assert response.status_code == 403 and response.json()['code'] == 'EXAMPLE_READ_ONLY'


@pytest.mark.parametrize('route,lookup', [
    ('delete', 'list_children'), ('batch_delete', 'list_children'),
    ('delete', 'list_node_runs'), ('batch_delete', 'list_node_runs'),
    ('delete', 'list_workspaces'), ('single', 'list_workspaces'),
    ('target', 'list_ancestors'), ('batch', 'list_ancestors'),
])
def test_existing_output_lookup_error_stops_request(examples, boundary_client, monkeypatch, route, lookup):
    from topdown_agent.api.deps import get_thread_store

    _, config, _, _ = examples
    store = seed_nodes(examples, [('selected', None, config.parent / 'ordinary-workspace' / 'result')])

    async def unavailable(*args, **kwargs):
        raise RuntimeError('synthetic lookup error')

    monkeypatch.setattr(get_thread_store() if lookup == 'list_workspaces' else store, lookup, unavailable)
    if route in ('delete', 'batch_delete'):
        response = delete_request(boundary_client, 'single' if route == 'delete' else 'batch', cascade=True)
    else:
        response = run_request(boundary_client, route)
    assert response.status_code == 503 and response.json()['code'] == 'EXAMPLE_LOOKUP_UNAVAILABLE'
