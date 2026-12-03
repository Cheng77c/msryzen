import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.websockets import WebSocketDisconnect

from tests.api.conftest import api_client
from tests.api.test_demo_examples import EXAMPLE, ORDINARY, examples
from topdown_agent.api.thread_gate import ThreadWriteGate


@pytest.fixture(autouse=True)
def _langgraph_server_env(monkeypatch):
    """``langgraph_api.config`` reads these at import time and has no defaults; ``langgraph dev``
    patches them in before it loads anything. Without them the tests below that import the
    server's routes fail with ``Config 'REDIS_URI' is missing``."""
    monkeypatch.setenv("REDIS_URI", "redis://127.0.0.1:6379")
    monkeypatch.setenv("DATABASE_URI", "sqlite:///:memory:")
    monkeypatch.setenv("LANGGRAPH_RUNTIME_EDITION", "inmem")


def test_manifest_import_cannot_mutate_example_via_ordinary_project(examples):
    client, config, _, manifests = examples
    example_manifest = manifests[0]
    response = client.post('/sample-manifests/import', json={
        'project': str(config.parent / 'ordinary-workspace'),
        'text': 'file\tsample_key\nother.mzML\tOther\n',
        'format': 'samples.tsv',
        'commit': True,
        'manifest_id': example_manifest,
        'base_version': 1,
        'thread_id': ORDINARY,
    })
    after = client.get(f'/sample-manifests/{example_manifest}/versions/2')
    print('import status:', response.status_code, 'response:', response.text)
    print('example version 2 status:', after.status_code, 'body:', after.text)
    assert response.status_code == 403


def test_internal_store_cannot_modify_example_run(examples):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    client, _, _, _ = examples
    endpoint = '/internal/autosearch-store'
    async def seed():
        await ExperimentalistStore(get_job_store()).insert_run(
            'review-existing-run', '{}', state='COMPLETED', thread_id=EXAMPLE)
    client.portal.call(seed)
    created = client.post(endpoint, json={
        'op': 'insert_run', 'args': ['review-run', '{}'],
        'kwargs': {'state': 'COMPLETED', 'thread_id': EXAMPLE},
    })
    changed = client.post(endpoint, json={
        'op': 'update_run_state', 'args': ['review-existing-run', 'ABORTED'],
        'kwargs': {'expected_state': 'COMPLETED'},
    })
    run = client.get('/autosearch/review-existing-run')
    print('insert status:', created.status_code, 'update status:', changed.status_code,
          'run status:', run.status_code, 'state:', run.json().get('state'))
    assert created.status_code == 403 and changed.status_code == 403
    assert run.status_code == 200 and run.json()['state'] == 'COMPLETED'
    ordinary = client.post(endpoint, json={
        'op': 'insert_run', 'args': ['ordinary-run', '{}'], 'kwargs': {'thread_id': ORDINARY},
    })
    update_ordinary = client.post(endpoint, json={
        'op': 'update_run_state', 'args': ['ordinary-run', 'ABORTED'],
        'kwargs': {'expected_state': 'CREATED'},
    })
    assert ordinary.status_code == 200 and update_ordinary.status_code == 200
    assert client.get('/autosearch/ordinary-run').json()['state'] == 'ABORTED'


def test_langgraph_batch_prune_cannot_delete_example(examples, monkeypatch):
    from langgraph_api.api import threads as lg_threads

    existing = {EXAMPLE, ORDINARY}
    async def prune(*, thread_ids, strategy):
        count = 0
        for thread_id in thread_ids:
            if thread_id in existing:
                existing.remove(thread_id)
                count += 1
        return count

    monkeypatch.setattr(lg_threads.Threads, 'prune', staticmethod(prune))
    route = next(route for route in lg_threads.threads_routes if route.path == '/threads/prune')
    app = Starlette(routes=[route])
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post('/threads/prune', json={
        'thread_ids': [EXAMPLE], 'strategy': 'delete',
    })
    print('batch prune status:', response.status_code, 'body:', response.text,
          'example remains:', EXAMPLE in existing)
    assert response.status_code == 400
    assert response.json()['code'] == 'CONFIRMATION_REQUIRED'
    assert EXAMPLE in existing


def test_langgraph_websocket_cannot_dispatch_example_commands(examples, monkeypatch):
    from langgraph_api.api import event_streaming

    events = []
    class Manager:
        def start_thread_stream(self):
            pass
        async def wait_for_thread_stream_end(self):
            await asyncio.Event().wait()
        async def handle_command(self, command):
            events.append(command['method'])
            return {'id': command['id'], 'type': 'accepted'}
        async def close(self):
            pass

    monkeypatch.setattr(event_streaming, '_make_manager', lambda *a, **kw: Manager())
    route = next(route for route in event_streaming.event_streaming_routes
                 if route.path == '/threads/{thread_id}/stream/events'
                 and not hasattr(route, 'methods'))
    app = Starlette(routes=[route])
    app.add_middleware(ThreadWriteGate)
    with pytest.raises(WebSocketDisconnect):
        with TestClient(app).websocket_connect(f'/threads/{EXAMPLE}/stream/events') as socket:
            socket.send_json({'id': 1, 'method': 'run.start', 'params': {}})
            socket.receive_json()
    assert not events
    with TestClient(app).websocket_connect(f'/threads/{ORDINARY}/stream/events') as socket:
        socket.send_json({'id': 2, 'method': 'run.start', 'params': {}})
        assert socket.receive_json() == {'id': 2, 'type': 'accepted'}
    assert events == ['run.start']


def test_draft_create_checks_parent_ownership(examples):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact, _utcnow
    from topdown_agent.service.models import ToolResult

    client, config, _, _ = examples
    store = get_job_store()
    async def seed():
        await store.ensure_lineage_root('example-parent', '/synthetic/input.raw', thread_id=EXAMPLE)
        await store.insert_node(NodeFact(node_id='example-parent', root_id='example-parent',
            parent_node_id=None, job_group_id=None, tool='msconvert', params={}, status='PENDING'))
        await store.update_node_running('example-parent', 'example-run')
        await store.finalize_node('example-parent', ToolResult(tool='msconvert', run_id='example-run',
            status='completed', output_dir='/synthetic/out', output_files=('/synthetic/out/sample.mzML',),
            params_used={}, exit_code=0, started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1))
    client.portal.call(seed)
    response = client.post('/drafts', json={
        'parent_node_id': 'example-parent', 'tool': 'topfd', 'params': {},
        'input_specs': [{'path': '/synthetic/out/sample.mzML', 'input_type': 'primary', 'name': 'spectrum'}],
        'thread_id': ORDINARY, 'output_dir': str(config.parent / 'ordinary-workspace' / 'output'),
    })
    node_id = response.json().get('node_id')
    child = client.portal.call(store.get_node, node_id) if node_id else None
    print('draft status:', response.status_code, 'body:', response.text,
          'child root:', getattr(child, 'root_id', None))
    assert response.status_code == 403


def test_template_instantiation_checks_parent_ownership(examples):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact

    client, _, _, _ = examples
    store = get_job_store()
    async def seed():
        await store.ensure_lineage_root('example-dataset', '/synthetic/input.mzML', thread_id=EXAMPLE)
        await store.insert_node(NodeFact(node_id='example-dataset', root_id='example-dataset',
            parent_node_id=None, job_group_id=None, tool=None, params={}, status='DATASET'))
        await store.ensure_lineage_root('ordinary-dataset', '/synthetic/ordinary.mzML', thread_id=ORDINARY)
        await store.insert_node(NodeFact(node_id='ordinary-dataset', root_id='ordinary-dataset',
            parent_node_id=None, job_group_id=None, tool=None, params={}, status='DATASET'))
    client.portal.call(seed)
    response = client.post('/api/templates/topdown-topfd/instantiate', json={
        'parent_node_id': 'example-dataset', 'thread_id': ORDINARY,
    })
    nodes = response.json().get('nodes', [])
    child = client.portal.call(store.get_node, nodes[0]['node_id']) if nodes else None
    print('template status:', response.status_code, 'node count:', len(nodes),
          'child root:', getattr(child, 'root_id', None), 'body:', response.text)
    assert response.status_code == 403
    ordinary = client.post('/api/templates/topdown-topfd/instantiate', json={
        'parent_node_id': 'ordinary-dataset', 'thread_id': ORDINARY,
    })
    assert ordinary.status_code == 200 and ordinary.json()['nodes']


def test_ordinary_artifact_revert_cannot_rewrite_example_workspace(examples):
    import hashlib
    from topdown_agent.api.deps import get_artifact_store

    client, config, _, _ = examples
    workspace = config.parent / 'example-workspace'
    set_workspace = client.put(f'/threads/{ORDINARY}/workspace', json={'path': str(workspace)})
    source = workspace / 'review-output.txt'
    # The snapshots sit in the conversation's own workspace (where they are stored relative
    # to); the bound source is the example workspace's file a revert must not rewrite.
    first = config.parent / 'ordinary-workspace' / 'review-v1.txt'
    second = config.parent / 'ordinary-workspace' / 'review-v2.txt'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    source.write_bytes(b'second\n')
    store = get_artifact_store()
    async def seed():
        record = await store.register(thread_id=ORDINARY, title='review-output.txt', kind='text',
            mime='text/plain', path=first, sha256=hashlib.sha256(first.read_bytes()).hexdigest(),
            bytes=first.stat().st_size, artifact_id='review-artifact', source_path=source,
            source_state='bound')
        await store.add_version(record.artifact_id, path=second,
            sha256=hashlib.sha256(second.read_bytes()).hexdigest(), bytes=second.stat().st_size)
    client.portal.call(seed)
    response = client.delete('/artifacts/review-artifact/versions',
        params={'after_version': 1, 'thread_id': ORDINARY})
    print('ordinary workspace status:', set_workspace.status_code,
          'revert status:', response.status_code, 'body:', response.text,
          'example file:', source.read_text())
    assert set_workspace.status_code == 403 and response.status_code == 403
    assert source.read_bytes() == b'second\n'
    assert len(client.portal.call(store.list_versions, 'review-artifact')) == 2


def test_langgraph_global_cancel_does_not_cancel_example(examples, monkeypatch):
    from contextlib import asynccontextmanager
    from langgraph_api.api import runs as lg_runs

    states = {EXAMPLE: 'running', ORDINARY: 'running'}
    @asynccontextmanager
    async def connect():
        yield object()
    async def cancel(conn, run_ids, *, action, thread_id, status):
        if status in ('running', 'all'):
            for key in states:
                states[key] = 'cancelled'
    monkeypatch.setattr(lg_runs, 'connect', connect)
    monkeypatch.setattr(lg_runs.Runs, 'cancel', staticmethod(cancel))
    route = next(route for route in lg_runs.runs_routes if route.path == '/runs/cancel')
    app = Starlette(routes=[route])
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post('/runs/cancel', json={'status': 'running'})
    print('global cancel status:', response.status_code, 'example state:', states[EXAMPLE])
    assert response.status_code == 403 and states[EXAMPLE] == 'running'


def test_langgraph_uuid_case_does_not_change_example_identity(examples, monkeypatch):
    import json
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from uuid import UUID
    from langgraph_api.api import threads as lg_threads
    from langgraph_runtime_inmem import ops

    _, config, data, _ = examples
    example_id = 'abcdefab-cdef-4abc-8def-abcdefabcdef'
    data['presets'][1]['thread_id'] = example_id
    config.write_text(json.dumps(data), encoding='utf-8')
    store = {'threads': [{'thread_id': UUID(example_id), 'metadata': {}}],
             'runs': [{'thread_id': UUID(example_id)}], 'crons': []}
    @asynccontextmanager
    async def connect():
        yield SimpleNamespace(store=store)
    async def delete_checkpoints(*args):
        pass
    monkeypatch.setattr(lg_threads, 'connect', connect)
    monkeypatch.setattr(ops, '_delete_checkpoints_for_thread', delete_checkpoints)
    route = next(route for route in lg_threads.threads_routes
                 if route.path == '/threads/{thread_id}' and 'DELETE' in route.methods)
    app = Starlette(routes=[route])
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).delete(f'/threads/{example_id.upper()}')
    print('uppercase delete status:', response.status_code,
          'threads remaining:', len(store['threads']), 'runs remaining:', len(store['runs']))
    assert response.status_code == 403


def test_global_permission_setting_is_not_changed_anonymously(examples):
    client, _, _, _ = examples
    initial = client.put('/permissions-settings', json={'outside_read': 'ask_per_dir'})
    response = client.put('/permissions-settings', json={'outside_read': 'allow'})
    after = client.get('/permissions-settings')
    print('initial status:', initial.status_code, 'change status:', response.status_code,
          'current setting:', after.json().get('outside_read'))
    assert response.status_code == 403


def test_example_node_lookup_error_does_not_allow_write(examples, monkeypatch):
    import sqlite3
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.models import NodeFact

    client, _, _, _ = examples
    store = get_job_store()
    async def seed():
        await store.ensure_lineage_root('example-node', '/synthetic/input.mzML', thread_id=EXAMPLE)
        await store.insert_node(NodeFact(node_id='example-node', root_id='example-node',
            parent_node_id=None, job_group_id=None, tool=None, params={}, status='DATASET'))
    client.portal.call(seed)
    original_get_node = store.get_node
    first = True
    async def intermittent(node_id):
        nonlocal first
        if first:
            first = False
            raise sqlite3.OperationalError('synthetic transient read failure')
        return await original_get_node(node_id)
    monkeypatch.setattr(store, 'get_node', intermittent)
    response = client.patch('/nodes/example-node/tags', json={'thread_id': ORDINARY, 'tags': ['changed']})
    node = client.portal.call(original_get_node, 'example-node')
    print('status:', response.status_code, 'body:', response.text, 'tags:', node.user_tags)
    assert response.status_code == 503


@pytest.mark.parametrize('position', ['path', 'body', 'query'])
def test_uuid_forms_are_consistent_across_request_positions(examples, position):
    import json
    from fastapi import FastAPI

    _, config, data, _ = examples
    example_id = 'abcdefab-cdef-4abc-8def-abcdefabcdef'
    data['presets'][1]['thread_id'] = example_id.upper()
    config.write_text(json.dumps(data), encoding='utf-8')
    app = FastAPI()

    @app.post('/{path:path}')
    async def write(path: str):
        return {'written': True}

    app.add_middleware(ThreadWriteGate)
    variant = '{' + example_id + '}'
    target = f'/threads/{variant}/state' if position == 'path' else '/other'
    client = TestClient(app)
    response = client.post(target,
        params={'thread_id': variant} if position == 'query' else {},
        json={'threadId': variant} if position == 'body' else {})
    assert response.status_code == 403
    assert client.post('/other', json={'threadId': 'example-minimal'}).status_code == 403
    assert client.post('/other', json={'threadId': 'Example-minimal'}).status_code == 200


@pytest.mark.parametrize('path', ['/threads/prune', '/other-batch'])
def test_any_batch_with_example_is_rejected(examples, path):
    from fastapi import FastAPI
    app = FastAPI()
    writes = []

    @app.post('/{path:path}')
    async def write(path: str):
        writes.append(path)
        return {'ok': True}

    app.add_middleware(ThreadWriteGate)
    client = TestClient(app)
    is_native_prune = path == '/threads/prune'
    mixed_response = client.post(path, json={'thread_ids': [ORDINARY, EXAMPLE]})
    assert mixed_response.status_code == (400 if is_native_prune else 403)
    assert not writes
    ordinary_response = client.post(path, json={'thread_ids': [ORDINARY]})
    assert ordinary_response.status_code == (400 if is_native_prune else 200)
    if is_native_prune:
        assert mixed_response.json()['code'] == 'CONFIRMATION_REQUIRED'
        assert ordinary_response.json()['code'] == 'CONFIRMATION_REQUIRED'


@pytest.mark.parametrize('location', ['same', 'child', 'parent', 'symlink'])
def test_ordinary_workspace_cannot_overlap_example(examples, location):
    client, config, _, _ = examples
    root = config.parent / 'example-workspace'
    child = root / 'child'
    child.mkdir()
    link = config.parent / 'workspace-link'
    link.symlink_to(root, target_is_directory=True)
    candidate = {'same': root, 'child': child, 'parent': root.parent, 'symlink': link}[location]
    response = client.put(f'/threads/{ORDINARY}/workspace', json={'path': str(candidate)})
    assert response.status_code == 403


@pytest.mark.parametrize('payload', [
    {'op': 'mark_started', 'args': ['example-run'], 'kwargs': {}},
    {'op': 'update_run_state', 'args': [],
     'kwargs': {'run_id': 'example-run', 'state': 'ABORTED', 'expected_state': 'CREATED'}},
    {'op': 'insert_stage_output', 'args': [], 'kwargs': {'run_id': 'example-run',
     'cycle_id': 1, 'stage_order': 1, 'stage_name': 'stage', 'summary': None, 'metadata': None}},
])
def test_internal_store_uses_actual_run_ownership(examples, payload):
    from topdown_agent.api.deps import get_job_store
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
    client, _, _, _ = examples

    async def seed():
        store = ExperimentalistStore(get_job_store())
        await store.insert_run('example-run', '{}', thread_id=EXAMPLE)
        await store.insert_cycle('example-run', 1)
    client.portal.call(seed)
    response = client.post('/internal/autosearch-store', json=payload)
    assert response.status_code == 403


@pytest.mark.parametrize('method,path', [
    ('PUT', '/permissions-settings'),
    ('PUT', '/api/model-config/roles/main'), ('PUT', '/api/model-config/roles/aux'),
    ('DELETE', '/api/model-config/roles/vision'), ('POST', '/api/model-config/check'),
    ('POST', '/api/model-config/remote-models'),
    ('POST', '/api/tool-trust/programs/confirm'), ('POST', '/api/tool-trust/programs/revoke'),
    ('PUT', '/api/extensions/hooks/example/enabled'), ('PUT', '/api/extensions/mcp-servers/example/enabled'),
    ('POST', '/api/tools/packs'), ('DELETE', '/api/tools/packs/example'),
    ('POST', '/api/tools/redetect'), ('PUT', '/api/tools/example/enabled'),
    ('PUT', '/api/tools/example/path'), ('DELETE', '/api/tools/example/path'),
    ('PUT', '/api/tools/example/license'),
    ('POST', '/api/templates/example'), ('DELETE', '/api/templates/example'),
])
def test_demo_refuses_global_settings_writes(examples, method, path):
    from fastapi import FastAPI
    app = FastAPI()
    calls = []

    @app.api_route('/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE'])
    async def write(path: str):
        calls.append(path)
        return {'ok': True}

    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).request(method, path, json={})
    assert response.status_code == 403 and not calls


def test_demo_global_settings_also_blocked_without_configured_examples(examples):
    import json
    from fastapi import FastAPI
    _, config, data, _ = examples
    data['presets'] = data['presets'][:1]
    config.write_text(json.dumps(data), encoding='utf-8')
    app = FastAPI()

    @app.put('/permissions-settings')
    async def write():
        return {'ok': True}

    app.add_middleware(ThreadWriteGate)
    assert TestClient(app).put('/permissions-settings', json={}).status_code == 403


@pytest.mark.parametrize('path,body', [
    ('/drafts', {'parent_node_ids': ['ordinary-node', 'example-node']}),
    ('/drafts/ordinary-node/parents', {'add': ['example-node']}),
])
def test_parent_lists_use_server_ownership(examples, monkeypatch, path, body):
    from fastapi import FastAPI
    app = FastAPI()

    @app.api_route('/{path:path}', methods=['POST', 'PATCH'])
    async def write(path: str):
        return {'ok': True}

    async def node_thread(path):
        return EXAMPLE if path.endswith('/example-node') else ORDINARY

    monkeypatch.setattr(ThreadWriteGate, '_node_thread', staticmethod(node_thread))
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).request('PATCH' if '/parents' in path else 'POST', path,
                                       json={**body, 'thread_id': ORDINARY})
    assert response.status_code == 403


def test_draft_output_cannot_target_example_workspace(examples):
    from fastapi import FastAPI
    _, config, _, _ = examples
    app = FastAPI()

    @app.post('/drafts')
    async def write():
        return {'ok': True}

    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post('/drafts', json={
        'thread_id': ORDINARY, 'output_dir': str(config.parent / 'example-workspace' / 'output')})
    assert response.status_code == 403


@pytest.mark.parametrize('kind', ['run', 'sweep', 'manifest', 'workspace', 'artifact'])
def test_ownership_lookup_failures_return_503(examples, monkeypatch, kind):
    from fastapi import FastAPI
    from topdown_agent.api import deps
    from topdown_agent.runtime import sample_manifest
    app = FastAPI()

    @app.api_route('/{path:path}', methods=['POST', 'PUT', 'DELETE'])
    async def write(path: str):
        return {'ok': True}

    async def fail(*args, **kwargs):
        raise OSError('temporary lookup failure')

    if kind == 'run':
        monkeypatch.setattr(deps.get_job_store(), 'get_run', fail)
        method, path, body = 'POST', '/dag/runs/group/decision', {}
    elif kind == 'sweep':
        monkeypatch.setattr(deps, 'get_sweep_manager', fail)
        method, path, body = 'POST', '/autosearch/run/pause', {}
    elif kind == 'manifest':
        monkeypatch.setattr(sample_manifest, 'get_version', fail)
        method, path, body = 'POST', f'/sample-manifests/{examples[3][0]}/versions/1/confirm', {}
    elif kind == 'workspace':
        monkeypatch.setattr(deps.get_thread_store(), 'list_workspaces', fail)
        method, path, body = 'PUT', f'/threads/{ORDINARY}/workspace', {'path': '/tmp/synthetic'}
    else:
        monkeypatch.setattr(deps.get_artifact_store(), 'get', fail)
        method, path, body = 'DELETE', '/artifacts/artifact/versions', {}

    app.add_middleware(ThreadWriteGate)
    response = TestClient(app, raise_server_exceptions=False).request(method, path, json=body)
    assert response.status_code == 503


def test_missing_loaded_demo_configuration_does_not_allow_write(examples, monkeypatch):
    from topdown_agent.runtime import demo_presets
    client, _, _, _ = examples
    monkeypatch.setattr(demo_presets, 'load_config', lambda: None)
    response = client.patch(f'/threads/{EXAMPLE}', json={'panel_type': 'bottom-up'})
    assert response.status_code == 503


@pytest.mark.parametrize('second_result,expected', [('error', 503), ('example', 403)])
def test_later_node_ownership_lookup_is_checked(examples, monkeypatch, second_result, expected):
    from fastapi import FastAPI
    app = FastAPI()
    calls = 0

    @app.patch('/nodes/{node_id}/tags')
    async def write(node_id: str):
        return {'node_id': node_id}

    async def node_thread(path):
        nonlocal calls
        calls += 1
        if calls == 1:
            return ORDINARY
        if second_result == 'example':
            return EXAMPLE
        raise OSError('temporary lookup failure')

    monkeypatch.setattr(ThreadWriteGate, '_node_thread', staticmethod(node_thread))
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).patch('/nodes/ordinary-node/tags', json={})
    assert response.status_code == expected


def test_upload_cannot_write_inside_example_workspace(examples, monkeypatch):
    client, config, _, _ = examples
    monkeypatch.setenv('STUDIO_WORKSPACE', str(config.parent / 'example-workspace'))
    response = client.post('/uploads', files={'file': ('sample.txt', b'synthetic')})
    assert response.status_code == 403
    assert not (config.parent / 'example-workspace' / 'uploads').exists()
    monkeypatch.setenv('STUDIO_WORKSPACE', str(config.parent))
    from types import SimpleNamespace
    from topdown_agent.api import uploads
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _path: SimpleNamespace(
        total=100 * 1024**3, used=0, free=100 * 1024**3))
    ordinary = client.post(f'/uploads?thread_id={ORDINARY}', files={'file': ('sample.txt', b'synthetic')})
    assert ordinary.status_code == 200
    assert Path(ordinary.json()['path']).is_relative_to(config.parent / 'ordinary-workspace' / 'uploads')
    assert Path(ordinary.json()['path']).read_bytes() == b'synthetic'


@pytest.mark.parametrize('path,body', [
    (f'/threads/{ORDINARY}/runs', {}),
    ('/drafts', {'thread_id': ORDINARY}),
])
def test_existing_overlapping_workspace_cannot_start_writes(examples, monkeypatch, path, body):
    from fastapi import FastAPI
    client, config, _, _ = examples
    monkeypatch.delenv('STUDIO_DEMO_PRESETS')
    assert client.put(f'/threads/{ORDINARY}/workspace', json={
        'path': str(config.parent / 'example-workspace')}).status_code == 200
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', str(config))
    app = FastAPI()

    @app.post('/{path:path}')
    async def write(path: str):
        return {'ok': True}

    app.add_middleware(ThreadWriteGate)
    assert TestClient(app).post(path, json=body).status_code == 403
