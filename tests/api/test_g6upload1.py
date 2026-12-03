"""Uploads use the conversation workspace and enforce demo capacity."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.api.test_demo_examples import DEMO, EXAMPLE, examples


def post(client, tid=None, payload=b"data", **fields):
    url = "/uploads" + (f"?thread_id={tid}" if tid is not None else "")
    return client.post(url, files={"file": ("sample.fasta", payload, "application/octet-stream")}, data=fields)


def test_upload_uses_selected_workspace_and_viewer(api_client, tmp_path):
    workspace = tmp_path / "conversation"
    workspace.mkdir()
    assert api_client.put('/threads/upload-one/workspace', json={'path': str(workspace)}).status_code == 200
    response = post(api_client, 'upload-one')
    assert response.status_code == 200, response.text
    path = Path(response.json()['path'])
    assert path.is_relative_to(workspace / 'uploads')
    assert path.read_bytes() == b'data'
    from topdown_agent.api.deps import get_thread_store
    from topdown_agent.workspace import WorkspaceResolver
    from topdown_agent.workspace.paths import classify_registered_read
    ctx = api_client.portal.call(WorkspaceResolver(get_thread_store()).path_context, 'upload-one')
    assert api_client.portal.call(classify_registered_read, str(path), ctx) == path
    assert api_client.get('/workspace-file', params={'thread_id': 'upload-one', 'path': str(path)}).status_code == 200


def test_without_thread_keeps_global_directory(api_client, tmp_path):
    response = post(api_client)
    assert response.status_code == 200
    assert Path(response.json()['path']).is_relative_to(tmp_path / 'uploads')


def test_demo_requires_thread_and_example_is_refused(examples):
    client, config, _, _ = examples
    assert post(client).status_code == 400
    response = post(client, EXAMPLE)
    assert response.status_code == 403
    assert response.json()['code'] == 'EXAMPLE_READ_ONLY'
    assert not (config.parent / 'example-workspace' / 'uploads').exists()


def test_uploads_symlink_outside_workspace_is_refused(api_client, tmp_path):
    workspace = tmp_path / 'conversation'
    outside = tmp_path / 'outside'
    workspace.mkdir()
    outside.mkdir()
    (workspace / 'uploads').symlink_to(outside, target_is_directory=True)
    assert api_client.put('/threads/upload-link/workspace', json={'path': str(workspace)}).status_code == 200
    response = post(api_client, 'upload-link')
    assert response.status_code == 400
    assert not list(outside.iterdir())


@pytest.fixture
def limited_demo(examples, monkeypatch):
    from topdown_agent.api import uploads
    monkeypatch.setattr(uploads, 'DEMO_FILE_LIMIT', 8, raising=False)
    monkeypatch.setattr(uploads, 'DEMO_SESSION_LIMIT', 20, raising=False)
    monkeypatch.setattr(uploads, 'DEMO_DISK_RESERVE', 10, raising=False)
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=100, total=1000, used=900))
    return examples


def test_demo_single_file_limit(limited_demo):
    client, config, _, _ = limited_demo
    response = post(client, DEMO, b'123456789')
    assert response.status_code == 413
    assert response.json()['error']
    assert not list((config.parent / 'live-workspace' / 'uploads').glob('*/sample.fasta'))


def test_demo_cumulative_limit_cleans_partial_chunks(limited_demo):
    client, config, _, _ = limited_demo
    root = config.parent / 'live-workspace' / 'uploads'
    response = post(client, DEMO, b'1234', chunk='0', totalChunks='2', uploadId='big', totalSize='8')
    assert response.status_code == 200
    response = post(client, DEMO, b'56789', chunk='1', totalChunks='2', uploadId='big', totalSize='8')
    assert response.status_code == 413
    assert not (root / '.chunks' / 'big').exists()


def test_demo_declared_size_limit_cleans_partial_chunks(limited_demo):
    client, config, _, _ = limited_demo
    root = config.parent / 'live-workspace' / 'uploads'
    assert post(client, DEMO, b'1234', chunk='0', totalChunks='2', uploadId='declared', totalSize='8').status_code == 200
    response = post(client, DEMO, b'5678', chunk='1', totalChunks='2', uploadId='declared', totalSize='9')
    assert response.status_code == 413
    assert not (root / '.chunks' / 'declared').exists()


def test_demo_session_total_limit_cleans_partial_chunks(limited_demo, monkeypatch):
    from topdown_agent.api import uploads
    client, config, _, _ = limited_demo
    root = config.parent / 'live-workspace' / 'uploads'
    assert post(client, DEMO, b'1234', chunk='0', totalChunks='2', uploadId='session', totalSize='8').status_code == 200
    monkeypatch.setattr(uploads, 'DEMO_SESSION_LIMIT', 3, raising=False)
    response = post(client, DEMO, b'5678', chunk='1', totalChunks='2', uploadId='session', totalSize='8')
    assert response.status_code == 413
    assert not (root / '.chunks' / 'session').exists()


def test_demo_simultaneous_uploads_limited(limited_demo):
    client, _, _, _ = limited_demo
    for i in range(3):
        assert post(client, DEMO, b'1', chunk='0', totalChunks='2', uploadId=f'u{i}', totalSize='2').status_code == 200
    response = post(client, DEMO, b'1', chunk='0', totalChunks='2', uploadId='u3', totalSize='2')
    assert response.status_code == 429
    assert response.json()['error']


def test_demo_disk_reserve_cleans_partial_chunks(limited_demo, monkeypatch):
    from topdown_agent.api import uploads
    client, config, _, _ = limited_demo
    root = config.parent / 'live-workspace' / 'uploads'
    assert post(client, DEMO, b'1234', chunk='0', totalChunks='2', uploadId='disk', totalSize='8').status_code == 200
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=10, total=1000, used=990))
    response = post(client, DEMO, b'5678', chunk='1', totalChunks='2', uploadId='disk', totalSize='8')
    assert response.status_code == 413
    assert not (root / '.chunks' / 'disk').exists()


def test_demo_reserves_space_for_the_remaining_file(limited_demo, monkeypatch):
    from topdown_agent.api import uploads
    client, config, _, _ = limited_demo
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=17, total=100, used=83))
    response = post(client, DEMO, b'1', chunk='0', totalChunks='2', uploadId='reserve', totalSize='8')
    assert response.status_code == 413
    assert not (config.parent / 'live-workspace' / 'uploads' / '.chunks' / 'reserve').exists()


def test_cancelling_partial_upload_releases_capacity(limited_demo):
    client, config, _, _ = limited_demo
    for i in range(3):
        assert post(client, DEMO, b'1', chunk='0', totalChunks='2', uploadId=f'cancel{i}', totalSize='2').status_code == 200
    response = client.delete(f'/uploads?thread_id={DEMO}&uploadId=cancel0')
    assert response.status_code == 200
    assert not (config.parent / 'live-workspace' / 'uploads' / '.chunks' / 'cancel0').exists()
    assert post(client, DEMO, b'1', chunk='0', totalChunks='2', uploadId='next', totalSize='2').status_code == 200


def test_demo_limit_values_and_exact_boundaries(limited_demo):
    from topdown_agent.api import uploads
    client, _, _, _ = limited_demo
    assert uploads.DEMO_CONCURRENT_LIMIT == 3
    for payload in (b'12345678', b'12345678', b'1234'):
        assert post(client, DEMO, payload).status_code == 200
    assert post(client, DEMO, b'1').status_code == 413


def test_demo_resolved_workspace_is_isolated(limited_demo):
    from tests.api.test_demo_examples import ORDINARY
    client, config, _, _ = limited_demo
    first = post(client, DEMO)
    second = post(client, ORDINARY)
    assert first.status_code == second.status_code == 200
    first_path = Path(first.json()['path'])
    second_path = Path(second.json()['path'])
    assert first_path.is_relative_to(config.parent / 'live-workspace' / 'uploads')
    assert second_path.is_relative_to(config.parent / 'ordinary-workspace' / 'uploads')
    assert client.get('/workspace-file', params={'thread_id': ORDINARY, 'path': str(first_path)}).status_code == 403


def test_demo_production_capacity_values():
    from topdown_agent.api import uploads
    assert uploads.DEMO_FILE_LIMIT == 2 * 1024**3
    assert uploads.DEMO_SESSION_LIMIT == 10 * 1024**3
    assert uploads.DEMO_DISK_RESERVE == 10 * 1024**3
    assert uploads.DEMO_CONCURRENT_LIMIT == 3


def test_existing_chunk_link_cannot_write_outside_workspace(api_client, tmp_path):
    workspace = tmp_path / 'conversation'
    partial = workspace / 'uploads' / '.chunks' / 'linked'
    partial.mkdir(parents=True)
    outside = tmp_path / 'outside.fasta'
    outside.write_bytes(b'original')
    (partial / 'chunk-00000').symlink_to(outside)
    assert api_client.put('/threads/linked/workspace', json={'path': str(workspace)}).status_code == 200
    response = post(api_client, 'linked', b'changed', chunk='0', totalChunks='2', uploadId='linked')
    assert response.status_code == 400
    assert outside.read_bytes() == b'original'


def test_demo_accepts_chunked_file_when_exact_disk_reserve_remains(limited_demo, monkeypatch):
    from topdown_agent.api import uploads
    client, _, _, _ = limited_demo
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _path: SimpleNamespace(free=18, total=100, used=82))
    first = post(client, DEMO, b'1234', chunk='0', totalChunks='2', uploadId='fits', totalSize='8')
    assert first.status_code == 200
    last = post(client, DEMO, b'5678', chunk='1', totalChunks='2', uploadId='fits', totalSize='8')
    assert last.status_code == 200
    assert Path(last.json()['path']).read_bytes() == b'12345678'


def test_demo_mode_is_announced_without_changing_preset_json(examples, monkeypatch):
    client, _, _, _ = examples
    response = client.get('/demo-presets')
    assert response.headers['x-studio-demo'] == '1'
    assert set(response.json()) == {'presets'}
    monkeypatch.delenv('STUDIO_DEMO_PRESETS')
    response = client.get('/demo-presets')
    assert response.headers['x-studio-demo'] == '0'
    assert response.json() == {'presets': []}
