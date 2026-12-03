"""Review probe: a normal-deployment chunk must not alter an existing file."""
import os
from tests.api.conftest import api_client
from tests.helpers.state import make_thread_store
from topdown_agent.workspace import upload_partials


def test_normal_chunk_preserves_existing_file(api_client, tmp_path, monkeypatch):
    monkeypatch.delenv('STUDIO_DEMO_PRESETS', raising=False)
    workspace = tmp_path / 'conversation'
    workspace.mkdir()
    existing = tmp_path / 'outside-existing.fasta'
    existing.write_bytes(b'original-data')
    chunk_dir = workspace / 'uploads' / '.chunks' / 'existing-id'
    chunk_dir.mkdir(parents=True)
    os.link(existing, chunk_dir / 'chunk-00000')
    register = api_client.put('/threads/review-normal/workspace', json={'path': str(workspace)})
    assert register.status_code == 200, register.text
    response = api_client.post('/uploads', params={'thread_id': 'review-normal', 'uploadId': 'existing-id'},
        files={'file': ('input.fasta', b'changed', 'application/octet-stream')},
        data={'chunk': '0', 'totalChunks': '2', 'uploadId': 'existing-id', 'totalSize': '14'})
    actual = existing.read_bytes()
    assert response.status_code >= 400 and actual == b'original-data', (
        f'status={response.status_code}, response={response.text}, existing={actual!r}')
"""Resource lifecycle probes for isolated conversation uploads."""
import asyncio
import os
import time
from types import SimpleNamespace

import httpx
from fastapi import FastAPI
from blockbuster import blockbuster_ctx
from tests.api.conftest import api_client
from tests.api.test_demo_examples import DEMO, examples
from tests.api.test_thread_delete_api import A, _settle, ctx


def post(client, tid, ident, chunk, filename='sample.fasta'):
    return client.post('/uploads', params={'thread_id': tid, 'uploadId': ident},
        files={'file': (filename, b'x', 'application/octet-stream')},
        data={'chunk': str(chunk), 'totalChunks': '2', 'uploadId': ident, 'totalSize': '2'})


def test_registrations_complete_cancel_error_and_expire(examples, tmp_path, monkeypatch):
    from topdown_agent.api import uploads
    client, config, _, _ = examples
    tmp = tmp_path / 'registration-area'
    tmp.mkdir()
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(tmp))
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    root = config.parent / 'live-workspace' / 'uploads'
    def record(ident):
        return upload_partials._ownership_record(root, ident)
    assert post(client, DEMO, 'complete', 0).status_code == 200
    assert record('complete').exists()
    assert post(client, DEMO, 'complete', 1).status_code == 200
    assert not record('complete').exists()
    assert post(client, DEMO, 'cancel', 0).status_code == 200
    assert client.delete('/uploads', params={'thread_id': DEMO, 'uploadId': 'cancel'}).status_code == 200
    assert not record('cancel').exists()
    assert post(client, DEMO, 'error', 0).status_code == 200
    assert post(client, DEMO, 'error', 1, 'bad.no_such_extension').status_code == 400
    assert not record('error').exists()
    assert post(client, DEMO, 'expired', 0).status_code == 200
    partial = root / '.chunks' / 'expired'
    old = time.time() - upload_partials.DEMO_PARTIAL_TTL - 10
    os.utime(partial, (old, old))
    assert post(client, DEMO, 'trigger', 0).status_code == 200
    assert not partial.exists() and not record('expired').exists()
    assert client.delete('/uploads', params={'thread_id': DEMO, 'uploadId': 'trigger'}).status_code == 200
    assert not list((root / '.chunks').glob('.receiving-*'))


def test_deleting_managed_session_removes_partial_registration(ctx, tmp_path, monkeypatch):
    from topdown_agent.api import deps, uploads
    workspace = tmp_path / '.studio-demo-workspaces' / A
    workspace.mkdir(parents=True)
    tmp = tmp_path / 'registration-area'
    tmp.mkdir()
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', 'synthetic-demo')
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(tmp))
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    store = ctx.client.portal.call(make_thread_store, tmp_path)
    ctx.client.portal.call(store.set_workspace, A, str(workspace))
    ctx.client.portal.call(store.mark_demo, A, str(workspace))
    monkeypatch.setattr(deps, 'get_thread_store', lambda: store)
    ctx.app.include_router(uploads.router)
    try:
        created = post(ctx.client, A, 'unfinished', 0)
        assert created.status_code == 200, created.text
        root = workspace / 'uploads'
        record = upload_partials._ownership_record(root, 'unfinished')
        assert record.exists()
        response = ctx.client.post(f'/threads/{A}/delete', json={"confirmed": True})
        assert response.status_code in (200, 202), response.text
        _settle(ctx)
        assert not workspace.exists(), response.text
        assert not record.exists(), f'workspace removed but registration remains: {record}'
    finally:
        ctx.client.portal.call(store.close)


def test_upload_route_on_blockbuster_event_loop(tmp_path, monkeypatch):
    from topdown_agent.api import deps, uploads
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    tmp = tmp_path / 'registration-area'
    tmp.mkdir()
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(tmp))
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', 'synthetic-demo')
    class Store:
        async def initialize(self): pass
        async def get_thread(self, thread_id): return SimpleNamespace(workspace_root=str(workspace))
    monkeypatch.setattr(deps, 'get_thread_store', lambda: Store())
    app = FastAPI()
    app.include_router(uploads.router)
    payload = b'a' * (1024 * 1024 + 32)
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://local') as client:
            with blockbuster_ctx():
                response = await client.post('/uploads', params={'thread_id': 'real-loop', 'uploadId': 'loop'},
                    files={'file': ('sample.fasta', payload, 'application/octet-stream')},
                    data={'chunk': '0', 'totalChunks': '1', 'uploadId': 'loop', 'totalSize': str(len(payload))})
                return response.status_code, response.text
    result = asyncio.run(exercise())
    assert result[0] == 200, result


def test_full_backend_on_blockbuster_event_loop(examples, tmp_path, monkeypatch):
    from topdown_agent.api import uploads
    client, _, _, _ = examples
    tmp = tmp_path / 'registration-area'
    tmp.mkdir()
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(tmp))
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    payload = b'a' * (1024 * 1024 + 32)
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url='http://local') as visitor:
            with blockbuster_ctx():
                response = await visitor.post('/uploads', params={'thread_id': DEMO, 'uploadId': 'full-loop'},
                    files={'file': ('sample.fasta', payload, 'application/octet-stream')},
                    data={'chunk': '0', 'totalChunks': '1', 'uploadId': 'full-loop', 'totalSize': str(len(payload))})
                return response.status_code, response.text
    result = client.portal.call(exercise)
    assert result[0] == 200, result


def normal_upload_root(tmp_path, monkeypatch):
    from topdown_agent.api import uploads
    area = tmp_path / 'registrations'
    area.mkdir()
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(area))
    root = tmp_path / 'workspace' / 'uploads'
    root.mkdir(parents=True)
    return uploads, root


def test_normal_chunks_out_of_order_are_registered_and_forgotten(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'out-of-order', 1, 3, 'sample.fasta', b'b')[0] == 200
    assert upload_partials._ownership_record(root, 'out-of-order:00001').exists()
    assert uploads._store_chunk(root, 'out-of-order', 0, 3, 'sample.fasta', b'a')[0] == 200
    status, result = uploads._store_chunk(root, 'out-of-order', 2, 3, 'sample.fasta', b'c')
    assert status == 200
    from pathlib import Path
    assert Path(result['path']).read_bytes() == b'abc'
    assert not any(upload_partials._ownership_record(root, f'out-of-order:{i:05d}').exists() for i in range(3))


def test_normal_cancel_keeps_unregistered_file(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'cancel-normal', 0, 2, 'sample.fasta', b'a')[0] == 200
    partial = root / '.chunks' / 'cancel-normal'
    other = partial / 'chunk-00007'
    other.write_bytes(b'other')
    assert uploads._cancel_upload(root, 'cancel-normal', False)[0] == 200
    assert other.read_bytes() == b'other'
    assert not (partial / 'chunk-00000').exists()
    assert not upload_partials._ownership_record(root, 'cancel-normal:00000').exists()


def test_normal_merge_rejects_replaced_chunk_without_deleting_it(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'replaced', 0, 2, 'sample.fasta', b'a')[0] == 200
    part = root / '.chunks' / 'replaced' / 'chunk-00000'
    replacement = part.with_name('replacement')
    replacement.write_bytes(b'other')
    os.replace(replacement, part)
    status, _ = uploads._store_chunk(root, 'replaced', 1, 2, 'sample.fasta', b'b')
    assert status in (400, 409)
    assert part.read_bytes() == b'other'
    assert not (root / 'replaced' / 'sample.fasta').exists()
    assert not upload_partials._ownership_record(root, 'replaced:00000').exists()


def test_normal_merge_rejects_extra_link(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'extra-link', 0, 2, 'sample.fasta', b'a')[0] == 200
    part = root / '.chunks' / 'extra-link' / 'chunk-00000'
    other = tmp_path / 'linked-file'
    os.link(part, other)
    status, _ = uploads._store_chunk(root, 'extra-link', 1, 2, 'sample.fasta', b'b')
    assert status in (400, 409)
    assert other.read_bytes() == b'a'
    assert not (root / 'extra-link' / 'sample.fasta').exists()


def test_normal_conflict_keeps_unregistered_chunk(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'conflict', 0, 2, 'sample.fasta', b'a')[0] == 200
    other = root / '.chunks' / 'conflict' / 'chunk-00007'
    other.write_bytes(b'other')
    destination = root / 'conflict' / 'sample.fasta'
    destination.parent.mkdir()
    destination.write_bytes(b'existing')
    assert uploads._store_chunk(root, 'conflict', 1, 2, 'sample.fasta', b'b')[0] == 409
    assert destination.read_bytes() == b'existing'
    assert other.read_bytes() == b'other'
    assert not upload_partials._ownership_record(root, 'conflict:00000').exists()
    assert not upload_partials._ownership_record(root, 'conflict:00001').exists()


def test_normal_single_does_not_replace_existing_file(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    monkeypatch.setattr(uploads.uuid, 'uuid4', lambda: SimpleNamespace(hex='fixed-id-1234'))
    destination = root / 'fixed-id' / 'sample.fasta'
    destination.parent.mkdir()
    destination.write_bytes(b'existing')
    status, _ = uploads._store_single(root, 'sample.fasta', b'new')
    assert status in (400, 409)
    assert destination.read_bytes() == b'existing'


def test_orphan_registrations_are_cleaned_across_workspaces(tmp_path, monkeypatch):
    import io
    import shutil
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    assert uploads._demo_store(root, 'sample.fasta', io.BytesIO(b'a'), 0, 2, 'orphan', 2)[0] == 200
    record = upload_partials._ownership_record(root, 'orphan')
    assert record.exists()
    shutil.rmtree(root.parent)
    other = tmp_path / 'other' / 'uploads'
    assert uploads._demo_store(other, 'sample.fasta', io.BytesIO(b'a'), 0, 2, 'trigger', 2)[0] == 200
    assert not record.exists()
    assert upload_partials._ownership_record(other, 'trigger').exists()


def test_orphan_cleanup_waits_for_active_receiving(tmp_path, monkeypatch):
    import io
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    assert uploads._demo_store(root, 'sample.fasta', io.BytesIO(b'a'), 0, 2, 'receiving', 2)[0] == 200
    record = upload_partials._ownership_record(root, 'receiving')
    marker = uploads._start_receiving(root)
    (root / '.chunks' / 'receiving' / 'file.part').unlink()
    other = tmp_path / 'other' / 'uploads'
    assert uploads._demo_store(other, 'sample.fasta', io.BytesIO(b'a'), 0, 2, 'first', 2)[0] == 200
    assert record.exists()
    uploads._finish_receiving(root, marker, None)
    assert uploads._demo_store(other, 'sample.fasta', io.BytesIO(b'a'), 0, 2, 'second', 2)[0] == 200
    assert not record.exists()


def test_normal_last_chunk_can_arrive_first(tmp_path, monkeypatch):
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'reverse', 2, 3, 'sample.fasta', b'c')[0] == 200
    assert uploads._store_chunk(root, 'reverse', 0, 3, 'sample.fasta', b'a')[0] == 200
    status, result = uploads._store_chunk(root, 'reverse', 1, 3, 'sample.fasta', b'b')
    from pathlib import Path
    assert status == 200 and Path(result['path']).read_bytes() == b'abc'


def test_workspace_upload_deletion_cleans_only_its_batch(tmp_path, monkeypatch):
    from topdown_agent.runtime import session_delete
    uploads, root = normal_upload_root(tmp_path, monkeypatch)
    assert uploads._store_chunk(root, 'batch', 0, 2, 'sample.fasta', b'a')[0] == 200
    assert uploads._store_chunk(root, 'other', 0, 2, 'sample.fasta', b'b')[0] == 200
    record = upload_partials._ownership_record(root, 'batch:00000')
    other_record = upload_partials._ownership_record(root, 'other:00000')
    assert record.exists() and other_record.exists()
    destination = root / 'batch' / 'sample.fasta'
    destination.parent.mkdir()
    destination.write_bytes(b'completed')
    row = {'path': str(destination), 'root': str(root), 'root_kind': 'workspace_uploads', 'thread_id': 't'}
    assert session_delete._remove_row(row, session_delete.Services(None)) == 'done'
    assert not destination.exists() and not record.exists()
    assert other_record.exists()


def test_legacy_registration_is_removed_with_managed_session(ctx, tmp_path, monkeypatch):
    import json
    from topdown_agent.api import deps, uploads
    workspace = tmp_path / '.studio-demo-workspaces' / A
    workspace.mkdir(parents=True)
    area = tmp_path / 'registrations'
    area.mkdir()
    monkeypatch.setenv('STUDIO_DEMO_PRESETS', 'synthetic-demo')
    monkeypatch.setattr(upload_partials.tempfile, 'gettempdir', lambda: str(area))
    monkeypatch.setattr(uploads.shutil, 'disk_usage', lambda _: SimpleNamespace(free=100 * 1024**3))
    store = ctx.client.portal.call(make_thread_store, tmp_path)
    ctx.client.portal.call(store.set_workspace, A, str(workspace))
    ctx.client.portal.call(store.mark_demo, A, str(workspace))
    monkeypatch.setattr(deps, 'get_thread_store', lambda: store)
    ctx.app.include_router(uploads.router)
    try:
        assert post(ctx.client, A, 'legacy', 0).status_code == 200
        record = upload_partials._ownership_record(workspace / 'uploads', 'legacy')
        data = json.loads(record.read_text())
        record.write_text(json.dumps(data['identity'] if isinstance(data, dict) else data))
        assert ctx.client.post(f'/threads/{A}/delete', json={"confirmed": True}).status_code in (200, 202)
        _settle(ctx)
        assert not workspace.exists() and not record.exists()
    finally:
        ctx.client.portal.call(store.close)
