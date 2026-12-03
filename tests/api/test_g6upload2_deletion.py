"""Reproduce the workspace upload and deletion path through both HTTP endpoints."""
from pathlib import Path

from tests.api.test_thread_delete_api import A, _settle, ctx
from tests.helpers.state import make_thread_store
from topdown_agent.api import deps, uploads


def test_deleting_session_keeps_other_workspace_uploads(ctx, tmp_path, monkeypatch):
    project = tmp_path / 'uploads' / 'project'
    project.mkdir(parents=True)
    store = ctx.client.portal.call(make_thread_store, tmp_path)
    ctx.client.portal.call(store.set_workspace, A, str(project))
    monkeypatch.setattr(deps, 'get_thread_store', lambda: store)
    ctx.app.include_router(uploads.router)
    try:
        response = ctx.client.post(
            '/uploads', params={'thread_id': A},
            files={'file': ('input.fasta', b'input', 'application/octet-stream')},
        )
        assert response.status_code == 200, response.text
        saved = response.json()['path']
        other = project / 'uploads' / 'other' / 'keep.fasta'
        other.parent.mkdir(parents=True)
        other.write_bytes(b'keep')
        ctx.client.portal.call(_point_lineage_at, store, saved)
        preview = ctx.client.get(f'/threads/{A}/deletion-preview')
        assert preview.status_code == 200, preview.text
        deleted = ctx.client.post(f'/threads/{A}/delete', json={"confirmed": True})
        assert deleted.status_code in (200, 202), deleted.text
        _settle(ctx)
        assert other.exists(), f'upload={saved}, preview={preview.json()}, delete={deleted.json()}'
        assert not Path(saved).exists()
    finally:
        ctx.client.portal.call(store.close)


async def _point_lineage_at(store, path: str) -> None:
    """A's lineage roots now read the uploaded file (stored as root id + rel)."""
    from topdown_agent.runtime.thread_store import locate, realpaths

    reals = await realpaths([path])
    async with store.database.write() as tx:
        root_id, rel = await locate(tx, A, path, reals)
        await tx.execute("UPDATE lineage_roots SET input_root_id = ?, input_rel = ? WHERE thread_id = ?",
                         (root_id, rel, A))
