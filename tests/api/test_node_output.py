"""Tests for GET /node-output (deferred #9 — Output preview tab)."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.runtime.models import NodeFact, _utcnow


def _seed_node(
    store, tmp_path: Path, *, node_id: str = "n-1", root_id: str = "r-1",
    output_file: Path | None = None,
) -> tuple[str, str]:
    """Synchronously seed a COMPLETED NodeFact with a real on-disk output."""
    out = output_file or (tmp_path / f"{node_id}_out.txt")
    if not out.exists() and output_file is None:
        out.write_text("line1\nline2\nline3\nline4\n")

    async def _go():
        await seed_thread(store, "t-1")
        await store.ensure_lineage_root(root_id, str(tmp_path), thread_id="t-1")
        node = NodeFact(
            node_id=node_id, root_id=root_id, parent_node_id=None,
            job_group_id=None, tool="msconvert", params={}, status="COMPLETED",
            submitted_at=_utcnow(),
            output_files=[str(out)],
        )
        await store.insert_node(node)
    portal_run(_go)
    return (node_id, str(out))


class TestNodeOutput:
    def test_preview_happy_path(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        from topdown_agent.api import deps as _deps
        node_id, path = _seed_node(_deps.get_job_store(), tmp_path)
        r = api_client.get(
            f"/node-output?node_id={node_id}&path={path}&lines=2",
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["ok"] is True
        assert body["preview"] == "line1\nline2"
        assert body["lines_returned"] == 2
        assert body["truncated_bytes"] is False

    def test_unknown_node_returns_404(self, api_client: TestClient) -> None:
        r = api_client.get("/node-output?node_id=ghost&path=/x")
        assert r.status_code == 404

    def test_path_not_in_output_files_returns_403(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        from topdown_agent.api import deps as _deps
        node_id, _ = _seed_node(_deps.get_job_store(), tmp_path, node_id="n-403")
        r = api_client.get(
            f"/node-output?node_id={node_id}&path=/etc/passwd",
        )
        assert r.status_code == 403

    def test_lines_out_of_range_returns_400(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        from topdown_agent.api import deps as _deps
        node_id, path = _seed_node(_deps.get_job_store(), tmp_path, node_id="n-400")
        r = api_client.get(
            f"/node-output?node_id={node_id}&path={path}&lines=99999",
        )
        assert r.status_code == 400

    def test_missing_file_returns_404(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        """Path is allowed but does not exist on disk → 404."""
        from topdown_agent.api import deps as _deps
        ghost = tmp_path / "nonexistent.txt"
        # Don't create the file — just put it in output_files
        store = _deps.get_job_store()

        async def _go():
            await seed_thread(store, "t-1")
            await store.ensure_lineage_root("r-miss", str(tmp_path), thread_id="t-1")
            node = NodeFact(
                node_id="n-miss", root_id="r-miss", parent_node_id=None,
                job_group_id=None, tool="topfd", params={}, status="COMPLETED",
                submitted_at=_utcnow(), output_files=[str(ghost)],
            )
            await store.insert_node(node)
        portal_run(_go)

        r = api_client.get(f"/node-output?node_id=n-miss&path={ghost}")
        assert r.status_code == 404


@pytest.fixture
def preview_client(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from fastapi import FastAPI
    from topdown_agent.api import node_output as module
    path = tmp_path / "matrix.tsv"
    async def get_node(_):
        return SimpleNamespace(output_files=[str(path)], output_dir=str(tmp_path), metadata={})
    async def roots():
        return [tmp_path]
    monkeypatch.setattr(module, "get_job_store", lambda: SimpleNamespace(get_node=get_node))
    monkeypatch.setattr(module, "allowed_read_roots", roots)
    app = FastAPI()
    app.include_router(module.router)
    with TestClient(app) as client:
        yield client


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gbk", "utf-16", "utf-16-le", "utf-16-be", "utf-16-be-bom", "mixed"])
@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("rewrite", [False, True])
def test_preview_encoding_matrix(preview_client, tmp_path, encoding, ending, rewrite):
    api_client = preview_client
    text = ending.join(["name\t数值", "中文\t1", "结果\t2", "last\t3"]) + ending
    if encoding == "mixed":
        raw = ("name\t数值" + ending).encode() + ("中文\t1" + ending).encode("gbk") + ("结果\t2" + ending + "last\t3" + ending).encode()
    elif encoding == "utf-16-be-bom":
        raw = b"\xfe\xff" + text.encode("utf-16-be")
    else:
        raw = text.encode(encoding)
    path = tmp_path / "matrix.tsv"
    if rewrite:
        path.write_bytes(b"warm\tup\nold\t1\n")
        warm = api_client.get('/node-output', params=dict(node_id='matrix', path=str(path), lines=2)).json()
        assert warm['preview'] == 'warm\tup\nold\t1'
    path.write_bytes(raw)
    node_id = "matrix"
    first = api_client.get('/node-output', params=dict(node_id=node_id, path=str(path), lines=2)).json()
    assert first['preview'] == 'name\t数值\n中文\t1'
    assert first['next_offset'] == 1 and first['rows_total'] == 3
    second = api_client.get('/node-output', params=dict(node_id=node_id, path=str(path), lines=3, offset=first['next_offset'])).json()
    assert second['preview'] == 'name\t数值\n结果\t2\nlast\t3'
    assert second['next_offset'] is None and second['rows_total'] == 3


@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig', 'gbk', 'utf-16-le', 'utf-16-be', 'mixed'])
@pytest.mark.parametrize('invalid_prefix', [False, True])
@pytest.mark.parametrize('cut', ['none', 'character', 'odd'])
def test_preview_clipped_encoding_matrix(preview_client, tmp_path, monkeypatch, encoding, invalid_prefix, cut):
    from topdown_agent.api import node_output as module
    utf16 = encoding.startswith('utf-16')
    codec = 'gbk' if encoding == 'mixed' else ('utf-8' if encoding == 'utf-8-sig' else encoding)
    bom = {'utf-8-sig': b'\xef\xbb\xbf', 'utf-16-le': b'\xff\xfe', 'utf-16-be': b'\xfe\xff'}.get(encoding, b'')
    # Malformed prefix is its own physical row: later rows must still decode.
    prefix = ('prefix\n'.encode(codec) if not invalid_prefix else
              (b'\x00\xd8' if codec == 'utf-16-le' else b'\xd8\x00') + '\n'.encode(codec) if utf16 else b'\xff\n')
    if encoding == 'mixed' and not invalid_prefix:
        prefix = '启动\n'.encode('utf-8')
    text = 'row\t' + ('😀' if utf16 else '中文') + ' rest'
    raw = text.encode(codec)
    limit = len(raw) + 10 if cut == 'none' else len('row\t'.encode(codec)) + (2 if utf16 and cut == 'character' else 1)
    monkeypatch.setattr(module, '_MAX_PREVIEW_BYTES', limit)
    path = tmp_path / 'matrix.tsv'
    path.write_bytes(bom + prefix + raw + '\n'.encode(codec))
    response = preview_client.get('/node-output', params=dict(node_id='matrix', path=str(path), header=False, offset=1, lines=1))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result['preview'] == (text if cut == 'none' else 'row\t')
    assert result['truncated_bytes'] is (cut != 'none')
    assert result['rows_total'] == 2 and result['next_offset'] is None


def test_gbk_preview_on_non_chinese_windows(preview_client, tmp_path, monkeypatch):
    from topdown_agent.service import log_text
    monkeypatch.setattr(log_text, 'windows_codepages', lambda: ('cp1252',))
    path = tmp_path / 'matrix.tsv'
    path.write_bytes('name\t数值\n中文\t1\n'.encode('gbk'))
    response = preview_client.get('/node-output', params=dict(node_id='matrix', path=str(path), lines=2))
    assert response.json()['preview'] == 'name\t数值\n中文\t1'


@pytest.mark.parametrize("path_form", ["short", "path", "extended"])
def test_win32_node_output_long_path_io_seam(tmp_path, monkeypatch, path_form):
    from tests.api.test_workspace_file import _win32_api_seam
    seam = _win32_api_seam(tmp_path, monkeypatch)
    path = getattr(seam, path_form)
    seam.node.output_files = [path]
    with seam.client as client:
        response = client.get("/node-output", params={"node_id": "n-win32", "path": path})
    assert response.status_code == 200, (response.text, seam.trace)
    body = response.json()
    assert body["preview"] == "a\tb\n1\t2" and body["size_bytes"] == 8
    assert body["path"] == path and body["rows_total"] == 1


def test_win32_node_output_only_registered_path_can_be_read(tmp_path, monkeypatch):
    from tests.api.test_workspace_file import _win32_api_seam
    seam = _win32_api_seam(tmp_path, monkeypatch)
    with seam.client as client:
        response = client.get("/node-output", params={"node_id": "n-win32", "path": seam.extended})
    assert response.status_code == 403
    assert not any(op == "io" for op, _ in seam.trace)


@pytest.mark.parametrize("handle_path", [r"C:\other\result.tsv", r"\\server\share\result.tsv"])
def test_win32_node_output_final_handle_stays_authorized(tmp_path, monkeypatch, handle_path):
    from tests.api.test_workspace_file import _win32_api_seam
    seam = _win32_api_seam(tmp_path, monkeypatch)
    seam.node.output_files = [seam.short]
    seam.handle_path = handle_path
    with seam.client as client:
        response = client.get("/node-output", params={"node_id": "n-win32", "path": seam.short})
    assert response.status_code == 409, response.text
    assert "a\tb" not in response.text
