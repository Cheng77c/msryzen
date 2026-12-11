"""Seek log protocol, including a writer paused at observable boundaries."""
import asyncio
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.api import logs


@pytest.fixture
def log_client(tmp_path, monkeypatch):
    node = SimpleNamespace(status="RUNNING")

    async def get_node(_):
        return node

    async def roots():
        return [tmp_path]

    monkeypatch.setattr(logs, "get_job_store", lambda: SimpleNamespace(get_node_by_output_dir=get_node))
    monkeypatch.setattr(logs, "allowed_read_roots", roots)
    app = FastAPI()
    app.include_router(logs.router)
    path = tmp_path / "tool_stdout.log"
    with TestClient(app) as client:
        yield client, path, node


def poll(client, path, **params):
    response = client.get("/log-content", params={"output_dir": str(path.parent), **params})
    assert response.status_code == 200, response.text
    return response.json()


def test_writer_partial_append_and_rewrite(log_client):
    client, path, node = log_client
    def write(raw, mode):
        with path.open(mode) as fh:
            fh.write(raw)
            fh.flush()
    with ThreadPoolExecutor(max_workers=1) as writer:
        writer.submit(write, b"first\nhalf", "wb").result()
        first = poll(client, path, run_id="legacy", tool="tool")
        assert first["lines"] == ["first"]
        assert first["offset"] == 6
        assert first["partial_tail"] is True
        assert first["status"] == "RUNNING" and first["done"] is False
        assert first["encoding"] == "utf-8"
        writer.submit(write, "中文\nlast".encode(), "ab").result()
        second = poll(client, path, offset=first["offset"], file_token=first["file_token"])
        assert second["lines"] == ["half中文"]
        assert not second["reset"]  # appending to a <64-byte file isn't replacement
        assert second["partial_tail"]
        node.status = "COMPLETED"
        last = poll(client, path, offset=second["offset"], file_token=second["file_token"])
        assert first["lines"] + second["lines"] + last["lines"] == ["first", "half中文", "last"]
        assert last["offset"] == path.stat().st_size and not last["partial_tail"]
        for raw in (b"new\n", b"rewritten and longer than previous offset\n" * 4):
            writer.submit(write, raw, "wb").result()
            current = poll(client, path, offset=last["offset"], file_token=last["file_token"])
            assert current["reset"]
            assert current["lines"] == raw.decode().splitlines()
            last = current


def test_tail_and_before_align_utf8(log_client):
    client, path, node = log_client
    node.status = "COMPLETED"
    raw = "开头\n第二行\n第三行\n最后\n".encode()
    path.write_bytes(raw)
    end = len("开头\n第二行\n第三行\n".encode())
    page = poll(client, path, before=end, tail=15)
    assert page["lines"] == ["第三行"]
    assert page["start"] == len("开头\n第二行\n".encode())
    assert page["offset"] == end and page["has_more_before"]
    previous = poll(client, path, before=page["start"], tail=100)
    assert previous["lines"] == ["开头", "第二行"]
    assert previous["start"] == 0 and not previous["has_more_before"]
    # A page ending in the middle of a line never publishes a fragment.
    middle = poll(client, path, before=end - 2, tail=100)
    assert middle["lines"] == ["开头", "第二行"]
    assert middle["partial_tail"]


@pytest.mark.parametrize("params", [dict(offset=-1), dict(tail=0), dict(tail=4194305), dict(before=-1)])
def test_invalid_windows(log_client, params):
    client, path, _ = log_client
    assert client.get('/log-content', params=dict(output_dir=str(path.parent), **params)).status_code == 400


def test_busy_preserves_cursor(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b"line\n")
    original = logs.fd_helpers.open_shared_read
    def denied(p, *args, **kwargs):
        if str(p) == str(path):
            raise PermissionError("sharing violation")
        return original(p, *args, **kwargs)
    monkeypatch.setattr(logs.fd_helpers, 'open_shared_read', denied)
    result = poll(client, path, offset=3)
    assert result['busy'] and result['offset'] == 3 and result['lines'] == []


def test_bounded_read_and_disk_thread(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b"1234567\n" * 200000)
    original = os.fdopen
    reads = []
    def no_whole_file(*args):
        raise AssertionError("log must use bounded seek reads, not Path.read_bytes")
    monkeypatch.setattr(Path, "read_bytes", no_whole_file)
    class Handle:
        def __init__(self, fh): self.fh = fh
        def __enter__(self): return self
        def __exit__(self, *args): self.fh.close()
        def __getattr__(self, name): return getattr(self.fh, name)
        def read(self, n=-1):
            with pytest.raises(RuntimeError): asyncio.get_running_loop()
            assert n >= 0, 'unbounded read'
            reads.append(n)
            return self.fh.read(n)
    monkeypatch.setattr(os, 'fdopen', lambda *a, **k: Handle(original(*a, **k)))
    result = poll(client, path, tail=4096)
    assert result['lines'][-1] == '1234567'
    assert sum(reads) <= 4096 + 129  # header checked before and after the page


def test_long_line_and_replacement_character(log_client):
    client, path, _ = log_client
    path.write_bytes(b'x' * 70000)
    result = poll(client, path)
    assert result['lines'] == ['x' * 70000]
    assert result['offset'] == 70000 and not result['partial_tail']
    path.write_bytes('中文\ufffd\n'.encode())
    result = poll(client, path, offset=result['offset'], file_token=result['file_token'])
    assert result['reset'] and result['lines'] == ['中文\ufffd']


def test_cr_is_not_a_log_line_terminator(log_client):
    client, path, _ = log_client
    path.write_bytes(b'10%\r20%')
    result = poll(client, path)
    assert result['offset'] == 0 and result['lines'] == [] and result['partial_tail']
    with path.open('ab') as fh: fh.write(b'\n')
    result = poll(client, path)
    assert result['lines'] == ['10%\r20%']


def test_forced_long_line_retains_split_utf8(log_client):
    client, path, _ = log_client
    prefix = b'a' * 65537
    char = '中'.encode()
    path.write_bytes(prefix + char[:2])
    first = poll(client, path)
    assert first['offset'] == len(prefix)
    assert first['lines'] == ['a' * len(prefix)]
    with path.open('ab') as fh: fh.write(char[2:] + b'\n')
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'])
    assert second['lines'] == ['中']
    assert second['offset'] == path.stat().st_size


def test_tiny_tail_does_not_publish_a_cut_head(log_client):
    client, path, node = log_client
    node.status = 'COMPLETED'
    path.write_bytes('中文中文中文'.encode())
    result = poll(client, path, tail=5)
    assert not any('�' in line for line in result['lines'])
    assert result['lines'] == []


def test_short_read_requests_reset(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b'first\nsecond\n')
    original = os.fdopen
    class Handle:
        def __init__(self, fh): self.fh = fh
        def __enter__(self): return self
        def __exit__(self, *args): self.fh.close()
        def __getattr__(self, name): return getattr(self.fh, name)
        def read(self, n=-1):
            # Simulate a writer truncating after the prefix read and fstat.
            if self.fh.tell() == 6:
                with path.open('wb') as writer: writer.write(b'new\n')
                self.fh.seek(6)  # invalidate buffered content too
            return self.fh.read(n)
    monkeypatch.setattr(os, 'fdopen', lambda *a, **k: Handle(original(*a, **k)))
    result = poll(client, path, offset=6)
    assert result['reset'] and result['offset'] == 0 and result['lines'] == []


def test_replaced_inode_resets_even_with_identical_prefix(log_client):
    client, path, _ = log_client
    path.write_bytes(b'first\n')
    first = poll(client, path)
    replacement = path.parent / 'replacement.log'
    replacement.write_bytes(b'first\nnew\n')
    replacement.replace(path)
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'])
    assert second['reset'] and second['lines'] == ['first', 'new']


def test_opened_handle_must_match_authorized_path(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b'allowed\n')
    other = path.parent / 'different.txt'
    other.write_bytes(b'not this log\n')
    original = logs.fd_helpers.open_shared_read
    def swap(p, *args, **kwargs):
        return original(other if str(p) == str(path) else p, *args, **kwargs)
    monkeypatch.setattr(logs.fd_helpers, 'open_shared_read', swap)
    response = client.get('/log-content', params=dict(output_dir=str(path.parent)))
    assert response.status_code == 403
    assert 'not this log' not in response.text


def test_appends_after_fstat_wait_until_next_poll(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b'first\n')
    original = os.fstat
    appended = False
    def append(fd):
        nonlocal appended
        info = original(fd)
        if not appended:
            appended = True
            with path.open('ab') as writer: writer.write(b'second\n')
        return info
    monkeypatch.setattr(os, 'fstat', append)
    first = poll(client, path)
    assert first['lines'] == ['first'] and first['size'] == 6
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'])
    assert not second['reset'] and second['lines'] == ['second']


def test_long_line_escape_with_small_tail(log_client):
    client, path, _ = log_client
    path.write_bytes(b'x' * 70000)
    result = poll(client, path, tail=128)
    assert result['lines'][-1] == 'x' * 128
    assert result['offset'] == 70000 and not result['partial_tail']


@pytest.mark.parametrize('extra', [b'', b'more\n' * 20])
def test_rewrite_with_unchanged_head_resets(log_client, extra):
    client, path, _ = log_client
    head = b'header\n' * 12
    path.write_bytes(head + b'OLD\n' * 20)
    first = poll(client, path)
    raw = head + b'NEW\n' * 20 + extra
    path.write_bytes(raw)
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'])
    assert second['reset'] is True
    assert second['lines'] == raw.decode().splitlines()
    assert second['offset'] == len(raw)


def test_equal_length_rewrite_after_head_read(log_client, monkeypatch):
    client, path, _ = log_client
    path.write_bytes(b'old\n' * 40)
    first = poll(client, path)
    original = os.fdopen
    rewritten = False
    class Handle:
        def __init__(self, fh): self.fh = fh
        def __enter__(self): return self
        def __exit__(self, *args): self.fh.close()
        def __getattr__(self, name): return getattr(self.fh, name)
        def read(self, n=-1):
            nonlocal rewritten
            data = self.fh.read(n)
            if not rewritten:
                rewritten = True
                path.write_bytes(b'new\n' * 40)
            return data
    monkeypatch.setattr(os, 'fdopen', lambda *a, **k: Handle(original(*a, **k)))
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'])
    assert second['reset'] is True
    # Either return the new complete page, or request a clean retry.
    assert (second['lines'], second['offset']) in [(['new'] * 40, 160), ([], 0)]


def test_reset_tiny_tail_cursor_stays_in_new_file(log_client):
    client, path, _ = log_client
    path.write_bytes(b'x\n' * 500)
    first = poll(client, path)
    path.write_bytes(b'y' * 100)
    second = poll(client, path, offset=first['offset'], file_token=first['file_token'], tail=5)
    assert second['reset'] is True
    assert second['lines'] == []
    assert 0 <= second['offset'] <= second['size'] == 100


@pytest.mark.parametrize('moved_outside', [False, True])
def test_handle_boundary_never_resolves_swapped_name(log_client, monkeypatch, moved_outside):
    client, path, _ = log_client
    run = path.parent / 'run'
    run.mkdir()
    path = run / path.name
    path.write_bytes(b'original\n')
    other = run / 'other.txt'
    other.write_bytes(b'other file\n')
    original_handle_path = logs._handle_path
    original_resolve = Path.resolve
    resolved_after_handle = []
    handle_name = None
    def resolve(p, *args, **kwargs):
        if handle_name is not None and p == handle_name:
            resolved_after_handle.append(p)
        return original_resolve(p, *args, **kwargs)
    def swap(fd):
        nonlocal handle_name
        if moved_outside:
            path.rename(run.parent / 'outside.log')
        handle_name = original_handle_path(fd)
        handle_name.rename(run.parent / 'held.log')
        handle_name.symlink_to(other)
        return handle_name
    monkeypatch.setattr(Path, 'resolve', resolve)
    monkeypatch.setattr(logs, '_handle_path', swap)
    response = client.get('/log-content', params=dict(output_dir=str(run)))
    if moved_outside:
        assert response.status_code == 403
        assert 'original' not in response.text
    else:
        assert response.status_code == 200
        assert response.json()['lines'] == ['original']
    assert resolved_after_handle == []
