"""P5-D1: diagnostic exports are a bounded, redacted view of ONE node."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from tests.helpers.state import make_thread_store, seed_thread, state_env
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact
from topdown_agent.workspace import layout


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)


@pytest.fixture
def case(api_client, tmp_path):
    root = tmp_path / 'node'
    root.mkdir()
    (root / '.run').mkdir()
    (root / 'tool_stdout.log').write_text('ordinary log\n', encoding='utf-8')
    node = NodeFact(node_id='diag-node', root_id='diag-root', parent_node_id=None,
                    job_group_id=None, tool='tool', status='COMPLETED', output_dir=str(root))

    def save(n=node):
        async def seed():
            store = get_job_store()
            await seed_thread(store, 'diag-thread')
            await store.ensure_lineage_root('diag-root', '/unused.raw', thread_id='diag-thread')
            await store.insert_node(n)
        api_client.portal.call(seed)
    save()
    return api_client, root, node, save


def export(case, **kwargs):
    response = case[0].post('/nodes/diag-node/diagnostics', **kwargs)
    assert response.status_code == 200, response.text
    assert response.headers['content-type'] == 'application/zip'
    with ZipFile(io.BytesIO(response.content)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(files['MANIFEST.json'])
    return response, files, manifest


def skipped(manifest, reason=None):
    assert manifest['omitted']
    if reason:
        assert reason in {entry['reason'] for entry in manifest['omitted']}


def test_A1_only_node_id_and_whitelist(case, tmp_path):
    response = case[0].post('/nodes/diag-node/diagnostics', json={'path': str(tmp_path)})
    assert response.status_code == 400
    response = case[0].post('/nodes/diag-node/diagnostics?path=/etc/passwd')
    assert response.status_code == 400
    # A harmless non-whitelisted file must never even be opened.
    (case[1] / 'settings.json').write_text(json.dumps({'value': 'FORBIDDEN-CONFIG'}))
    _, files, _ = export(case)
    assert b'FORBIDDEN-CONFIG' not in b''.join(files.values())
    assert case[0].post('/nodes/missing/diagnostics').status_code == 404


def test_body_is_refused_without_being_read(case):
    # declared length: refused from the header alone
    assert case[0].post('/nodes/diag-node/diagnostics', content=b'x' * 4096).status_code == 400

    # chunked: the check stops at the first non-empty chunk, however many follow
    import asyncio
    from topdown_agent.api.diagnostics import _has_body

    pulled = []

    class Fake:
        headers = {}

        async def stream(self):
            for i in range(50):          # 50 x 1 MB, as a 50 MB chunked upload
                pulled.append(i)
                yield b'x' * 1_000_000
            yield b''

    assert asyncio.run(_has_body(Fake())) is True
    assert pulled == [0]

    class Empty:
        headers = {}

        async def stream(self):
            yield b''

    assert asyncio.run(_has_body(Empty())) is False
    # an empty body still exports
    export(case)


@pytest.mark.parametrize('location', ['outside', 'other-session'], ids=['A2', 'A2prime'])
def test_A2_links_cannot_cross_node_boundary(case, tmp_path, location):
    target = tmp_path / location
    target.mkdir()
    (target / 'log').write_text('FOREIGN-CONTENT')
    path = case[1] / 'tool_stdout.log'
    path.rename(case[1] / 'old.log')
    path.symlink_to(target / 'log')
    _, files, manifest = export(case)
    assert b'FOREIGN-CONTENT' not in b''.join(files.values())
    skipped(manifest)


def test_A3_server_owns_temp_and_cleans_after_response(case, tmp_path):
    response, _, _ = export(case)
    assert 'attachment;' in response.headers['content-disposition']
    assert not list((tmp_path / 'tmp').glob('diag-*'))
    assert case[0].post('/nodes/diag-node/diagnostics', json={'output_path': str(tmp_path / 'evil.zip')}).status_code == 400
    assert not (tmp_path / 'evil.zip').exists()


def test_A4_names_are_portable_and_collision_free(case):
    export(case)
    from topdown_agent.api.diagnostics import archive_name
    values = ['../escape', '/absolute', 'C:\\evil:ads', 'CON', 'NUL.txt', 'x. ', '中' * 210 + '.json']
    names = [archive_name(v) for v in values]
    for name in names:
        assert len(name) <= 200
        assert not any(x in name for x in ['..', '\\', ':'])
        assert not name.startswith('/') and not name.endswith((' ', '.'))
        assert name.split('.')[0].upper() not in {'CON', 'NUL'}
    assert len(names) == len(set(names))


def test_A5_bounded_logs_and_entries(case):
    (case[1] / 'tool_stdout.log').write_bytes(b'HEAD\n' + b'x' * (3 * 1024 * 1024) + b'\nTAIL')
    _, files, manifest = export(case)
    log = next(value for name, value in files.items() if name.startswith('logs/'))
    assert len(log) <= 1_153_433 and b'HEAD' in log and b'TAIL' in log
    assert any(entry['truncated'] for entry in manifest['entries'])
    skipped(manifest, 'truncated')
    assert len(b''.join(files.values())) <= 20 * 1024 * 1024


def test_A6_structured_secret_values_and_paths(case):
    (case[1] / '.run' / 'execution.json').write_text(json.dumps({
        'params': {'ApiToken': 'FAKE-STRUCTURED-SECRET', 'license': 'FAKE-LICENSE'},
        'argv': ['tool', '--password', 'FAKE-ARGV-SECRET'],
        'environment': {'INNOCENT_NAME': 'FAKE-ENV-VALUE'},
        'providers': {'url': 'FAKE-PROVIDER-CONFIG'},
        'cwd': '/home/private-user/work'}))
    _, files, manifest = export(case)
    all_bytes = b''.join(files.values())
    for value in [b'FAKE-STRUCTURED-SECRET', b'FAKE-LICENSE', b'FAKE-ARGV-SECRET', b'FAKE-ENV-VALUE', b'FAKE-PROVIDER-CONFIG', b'/home/private-user']:
        assert value not in all_bytes
    assert all(entry['redacted'] for entry in manifest['entries'])


def test_A7_log_secrets_are_scanned(case):
    secrets = ['sk-fake012345678901234567890', 'ghp_fake012345678901234567890', 'AKIAFAKE012345678901', 'FAKE-BEARER-TOKEN', 'FAKE-ASSIGNMENT']
    (case[1] / 'tool_stdout.log').write_text('\n'.join(secrets[:3] + ['Authorization: Bearer ' + secrets[3], 'key=' + secrets[4]]))
    _, files, manifest = export(case)
    for secret in secrets:
        assert secret.encode() not in b''.join(files.values())
    assert manifest['redaction_count'] >= len(secrets)


def test_A8_alias_uses_origin_and_reports_missing(case):
    origin = NodeFact(node_id='origin', root_id='diag-root', parent_node_id=None, job_group_id=None,
                      tool='tool', output_dir=str(case[1]), status='COMPLETED')
    case[3](origin)
    alias = NodeFact(node_id='alias', root_id='diag-root', parent_node_id=None, job_group_id=None,
                     tool='tool', status='COMPLETED', metadata={'reused_from': 'origin'})
    case[3](alias)
    response = case[0].post('/nodes/alias/diagnostics')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert json.loads(archive.read('MANIFEST.json'))['origin_node_id'] == 'origin'
        assert any(n.startswith('logs/') for n in archive.namelist())
    case[1].rename(case[1].with_name('gone'))
    response = case[0].post('/nodes/alias/diagnostics')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        skipped(json.loads(archive.read('MANIFEST.json')), 'origin_missing')


def test_A9_open_handle_boundary_wins_over_names(case, tmp_path, monkeypatch):
    from topdown_agent.api import workspace_file
    foreign = tmp_path / 'foreign.log'
    foreign.write_text('FOREIGN-CONTENT')
    # Model Windows GetFinalPathNameByHandleW resolving an intermediate junction
    # changed after the pathname check, without relying on Linux junction support.
    monkeypatch.setattr(workspace_file, '_handle_path', lambda fd: foreign)
    _, files, manifest = export(case)
    assert not any(n.startswith('logs/') for n in files)
    skipped(manifest, 'out_of_node_dir')


def test_A10_long_chinese_paths(case):
    root = case[1]
    long_root = root / ('目录' * 35) / ('运行' * 35)
    long_root.mkdir(parents=True)
    (long_root / 'tool_stdout.log').write_text('中文日志\n', encoding='utf-8')
    other = NodeFact(node_id='long', root_id='diag-root', parent_node_id=None, job_group_id=None,
                     tool='tool', output_dir=str(long_root), status='COMPLETED')
    case[3](other)
    response = case[0].post('/nodes/long/diagnostics')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert any('中文日志' in archive.read(n).decode() for n in archive.namelist())


def test_A11_hardlinks_are_never_collected(case, tmp_path):
    source = tmp_path / 'owned-private.log'
    source.write_text('HARDLINK-PRIVATE-CONTENT')
    log = case[1] / 'tool_stdout.log'
    log.rename(case[1] / 'previous.log')
    os.link(source, log)
    assert log.stat().st_nlink > 1  # E2: same-user Linux hardlinks are real.
    _, files, manifest = export(case)
    assert b'HARDLINK-PRIVATE-CONTENT' not in b''.join(files.values())
    skipped(manifest, 'hardlink')


def test_A5_timeout_returns_written_failure(case, monkeypatch):
    from topdown_agent.api import diagnostics
    monkeypatch.setattr(diagnostics, 'TIME_LIMIT', 0)
    response = case[0].post('/nodes/diag-node/diagnostics')
    assert response.status_code == 504
    assert '超时' in response.json()['detail']


def test_A5_concurrent_export_returns_429(case, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from topdown_agent.api import diagnostics
    entered, release = threading.Event(), threading.Event()
    build = diagnostics._build

    def held(*args):
        if entered.is_set():
            return build(*args)
        entered.set()
        assert release.wait(10)
        return build(*args)

    monkeypatch.setattr(diagnostics, '_build', held)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(export, case)
        try:
            assert entered.wait(5)
            assert case[0].post('/nodes/diag-node/diagnostics').status_code == 429
        finally:
            release.set()
        first.result(timeout=15)
    export(case)  # lock released after download


def test_A5_package_limit_is_enforced(case, monkeypatch):
    from topdown_agent.api import diagnostics
    monkeypatch.setattr(diagnostics, 'PACKAGE_BYTES', 600 * 1024)
    import base64
    noisy = base64.b64encode(os.urandom(900 * 1024))
    (case[1] / 'tool_stdout.log').write_bytes(b'\n'.join(noisy[i:i + 120] for i in range(0, len(noisy), 120)))
    response = case[0].post('/nodes/diag-node/diagnostics')
    assert response.status_code == 413
    assert '包体过大' in response.text


@pytest.mark.parametrize('kind', ['parent_alias', 'junction'])
def test_A2_parent_alias_and_windows_intermediate_junction(case, tmp_path, monkeypatch, kind):
    from topdown_agent.api import diagnostics
    if kind == 'parent_alias':
        alias = tmp_path / 'alias'
        alias.symlink_to(tmp_path, target_is_directory=True)
        node = NodeFact(node_id='parent-alias', root_id='diag-root', parent_node_id=None,
                        job_group_id=None, tool='tool', output_dir=str(alias / 'node'))
        case[3](node)
        response = case[0].post('/nodes/parent-alias/diagnostics')
    else:
        (case[1] / '.run' / 'facts.json').write_text('{"foreign":"PRIVATE-JUNCTION"}')
        original = diagnostics.is_link_or_junction
        monkeypatch.setattr(diagnostics, 'is_link_or_junction', lambda p: Path(p).name == '.run' or original(p))
        response = case[0].post('/nodes/diag-node/diagnostics')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        manifest = json.loads(archive.read('MANIFEST.json'))
        skipped(manifest, 'link_outside')
        if kind == 'parent_alias':
            assert not any(n.startswith('logs/') for n in archive.namelist())
        assert b'PRIVATE-JUNCTION' not in b''.join(archive.read(n) for n in archive.namelist())


def test_A9_lstat_fstat_identity_change(case, monkeypatch):
    from topdown_agent.api import diagnostics
    original = diagnostics._open_source
    changed = False

    def replaced(path):
        nonlocal changed
        if Path(path).name == 'tool_stdout.log' and not changed:
            changed = True
            Path(path).rename(case[1] / 'old-inode.log')
            Path(path).write_text('REPLACEMENT-CONTENT')
        return original(path)

    monkeypatch.setattr(diagnostics, '_open_source', replaced)
    _, files, manifest = export(case)
    assert changed and b'REPLACEMENT-CONTENT' not in b''.join(files.values())
    skipped(manifest, 'changed')


def test_A11_windows_nlink_model(case, monkeypatch):
    from types import SimpleNamespace
    from topdown_agent.api import diagnostics
    original = diagnostics.os.fstat

    def linked(fd):
        info = original(fd)
        # Model NTFS fstat reporting more than one name for an otherwise ordinary file.
        return SimpleNamespace(st_dev=info.st_dev, st_ino=info.st_ino, st_size=info.st_size,
                               st_mode=info.st_mode, st_nlink=2)

    monkeypatch.setattr(diagnostics.os, 'fstat', linked)
    _, files, manifest = export(case)
    assert not any(n.startswith('logs/') for n in files)
    skipped(manifest, 'hardlink')


def test_metadata_is_recorded_not_recomputed(case):
    record = {'template': {'threads': 4}, 'graph': {'threads': 8}, 'effective': {'threads': 2},
              'by': {'threads': 'user'}, 'overrides': [{'k': 'threads', 'from': 8, 'to': 2, 'reason': 'RESOURCE_CAP'}]}
    async def seed():
        store = get_job_store()
        await seed_thread(store, 'diag-thread')
        await store.create_run(run_id='run-diag', thread_id='diag-thread', panel='bottom-up', tab_id='tab',
                               job_group_id='group', plan={'steps': [{'id': 'step', 'tool': 'tool', 'params': {'threads': 8}}, {'id': 'other'}]})
        await store.insert_node(NodeFact(node_id='recorded', root_id='diag-root', parent_node_id=None,
                                        job_group_id='group', tool='tool', output_dir=str(case[1]),
                                        metadata={'param_record': record, 'workflow_step_id': 'step[one]'}))
    case[0].portal.call(seed)
    response = case[0].post('/nodes/recorded/diagnostics')
    assert response.status_code == 200
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert json.loads(archive.read('params.json')) == record
        run = json.loads(archive.read('run.json'))
        assert run['run']['state'] == 'QUEUED' and isinstance(run['run']['rev'], int)
        assert run['plan_step'] == [{'id': 'step', 'tool': 'tool', 'params': {'threads': 8}}]


def test_A6_zip_names_cannot_leak_secret_tool_names(case):
    tool = 'sk-fake012345678901234567890'
    (case[1] / f'{tool}_stdout.log').write_text('normal')
    case[3](NodeFact(node_id='secret-name', root_id='diag-root', parent_node_id=None,
                    job_group_id=None, tool=tool, output_dir=str(case[1])))
    response = case[0].post('/nodes/secret-name/diagnostics')
    assert response.status_code == 200
    assert tool.encode() not in response.content  # zip names are not compressed


def test_A3_disposition_uses_rfc5987(case):
    response, _, _ = export(case)
    assert "filename*=UTF-8''" in response.headers['content-disposition']


def test_A5_artifact_fields_are_reduced_before_413(case, monkeypatch):
    from topdown_agent.api import diagnostics
    monkeypatch.setattr(diagnostics, 'PACKAGE_BYTES', 600 * 1024)
    (case[1] / '.run' / 'manifest-run.json').write_text(json.dumps({
        'outputs': [{'sha256': 'a' * 64, 'path': 'x' * (100 * 1024), 'bytes': 123}]}))
    _, files, manifest = export(case)
    artifacts = json.loads(files['artifacts.json'])
    assert artifacts == {'outputs': [{'sha256': 'a' * 64}]}
    skipped(manifest, 'artifact_fields_omitted')


def test_A3_cleanup_refuses_unowned_files(case, tmp_path):
    from topdown_agent.api import diagnostics
    forged = tmp_path / 'tmp' / 'diag-not-owned' / 'bundle.zip'
    forged.parent.mkdir(parents=True)
    forged.write_bytes(b'USER-FILE')
    with pytest.raises(ValueError, match='not owned'):
        diagnostics._cleanup(forged)
    assert forged.read_bytes() == b'USER-FILE'


def test_A6_free_text_flags_and_uncommon_absolute_roots(case):
    private_path = '/uncommon-volume/customer-private/input.raw'
    (case[1] / 'tool_stdout.log').write_text(f'input {private_path}\n--api-key FAKE-FLAG-SECRET\n')
    (case[1] / '.run' / 'execution.json').write_text(json.dumps({'input': private_path}))
    _, files, _ = export(case)
    output = b''.join(files.values())
    assert private_path.encode() not in output
    assert b'FAKE-FLAG-SECRET' not in output


@pytest.mark.parametrize('value', [
    '%2Fhome%2Ffakeuser%2Fprivate.txt',
    '%252Fhome%252Ffakeuser%252Fprivate.txt',
    'relative/fakeuser/file.txt', r'C:\Users\fakeuser\x',
    r'\\server\share\Users\fakeuser\x', '--input=relative/fakeuser/file.txt',
])
def test_fix1_structured_paths(case, monkeypatch, value):
    monkeypatch.setenv('USER', 'fakeuser')
    monkeypatch.setenv('USERNAME', 'fakeuser')
    (case[1] / '.run' / 'execution.json').write_text(json.dumps({
        'argv': [value], 'params': {'input': value}}))
    _, files, _ = export(case)
    assert b'fakeuser' not in b''.join(files.values())


@pytest.mark.parametrize('kind', ['deep', 'near_limit', 'metadata', 'escaped_metadata', 'tool_version'])
def test_fix1_memory_and_output_bounds(case, monkeypatch, kind):
    import time
    import tracemalloc
    from topdown_agent.api import diagnostics as d
    metadata = {}
    if kind == 'deep':
        raw = '[' * 100 + ','.join('0' for _ in range(20000)) + ']' * 100
    elif kind == 'near_limit':
        raw = '[' + ','.join('0.123456789' for _ in range(170000)) + ']'
    elif kind == 'tool_version':
        raw = '{}'
        case[2].metadata = {'tool_version': ['x' * 1024] * 10000}
    elif kind == 'metadata':
        raw = '{}'
        metadata = {'params.json': ['x' * 1024] * 10000}
    else:
        raw = '{}'
        metadata = {'params.json': {'value': '\x01' * (d.TEXT_BYTES - 64)}}
    (case[1] / '.run' / 'facts.json').write_text(raw)
    tracemalloc.start()
    try:
        spool, _ = d._build(case[2], case[2], metadata, time.monotonic() + 60)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    try:
        with ZipFile(spool) as archive:
            manifest = json.loads(archive.read('MANIFEST.json'))
            assert sum(i.file_size for i in archive.infolist()) <= d.PACKAGE_BYTES
            assert all(i.file_size <= d.TEXT_BYTES for i in archive.infolist())
            if kind == 'deep':
                assert 'facts.json' in archive.namelist(), 'compact deep JSON should fit'
            else:
                skipped(manifest, 'text_too_large')
        assert peak < d.PACKAGE_BYTES, f'peak memory {peak} exceeds {d.PACKAGE_BYTES}'
    finally:
        d._cleanup(spool)


@pytest.mark.parametrize('unc', [False, True])
@pytest.mark.parametrize('outside', [False, True])
def test_fix1_windows_prefixed_handle_containment(case, monkeypatch, unc, outside):
    import time
    from pathlib import PureWindowsPath
    from topdown_agent.api import diagnostics as d
    from topdown_agent.path_bounds import str_within
    actual = case[1] / 'tool_stdout.log'
    prefix = r'\\?\UNC\server\share' if unc else r'\\?\C:'
    plain = r'\\server\share' if unc else 'C:'

    class WindowsPath(PureWindowsPath):
        def stat(self):
            return actual.stat()
        lstat = stat

    root = WindowsPath(prefix + '\\' + '目录' * 140)
    path = root / 'tool_stdout.log'
    real = PureWindowsPath(plain + '\\' + '目录' * 140 + ('-outside' if outside else '')) / path.name
    monkeypatch.setattr(d, '_boundary', lambda *args: None)  # filesystem checks tested separately
    monkeypatch.setattr(d, '_open_source', lambda *args: actual.open('rb'))
    monkeypatch.setattr(d.workspace_file, '_handle_path', lambda fd: real)
    monkeypatch.setattr(d, 'str_within', lambda a, b: str_within(a, b, windows=True))
    if outside:
        with pytest.raises(d.Omitted, match='out_of_node_dir'):
            d._read(root, path, True, time.monotonic() + 60)
    else:
        assert d._read(root, path, True, time.monotonic() + 60)[0] == 'ordinary log\n'


def test_fix1_delete_refused_during_export(case, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate, session_delete as sd
    entered, release = threading.Event(), threading.Event()
    original_build = d._build
    changed = []

    def held(*args):
        entered.set()
        assert release.wait(15)
        return original_build(*args)

    async def collect(*args, **kwargs):
        return SimpleNamespace(blockers=[])

    async def pending(*args):
        changed.append('pending')

    async def flow(*args):
        changed.append('deleted')
        return sd.Outcome('deleted', 'diag-thread')

    monkeypatch.setattr(d, '_build', held)
    monkeypatch.setattr(sd.sd, 'is_valid_thread_id', lambda _: True)
    monkeypatch.setattr(sd.sd, 'collect', collect)
    monkeypatch.setattr(sd.sd, 'mark_pending', pending)
    monkeypatch.setattr(sd, '_flow', flow)

    async def attempt():
        try:
            await sd.delete(sd.Services(get_job_store()), 'diag-thread')
        except sd.DeletionRefused as exc:
            return exc.code, exc.message
        return 'deleted', ''

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(export, case)
            try:
                assert entered.wait(5)
                code, message = case[0].portal.call(attempt)
                assert code == 'DIAGNOSTIC_EXPORT_ACTIVE'
                assert '诊断包' in message and '重试' in message
                assert changed == []
            finally:
                release.set()
            future.result(timeout=15)
        assert case[0].portal.call(attempt)[0] == 'deleted'
    finally:
        deletion_gate.clear()


@pytest.mark.parametrize('phase', ['build', 'send'])
def test_fix1_cancel_disconnect_cleanup_and_lease(case, monkeypatch, tmp_path, phase):
    import asyncio
    import threading
    from starlette.requests import Request
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate
    original_build = d._build
    entered, release = threading.Event(), threading.Event()

    def held(*args):
        entered.set()
        assert release.wait(15)
        return original_build(*args)

    async def scenario():
        async def receive():
            return {'type': 'http.request', 'body': b'', 'more_body': False}
        scope = {'type': 'http', 'method': 'POST', 'path': '/nodes/diag-node/diagnostics',
                 'query_string': b'', 'headers': [], 'asgi': {'spec_version': '2.4'}}
        if phase == 'build':
            task = asyncio.create_task(d.diagnostics('diag-node', Request(scope, receive)))
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                task.cancel()
                await asyncio.sleep(0.02)
                task.cancel()
                await asyncio.sleep(0.02)
                assert task.done(), 'cancellation must not wait for blocked filesystem I/O'
                deletion_gate.mark('diag-thread')
                deletion_gate.unmark('diag-thread')
            finally:
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
        else:
            response = await d.diagnostics('diag-node', Request(scope, receive))
            response.chunk_size = 64
            sent = []

            async def send(message):
                deletion_gate.mark('diag-thread')
                deletion_gate.unmark('diag-thread')
                sent.append(message)
                if message['type'] == 'http.response.body':
                    raise OSError('client disconnected')

            with pytest.raises(OSError, match='client disconnected'):
                await response(scope, receive, send)
            headers = dict(sent[0]['headers'])
            bodies = [m for m in sent if m['type'] == 'http.response.body']
            assert int(headers[b'content-length']) > sum(len(m['body']) for m in bodies)
            assert all(m['more_body'] for m in bodies), 'partial zip cannot signal completion'
        deletion_gate.mark('diag-thread')  # cleanup released the lease
        deletion_gate.unmark('diag-thread')
        assert 'diag-node' not in d._active
        if phase == 'build':
            await asyncio.wait_for(asyncio.gather(*list(d._background)), 2)
        assert not d._owned_spools

    if phase == 'build':
        monkeypatch.setattr(d, '_build', held)
    try:
        case[0].portal.call(scenario)
        assert not list((tmp_path / 'tmp').glob('diag-*'))
    finally:
        release.set()
        deletion_gate.clear()


def test_fix1_each_metadata_entry_checks_deadline(case, monkeypatch):
    from topdown_agent.api import diagnostics as d
    clock = [0.0]
    original = d._json

    def serialize(value):
        result = original(value)
        clock[0] += 2
        return result

    monkeypatch.setattr(d.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(d, '_json', serialize)
    spool, _ = d._build(case[2], case[2], {'first.json': {}, 'second.json': {}}, 1.0)
    try:
        with ZipFile(spool) as archive:
            assert 'second.json' not in archive.namelist()
            manifest = json.loads(archive.read('MANIFEST.json'))
            assert any(x['orig'] == 'second.json' and x['reason'] == 'timeout' for x in manifest['omitted'])
    finally:
        d._cleanup(spool)


def test_fix2_slow_send_allows_delete(case, monkeypatch):
    import asyncio
    from starlette.requests import Request
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate as gate

    from types import SimpleNamespace
    from topdown_agent.runtime import session_delete as sd
    async def collect(*args, **kwargs):
        return SimpleNamespace(blockers=[])
    async def pending(*args):
        pass
    async def flow(*args):
        return sd.Outcome('deleted', 'diag-thread')
    monkeypatch.setattr(sd.sd, 'is_valid_thread_id', lambda _: True)
    monkeypatch.setattr(sd.sd, 'collect', collect)
    monkeypatch.setattr(sd.sd, 'mark_pending', pending)
    monkeypatch.setattr(sd, '_flow', flow)

    async def scenario():
        scope = {'type': 'http', 'method': 'POST', 'query_string': b'', 'headers': []}
        async def receive():
            return {'type': 'http.request', 'body': b''}
        response = await d.diagnostics('diag-node', Request(scope, receive))
        entered, unblock = asyncio.Event(), asyncio.Event()
        async def send(message):
            entered.set()
            await unblock.wait()
        task = asyncio.create_task(response(scope, receive, send))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            outcome = await sd.delete(sd.Services(get_job_store()), 'diag-thread')
            assert outcome.status == 'deleted'
        finally:
            unblock.set()
            await task
            gate.clear()
        assert not d._owned_spools
    case[0].portal.call(scenario)


@pytest.mark.parametrize('blocked_at', ['collect', 'zip'])
def test_fix2_collection_timeout_releases_and_cleans_late_result(case, tmp_path, monkeypatch, blocked_at):
    import asyncio
    import threading
    from fastapi import HTTPException
    from starlette.requests import Request
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate as gate
    entered, unblock, ended = threading.Event(), threading.Event(), threading.Event()
    original = d._build if blocked_at == 'collect' else d.ZipFile.writestr
    def held(*args, **kwargs):
        entered.set()
        assert unblock.wait(5)
        return original(*args, **kwargs)
    original_cleanup = d._cleanup
    def cleanup(spool):
        original_cleanup(spool)
        ended.set()
    if blocked_at == 'collect':
        monkeypatch.setattr(d, '_build', held)
    else:
        monkeypatch.setattr(d.ZipFile, 'writestr', held)
    monkeypatch.setattr(d, '_cleanup', cleanup)
    monkeypatch.setattr(d, 'TIME_LIMIT', 0.1)
    async def scenario():
        scope = {'type': 'http', 'method': 'POST', 'query_string': b'', 'headers': []}
        async def receive():
            return {'type': 'http.request', 'body': b''}
        task = asyncio.create_task(d.diagnostics('diag-node', Request(scope, receive)))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            done, _ = await asyncio.wait({task}, timeout=0.5)
            assert task in done, 'collection exceeded hard deadline'
            with pytest.raises(HTTPException) as exc:
                task.result()
            assert exc.value.status_code == 504
            assert '超时' in str(exc.value.detail)
            gate.mark('diag-thread')
            gate.unmark('diag-thread')
        finally:
            unblock.set()
            result = await asyncio.gather(task, return_exceptions=True)
            if isinstance(result[0], d.DiagnosticResponse):
                d._cleanup(result[0].spool)
                for release in getattr(result[0], 'leases', ()):
                    release()
                d._active.discard('diag-node')
            gate.clear()
        await asyncio.wait_for(asyncio.gather(*list(d._background)), 2)
        if blocked_at == 'zip':
            assert ended.is_set()  # An existing spool must still be cleaned.
        assert not d._owned_spools
    case[0].portal.call(scenario)
    assert not list((tmp_path / 'tmp').glob('diag-*'))


def test_fix2_expired_lease_allows_delete(monkeypatch):
    from topdown_agent.runtime import deletion_gate as gate
    from types import SimpleNamespace
    clock = [0.0]
    monkeypatch.setattr(gate, 'time', SimpleNamespace(monotonic=lambda: clock[0]), raising=False)
    release = gate.acquire_diagnostic_read('expiry-thread')
    try:
        with pytest.raises(gate.DiagnosticExportActive):
            gate.mark('expiry-thread')
        clock[0] = 121.0
        gate.mark('expiry-thread')
        gate.unmark('expiry-thread')
        fresh = gate.acquire_diagnostic_read('expiry-thread')
        release()
        with pytest.raises(gate.DiagnosticExportActive):
            gate.mark('expiry-thread')
        fresh()
        gate.mark('expiry-thread')
    finally:
        release()
        gate.clear()


@pytest.mark.parametrize('cancel', [False, True])
def test_fix2_drain_bounded_and_cancel_propagates(case, monkeypatch, cancel):
    import asyncio
    from topdown_agent.api import diagnostics as d
    monkeypatch.setattr(d, 'DRAIN_LIMIT', 0.02, raising=False)
    async def scenario():
        unblock = asyncio.Event()
        worker = asyncio.create_task(unblock.wait())
        waiter = asyncio.create_task(d._drain(worker))
        try:
            await asyncio.sleep(0)
            if cancel:
                waiter.cancel()
                await asyncio.sleep(0)
                waiter.cancel()
            done, _ = await asyncio.wait({waiter}, timeout=0.2)
            assert waiter in done, 'cleanup drain ignored deadline or repeated cancellation'
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    waiter.result()
            else:
                assert waiter.result() is None
            assert not worker.done(), 'cleanup owner must survive request cancellation'
        finally:
            unblock.set()
            await asyncio.gather(worker, waiter, return_exceptions=True)
    case[0].portal.call(scenario)


def test_fix3_windows_source_shares_delete(case, monkeypatch):
    import ctypes
    import sys
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock
    from topdown_agent.api import diagnostics as d

    path = case[1] / 'tool_stdout.log'
    handle = 0x1234567887654321 if ctypes.sizeof(ctypes.c_void_p) == 8 else 0x12345678
    create = Mock(return_value=handle)
    close = Mock(return_value=1)
    kernel = SimpleNamespace(CreateFileW=create, CloseHandle=close)
    loader = Mock(return_value=kernel)
    convert = Mock(side_effect=lambda h, flags: os.open(path, os.O_RDONLY))
    monkeypatch.setattr(ctypes, 'WinDLL', loader, raising=False)
    monkeypatch.setitem(sys.modules, 'msvcrt', SimpleNamespace(open_osfhandle=convert))
    # Change only this module's platform view; pathlib and pytest stay native.
    monkeypatch.setattr(d, 'os', SimpleNamespace(**{**vars(os), 'name': 'nt', 'O_BINARY': 0x8000}))
    assert d._read(case[1], path, True, time.monotonic() + 60)[0] == 'ordinary log\n'
    assert create.call_count == 1, 'source bypassed Windows shared opening'
    assert create.call_args.args == (str(path), 0x80000000, 0x7, None, 3, 0x80, None)
    assert len(create.argtypes) == 7
    assert create.restype is ctypes.c_void_p
    assert create.argtypes[-1] is ctypes.c_void_p
    assert close.argtypes == [ctypes.c_void_p]
    assert close.restype is not None
    assert convert.call_args.args == (handle, os.O_RDONLY | 0x8000)
    close.assert_not_called()  # fdopen owns the handle after successful conversion


async def _move_diag_node(store, tid: str, root: Path) -> None:
    """The seeded diagnostic node now belongs to ``tid`` and has ``root`` as its output dir."""
    async with store.transaction() as db:
        await db.execute('UPDATE lineage_roots SET thread_id = ? WHERE root_id = ?', (tid, 'diag-root'))
        async with db.execute("SELECT r.abs_path FROM nodes n JOIN roots r ON r.root_id = n.output_root_id "
                              "WHERE n.node_id = 'diag-node'") as cur:
            (base,) = await cur.fetchone()
        await db.execute('UPDATE nodes SET output_rel = ? WHERE node_id = ?',
                         (os.path.relpath(root, base), 'diag-node'))


@pytest.mark.parametrize('ending', ['cancel', 'timeout'])
def test_fix3_stop_closes_source_and_real_delete(case, tmp_path, monkeypatch, ending):
    import asyncio
    import threading
    from fastapi import HTTPException
    from starlette.requests import Request
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate as gate, session_delete as sd

    tid = '33333333-3333-3333-3333-333333333333'
    root = tmp_path / layout.PRODUCT_RUNS_DIR / 'run-diag'
    root.parent.mkdir(parents=True)
    case[1].rename(root)
    source = root / '.run' / 'facts.json'
    source.write_text(json.dumps({'text': 'x' * (1536 * 1024)}))
    entered, resume, finish, closed = (threading.Event() for _ in range(4))
    sizes = []
    streams = []
    original_fdopen = os.fdopen
    source_identity = (source.stat().st_dev, source.stat().st_ino)

    class ObservedRead:
        def __init__(self, stream):
            self.stream = stream
        def __getattr__(self, name):
            return getattr(self.stream, name)
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.stream.close()
            closed.set()
        def read(self, size=-1):
            sizes.append(size)
            data = self.stream.read(size)
            if len(sizes) == 1:
                entered.set()
                assert resume.wait(10)
            else:
                # An extra read after cancellation holds the actual fd open.
                assert finish.wait(10)
            return data

    def observe(fd, *args, **kwargs):
        stream = original_fdopen(fd, *args, **kwargs)
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) == source_identity:
            streams.append(stream)
            return ObservedRead(stream)
        return stream

    monkeypatch.setattr(d.os, 'fdopen', observe)
    if ending == 'timeout':
        monkeypatch.setattr(d, 'TIME_LIMIT', 0.3)

    async def scenario():
        threads = await make_thread_store(tmp_path)
        await threads.close()
        store = get_job_store()
        await seed_thread(store, tid)
        await _move_diag_node(store, tid, root)
        scope = {'type': 'http', 'method': 'POST', 'query_string': b'', 'headers': []}
        async def receive():
            return {'type': 'http.request', 'body': b''}
        task = asyncio.create_task(d.diagnostics('diag-node', Request(scope, receive)))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert not streams[0].closed
            if ending == 'cancel':
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(HTTPException) as exc:
                    await asyncio.wait_for(task, 2)
                assert exc.value.status_code == 504
            # Real inventory, database deletion, cleanup queue, and file removal.
            # Every owned output is under this test's temporary directory.
            assert source.resolve().is_relative_to(tmp_path.resolve())
            outcome = await sd.delete(sd.Services(store, inline_wait=5), tid)
            assert outcome.status == 'deleted', outcome
            assert outcome.files_left == 0 and not outcome.refused
            assert not source.exists() and not root.exists()
            assert await store.get_node('diag-node') is None
            resume.set()
            assert await asyncio.to_thread(closed.wait, 1), 'source handle still open after one block'
            assert sizes == [1024 * 1024], f'read must stop within one 1 MiB block: {sizes}'
            assert streams[0].closed
        finally:
            resume.set()
            finish.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.wait_for(asyncio.gather(*list(d._background)), 3)
            gate.clear()
        assert not d._owned_spools
    case[0].portal.call(scenario)


# ---- P5-D1 fix round 4 ------------------------------------------------------

@pytest.fixture
def fake_user(monkeypatch):
    def set_user(name):
        for var in ('USERPROFILE', 'LOGNAME', 'LNAME'):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv('USER', name)
        monkeypatch.setenv('USERNAME', name)
        monkeypatch.setenv('HOME', '/home/' + name)
    return set_user


def _package_text(files):
    return b''.join(files.values()).decode('utf-8', 'replace')


@pytest.mark.parametrize('line,secret', [
    ('Authorization: Basic RkFLRUJBU0lDMDAwNQ==', 'RkFLRUJBU0lDMDAwNQ=='),
    ('Authorization: Token FAKETOKSCHEME0005', 'FAKETOKSCHEME0005'),
    ('Proxy-Authorization: Digest username="u", response="FAKEDIGEST0006"', 'FAKEDIGEST0006'),
    ('{"Authorization": "Basic FAKEJSONAUTH0007"}', 'FAKEJSONAUTH0007'),
    ('Authorization: Bearer FAKEBEARER0004', 'FAKEBEARER0004'),
    ('Cookie: session=FAKECOOKIE0008; other=1', 'FAKECOOKIE0008'),
])
def test_fix4_B1_credential_headers_are_replaced_whole(case, line, secret):
    (case[1] / 'tool_stdout.log').write_text(f'before\n{line}\nafter\n')
    (case[1] / '.run' / 'status.json').write_text(json.dumps({'message': line}))
    _, files, manifest = export(case)
    assert secret not in _package_text(files)
    assert b'before' in files['logs/tool_stdout.log'] and b'after' in files['logs/tool_stdout.log']


def _nul_log(case, body):
    (case[1] / 'tool_stdout.log').write_bytes(body)


MARKERS = ['fakeuser_zq', 'FAKENUL0001', 'FAKENUL0002', 'FAKENUL0003']
NUL_TEXT = ('start of tool output\nreading /home/fakeuser_zq/data.raw\npassword=FAKENUL0001\n'
            'Authorization: Bearer FAKENUL0002\nsk-FAKENUL0003xyz\n')


def test_fix4_B2_stray_nul_is_binary_not_utf16(case, fake_user):
    fake_user('fakeuser_zq')
    body = b'\x00\n' + NUL_TEXT.encode()
    _nul_log(case, body + (b'\n' if len(body) % 2 else b''))
    _, files, manifest = export(case)
    assert 'logs/tool_stdout.log' not in files
    reasons = {(e['orig'], e['reason'], e['status']) for e in manifest['omitted']}
    assert ('tool_stdout.log', 'binary_uncertain', '已跳过（无法可靠脱敏）') in reasons
    assert not any(e['name'].startswith('logs/') for e in manifest['entries'])
    for blob in (files[n] for n in files):
        for marker in MARKERS:
            assert marker.encode() not in blob
            assert marker.encode('utf-16-be') not in blob and marker.encode('utf-16-le') not in blob


@pytest.mark.parametrize('codec', ['utf-16-le', 'utf-16-be', 'utf-16'])
def test_fix4_B2_real_utf16_is_decoded_then_redacted(case, fake_user, codec):
    fake_user('fakeuser_zq')
    _nul_log(case, NUL_TEXT.encode(codec))
    _, files, manifest = export(case)
    text = files['logs/tool_stdout.log'].decode('utf-8')
    assert 'start of tool output' in text
    for marker in MARKERS:
        assert marker not in text
    assert manifest['entries'][[e['name'] for e in manifest['entries']].index('logs/tool_stdout.log')]['redacted'] is True


PATHS = [
    '/home/{u}/data/run1.raw', 'C:\\Users\\{u}\\Documents\\x.raw', 'C:/USERS/{U}/x.raw',
    '\\\\fileserver\\share\\Users\\{u}\\x.raw', '\\\\?\\C:\\Users\\{u}\\x.raw', '/mnt/c/Users/{u}/x.raw',
    'file:///home/{u}/x.raw', 'path=%2Fhome%2F{e}%2Fprivate.txt', 'arg=C%3A%5CUsers%5C{e}%5Cx.raw',
    'path=%252Fhome%252F{e}%252Fprivate.txt', '{{"file": "C:\\\\Users\\\\{u}\\\\x.raw"}}', '--out=/home/{u}/out',
    'saved relative/{u}/file.txt', 'Users\\{u}\\Desktop\\x', '/srv/{u}/x', 'https://host/api?p=/home/{u}/x',
    '~{u}/x',
]


@pytest.mark.parametrize('user', ['fakeuser_zq', 'Fake Userzq', '张伟测试'])
def test_fix4_B3_log_channel_follows_path_rules(case, fake_user, user):
    from urllib.parse import quote
    fake_user(user)
    lines = [p.format(u=user, U=user.upper(), e=quote(user, safe='')) for p in PATHS]
    (case[1] / 'tool_stdout.log').write_text('\n'.join(f'[{i}] {l}' for i, l in enumerate(lines)) + '\n', encoding='utf-8')
    _, files, _ = export(case)
    package = _package_text(files)
    leftovers = [m for m in {user, user.lower(), user.upper(), quote(user, safe=''), *user.split()} if len(m) > 2 and m.lower() in package.lower()]
    assert not leftovers, leftovers


def test_fix4_B3_spaced_non_user_windows_directory_is_one_path(case):
    (case[1] / 'tool_stdout.log').write_text('run C:\\Program Files\\FakeVendorZQ\\tool.exe now\n')
    _, files, _ = export(case)
    assert b'FakeVendorZQ' not in files['logs/tool_stdout.log'] and b'Files' not in files['logs/tool_stdout.log']


def test_fix4_N1_json_dict_and_pem_secrets(case):
    pem = '-----BEGIN PRIVATE KEY-----\nFAKEPEMLINE1\nFAKEPEMLINE2\n-----END PRIVATE KEY-----'
    (case[1] / 'tool_stdout.log').write_text(
        '{"api_key": "FAKEJSONKEY0007"}\n' + "{'password': 'FAKEPYDICT0008'}\n" + pem + '\nDB_PASS=FAKEDBPASS0014\ntail ok\n')
    (case[1] / 'attempt-01').mkdir()
    (case[1] / 'attempt-01' / 'tool_stdout.log').write_text('-----BEGIN RSA PRIVATE KEY-----\nFAKEPEMTRUNC0009\n')
    _, files, _ = export(case)
    package = _package_text(files)
    for secret in ('FAKEJSONKEY0007', 'FAKEPYDICT0008', 'FAKEPEMLINE1', 'FAKEPEMLINE2', 'FAKEDBPASS0014', 'FAKEPEMTRUNC0009'):
        assert secret not in package
    assert 'tail ok' in files['logs/tool_stdout.log'].decode()


def test_fix4_N2_client_disconnect_stops_collection_and_frees_lease(case, monkeypatch, tmp_path):
    import asyncio
    import threading
    import time
    from starlette.requests import Request
    from topdown_agent.api import diagnostics as d
    from topdown_agent.runtime import deletion_gate
    original_build = d._build
    entered = threading.Event()

    def held(*args):
        entered.set()
        stop = args[-1]
        deadline = time.monotonic() + 15
        while not stop.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        return original_build(*args)

    monkeypatch.setattr(d, '_build', held)

    async def scenario():
        gone = asyncio.Event()
        sent_body = False

        async def receive():
            nonlocal sent_body
            if not sent_body:
                sent_body = True
                return {'type': 'http.request', 'body': b'', 'more_body': False}
            await gone.wait()
            return {'type': 'http.disconnect'}
        scope = {'type': 'http', 'method': 'POST', 'path': '/nodes/diag-node/diagnostics',
                 'query_string': b'', 'headers': [], 'asgi': {'spec_version': '2.4'}}
        task = asyncio.create_task(d.diagnostics('diag-node', Request(scope, receive)))
        assert await asyncio.to_thread(entered.wait, 5)
        started = time.monotonic()
        gone.set()
        response = await asyncio.wait_for(task, 5)
        assert response.status_code == 499 and time.monotonic() - started < 3
        deletion_gate.mark('diag-thread')  # raises while the export lease is held
        deletion_gate.unmark('diag-thread')
        assert 'diag-node' not in d._active
        await asyncio.wait_for(asyncio.gather(*list(d._background)), 5)
        assert not d._owned_spools

    try:
        case[0].portal.call(scenario)
        assert not list((tmp_path / 'tmp').glob('diag-*'))
    finally:
        deletion_gate.clear()


# ---- P5-D1 fix round 5 ------------------------------------------------------

def test_fix5_name_value_records_hide_secret_values(case):
    (case[1] / '.run' / 'facts.json').write_text(json.dumps(
        {'labels': [{'name': 'api_key', 'value': 'FAKELABEL0504'}, {'name': 'sample', 'value': 'keepme'}]}))
    _, files, _ = export(case)
    text = files['facts.json'].decode()
    assert 'FAKELABEL0504' not in text and 'keepme' in text


def test_fix5_environment_maps_keep_names_drop_values(case):
    (case[1] / '.run' / 'execution.json').write_text(json.dumps({
        'environment_extra': {'MY_DB_PASS': 'FAKEENVVAL0106', 'PATHX': 'FAKEENVVAL0107'},
        'env_overrides': ['JAVA_HOME=FAKEENVVAL0108', 'OTHER=FAKEENVVAL0109'],
        'env': {'A_NAME': 'FAKEENVVAL0110'},
        'pairs': ['X_ONE=FAKEENVVAL0111', 'X_TWO=FAKEENVVAL0112'],
        'argv': ['tool', '--mode=fast']}))
    _, files, _ = export(case)
    text = files['execution.json'].decode()
    assert 'FAKEENVVAL' not in text
    for name in ('MY_DB_PASS', 'PATHX', 'JAVA_HOME', 'A_NAME', 'X_TWO'):
        assert name in text
    assert '--mode=fast' in text


@pytest.mark.parametrize('user', ['fakeuser_zq', 'Fake Userzq', '张伟测试'])
def test_fix5_login_user_name_replaced_everywhere(case, fake_user, user):
    fake_user(user)
    (case[1] / 'tool_stdout.log').write_text(f'user {user} started the run\nwho: {user.upper()}.\n')
    (case[1] / '.run' / 'env.json').write_text(json.dumps({'user': user, 'hostname': 'h'}))
    _, files, _ = export(case)
    assert user.lower() not in _package_text(files).lower()
    assert b'started the run' in files['logs/tool_stdout.log']


def test_fix5_short_user_name_is_not_replaced_by_name(case, fake_user):
    fake_user('ab')
    (case[1] / 'tool_stdout.log').write_text('ab cd about\n')
    _, files, _ = export(case)
    assert files['logs/tool_stdout.log'].decode().startswith('ab cd about')


def test_fix5_long_tokens_are_scanned_in_linear_time():
    import time
    from topdown_agent.api.diagnostics import Sanitizer
    sanitizer = Sanitizer('/tmp/x')
    started = time.monotonic()
    for value in ('x' * 102400, 'a/' * 50000, '%2F' * 30000):
        sanitizer.text(value)
    assert time.monotonic() - started < 5


# ---- P5-D1 fix round 6 ------------------------------------------------------

def _views(files):
    """Every way a reader could recover text from the package bytes."""
    from urllib.parse import unquote
    out = []
    for name, blob in files.items():
        out.append(name)
        text = blob.decode('utf-8', 'replace')
        out.append(text)
        out.append(blob.replace(b'\0', b'').decode('latin-1'))
        for codec in ('utf-16-le', 'utf-16-be'):
            out.append(text.encode(codec, 'replace').replace(b'\0', b'').decode('latin-1'))
            out.append(blob[:len(blob) // 2 * 2].decode(codec, 'replace'))
        layered = text
        for _ in range(6):
            layered = unquote(layered)
        out.append(layered)
    return '\n'.join(out).lower()


def test_fix6_CX2_mixed_nul_log_cannot_be_recovered_as_utf16(case):
    (case[1] / 'tool_stdout.log').write_bytes(b'A\0' * 64 + b'password=FAKE0004\n')
    _, files, manifest = export(case)
    assert 'fake0004' not in _views(files)
    assert 'FAKE0004' not in str(manifest)


def test_fix6_CX3_multilayer_encoded_digits_are_decoded(case, fake_user):
    fake_user('fakeuser_zq')
    (case[1] / 'tool_stdout.log').write_text(
        'path=%25%32%46home%25%32%46%66akeuser_zq%25%32%46x\nok line\n')
    _, files, _ = export(case)
    assert 'fakeuser_zq' not in _views(files)


def test_fix6_CX4_name_record_with_extra_keys(case):
    (case[1] / '.run' / 'facts.json').write_text(json.dumps(
        {'labels': [{'k': 'sample', 'name': 'api_key', 'value': 'FAKE0002'},
                    {'id': 'db_password', 'value': 'FAKE0012'}, {'key': 'license', 'value': 'FAKE0013'},
                    {'k': 'sample', 'name': 'plain', 'value': 'keepme'}]}))
    _, files, _ = export(case)
    text = files['facts.json'].decode()
    assert 'FAKE00' not in text and 'keepme' in text


@pytest.mark.parametrize('key', ['environmentVariables', 'ENV_VARS', 'env-map', 'Env Vars', 'envMap'])
def test_fix6_CX5_environment_maps_by_normalised_key(case, key):
    (case[1] / '.run' / 'execution.json').write_text(json.dumps({key: {'X_NAME': 'FAKE0003'}, 'argv': ['tool']}))
    _, files, _ = export(case)
    text = files['execution.json'].decode()
    assert 'FAKE0003' not in text and 'X_NAME' in text


def test_fix6_CX5_secret_keys_by_normalised_name(case):
    (case[1] / '.run' / 'execution.json').write_text(json.dumps(
        {'Api-Key': 'FAKE0014', 'accessToken': 'FAKE0015', 'DB PASSWORD': 'FAKE0016', 'note': 'fine'}))
    _, files, _ = export(case)
    text = files['execution.json'].decode()
    assert 'FAKE00' not in text and 'fine' in text


def test_fix6_CX7_user_name_does_not_merge_or_drop_keys(case, fake_user):
    fake_user('run')
    (case[1] / '.run' / 'facts.json').write_text(json.dumps({'run': 1, 'RUN': 2, 'Run': 3, 'other': 4}))
    _, files, _ = export(case)
    facts = json.loads(files['facts.json'])
    assert sorted(facts.values()) == [1, 2, 3, 4]


def test_fix6_CX10_encoded_fragment_is_linear_and_capped():
    import time
    from topdown_agent.api.diagnostics import Sanitizer
    sanitizer = Sanitizer('/tmp/x')
    fragment = '%' + '25' * 50000 + '2Fhome%2Ffakeuser_zq'
    started = time.monotonic()
    result = sanitizer.text(fragment)
    assert time.monotonic() - started < 1
    assert 'fakeuser_zq' not in result and len(result) < 100


def test_fix6_CX10_four_layers_decode_five_layers_are_replaced():
    from topdown_agent.api.diagnostics import Sanitizer
    sanitizer = Sanitizer('/tmp/x')
    four = '/home/fakeuser_zq/x'.replace('/', '%2F')
    for _ in range(3):
        four = four.replace('%', '%25')
    five = four.replace('%', '%25')
    assert 'fakeuser_zq' not in sanitizer.text('p=' + four)
    assert sanitizer.text('p=' + five) == '<encoded>' or '%25' not in sanitizer.text('p=' + five)


def test_fix6_rescan_withholds_file_when_front_layers_miss(case, fake_user, monkeypatch):
    """Rule 17: break the sanitiser itself; only the output-side rescan is left to stop the leak."""
    from topdown_agent.api import diagnostics as d
    fake_user('fakeuser_zq')
    monkeypatch.setattr(d.Sanitizer, 'text', lambda self, value: value)
    (case[1] / 'tool_stdout.log').write_text('before\npassword=FAKE0006\nreading /home/fakeuser_zq/x\nAuthorization: Bearer FAKE0007\n')
    (case[1] / '.run' / 'facts.json').write_text(json.dumps({'note': 'token: FAKE0008'}))
    _, files, manifest = export(case)
    assert not any(m in _views(files) for m in ('fake0006', 'fake0007', 'fake0008', 'fakeuser_zq'))
    placeholder = files['logs/tool_stdout.log'].decode()
    assert 'sha256' not in placeholder and '因无法确认已脱敏而略去' in placeholder and 'original_bytes' in placeholder
    assert any(e['reason'] == 'output_rescan' for e in manifest['omitted'])
    assert 'node.json' in files and json.loads(files['node.json'])


def test_fix6_rescan_keeps_ordinary_logs(case, fake_user):
    fake_user('fakeuser_zq')
    (case[1] / 'tool_stdout.log').write_text('step 1 done\npassword=hunter FAKE0009\nreading /home/fakeuser_zq/in.raw\nfinished\n')
    _, files, manifest = export(case)
    assert b'step 1 done' in files['logs/tool_stdout.log'] and b'finished' in files['logs/tool_stdout.log']
    assert not any(e['reason'] == 'output_rescan' for e in manifest['omitted'])


# ---- P5-D1 fix round 7 ------------------------------------------------------

def _gbk_views(files):
    """_views plus the GBK / cp936 re-encodings a reader of a GBK log would see."""
    out = [_views(files)]
    for blob in files.values():
        text = blob.decode('utf-8', 'replace')
        for codec in ('gbk', 'cp936'):
            out.append(text.encode(codec, 'replace').replace(b'\0', b'').decode('latin-1').lower())
    return '\n'.join(out)


@pytest.mark.parametrize('name,data,secret', [
    ('G1', b'x \x81password=FAKE0005\n', 'fake0005'),
    ('G4', '新password=FAKE0008 '.encode() + b'\x81\x40\n', 'fake0008'),
    ('G5', None, 'fake0009'),
])
def test_fix7_B1_gbk_lead_byte_cannot_hide_a_secret(case, name, data, secret):
    if data is None:
        (case[1] / '.run' / 'facts.json').write_bytes(b'{"note":"\x81password=FAKE0009"}')
    else:
        (case[1] / 'tool_stdout.log').write_bytes(data)
    _, files, _ = export(case)
    assert secret not in _gbk_views(files)


def test_fix7_B1_rescan_alone_catches_gbk_misalignment(case, monkeypatch):
    """Rule 17: the first layer is told to keep the (wrongly decoded) line; only the rescan is left."""
    from topdown_agent.api import diagnostics as d
    monkeypatch.setattr(d, '_decode', lambda raw, encoding, truncated=False: d.log_text.decode_text(raw, encoding, truncated=truncated))
    (case[1] / 'tool_stdout.log').write_bytes(b'x \x81password=FAKE0005\n')
    _, files, manifest = export(case)
    assert 'fake0005' not in _gbk_views(files)
    assert any(e['reason'] == 'output_rescan' for e in manifest['omitted'])


def test_fix7_B1_gbk_chinese_log_stays_readable(case):
    (case[1] / 'tool_stdout.log').write_bytes('运行完成 结果 12345 路径 ok\n'.encode('gbk'))
    _, files, manifest = export(case)
    assert '运行完成' in files['logs/tool_stdout.log'].decode()
    assert not any(e['reason'] == 'output_rescan' for e in manifest['omitted'])


def test_fix7_N1_only_a_bare_mask_counts_as_redacted(case):
    from topdown_agent.api import diagnostics as d
    assert d._unmasked_secret('token: "FAKE0006 ***"')
    assert d._unmasked_secret('password=FAKE0006***')
    assert not d._unmasked_secret('password=***')
    assert not d._unmasked_secret('token: "***"')
    (case[1] / 'tool_stdout.log').write_bytes(b'A\0' * 64 + b'token: "FAKE0006 ***"\n')
    _, files, _ = export(case)
    assert 'fake0006' not in _gbk_views(files)


def test_fix7_N4_placeholder_has_no_digest(case, monkeypatch):
    from topdown_agent.api import diagnostics as d
    for name in ('a.log', 'a.json'):
        text = d._placeholder(name, b'{"k":"weak"}').decode()
        assert 'sha256' not in text and 'original_bytes' in text and name in text
