"""Boundary checks for filesystem, liveness, queue ownership and wall limits."""
from __future__ import annotations

import asyncio
import json
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, make_thread_store, seed_thread, state_db_file

SWEEP_THREAD = "t-sweep"


@pytest_asyncio.fixture
async def download_adapter(tmp_path):
    from topdown_agent.workspace import WorkspaceResolver

    store = await make_thread_store(tmp_path)
    resolver = WorkspaceResolver(store)

    async def select(root):
        await seed_thread(store, "thread", root)
        return SimpleNamespace(_workspace_root=root, path_context=resolver.path_context)

    yield select
    await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('windows_fallback', [False, True])
async def test_changed_parent_rejects_download_and_removes_open_temp(
    tmp_path, monkeypatch, windows_fallback, download_adapter,
):
    from topdown_agent import platform_layer
    from topdown_agent.agent.tools.meta import build_meta_tools
    from topdown_agent.uniprot import service

    root, outside = tmp_path / 'ws', tmp_path / 'outside'
    (root / 'db').mkdir(parents=True)
    outside.mkdir()
    (outside / 'file.fasta').write_bytes(b'>old\nSEQ\n')
    discarded = []
    if windows_fallback:
        monkeypatch.setattr(platform_layer, 'IS_WINDOWS', True)
        monkeypatch.setattr(service, '_windows_open_temp', lambda path: open(path, 'xb'), raising=False)
        def discard(handle):
            discarded.append(True)
            (root / 'moved' / Path(handle.name).name).unlink()
        monkeypatch.setattr(service, '_windows_discard_temp', discard, raising=False)
    class Response:
        def raise_for_status(self): pass
        def iter_content(self, chunk_size):
            (root / 'db').rename(root / 'moved')
            (root / 'db').symlink_to(outside, target_is_directory=True)
            yield b'>new\nSEQ\n'
        def close(self): pass
    monkeypatch.setattr(service, '_get_session', lambda: SimpleNamespace(get=lambda *a, **kw: Response()))
    adapter = await download_adapter(root)
    tool = next(t for t in build_meta_tools(adapter) if t.name == 'uniprot_search')
    result = json.loads(await tool.ainvoke({'query': 'example', 'output_path': 'db/file.fasta'},
                                           {'configurable': {'thread_id': 'thread'}}))
    assert not result['ok']
    assert 'parent' in result['message'].lower()
    assert (outside / 'file.fasta').read_bytes() == b'>old\nSEQ\n'
    assert list((root / 'moved').iterdir()) == []
    if windows_fallback:
        assert discarded == [True]


@pytest.mark.asyncio
async def test_parent_replaced_during_approval_is_refused(tmp_path, monkeypatch, download_adapter):
    from topdown_agent.agent.tools.meta import build_meta_tools
    from topdown_agent.uniprot import service
    from topdown_agent.workspace import paths

    root = tmp_path / 'ws'
    (root / 'db').mkdir(parents=True)
    (root / 'replacement').mkdir()
    class Response:
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b'>new\nSEQ\n'
        def close(self): pass
    monkeypatch.setattr(service, '_get_session', lambda: SimpleNamespace(get=lambda *a, **kw: Response()))
    check = paths.resolve_user_path
    async def replace_after_check(raw, ctx, *, purpose):
        target = await check(raw, ctx, purpose=purpose)
        (root / 'db').rename(root / 'original')
        (root / 'replacement').rename(root / 'db')
        return target
    monkeypatch.setattr(paths, 'resolve_user_path', replace_after_check)
    adapter = await download_adapter(root)
    tool = next(t for t in build_meta_tools(adapter) if t.name == 'uniprot_search')
    result = json.loads(await tool.ainvoke({'query': 'example', 'output_path': 'db/file.fasta'},
                                           {'configurable': {'thread_id': 'thread'}}))
    assert not result['ok'] and 'parent' in result['message'].lower()
    assert list((root / 'db').iterdir()) == []
    assert list((root / 'original').iterdir()) == []


@pytest.mark.asyncio
async def test_existing_temporary_name_is_not_removed(tmp_path, monkeypatch, download_adapter):
    import secrets

    from topdown_agent.agent.tools.meta import build_meta_tools
    from topdown_agent.uniprot import service

    root = tmp_path / 'ws'
    root.mkdir()
    existing = root / '.file.fasta.fixed'
    existing.write_bytes(b'original')
    monkeypatch.setattr(secrets, 'token_hex', lambda _: 'fixed')
    class Response:
        def raise_for_status(self): pass
        def iter_content(self, chunk_size): yield b'>new\nSEQ\n'
        def close(self): pass
    monkeypatch.setattr(service, '_get_session', lambda: SimpleNamespace(get=lambda *a, **kw: Response()))
    adapter = await download_adapter(root)
    tool = next(t for t in build_meta_tools(adapter) if t.name == 'uniprot_search')
    result = json.loads(await tool.ainvoke({'query': 'example', 'output_path': 'file.fasta'},
                                           {'configurable': {'thread_id': 'thread'}}))
    assert not result['ok']
    assert existing.read_bytes() == b'original'
    assert not (root / 'file.fasta').exists()


@pytest.mark.asyncio
async def test_parent_change_cleans_temp_even_if_response_close_fails(tmp_path, monkeypatch, download_adapter):
    from topdown_agent.agent.tools.meta import build_meta_tools
    from topdown_agent.uniprot import service

    root, outside = tmp_path / 'ws', tmp_path / 'outside'
    (root / 'db').mkdir(parents=True)
    outside.mkdir()
    class Response:
        def raise_for_status(self): pass
        def iter_content(self, chunk_size):
            (root / 'db').rename(root / 'moved')
            (root / 'db').symlink_to(outside, target_is_directory=True)
            yield b'>new\nSEQ\n'
        def close(self): raise RuntimeError('response close failed')
    monkeypatch.setattr(service, '_get_session', lambda: SimpleNamespace(get=lambda *a, **kw: Response()))
    adapter = await download_adapter(root)
    tool = next(t for t in build_meta_tools(adapter) if t.name == 'uniprot_search')
    result = json.loads(await tool.ainvoke({'query': 'example', 'output_path': 'db/file.fasta'},
                                           {'configurable': {'thread_id': 'thread'}}))
    assert not result['ok'] and 'parent' in result['message'].lower()
    assert list((root / 'moved').iterdir()) == []
    assert list(outside.iterdir()) == []


@pytest.mark.asyncio
async def test_created_registered_process_reaped_atomically_unregistered_left_alone(tmp_path, monkeypatch):
    from topdown_agent.runtime.experimentalist import agent_bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        store = ExperimentalistStore(js)
        manager = agent_bridge.SweepManager(store, state_db_file(tmp_path), tmp_path / 'runs')
        await seed_thread(js, 'thread')
        await store.insert_run('dead', '{}', state='CREATED', thread_id='thread')
        await store.insert_run('new', '{}', state='CREATED', thread_id='thread')
        directory = tmp_path / 'runs' / 'dead'
        directory.mkdir(parents=True)
        (directory / 'runner.pid').write_text('1234')
        monkeypatch.setattr(agent_bridge, 'IS_WINDOWS', True)
        monkeypatch.setitem(agent_bridge._RUNNERS, str(directory), SimpleNamespace(returncode=0))
        assert (await manager.get_status('dead'))['state'] == 'INTERRUPTED'
        assert (await manager.get_status('new'))['state'] == 'CREATED'
        assert (await store.get_run('dead'))['interrupt_reason'] == 'dead_process'
        activity = (await manager.thread_activity())['thread']
        assert activity['last_state'] == 'INTERRUPTED'
        assert activity['finished_at'] is None
    finally:
        await js.close()


@pytest.mark.asyncio
async def test_failed_registration_releases_reserved_ticket(tmp_path, monkeypatch):
    from topdown_agent.cli import run as cli
    monkeypatch.delenv('STUDIO_STATE_DIR', raising=False)
    class Store:
        async def insert_run(self, *args, **kwargs):
            assert len(list((tmp_path / 'state' / '.autosearch_queue').glob('ticket-*.json'))) == 1
            raise RuntimeError('registration failed')
    @asynccontextmanager
    async def store(_args):
        yield Store()
    monkeypatch.setattr(cli, '_open_store', store)
    monkeypatch.setattr(cli, '_make_stages', lambda *args: [object()] * 6)
    cfg = {'run_id': 'sample', 'mode': 'toppic', 'dataset_path': str(tmp_path / 's.msalign'),
           'fasta_path': str(tmp_path / 'f.fa'),
           'budget': {'max_cpu_hours': 10, 'max_wall_clock_hours': 10, 'max_disk_gb': 1}}
    config = tmp_path / 'config.yaml'
    config.write_text(json.dumps(cfg))
    args = SimpleNamespace(config=config, outputs=tmp_path / 'runs', db=state_db_file(tmp_path),
                           backend=None, max_cycles=1, thread='thread')
    with pytest.raises(RuntimeError, match='registration failed'):
        await cli.cmd_start(args)
    queue = tmp_path / 'state' / '.autosearch_queue'
    assert not list(queue.glob('ticket-*.json'))
    assert not list(queue.glob('ticket-*.lock'))


def test_multiple_slots_still_admit_waiting_tickets_in_order(tmp_path):
    from topdown_agent.runtime.experimentalist.queue_gate import _claim, reserved_ticket

    queue = tmp_path / 'queue'
    with reserved_ticket(queue) as first, reserved_ticket(queue) as second:
        assert not _claim(queue, second, 2)
        assert _claim(queue, first, 2)
        assert _claim(queue, second, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize('wall_hours,configured,expected,reason', [
    (1, 7200, 3600, 'budget_exhausted'),
    (2, 1200, 1200, 'baseline_failed'),
])
async def test_toppic_limit_reports_budget_or_tool_timeout(tmp_path, wall_hours, configured, expected, reason):
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.config import RunConfig
    from topdown_agent.runtime.experimentalist.controller import RunController
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage

    fasta, spectra = tmp_path / 'db.fa', tmp_path / 'sample.msalign'
    fasta.write_text('>p\nSEQ\n')
    spectra.write_text('')
    cfg = RunConfig.from_dict({"thread_id": SWEEP_THREAD, 'run_id': 'r', 'fasta_path': str(fasta),
                               'dataset_path': str(spectra),
        'validation': 'none', 'budget': {'max_cpu_hours': 10, 'max_wall_clock_hours': wall_hours, 'max_disk_gb': 1},
        'toppic_timeout_seconds': configured})
    now, timeouts = [0.0], []
    row = {'state': 'CREATED'}
    class Store:
        async def insert_run(self, *a, **kw): pass
        async def mark_started(self, *a): row['state'] = 'RUNNING'
        async def get_run(self, *a): return row
        async def update_run_state(self, run_id, state, **kw): row['state'] = state
    class Search:
        def run(self, cmd, cwd, timeout):
            timeouts.append(timeout)
            now[0] += timeout
            raise subprocess.TimeoutExpired(cmd, timeout)
    work = tmp_path / 'work'
    work.mkdir()
    stage = ExecuteStage(fasta_path=fasta, msalign_path=spectra, work_root=work, runner=Search(),
                         timeout_seconds=configured, validation='none')
    controller = RunController(cfg, Store(), CheckpointManager(work), [object()] * 4 + [stage, object()],
                               clock=lambda: now[0])
    await controller.create()
    assert await controller.start(max_cycles=1) == reason
    assert timeouts == [expected]
    assert controller.run_state.verification['decision'] == ('unverified' if reason == 'budget_exhausted' else 'error')


def test_toppic_uses_fractional_seconds_remaining(tmp_path):
    from topdown_agent.runtime.experimentalist.controller import WallBudgetExhausted
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage

    fasta, spectra = tmp_path / 'db.fa', tmp_path / 'sample.msalign'
    fasta.write_text('>p\nSEQ\n')
    spectra.write_text('')
    timeouts = []
    class Search:
        def run(self, cmd, cwd, timeout):
            timeouts.append(timeout)
            raise subprocess.TimeoutExpired(cmd, timeout)
    stage = ExecuteStage(fasta_path=fasta, msalign_path=spectra, work_root=tmp_path / 'work',
                         runner=Search(), timeout_seconds=7200, validation='none')
    stage.set_wall_budget(lambda: 1.75)
    with pytest.raises(WallBudgetExhausted):
        stage._run_trial({'toppic': {}}, 'full', tmp_path / 'trial', 0, 'baseline')
    assert timeouts == [1.75]


@pytest.mark.asyncio
async def test_budget_at_cycle_boundary_still_finalizes_other_stages(tmp_path):
    from tests.runtime.experimentalist.test_wall_budget_finish import Burn, Clock, _cfg, _controller
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    js = await make_job_store(tmp_path)
    await seed_thread(js, SWEEP_THREAD)
    try:
        clock = Clock()
        stage = Burn(clock, 1.0)
        controller = _controller(_cfg(2.0), ExperimentalistStore(js), tmp_path, stage, clock)
        await controller.create()
        assert await controller.start(max_cycles=5) == 'budget_exhausted'
        assert stage.finalized_with == [True]
    finally:
        await js.close()
