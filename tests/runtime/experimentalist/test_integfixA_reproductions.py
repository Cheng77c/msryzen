"""Read-only reproductions for review rvIntegA; all paths use pytest's tmp_path."""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest


@pytest.mark.asyncio
async def test_uniprot_stays_in_workspace_if_parent_changes_during_download(tmp_path, monkeypatch):
    from topdown_agent.agent.tools.meta import build_meta_tools
    from topdown_agent.uniprot import service

    root, external = tmp_path / 'workspace', tmp_path / 'outside'
    (root / 'db').mkdir(parents=True)
    external.mkdir()
    target = external / 'sample.fasta'
    target.write_bytes(b'>original\nORIGINAL\n')

    class Response:
        def raise_for_status(self):
            pass
        def iter_content(self, chunk_size):
            yield b'>new\nSEQUENCE\n'
        def close(self):
            pass

    def get(*args, **kwargs):
        # Emulates a concurrent rename after the tool's path check, before the write.
        (root / 'db').rename(root / 'db-original')
        (root / 'db').symlink_to(external, target_is_directory=True)
        return Response()

    monkeypatch.setattr(service, '_get_session', lambda: SimpleNamespace(get=get))
    adapter = SimpleNamespace(_workspace_root=root, get_workspace_for_thread=AsyncMock(return_value=None))
    tool = next(t for t in build_meta_tools(adapter) if t.name == 'uniprot_search')
    envelope = json.loads(await tool.ainvoke(
        {'query': 'example', 'output_path': 'db/sample.fasta'},
        {'configurable': {'thread_id': 'thread'}},
    ))
    print('tool envelope:', envelope)
    print('outside file:', target.read_bytes())
    assert target.read_bytes() == b'>original\nORIGINAL\n', 'an outside file was replaced'


@pytest.mark.asyncio
@pytest.mark.parametrize('marker_remains', [True, False])
async def test_dead_queued_runner_is_not_left_created(tmp_path, monkeypatch, marker_remains):
    from topdown_agent.agent import run_wake
    from topdown_agent.runtime.experimentalist import agent_bridge
    from topdown_agent.runtime.experimentalist import store as store_module

    out = tmp_path / 'runs' / 'sample'
    out.mkdir(parents=True)
    (out / 'runner.pid').write_text('1234', encoding='utf-8')
    if marker_remains:
        (out / 'queue.json').write_text('{"queued": true}', encoding='utf-8')
    row = {'run_id': 'sample', 'thread_id': 'thread', 'state': 'CREATED',
           'created_at': '2026-01-01T00:00:00.000000Z', 'started_at': None,
           'finished_at': None, 'heartbeat_at': None, 'comparability_uncertain': 0,
           'outputs_dir': str(out)}
    async def mark_interrupted(run_id, reason, *, expected_state='RUNNING'):
        if row['state'] not in ('CREATED', 'RUNNING'):
            return False
        row.update(state='INTERRUPTED', interrupt_reason=reason)
        return True
    store = SimpleNamespace(get_run=AsyncMock(return_value=row),
                            get_cycles=AsyncMock(return_value=[]),
                            list_runs=AsyncMock(return_value=[row]),
                            mark_interrupted=mark_interrupted)

    # The launcher has confirmed this Windows TASK runner has exited.
    monkeypatch.setattr(agent_bridge, 'IS_WINDOWS', True)
    monkeypatch.setitem(agent_bridge._RUNNERS, str(out), SimpleNamespace(returncode=0))
    monkeypatch.setattr(store_module, 'ExperimentalistStore', lambda js: store)
    manager = agent_bridge.SweepManager(store, tmp_path / 'jobs.db', out.parent)
    status = await manager.get_status('sample')
    activity = await manager.thread_activity()
    assert status['state'] == 'INTERRUPTED', 'dead queued runner remains CREATED'
    assert not status['queued']
    assert activity['thread']['running'] == 0
    assert activity['thread']['last_state'] == 'INTERRUPTED'
    ob = {'data': {'run_id': 'sample', 'outputs_dir': str(out)}, 'thread_id': 'thread'}
    js = SimpleNamespace(_db_path=str(tmp_path / 'jobs.db'))
    wake = await asyncio.wait_for(run_wake._autosearch_envelope(lambda: js, ob), timeout=0.3)
    assert wake['data']['state'] == 'INTERRUPTED'
    (out / 'config.yaml').write_text('run_id: sample', encoding='utf-8')
    async def respawn(*args, thread_id: str = '', expected_state: str = ''):
        return 'accepted'
    monkeypatch.setattr(manager, '_respawn', respawn)
    assert await manager.resume('sample') == 'accepted'



def test_exploratory_result_list_keeps_the_exploratory_marker(tmp_path):
    from topdown_agent.runtime.experimentalist.agent_bridge import _list_summary

    (tmp_path / 'results.json').write_text(json.dumps({
        'verification': {'decision': 'tuned', 'validation': 'none',
                         'low_depth_exploratory': True,
                         'reason': 'unverified on held-out spectra'},
        'final': {'pfm': 11},
    }), encoding='utf-8')
    summary = _list_summary(tmp_path)
    print('list summary:', summary)
    rendered = json.dumps(summary, ensure_ascii=False).lower()
    assert 'exploratory' in rendered or '探索' in rendered, 'list drops the exploratory marker'


@pytest.mark.asyncio
async def test_submission_acknowledged_first_runs_first(tmp_path, monkeypatch):
    from topdown_agent.cli import run as cli

    rows = {}
    release_first = asyncio.Event()
    first_inserted = asyncio.Event()
    started = []
    class Store:
        async def get_run(self, run_id):
            return rows.get(run_id)
        async def insert_run(self, run_id, config_json, state, **kwargs):
            rows[run_id] = {'state': state}
            if run_id == 'first':
                # A committed insert whose RPC response is temporarily delayed.
                first_inserted.set()
                await release_first.wait()
    store = Store()
    @asynccontextmanager
    async def open_store(args):
        yield store
    async def fake_start(self, max_cycles=None):
        started.append(self.config.run_id)
        rows[self.config.run_id]['state'] = 'RUNNING'
        return 'done'
    monkeypatch.delenv('STUDIO_STATE_DIR', raising=False)
    monkeypatch.setenv('AUTOSEARCH_MAX_CONCURRENT', '1')
    monkeypatch.setattr(cli, '_open_store', open_store)
    monkeypatch.setattr(cli.RunController, 'start', fake_start)
    monkeypatch.setattr(cli, '_make_stages', lambda *args: [object()] * 6)
    monkeypatch.setattr(cli, '_heartbeat', lambda *args: nullcontext())
    monkeypatch.setattr(cli, '_setup_runner_logging', lambda: None)
    for name in ('first', 'second'):
        config = {'run_id': name, 'mode': 'toppic',
                  'dataset_path': str(tmp_path / 'virtual.msalign'),
                  'fasta_path': str(tmp_path / 'virtual.fa'),
                  'budget': {'max_cpu_hours': 10, 'max_wall_clock_hours': 10, 'max_disk_gb': 1}}
        (tmp_path / f'{name}.yaml').write_text(json.dumps(config), encoding='utf-8')
    def args(name):
        from topdown_agent.db.bootstrap import SCHEMA_VERSION

        return SimpleNamespace(config=tmp_path / f'{name}.yaml', outputs=tmp_path / 'runs',
                               db=tmp_path / 'state' / f'db-v{SCHEMA_VERSION}' / 'jobs.db', backend=None, max_cycles=1,
                               thread='thread')
    first = asyncio.create_task(cli.cmd_start(args('first')))
    await asyncio.wait_for(first_inserted.wait(), 1)
    # SweepManager.start_run returns as soon as this committed row exists.
    assert (await store.get_run('first'))['state'] == 'CREATED'
    second = asyncio.create_task(cli.cmd_start(args('second')))
    await asyncio.sleep(0.1)
    assert not started, 'a later submission started before the earlier response'
    release_first.set()
    await asyncio.wait_for(asyncio.gather(first, second), 3)
    print('start order after first row was committed:', started)
    assert started == ['first', 'second'], 'a later acknowledged submission overtook the first'




@pytest.mark.asyncio
async def test_long_toppic_trial_respects_the_wall_budget(tmp_path):
    import subprocess
    from topdown_agent.runtime.experimentalist.checkpoint import CheckpointManager
    from topdown_agent.runtime.experimentalist.config import RunConfig
    from topdown_agent.runtime.experimentalist.controller import CycleStop, RunController
    from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage, ToppicRunResult

    fasta, msalign = tmp_path / 'f.fa', tmp_path / 's.msalign'
    fasta.write_text('>p\nSEQ\n')
    msalign.write_text('')
    cfg = RunConfig.from_dict({
        'run_id': 'sample', 'mode': 'toppic', 'dataset_path': str(msalign),
        'fasta_path': str(fasta), 'validation': 'none',
        'budget': {'max_cpu_hours': 10, 'max_wall_clock_hours': 1, 'max_disk_gb': 1},
    })
    now, timeouts = [0.0], []
    row = {'state': 'CREATED'}
    class Store:
        async def insert_run(self, *args, **kwargs): pass
        async def mark_started(self, run_id): row['state'] = 'RUNNING'
        async def get_run(self, run_id): return row
        async def update_run_state(self, run_id, state, **kwargs): row['state'] = state
    class Search:
        def run(self, cmd, cwd, timeout):
            timeouts.append(timeout)
            now[0] += min(90 * 60, timeout)
            if timeout < 90 * 60:
                raise subprocess.TimeoutExpired(cmd, timeout)
            return ToppicRunResult(returncode=1, stderr='search incomplete')
    checkpoint_dir = tmp_path / 'checkpoint'
    checkpoint_dir.mkdir()
    stage = ExecuteStage(fasta_path=fasta, msalign_path=msalign, work_root=checkpoint_dir,
                         runner=Search(), validation='none')
    ctl = RunController(cfg, Store(), CheckpointManager(checkpoint_dir),
                        [object()] * 4 + [stage, object()], clock=lambda: now[0])
    await ctl.create()
    reason = await ctl.start(max_cycles=1)
    assert timeouts and timeouts[0] == pytest.approx(3600)
    assert reason == CycleStop.BUDGET_EXHAUSTED
    assert ctl.run_state.wall_clock_hours_used <= cfg.budget_max_wall_clock_hours
    assert row['state'] == 'COMPLETED'
    assert ctl.run_state.verification.get('decision') != 'error'
