import asyncio
import json
from pathlib import Path
import pytest
from tests.agent.test_autosearch_wake import search, _start, _end, TID
from tests.agent.test_run_workflow import adapter
from tests.agent.test_run_wake import _until
from topdown_agent.agent import run_wake
from topdown_agent.runtime.experimentalist import agent_bridge as bridge

def tool(name, result): return {'type':'tool','name':name,'content':json.dumps(result)}
def reply(text): return {'type':'ai','content':text,'tool_calls':[]}
def _pending_notices(s) -> list[dict]:
    import sqlite3

    db = Path(s.adapter._jm._store._db_path)
    if not db.is_file():
        return []
    with sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute("SELECT * FROM wake_outbox WHERE delivered_at IS NULL").fetchall()
        except sqlite3.OperationalError:
            return []
        return [dict(r) | json.loads(r["facts_json"] or "{}") for r in rows]


def evidence(name, search, **data):
    (search.output / (name + '-evidence.json')).write_text(json.dumps({
        'messages': search.client.messages, 'notices': search.client.created,
        'pending': _pending_notices(search), **data}, indent=2))

async def test_unfinalized_inspection_does_not_discharge_final_result(search):
    search.client.card=True
    started=await _start(search)
    await search.store.update_run_state('neutral-search','COMPLETED',finished_at=True,expected_state='RUNNING')
    inspected=json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id':'neutral-search','view':'report'},{'configurable':{'thread_id':TID}}))
    assert inspected['ok'] and inspected['data']['state']=='COMPLETED'
    assert inspected['data']['finalized'] is False and inspected['data']['results'] is None
    search.client.messages=[tool('start_autosearch',started),tool('inspect_autosearch',inspected),
        reply('neutral-search has stopped; the final results are still being written. I will report them when ready.')]
    await _end(search,'COMPLETED','new-final-result')
    search.client.card=False
    await _until(lambda:not run_wake.pending_for(TID))
    evidence('unfinalized-inspection',search,current=await search.store.get_run('neutral-search'))
    assert len(search.client.created)==1, 'A reply before results exist must not consume the final-result notice'
    assert 'new-final-result' in search.client.created[0]['input']['messages'][0]['content']

async def test_panel_resume_does_not_reuse_previous_report_for_new_result(search,monkeypatch):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    from topdown_agent.api import sweeps
    search.client.card=True
    started=await _start(search)
    await _end(search,'INTERRUPTED','first-interruption')
    await _until(lambda:any(o.get('job_id')=='neutral-search' for o in _pending_notices(search)))
    assert any(o.get('job_id')=='neutral-search' for o in _pending_notices(search))
    inspected=json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id':'neutral-search','view':'report'},{'configurable':{'thread_id':TID}}))
    search.client.messages=[tool('start_autosearch',started),tool('inspect_autosearch',inspected),
        reply('neutral-search was interrupted; those results have been reported.')]
    (search.output/'config.yaml').write_text('run_id: neutral-search\n')
    async def launch(**kwargs):
        (search.output/'runner.done').unlink()
        (search.output/'queue.json').write_text('{"queued": true}')
        return 4242
    async def manager():
        return bridge.SweepManager(search.store,Path(search.adapter._jm._store._db_path),search.output.parent)
    monkeypatch.setattr(bridge,'_respawn_runner',launch)
    monkeypatch.setattr(sweeps,'get_sweep_manager',manager)
    resumed=await sweeps.resume_sweep('neutral-search',max_cycles=None)
    assert resumed['run_id']=='neutral-search'
    search.client.card=False
    await _until(lambda:not run_wake.pending_for(TID),timeout=.3)
    resumed_run=await search.adapter._jm._store.get_run(run_id='neutral-search')
    assert resumed_run['notify']==0 and resumed_run['request_id'] is None
    old_count=len(search.client.created)
    await _end(search,'COMPLETED','panel-resumed-result')
    await asyncio.sleep(.08)
    assert len(search.client.created)==old_count and not run_wake.pending_for(TID)

async def test_pause_resume_and_repeated_backend_restarts_keep_latest_notice(search,monkeypatch):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    search.client.card=True
    started=await _start(search)
    search.client.messages=[tool('start_autosearch',started)]
    (search.output/'config.yaml').write_text('run_id: neutral-search\n')
    async def launch(**kwargs):
        (search.output/'runner.done').unlink(missing_ok=True)
        (search.output/'queue.json').write_text('{"queued": true}')
        return 4242
    monkeypatch.setattr(bridge,'_respawn_runner',launch)
    for cycle in range(3):
        paused=json.loads(await search.tools['control_autosearch'].ainvoke(
            {'run_id':'neutral-search','action':'pause'},{'configurable':{'thread_id':TID}}))
        assert paused['ok']
        (search.output/'runner.done').touch()
        await asyncio.sleep(.03)
        assert not search.client.created
        resumed=json.loads(await search.tools['control_autosearch'].ainvoke(
            {'run_id':'neutral-search','action':'resume'},{'configurable':{'thread_id':TID}}))
        assert resumed['ok']
        search.client.messages.append(tool('control_autosearch',resumed))
        run_row=await search.adapter._jm._store.get_run(run_id='neutral-search')
        assert run_row is not None and run_row['state']=='RUNNING' and run_row['notify']==1
        await run_wake.shutdown()
        assert await run_wake.resume(lambda:search.adapter._jm._store)==0
    await _end(search,'COMPLETED','latest-result')
    search.client.lose_answers=1
    search.client.card=False
    await _until(lambda:not run_wake.pending_for(TID))
    assert len(search.client.created)==1
    assert 'latest-result' in search.client.created[0]['input']['messages'][0]['content']


async def test_status_without_reading_results_does_not_discharge_notice(search):
    search.client.card = True
    started = await _start(search)
    await _end(search, 'COMPLETED', 'status-only-result')
    inspected = json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id': 'neutral-search', 'view': 'status'},
        {'configurable': {'thread_id': TID}}))
    search.client.messages = [tool('start_autosearch', started),
                              tool('inspect_autosearch', inspected),
                              reply('neutral-search completed; I will read its results next.')]
    search.client.card = False
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1
    assert 'status-only-result' in str(search.client.created)


async def test_report_is_not_final_while_result_writer_is_alive(search):
    search.client.card = True
    await _start(search)
    (search.output / 'results.json').write_text(json.dumps({'stop_reason': 'old-result'}))
    await search.store.update_run_state('neutral-search', 'COMPLETED', finished_at=True, expected_state='RUNNING')
    inspected = json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id': 'neutral-search', 'view': 'report'},
        {'configurable': {'thread_id': TID}}))
    assert inspected['data']['finalized'] is False
    search.client.messages = [tool('inspect_autosearch', inspected),
                              reply('neutral-search has stopped; final results are still being written.')]
    await _end(search, 'COMPLETED', 'written-final-result')
    search.client.card = False
    await _until(lambda: not run_wake.pending_for(TID))
    assert len(search.client.created) == 1
    assert 'written-final-result' in str(search.client.created)


async def test_report_reads_results_after_observing_the_writer_exit(search, monkeypatch):
    search.client.card = True
    await _start(search)
    (search.output / 'results.json').write_text(json.dumps({'stop_reason': 'old-result'}))
    await search.store.update_run_state('neutral-search', 'COMPLETED', finished_at=True, expected_state='RUNNING')

    def writer_exited(_):
        (search.output / 'results.json').write_text(json.dumps({'stop_reason': 'written-final-result'}))
        (search.output / 'runner.done').touch()
        return 'dead'

    monkeypatch.setattr(bridge, '_runner_pid_state', writer_exited)
    inspected = json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id': 'neutral-search', 'view': 'report'},
        {'configurable': {'thread_id': TID}}))
    assert inspected['data']['finalized'] is True
    assert inspected['data']['results']['stop_reason'] == 'written-final-result'
    assert inspected['data']['stop_reason'] == 'written-final-result'


@pytest.mark.parametrize('previous_delivery', ['reported', 'notified'])
async def test_panel_resume_after_delivery_owes_even_an_identical_result(search, monkeypatch, previous_delivery):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    from topdown_agent.api import sweeps

    search.client.card = True
    await _start(search)
    await _end(search, 'INTERRUPTED', 'same-result')
    inspected = json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id': 'neutral-search', 'view': 'report'},
        {'configurable': {'thread_id': TID}}))
    if previous_delivery == 'reported':
        search.client.messages = [tool('inspect_autosearch', inspected),
                                  reply('neutral-search was interrupted with same-result.')]
    search.client.card = False
    await _until(lambda: not run_wake.pending_for(TID))
    assert not run_wake.pending_for(TID)
    old_count = len(search.client.created)
    assert old_count == (previous_delivery == 'notified')
    (search.output / 'config.yaml').write_text('run_id: neutral-search\n')

    async def launch(**kwargs):
        (search.output / 'runner.done').unlink()
        await search.store.mark_started('neutral-search')
        return 4242

    async def manager():
        return bridge.SweepManager(search.store, Path(search.adapter._jm._store._db_path), search.output.parent)

    monkeypatch.setattr(bridge, '_respawn_runner', launch)
    monkeypatch.setattr(sweeps, 'get_sweep_manager', manager)
    await sweeps.resume_sweep('neutral-search', max_cycles=None)
    resumed_run = await search.adapter._jm._store.get_run(run_id='neutral-search')
    assert resumed_run['notify'] == 0 and resumed_run['request_id'] is None
    await _end(search, 'INTERRUPTED', 'same-result')
    await asyncio.sleep(0.08)
    assert len(search.client.created) == old_count and not run_wake.pending_for(TID)


async def test_panel_resume_does_not_retain_a_previous_terminal_timestamp(search, monkeypatch):
    # the test process holds the state directory: the runner would call back to it
    monkeypatch.setenv("LANGGRAPH_API_URL", "http://127.0.0.1:9")
    from topdown_agent.api import sweeps

    search.client.card = True
    await _start(search)
    await _end(search, 'INTERRUPTED', 'first-result')
    inspected = json.loads(await search.tools['inspect_autosearch'].ainvoke(
        {'run_id': 'neutral-search', 'view': 'report'},
        {'configurable': {'thread_id': TID}}))
    search.client.messages = [tool('inspect_autosearch', inspected),
                              reply('neutral-search was interrupted with first-result.')]
    (search.output / 'config.yaml').write_text('run_id: neutral-search\n')

    async def launch(**kwargs):
        (search.output / 'runner.done').unlink()
        await search.store.mark_started('neutral-search')
        return 4242

    async def manager():
        return bridge.SweepManager(search.store, Path(search.adapter._jm._store._db_path), search.output.parent)

    monkeypatch.setattr(bridge, '_respawn_runner', launch)
    monkeypatch.setattr(sweeps, 'get_sweep_manager', manager)
    await sweeps.resume_sweep('neutral-search', max_cycles=None)
    running = await search.store.get_run('neutral-search')
    resumed_run = await search.adapter._jm._store.get_run(run_id='neutral-search')
    assert running['state'] == 'RUNNING' and running['finished_at'] is None
    assert resumed_run['notify'] == 0 and resumed_run['request_id'] is None
    assert await search.store.mark_interrupted('neutral-search', 'runner_exited')
    (search.output / 'results.json').write_text(json.dumps({'stop_reason': 'second-result'}))
    (search.output / 'runner.done').touch()
    search.client.card = False
    await asyncio.sleep(0.08)
    assert len(search.client.created) == 0 and not run_wake.pending_for(TID)
