import asyncio, json
import pytest
from tests.helpers.state import state_db_file, state_env

@pytest.mark.parametrize('explicit_close',[False,True])
@pytest.mark.parametrize('monitor_env',['0',None])
async def test_lifespan_releases_state_connections(tmp_path,monkeypatch,explicit_close,monitor_env):
    from topdown_agent.api.app import app
    from topdown_agent.api.deps import clear_job_manager
    from topdown_agent.runtime import state_db
    from topdown_agent.agent import run_wake
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv('STUDIO_WORKSPACE',str(tmp_path))
    monkeypatch.setenv('TOPDOWN_TOOL_DETECT','0')
    monkeypatch.delenv('CANVAS_DRAFT_GC_ENABLED',raising=False)
    if monitor_env is None:
        monkeypatch.delenv('JOB_MONITOR_ENABLED',raising=False)
    else:
        monkeypatch.setenv('JOB_MONITOR_ENABLED',monitor_env)
    monkeypatch.setattr(run_wake,'available',lambda:False)
    clear_job_manager()
    await state_db.aclose_stores()
    connections=[]
    try:
        async with app.router.lifespan_context(app):
            for getter in [state_db.get_job_store,state_db.get_thread_store]:
                store=getter();await store.initialize();connections.append(store.database._conn)
        if explicit_close:await state_db.aclose_stores()
        await asyncio.sleep(0.02)
        observed=[{'open':c._connection is not None,'thread_alive':c._thread.is_alive(),'daemon':c._thread.daemon} for c in connections]
        import psutil
        handles=[f.path for f in psutil.Process().open_files() if f.path==str(state_db_file(tmp_path))]
        print('LIFESPAN',json.dumps({'explicit_close':explicit_close,'monitor_env':monitor_env,'connections':observed,'open_database_handles':len(handles)}))
        assert all(not c._thread.is_alive() and c._connection is None for c in connections),'API lifespan left state-store connections and non-daemon threads open'
        assert not any(t.get_name() == 'job-monitor' and not t.done() for t in asyncio.all_tasks())
    finally:
        await state_db.aclose_stores()
        for c in connections:c._thread.join(timeout=2)


def _check_job_monitor_lifecycle(tmp_path, monkeypatch, env_val: str | None) -> None:
    from fastapi.testclient import TestClient

    from topdown_agent.agent import run_wake
    from topdown_agent.api.app import app
    from topdown_agent.api.deps import clear_job_manager, set_job_manager
    from topdown_agent.config.settings import job_monitor_enabled
    from topdown_agent.runtime import state_db
    from topdown_agent.runtime.models import RecoveryReport

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv('STUDIO_WORKSPACE', str(tmp_path))
    monkeypatch.setenv('TOPDOWN_TOOL_DETECT', '0')
    if env_val is None:
        monkeypatch.delenv('JOB_MONITOR_ENABLED', raising=False)
    else:
        monkeypatch.setenv('JOB_MONITOR_ENABLED', env_val)
    monkeypatch.setattr(run_wake, 'available', lambda: False)
    expected_on = env_val != '0'
    assert job_monitor_enabled() is expected_on

    calls = 0

    class _StubJM:
        async def interrupt_owned(self, reason: str):
            return []

        async def reconcile_orphans(self):
            nonlocal calls
            calls += 1
            return RecoveryReport()

    set_job_manager(_StubJM())
    try:
        with TestClient(app) as client:
            client.portal.call(asyncio.sleep, 0.05)
            tasks = client.portal.call(
                lambda: asyncio.sleep(0, result=[t.get_name() for t in asyncio.all_tasks() if not t.done()])
            )
            assert ('job-monitor' in tasks) is expected_on
        assert (calls >= 1) if expected_on else (calls == 0)
    finally:
        clear_job_manager()
        asyncio.run(state_db.aclose_stores())


def test_job_monitor_runs_by_default_and_cleans_up_on_testclient_exit(tmp_path, monkeypatch):
    _check_job_monitor_lifecycle(tmp_path, monkeypatch, None)


def test_job_monitor_can_be_disabled_via_env(tmp_path, monkeypatch):
    _check_job_monitor_lifecycle(tmp_path, monkeypatch, '0')
