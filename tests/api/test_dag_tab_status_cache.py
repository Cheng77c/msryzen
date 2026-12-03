"""E5: real polling path, explicit invalidation and single flight."""
import asyncio
import threading
import time

from topdown_agent.api import trees
from topdown_agent.service import registry, tool_status


def test_e5_twenty_polls_single_flight(api_client, monkeypatch, tmp_path):
    calls = []
    original = registry.view
    main = api_client.portal.call(threading.get_ident)

    def scan(workspace):
        assert threading.get_ident() != main
        calls.append(workspace)
        return original(workspace)

    monkeypatch.setattr(registry, "view", scan)
    tool_status.invalidate()

    async def poll():
        for _ in range(4):
            bodies = await asyncio.gather(*[
                trees.dag_tab_status("e5", f"tab-{i}") for i in range(5)])
            assert all(b.status_code == 200 for b in bodies)

    started, cpu = time.perf_counter(), time.process_time()
    api_client.portal.call(poll)
    print(f"E5 polls=20 concurrency=5 scans={len(calls)} wall={time.perf_counter()-started:.4f}s cpu={time.process_time()-cpu:.4f}s")
    assert len(calls) == 1


def test_enabled_write_invalidates_warm_poll(api_client):
    params = {'thread_id': 'e5-enabled', 'tab_id': 'tab'}
    before = api_client.get('/dag-tab-status', params=params).json()
    changed = api_client.put('/api/tools/msconvert/enabled', json={'enabled': False})
    assert changed.status_code == 200, changed.text
    after = api_client.get('/dag-tab-status', params=params).json()
    assert after['rev'] != before['rev']
    assert after['rev'] == changed.json()['rev'] == after['registry_rev']
    assert before['state_rev'] == after['state_rev']
