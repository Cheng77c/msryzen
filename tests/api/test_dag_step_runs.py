"""GET /dag-tab-runs/steps/{step_id} — one canvas step's history (C2b Task 3)."""
from __future__ import annotations

import pytest

from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact
from tests.helpers.state import seed_thread

SEEDED = [
    ("n-old", "2026-09-01T00:00:00Z", "FAILED", None),
    ("n-new", "2026-09-02T00:00:00Z", "COMPLETED", {"proteoforms": {"count": 7}}),
]


def _seed(api_client: TestClient) -> None:
    """Two runs of step B on tab-1, one of them with result facts."""
    store = get_job_store()

    async def _go() -> None:
        await seed_thread(store, "t-step")
        await store.ensure_lineage_root("r-step", "/data/a.mzML", thread_id="t-step")
        for node_id, submitted_at, status, facts in SEEDED:
            metadata: dict = {"workflow_step_id": "B", "tab_id": "tab-1"}
            if facts is not None:
                metadata["execution"] = {"facts": facts}
            await store.insert_node(NodeFact(
                node_id=node_id, root_id="r-step", parent_node_id=None,
                job_group_id=None, tool="topfd", status=status,
                submitted_at=submitted_at, params={"max_charge": 30},
                output_files=[f"/out/{node_id}.msalign"],
                metadata=metadata,
            ))

    api_client.portal.call(_go)


def test_lists_a_steps_runs_newest_first_with_their_facts(
    api_client: TestClient,
) -> None:
    _seed(api_client)

    r = api_client.get(
        "/dag-tab-runs/steps/B?thread_id=t-step&tab_id=tab-1&panel=bottom-up",
    )

    assert r.status_code == 200, r.text
    runs = r.json()["runs"]
    assert [x["node_id"] for x in runs] == ["n-new", "n-old"]
    assert runs[0]["facts"] == {"proteoforms": {"count": 7}}
    assert "facts" not in runs[1]
    assert runs[0]["output_files"] == ["/out/n-new.msalign"]
    # Staleness compares against these; /dag-tab-status carries no params.
    assert runs[0]["params"] == {"max_charge": 30}


def test_a_step_that_never_ran_is_an_empty_list(api_client: TestClient) -> None:
    r = api_client.get("/dag-tab-runs/steps/ghost?thread_id=t-step&tab_id=tab-1")

    assert r.status_code == 200
    assert r.json()["runs"] == []


def test_rejects_an_unknown_panel(api_client: TestClient) -> None:
    r = api_client.get(
        "/dag-tab-runs/steps/B?thread_id=t-step&tab_id=tab-1&panel=middle",
    )

    assert r.status_code == 400


def test_all_shards_paginates_and_matches_legacy_history(api_client):
    from urllib.parse import quote
    from unittest.mock import AsyncMock, patch

    store = get_job_store()
    step = 'B%_[x]'
    keys = [step, *[f'{step}[{i}]' for i in range(200)]]

    async def seed():
        await seed_thread(store, 't-all')
        await store.ensure_lineage_root('r-all', '/data/a', thread_id='t-all')
        for i, key in enumerate([*keys, 'BADxx[x][1]', step + '[broken', step.lower() + '[1]']):
            await store.insert_node(NodeFact(
                node_id=f'n-{i:03}', root_id='r-all', parent_node_id=None,
                job_group_id=None, tool='topfd', status='COMPLETED',
                submitted_at=f'2026-09-01T00:{i // 60:02}:{i % 60:02}Z',
                metadata={'workflow_step_id': key, 'tab_id': 'tab-all',
                          'reused_from': 'n-000'} if i else
                         {'workflow_step_id': key, 'tab_id': 'tab-all',
                          'execution': {'facts': {'count': 7}}},
            ))
    api_client.portal.call(seed)
    prefix = '/dag-tab-runs/steps/'
    query = '?thread_id=t-all&tab_id=tab-all'
    legacy = [run for key in keys for run in
              api_client.get(prefix + quote(key, safe='') + query).json()['runs']]
    legacy.sort(key=lambda run: run['submitted_at'] or '', reverse=True)
    url = prefix + quote(step, safe='') + query + '&shards=all&limit=200'
    with patch.object(store, 'get_node', new=AsyncMock(side_effect=AssertionError('per-node lookup'))), \
         patch.object(store, 'list_nodes_by_ids', wraps=store.list_nodes_by_ids) as batch:
        first = api_client.get(url)
        assert first.status_code == 200
        body = first.json()
        assert len(body['runs']) == 200
        assert batch.call_count == 1
    assert body['total'] == 201
    assert body['next_offset'] == 200
    second = api_client.get(url + '&offset=200').json()
    assert second['next_offset'] is None
    combined = body['runs'] + second['runs']
    assert [r['step_key'] for r in combined] == list(reversed(keys))
    assert [{k: v for k, v in r.items() if k != 'step_key'} for r in combined] == legacy
    assert len(api_client.get(prefix + quote(step, safe='') + query + '&shards=all').json()['runs']) == 50
    for extra in ('&limit=0', '&limit=201', '&offset=-1', '&shards=invalid'):
        assert api_client.get(prefix + quote(step, safe='') + query + extra).status_code == 422


@pytest.mark.parametrize("page_size", [1, 2, 200])
def test_ties_match_actual_legacy_key_merge(api_client, page_size):
    store = get_job_store()
    async def seed():
        await seed_thread(store, 't-ties')
        await store.ensure_lineage_root('r-ties', '/data/ties', thread_id='t-ties')
        # Different latest timestamps deliberately make key order nonlexical.
        for nid, key, stamp in [('a-old', 'B[2]', '01'), ('z-old', 'B[10]', '01'),
                                ('z-latest', 'B[2]', '02'), ('a-latest', 'B[10]', '03'),
                                ('b-old', 'B[10]', '01')]:
            await store.insert_node(NodeFact(node_id=nid, root_id='r-ties',
                parent_node_id=None, job_group_id=None, tool='topfd', status='FAILED',
                submitted_at='2026-09-' + stamp + 'T00:00:00Z',
                metadata={'workflow_step_id': key, 'tab_id': 'tab-ties'}))
    api_client.portal.call(seed)
    query = '?thread_id=t-ties&tab_id=tab-ties'
    keys = api_client.get('/dag-tab-status' + query).json()['steps']
    assert list(keys) == ['B[2]', 'B[10]']
    legacy = [run for key in keys for run in api_client.get(
        '/dag-tab-runs/steps/' + key + query).json()['runs']]
    legacy.sort(key=lambda r: r['submitted_at'], reverse=True)
    url = '/dag-tab-runs/steps/B' + query + f'&shards=all&limit={page_size}'
    rows = []
    from urllib.parse import quote
    page = api_client.get(url).json()
    for _ in range(len(legacy) + 1):
        rows.extend(page['runs'])
        if not page.get('next_cursor'):
            break
        page = api_client.get(url + '&cursor=' + quote(page['next_cursor'], safe='')).json()
    else:
        pytest.fail('cursor did not terminate within the legacy record count')
    assert [{k: v for k, v in r.items() if k != 'step_key'} for r in rows] == legacy


def test_cursor_insertion_keeps_old_records_once(api_client):
    _seed(api_client)
    url = '/dag-tab-runs/steps/B?thread_id=t-step&tab_id=tab-1&shards=all&limit=1'
    first = api_client.get(url).json()
    async def insert():
        await get_job_store().insert_node(NodeFact(node_id='inserted', root_id='r-step',
            parent_node_id=None, job_group_id=None, tool='topfd', status='FAILED',
            submitted_at='2026-09-03T00:00:00Z',
            metadata={'workflow_step_id': 'B', 'tab_id': 'tab-1'}))
    api_client.portal.call(insert)
    from urllib.parse import quote
    # Exercise the old offset behavior on the baseline, not a missing-field error.
    continuation = ('&cursor=' + quote(first['next_cursor'], safe='')) if first.get('next_cursor') else '&offset=1'
    second = api_client.get(url + continuation).json()
    assert [r['node_id'] for r in first['runs'] + second['runs']] == ['n-new', 'n-old']
    assert second['next_cursor'] is None
    assert api_client.get(url).json()['runs'][0]['node_id'] == 'inserted'


def test_huge_offset_returns_empty_page(api_client):
    _seed(api_client)
    response = api_client.get('/dag-tab-runs/steps/B?thread_id=t-step&tab_id=tab-1&shards=all&offset=9223372036854775808')
    assert response.status_code == 200
    assert response.json()['runs'] == []
