from __future__ import annotations

from fastapi.testclient import TestClient

from tests.helpers.state import record_tab_run, seed_thread
from topdown_agent.api.deps import get_job_store
from topdown_agent.runtime.models import NodeFact


def test_dag_tab_status_projects_latest_node_per_step(api_client: TestClient) -> None:
    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-status")
        await store.ensure_lineage_root("r-status", "/data/status.raw", thread_id="t-status")
        await store.insert_node(NodeFact(
            node_id="n-old",
            root_id="r-status",
            parent_node_id=None,
            job_group_id="oneshot",
            tool="peptideprophet",
            status="FAILED",
            submitted_at="2026-05-22T00:00:01+00:00",
            inputs=[],
            metadata={"tab_id": "tab-live", "workflow_step_id": "peptideprophet"},
        ))
        await store.insert_node(NodeFact(
            node_id="n-repair",
            root_id="r-status",
            parent_node_id=None,
            job_group_id=None,
            tool="peptideprophet",
            status="COMPLETED",
            submitted_at="2026-05-22T00:00:02+00:00",
            output_files=["/out/repair.pep.xml"],
            inputs=[],
            metadata={"tab_id": "tab-live", "workflow_step_id": "peptideprophet"},
        ))

    api_client.portal.call(_seed)

    response = api_client.get("/dag-tab-status", params={
        "thread_id": "t-status",
        "tab_id": "tab-live",
        "panel": "bottom-up",
    })

    assert response.status_code == 200
    body = response.json()
    assert len(body.pop("rev")) == 16
    body = {"run": body["run"], "steps": {
        key: {field: step[field] for field in (
            "node_id", "status", "output_files", "error_code", "error_message", "resolved_inputs")}
        for key, step in body["steps"].items()}}
    assert body == {
        "run": None,        # these nodes have no runs row
        "steps": {
            "peptideprophet": {
                "node_id": "n-repair",
                "status": "COMPLETED",
                "output_files": ["/out/repair.pep.xml"],
                "error_code": None,
                "error_message": None,
                "resolved_inputs": [],
            },
        },
    }


def test_dag_tab_status_resolves_nodes_via_dag_tab_runs(
    api_client: TestClient,
) -> None:
    """A oneshot DAG run links its nodes to the canvas tab through its
    ``runs`` row (tab_id → job_group_id), NOT through per-node
    ``metadata.tab_id`` — which the submission paths almost never write. The
    status projection must therefore resolve the tab's nodes by joining
    ``runs`` and ranking per ``workflow_step_id``. Regression for the
    canvas showing no live status because every node's ``metadata.tab_id`` was
    null."""

    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-jg")
        await store.ensure_lineage_root(
            "r-jg", "/data/jg.raw", thread_id="t-jg"
        )
        await record_tab_run(store, run_id="run-jg",
            thread_id="t-jg",
            panel="bottom-up",
            tab_id="tab-jg",
            job_group_id="grp-jg",
            dag_snapshot={"steps": [], "edges": []},
        )
        # Nodes carry workflow_step_id (reliably written by submit_workflow)
        # but NO tab_id — the real-world shape that broke the old query.
        await store.insert_node(NodeFact(
            node_id="n-frag",
            root_id="r-jg",
            parent_node_id=None,
            job_group_id="grp-jg",
            tool="msfragger-closed",
            status="COMPLETED",
            submitted_at="2026-05-22T00:00:01+00:00",
            output_files=["/out/frag.pepXML"],
            inputs=[],
            metadata={"workflow_step_id": "msfragger"},
        ))
        await store.insert_node(NodeFact(
            node_id="n-pep",
            root_id="r-jg",
            parent_node_id=None,
            job_group_id="grp-jg",
            tool="peptideprophet",
            status="FAILED",
            submitted_at="2026-05-22T00:00:02+00:00",
            inputs=[],
            metadata={"workflow_step_id": "peptideprophet"},
        ))

    api_client.portal.call(_seed)

    response = api_client.get("/dag-tab-status", params={
        "thread_id": "t-jg",
        "tab_id": "tab-jg",
        "panel": "bottom-up",
    })

    assert response.status_code == 200
    body = response.json()
    assert len(body.pop("rev")) == 16
    body = {"run": body["run"], "steps": {
        key: {field: step[field] for field in (
            "node_id", "status", "output_files", "error_code", "error_message", "resolved_inputs")}
        for key, step in body["steps"].items()}}
    assert body == {
        "run": {"job_group_id": "grp-jg", "rev": 0, "source": "run_table", "state": "QUEUED"},
        "steps": {
            "msfragger": {
                "node_id": "n-frag",
                "status": "COMPLETED",
                "output_files": ["/out/frag.pepXML"],
                "error_code": None,
                "error_message": None,
                "resolved_inputs": [],
            },
            "peptideprophet": {
                "node_id": "n-pep",
                "status": "FAILED",
                "output_files": [],
                "error_code": None,
                "error_message": None,
                "resolved_inputs": [],
            },
        },
    }


def test_dag_tab_status_includes_resolved_inputs(api_client: TestClient) -> None:
    async def _seed() -> None:
        store = get_job_store()
        await seed_thread(store, "t-ri")
        await store.ensure_lineage_root("r-ri", "/data/ri.raw", thread_id="t-ri")
        await store.insert_node(NodeFact(
            node_id="n-frag",
            root_id="r-ri",
            parent_node_id=None,
            job_group_id="oneshot",
            tool="msfragger-closed",
            status="COMPLETED",
            submitted_at="2026-05-22T00:00:01+00:00",
            output_files=["/out/frag.pepXML"],
            inputs=[],
            metadata={
                "tab_id": "tab-ri",
                "workflow_step_id": "msfragger",
                "resolved_inputs": [
                    {"files": ["/out/s.mzML"], "source_step_id": "convert",
                     "source_tool": "msconvert", "wiring": "edge", "role": "谱图"},
                ],
            },
        ))

    api_client.portal.call(_seed)

    response = api_client.get("/dag-tab-status", params={
        "thread_id": "t-ri", "tab_id": "tab-ri", "panel": "bottom-up",
    })
    assert response.status_code == 200
    ri = response.json()["steps"]["msfragger"]["resolved_inputs"]
    assert ri[0]["source_step_id"] == "convert"
    assert ri[0]["wiring"] == "edge"


import pytest


@pytest.mark.parametrize('kind', ['run', 'summary', 'nodes'])
@pytest.mark.parametrize('thread,tab,panel', [
    ('other-thread', 'owner-tab', 'bottom-up'),
    ('owner-thread', 'other-tab', 'bottom-up'),
    ('owner-thread', 'owner-tab', 'top-down'),
])
def test_history_rejects_foreign_scope(api_client, kind, thread, tab, panel):
    async def seed():
        store = get_job_store()
        await seed_thread(store, 'owner-thread')
        await store.ensure_lineage_root('owner-root', '/data/owner.raw', thread_id='owner-thread')
        plan = {'steps': [{'step_id': 'private-step', 'map_over': 'samples'},
                          {'step_id': 'private-draft'}], 'samples': {'enabled': ['A', 'B', 'C']}}
        if kind == 'run':
            await store.create_run(run_id='private-run', thread_id='owner-thread',
                tab_id='owner-tab', panel='bottom-up', job_group_id='private-group', plan=plan)
        elif kind == 'summary':
            await record_tab_run(store, run_id='private-run', thread_id='owner-thread',
                tab_id='owner-tab', panel='bottom-up', job_group_id='private-group',
                dag_snapshot=plan, submitted_at='2026-01-01')
        await store.insert_node(NodeFact(node_id='private-node', root_id='owner-root',
            parent_node_id=None, job_group_id='private-group', tool='demo', status='COMPLETED',
            submitted_at='2026-01-01', metadata={'workflow_step_id': 'private-step[A]',
                                              'tab_id': 'owner-tab', 'panel': 'bottom-up'}))
    api_client.portal.call(seed)
    def read(t, b, p):
        response = api_client.get('/dag-tab-status', params={
            'thread_id': t, 'tab_id': b, 'panel': p, 'job_group_id': 'private-group'})
        assert response.status_code == 200
        return response.json()
    own = read('owner-thread', 'owner-tab', 'bottom-up')
    assert own['steps']['private-step[A]']['node_id'] == 'private-node'
    body = read(thread, tab, panel)
    assert body['steps'] == {}
    assert body['run'] is None
    assert body['tab_state'] == 'idle'
    assert 'private-' not in str(body)


def test_draft_projection_keeps_legacy_steps_empty(api_client):
    async def seed():
        store = get_job_store()
        await seed_thread(store, 'draft-thread')
        await store.create_run(run_id='draft-run', thread_id='draft-thread', tab_id='draft-tab',
            panel='bottom-up', job_group_id='draft-group', plan={'steps': [{'step_id': 'unstarted'}]})
    api_client.portal.call(seed)
    body = api_client.get('/dag-tab-status', params={'thread_id': 'draft-thread',
        'tab_id': 'draft-tab', 'job_group_id': 'draft-group'}).json()
    assert body['steps'] == {}  # old overview and InputsSection see no execution row
    assert body['draft_steps'] == {'unstarted': {'state': 'not_run'}}


