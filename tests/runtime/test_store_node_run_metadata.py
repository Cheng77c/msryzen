"""node_runs keeps each version's execution record (migration 012)."""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import NodeFact, NodeRun
from topdown_agent.runtime.store import JobStore

TH = "t-test"


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    # aiosqlite runs each connection on a non-daemon thread; a store a failed
    # test left open (its traceback keeps it alive) blocks interpreter exit.
    await s.close()


async def _node(store: JobStore) -> None:
    await store.ensure_lineage_root("r1", "/data/a.mzML", thread_id=TH)
    await store.insert_node(NodeFact(
        node_id="n1", root_id="r1", parent_node_id=None, job_group_id=None, tool="topfd",
    ))


@pytest.mark.asyncio
async def test_metadata_round_trips_through_insert_and_update(store: JobStore) -> None:
    await _node(store)
    await store.insert_node_run(NodeRun(
        run_id="run-1", node_id="n1", version=1, params={},
        metadata={"execution": {"argv": ["topfd", "a.mzML"]}},
    ))
    [run] = await store.list_node_runs("n1")
    assert run.metadata == {"execution": {"argv": ["topfd", "a.mzML"]}}
    run.metadata = {"execution": {"argv": ["topfd", "b.mzML"]}}
    await store.update_node_run(run)
    [again] = await store.list_node_runs("n1")
    assert again.metadata["execution"]["argv"] == ["topfd", "b.mzML"]


@pytest.mark.asyncio
async def test_a_run_written_without_metadata_reads_back_empty(store: JobStore) -> None:
    await _node(store)
    await store.insert_node_run(NodeRun(run_id="run-1", node_id="n1", version=1, params={}))
    run = await store.get_node_run("n1", 1)
    assert run is not None and run.metadata == {}
