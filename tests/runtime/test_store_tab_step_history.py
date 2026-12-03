"""Every run of one canvas step, newest first (C2b Task 3).

`list_latest_nodes_by_tab` answers "what is the current state of each step".
This answers "what has this step ever done", which is what the version list
and the pin-a-version control need.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore


@pytest_asyncio.fixture
async def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def _run_of(
    s: JobStore,
    node_id: str,
    step_id: str,
    submitted_at: str,
    *,
    tab_id: str = "tab-1",
    status: str = "COMPLETED",
    outputs: tuple[str, ...] = (),
) -> None:
    await s.insert_node(NodeFact(
        node_id=node_id, root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", status=status, submitted_at=submitted_at,
        output_files=list(outputs),
        metadata={"workflow_step_id": step_id, "tab_id": tab_id},
    ))


@pytest_asyncio.fixture
async def seeded(store: JobStore) -> JobStore:
    await seed_thread(store, "t1")
    await store.ensure_lineage_root("r1", "/data/a.mzML", thread_id="t1")
    return store


@pytest.mark.asyncio
async def test_lists_every_run_of_one_step_newest_first(seeded: JobStore) -> None:
    await _run_of(seeded, "n-old", "B", "2026-09-01T00:00:00Z", outputs=("/out/old.msalign",))
    await _run_of(seeded, "n-new", "B", "2026-09-02T00:00:00Z", outputs=("/out/new.msalign",))

    runs = await seeded.list_nodes_by_tab_step(
        thread_id="t1", tab_id="tab-1", panel="bottom-up", step_id="B",
    )

    assert [n.node_id for n in runs] == ["n-new", "n-old"]
    assert runs[0].output_files == ["/out/new.msalign"]
    assert runs[1].output_files == ["/out/old.msalign"]


@pytest.mark.asyncio
async def test_a_failed_attempt_stays_in_the_history(seeded: JobStore) -> None:
    """The point of the list is to compare attempts, so a failure belongs in
    it — unlike the latest-per-step view, which a repair run supersedes."""
    await _run_of(seeded, "n-bad", "B", "2026-09-01T00:00:00Z", status="FAILED")
    await _run_of(seeded, "n-good", "B", "2026-09-02T00:00:00Z")

    runs = await seeded.list_nodes_by_tab_step(
        thread_id="t1", tab_id="tab-1", panel="bottom-up", step_id="B",
    )

    assert [(n.node_id, n.status) for n in runs] == [
        ("n-good", "COMPLETED"), ("n-bad", "FAILED"),
    ]


@pytest.mark.asyncio
async def test_other_steps_and_other_tabs_are_left_out(seeded: JobStore) -> None:
    await _run_of(seeded, "n-b", "B", "2026-09-01T00:00:00Z")
    await _run_of(seeded, "n-c", "C", "2026-09-01T00:00:00Z")
    await _run_of(seeded, "n-b-elsewhere", "B", "2026-09-01T00:00:00Z", tab_id="tab-2")

    runs = await seeded.list_nodes_by_tab_step(
        thread_id="t1", tab_id="tab-1", panel="bottom-up", step_id="B",
    )

    assert [n.node_id for n in runs] == ["n-b"]


@pytest.mark.asyncio
async def test_a_step_that_never_ran_has_no_history(seeded: JobStore) -> None:
    runs = await seeded.list_nodes_by_tab_step(
        thread_id="t1", tab_id="tab-1", panel="bottom-up", step_id="nothing",
    )

    assert runs == []
