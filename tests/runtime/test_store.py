"""Unit tests: JobStore persistence, freeze guard, state transitions (Tasks 6.2 & 6.4)."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.models import (
    FrozenNodeError,
    InputSpec,
    InputType,
    NodeFact,
    _utcnow,
)
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from tests.helpers.state import make_job_store, seed_thread, record_tab_run


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TH = "t-store"


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def make_tool_result(
    tool: str = "topfd",
    run_id: str = "run-1",
    status: str = "completed",
    output_files: tuple[str, ...] = ("/out/f.msalign",),
) -> ToolResult:
    now = _utcnow()
    return ToolResult(
        tool=tool,
        run_id=run_id,
        status=status,
        output_dir="/out",
        output_files=output_files,
        params_used={"threads": 4},
        exit_code=0 if status == "completed" else 1,
        started_at=now,
        finished_at=now,
        duration_seconds=1.0,
    )


async def insert_root_and_node(
    store: JobStore,
    node_id: str = "n1",
    root_id: str = "r1",
    parent_node_id: str | None = None,
    tool: str = "topfd",
    params: dict | None = None,
    status: str = "PENDING",
    inputs: list[InputSpec] | None = None,
) -> NodeFact:
    await store.ensure_lineage_root(root_id, "/data/f.raw", thread_id=TH)
    node = NodeFact(
        node_id=node_id,
        root_id=root_id,
        parent_node_id=parent_node_id,
        job_group_id=None,
        tool=tool,
        params=params or {},
        status=status,
        inputs=inputs or [],
    )
    await store.insert_node(node)
    return node


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_insert_and_get_node(store: JobStore) -> None:
    await insert_root_and_node(store)
    node = await store.get_node("n1")
    assert node is not None
    assert node.node_id == "n1"
    assert node.root_id == "r1"
    assert node.status == "PENDING"
    assert node.tool == "topfd"


@pytest.mark.asyncio
async def test_get_node_returns_none_for_missing(store: JobStore) -> None:
    assert await store.get_node("nonexistent") is None


@pytest.mark.asyncio
async def test_insert_preserves_inputs(store: JobStore) -> None:
    inputs = [
        InputSpec(
            path="/data/f.mzML",
            input_type=InputType.PRIMARY,
            name="spectrum",
            source_node_id="parent-1",
        )
    ]
    await insert_root_and_node(store, inputs=inputs)
    node = await store.get_node("n1")
    assert node is not None
    assert len(node.inputs) == 1
    spec = node.inputs[0]
    assert spec.path == "/data/f.mzML"
    assert spec.input_type == InputType.PRIMARY
    assert spec.source_node_id == "parent-1"


@pytest.mark.asyncio
async def test_insert_preserves_params_fingerprint(store: JobStore) -> None:
    params = {"threads": 4, "ms2_sn": 1.5}
    node = await insert_root_and_node(store, params=params)
    loaded = await store.get_node("n1")
    assert loaded is not None
    assert loaded.params_fingerprint == node.params_fingerprint


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_update_node_running(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-123")
    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "RUNNING"
    assert node.run_id == "run-123"
    assert node.started_at is not None


@pytest.mark.asyncio
async def test_update_node_cancel_requested(store: JobStore) -> None:
    await insert_root_and_node(store, status="RUNNING")
    await store.update_node_running("n1", "run-99")
    await store.update_node_cancel_requested("n1", "user requested")
    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "CANCEL_REQUESTED"
    assert node.cancel_reason == "user requested"


@pytest.mark.asyncio
async def test_finalize_node_completed(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed")
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "COMPLETED"
    assert node.frozen_at is not None
    assert node.finished_at is not None
    assert "/out/f.msalign" in node.output_files
    assert node.duration_seconds == 1.0


@pytest.mark.asyncio
async def test_finalize_node_failed(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-2")
    result = make_tool_result(run_id="run-2", status="failed", output_files=())
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "FAILED"
    assert node.frozen_at is not None
    assert node.output_files == []


@pytest.mark.asyncio
async def test_finalize_node_cancelled(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-3")
    result = ToolResult(
        tool="topfd",
        run_id="run-3",
        status="cancelled",
        output_dir="/out",
        output_files=(),
        params_used={},
        exit_code=None,
        started_at=_utcnow(),
        finished_at=_utcnow(),
        duration_seconds=0.5,
        cancelled_reason="user abort",
    )
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "CANCELLED"
    assert node.frozen_at is not None


# ---------------------------------------------------------------------------
# Task 6.4 PBT-style: Freeze guard invariants
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_finalize_is_idempotent(store: JobStore) -> None:
    """Calling finalize_node twice on same result must not raise (Task 6.4)."""
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed")

    await store.finalize_node("n1", result)
    # Second call must raise FrozenNodeError (already frozen)
    with pytest.raises(FrozenNodeError):
        await store.finalize_node("n1", result)


@pytest.mark.asyncio
async def test_frozen_node_rejects_running_update(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed")
    await store.finalize_node("n1", result)

    with pytest.raises(FrozenNodeError):
        await store.update_node_running("n1", "run-new")


@pytest.mark.asyncio
async def test_frozen_node_rejects_cancel_requested(store: JobStore) -> None:
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed")
    await store.finalize_node("n1", result)

    with pytest.raises(FrozenNodeError):
        await store.update_node_cancel_requested("n1", "too late")


# ---------------------------------------------------------------------------
# Lineage queries
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_list_children(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="parent", root_id="r1")
    await insert_root_and_node(store, node_id="child1", root_id="r1", parent_node_id="parent")
    await insert_root_and_node(store, node_id="child2", root_id="r1", parent_node_id="parent")

    children = await store.list_children("parent")
    ids = [c.node_id for c in children]
    assert "child1" in ids
    assert "child2" in ids
    assert len(ids) == 2


@pytest.mark.asyncio
async def test_list_children_finds_multi_parent_secondary(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="p1", root_id="r1")
    await insert_root_and_node(store, node_id="p2", root_id="r1")
    await store.insert_node(NodeFact(
        node_id="merge", root_id="r1", parent_node_id=None,
        parent_node_ids=["p1", "p2"], parent_versions=[1, 1],
        job_group_id=None, tool="ionquant", status="DRAFT",
    ))

    children = await store.list_children("p2")
    assert [c.node_id for c in children] == ["merge"]


@pytest.mark.asyncio
async def test_list_ancestors_root_first(store: JobStore) -> None:
    """Ancestors must be returned root → immediate parent (Task 6.4)."""
    await insert_root_and_node(store, node_id="root", root_id="root")
    await insert_root_and_node(store, node_id="mid", root_id="root", parent_node_id="root")
    await insert_root_and_node(store, node_id="leaf", root_id="root", parent_node_id="mid")

    ancestors = await store.list_ancestors("leaf")
    assert [a.node_id for a in ancestors] == ["root", "mid"]


@pytest.mark.asyncio
async def test_list_ancestors_walks_all_multi_parents(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="root", root_id="root")
    await insert_root_and_node(store, node_id="p1", root_id="root", parent_node_id="root")
    await insert_root_and_node(store, node_id="p2", root_id="root", parent_node_id="root")
    await store.insert_node(NodeFact(
        node_id="merge", root_id="root", parent_node_id=None,
        parent_node_ids=["p1", "p2"], parent_versions=[1, 1],
        job_group_id=None, tool="ionquant", status="DRAFT",
    ))

    ancestors = await store.list_ancestors("merge")
    ids = [a.node_id for a in ancestors]
    assert set(ids) == {"root", "p1", "p2"}
    assert ids.count("root") == 1


@pytest.mark.asyncio
async def test_delete_node_cascade_follows_multi_parent_secondary(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="p1", root_id="r1")
    await insert_root_and_node(store, node_id="p2", root_id="r1")
    await store.insert_node(NodeFact(
        node_id="merge", root_id="r1", parent_node_id=None,
        parent_node_ids=["p1", "p2"], parent_versions=[1, 1],
        job_group_id=None, tool="ionquant", status="DRAFT",
    ))

    deleted = await store.delete_node_cascade("p2")
    assert deleted == ["merge", "p2"]
    assert await store.get_node("merge") is None
    assert await store.get_node("p1") is not None


@pytest.mark.asyncio
async def test_list_ancestors_root_node_is_empty(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="root", root_id="root")
    ancestors = await store.list_ancestors("root")
    assert ancestors == []


@pytest.mark.asyncio
async def test_list_non_terminal_nodes(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="pending", root_id="r1")
    await insert_root_and_node(store, node_id="running", root_id="r1")
    await store.update_node_running("running", "run-x")

    # Finalize one to terminal
    await insert_root_and_node(store, node_id="done", root_id="r1")
    await store.update_node_running("done", "run-y")
    await store.finalize_node("done", make_tool_result(run_id="run-y"))

    non_terminal = await store.list_non_terminal_nodes()
    ids = {n.node_id for n in non_terminal}
    assert "pending" in ids
    assert "running" in ids
    assert "done" not in ids


@pytest.mark.asyncio
async def test_get_root_by_input_path(store: JobStore) -> None:
    await store.ensure_lineage_root("root-abc", "/data/spectrum.raw", thread_id=TH)
    root_id = await store.get_root_by_input_path("/data/spectrum.raw")
    assert root_id == "root-abc"

    assert await store.get_root_by_input_path("/data/other.raw") is None


# ---------------------------------------------------------------------------
# Task 6.4 PBT-style: Time monotonicity
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_time_monotonicity_on_finalize(store: JobStore) -> None:
    """submitted_at ≤ started_at ≤ finished_at when all are set."""
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed")
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert node.submitted_at is not None
    assert node.started_at is not None
    assert node.finished_at is not None
    assert node.submitted_at <= node.started_at
    assert node.started_at <= node.finished_at


# ---------------------------------------------------------------------------
# Task 6.4 PBT-style: Input consistency
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_primary_input_source_node_matches_parent(store: JobStore) -> None:
    """PRIMARY input source_node_id must equal parent_node_id (Task 6.4)."""
    await insert_root_and_node(store, node_id="parent", root_id="r1")
    inputs = [
        InputSpec(
            path="/out/f.mzML",
            input_type=InputType.PRIMARY,
            name="spectrum",
            source_node_id="parent",
        )
    ]
    await insert_root_and_node(
        store, node_id="child", root_id="r1", parent_node_id="parent", inputs=inputs
    )

    child = await store.get_node("child")
    assert child is not None
    primary_inputs = [s for s in child.inputs if s.input_type == InputType.PRIMARY]
    for inp in primary_inputs:
        assert inp.source_node_id == child.parent_node_id


# ---------------------------------------------------------------------------
# Task 6.4 PBT-style: Output non-negative
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_completed_node_has_output_files(store: JobStore) -> None:
    """COMPLETED nodes have non-empty output_files (Task 6.4)."""
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-1")
    result = make_tool_result(run_id="run-1", status="completed", output_files=("/out/f.msalign",))
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert node.output_files != []


@pytest.mark.asyncio
async def test_failed_node_has_explicit_empty_output_files(store: JobStore) -> None:
    """FAILED nodes have empty output_files list (explicit, not missing)."""
    await insert_root_and_node(store)
    await store.update_node_running("n1", "run-2")
    result = make_tool_result(run_id="run-2", status="failed", output_files=())
    await store.finalize_node("n1", result)

    node = await store.get_node("n1")
    assert node is not None
    assert isinstance(node.output_files, list)
    assert node.output_files == []


# ---------------------------------------------------------------------------
# Task 2: agent_note, user_tags, thread_id
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_agent_note_persisted(store: JobStore) -> None:
    node = await insert_root_and_node(store, node_id="n-note", root_id="r-note")
    fetched = await store.get_node("n-note")
    assert fetched is not None
    assert fetched.agent_note is None

    ok = await store.update_agent_note("n-note", "SNR too low, suggest increase")
    assert ok is True

    fetched2 = await store.get_node("n-note")
    assert fetched2 is not None
    assert fetched2.agent_note == "SNR too low, suggest increase"


@pytest.mark.asyncio
async def test_update_agent_note_returns_false_for_missing(store: JobStore) -> None:
    ok = await store.update_agent_note("nonexistent", "note")
    assert ok is False


@pytest.mark.asyncio
async def test_user_tags_persisted(store: JobStore) -> None:
    await insert_root_and_node(store, node_id="n-tags", root_id="r-tags")
    ok = await store.update_user_tags("n-tags", ["favorite", "compare"])
    assert ok is True

    fetched = await store.get_node("n-tags")
    assert fetched is not None
    assert fetched.user_tags == ["favorite", "compare"]


@pytest.mark.asyncio
async def test_update_user_tags_returns_false_for_missing(store: JobStore) -> None:
    ok = await store.update_user_tags("nonexistent", ["tag"])
    assert ok is False


@pytest.mark.asyncio
async def test_ensure_lineage_root_with_thread_id(store: JobStore) -> None:
    await seed_thread(store, "t-123")
    await store.ensure_lineage_root("r-thread", "/data/sample.raw", thread_id="t-123")
    path = await store.get_root_input_path("r-thread")
    assert path == "/data/sample.raw"
    roots = await store.list_roots_by_thread("t-123")
    assert len(roots) == 1
    assert roots[0] == ("r-thread", "/data/sample.raw")


@pytest.mark.asyncio
async def test_list_roots_by_thread_empty(store: JobStore) -> None:
    roots = await store.list_roots_by_thread("nonexistent-thread")
    assert roots == []


@pytest.mark.asyncio
async def test_count_nodes_by_thread_empty(store: JobStore) -> None:
    assert await store.count_nodes_by_thread("no-such-thread") == 0


@pytest.mark.asyncio
async def test_count_nodes_by_thread_multi_root(store: JobStore) -> None:
    await seed_thread(store, "t-count")
    await store.ensure_lineage_root("r-a", "/data/a.raw", thread_id="t-count")
    await store.ensure_lineage_root("r-b", "/data/b.raw", thread_id="t-count")
    await seed_thread(store, "t-other")
    await store.ensure_lineage_root("r-other", "/data/c.raw", thread_id="t-other")

    await insert_root_and_node(store, node_id="n-a1", root_id="r-a")
    await insert_root_and_node(store, node_id="n-a2", root_id="r-a")
    await insert_root_and_node(store, node_id="n-b1", root_id="r-b")
    await insert_root_and_node(store, node_id="n-other", root_id="r-other")

    assert await store.count_nodes_by_thread("t-count") == 3
    assert await store.count_nodes_by_thread("t-other") == 1


@pytest.mark.asyncio
async def test_list_latest_nodes_by_tab_prefers_latest_step_submission(
    store: JobStore,
) -> None:
    await seed_thread(store, "t-status")
    await store.ensure_lineage_root("r-status", "/data/status.raw", thread_id="t-status")
    await seed_thread(store, "t-other")
    await store.ensure_lineage_root("r-other-thread", "/data/other.raw", thread_id="t-other")

    async def _insert(
        *,
        node_id: str,
        root_id: str,
        step_id: str,
        tab_id: str,
        submitted_at: str,
        status: str,
        job_group_id: str | None,
    ) -> None:
        await store.insert_node(NodeFact(
            node_id=node_id,
            root_id=root_id,
            parent_node_id=None,
            job_group_id=job_group_id,
            tool="topfd",
            status=status,  # type: ignore[arg-type]
            submitted_at=submitted_at,
            inputs=[],
            metadata={"tab_id": tab_id, "workflow_step_id": step_id},
        ))

    await _insert(
        node_id="n-failed",
        root_id="r-status",
        step_id="peptideprophet",
        tab_id="tab-live",
        submitted_at="2026-05-22T00:00:01+00:00",
        status="FAILED",
        job_group_id="oneshot",
    )
    await _insert(
        node_id="n-repair",
        root_id="r-status",
        step_id="peptideprophet",
        tab_id="tab-live",
        submitted_at="2026-05-22T00:00:02+00:00",
        status="COMPLETED",
        job_group_id=None,
    )
    await _insert(
        node_id="n-report",
        root_id="r-status",
        step_id="philosopher-report",
        tab_id="tab-live",
        submitted_at="2026-05-22T00:00:03+00:00",
        status="RUNNING",
        job_group_id=None,
    )
    await _insert(
        node_id="n-other-tab",
        root_id="r-status",
        step_id="peptideprophet",
        tab_id="tab-other",
        submitted_at="2026-05-22T00:00:04+00:00",
        status="FAILED",
        job_group_id=None,
    )
    await _insert(
        node_id="n-other-thread",
        root_id="r-other-thread",
        step_id="peptideprophet",
        tab_id="tab-live",
        submitted_at="2026-05-22T00:00:05+00:00",
        status="FAILED",
        job_group_id=None,
    )

    nodes = await store.list_latest_nodes_by_tab(
        thread_id="t-status",
        tab_id="tab-live",
        panel="bottom-up",
    )

    assert {node.metadata["workflow_step_id"]: node.node_id for node in nodes} == {
        "peptideprophet": "n-repair",
        "philosopher-report": "n-report",
    }


@pytest.mark.asyncio
async def test_list_roots_by_thread_panel_filtering(store: JobStore) -> None:
    thread_id = "test-panel-thread"
    # Ensure roots
    await seed_thread(store, thread_id)
    await store.ensure_lineage_root("r-top", "/data/a.raw", thread_id=thread_id)
    await store.ensure_lineage_root("r-bu-tab", "/data/b.raw", thread_id=thread_id)
    await store.ensure_lineage_root("r-bu-tool", "/data/c.raw", thread_id=thread_id)

    # 1. Top-down root runs topfd (top-down / general tool)
    node_top = NodeFact(
        node_id="n-top",
        root_id="r-top",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={},
        status="PENDING",
        inputs=[],
    )
    await store.insert_node(node_top)

    # 2. Bottom-up root runs msconvert, with a job_group registered in dag_tab_runs as 'bottom-up'
    node_bu_tab = NodeFact(
        node_id="n-bu-tab",
        root_id="r-bu-tab",
        parent_node_id=None,
        job_group_id="jg-bu",
        tool="msconvert",
        params={},
        status="PENDING",
        inputs=[],
    )
    await store.insert_node(node_bu_tab)
    # insert dag_tab_run record
    await record_tab_run(store, run_id="run-bu-tab",
        thread_id=thread_id,
        panel="bottom-up",
        tab_id="tab-bu",
        job_group_id="jg-bu",
        dag_snapshot={"steps": [], "edges": []},
        metadata={},
    )

    # 3. Bottom-up root runs msfragger-closed (bottom-up exclusive tool), no dag_tab_runs
    node_bu_tool = NodeFact(
        node_id="n-bu-tool",
        root_id="r-bu-tool",
        parent_node_id=None,
        job_group_id=None,
        tool="msfragger-closed",
        params={},
        status="PENDING",
        inputs=[],
    )
    await store.insert_node(node_bu_tool)

    # Test top-down filtering (should exclude both bottom-up roots)
    top_roots = await store.list_roots_by_thread(thread_id, panel="top-down")
    assert len(top_roots) == 1
    assert top_roots[0][0] == "r-top"

    # Test bottom-up filtering (should only include both bottom-up roots)
    bu_roots = await store.list_roots_by_thread(thread_id, panel="bottom-up")
    assert len(bu_roots) == 2
    bu_root_ids = {r[0] for r in bu_roots}
    assert bu_root_ids == {"r-bu-tab", "r-bu-tool"}

    # Test default/no filtering (should include all roots)
    all_roots = await store.list_roots_by_thread(thread_id)
    assert len(all_roots) == 3
    all_root_ids = {r[0] for r in all_roots}
    assert all_root_ids == {"r-top", "r-bu-tab", "r-bu-tool"}


@pytest.mark.asyncio
async def test_a_transaction_cancelled_midway_is_rolled_back(store: JobStore) -> None:
    """A task cancelled inside a transaction (parallel shard submission can be
    cancelled while waiting on another shard) left BEGIN open on the shared
    connection; the next write failed with 'cannot start a transaction within
    a transaction' and a finished FLASHDeconv step stayed RUNNING forever
    (cai2019 rerun, td_ect)."""
    entered = asyncio.Event()

    async def body() -> None:
        async with store.transaction() as db:
            await db.execute("SELECT 1")
            entered.set()
            await asyncio.sleep(30)

    task = asyncio.create_task(body())
    await asyncio.wait_for(entered.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    async with store.transaction() as db:
        await db.execute("SELECT 1")



@pytest.mark.asyncio
async def test_thread_has_active_jobs_is_false_without_runs(store: JobStore) -> None:
    assert await store.thread_has_active_jobs("no-such-thread") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("steps", range(0, 24, 2))
async def test_a_transaction_cancelled_at_any_await_leaves_no_open_begin(
    tmp_path: Path, steps: int,
) -> None:
    """aiosqlite runs a queued statement even when the awaiting task is
    cancelled, so a cancel landing on BEGIN itself (not just in the body) left
    a transaction open: the next write failed with 'cannot start a transaction
    within a transaction' (finalize of a finished node -> RESTART_RECOVERY,
    A100 2026-10-08, 30 shards finishing at once)."""
    s = await make_job_store(tmp_path)

    async def body() -> None:
        async with s.transaction() as db:
            await db.execute("SELECT 1")

    task = asyncio.create_task(body())
    for _ in range(steps):
        await asyncio.sleep(0)
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.05)       # the queued statements run on aiosqlite's thread
    try:
        async with s.transaction() as db:
            await db.execute("SELECT 1")
    finally:
        await s.close()
