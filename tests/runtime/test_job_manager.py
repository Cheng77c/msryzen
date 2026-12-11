"""Integration tests: JobManager submit → cancel → recovery (Task 6.3)."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import (
    TERMINAL_STATES,
    InputSpec,
    InputType,
    NodeLineageError,
    _utcnow,
)
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult
from topdown_agent.workspace import layout

#: The conversation every write here belongs to (lineage needs a registered thread).
TH = "t-job-manager"


# ---------------------------------------------------------------------------
# Fake ToolService infrastructure
# ---------------------------------------------------------------------------

# Where a fake run "wrote" its products. JobManager writes the node's run
# record (.node_fact.json, .run/, ro-crate) into the result's output_dir, so a
# fixed "/out" put those files at the filesystem root (C:\out on Windows).
# Replaced per test by the autouse fixture below.
_OUT = Path("/nonexistent-test-output")


@pytest.fixture(autouse=True)
def _isolated_out(tmp_path: Path) -> None:
    global _OUT
    _OUT = tmp_path / "fake-run-out"
    _OUT.mkdir()


def make_tool_result(
    tool: str = "topfd",
    run_id: str = "run-1",
    status: str = "completed",
    output_files: tuple[str, ...] | None = None,
    output_dir: str | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    cancelled_reason: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> ToolResult:
    now = _utcnow()
    if output_dir is None:
        output_dir = str(_OUT)
    if output_files is None:
        output_files = (str(_OUT / "f.msalign"),)
    return ToolResult(
        tool=tool,
        run_id=run_id,
        status=status,
        output_dir=output_dir,
        output_files=output_files,
        params_used={"threads": 4},
        exit_code=0 if status == "completed" else (1 if status == "failed" else None),
        started_at=now,
        finished_at=now,
        duration_seconds=1.0,
        error_code=error_code,
        error_message=error_message,
        cancelled_reason=cancelled_reason,
        metadata=metadata or {},
    )


class FakeRunHandle:
    """Controllable RunHandle for testing."""

    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None
        self._done_event = asyncio.Event()
        self._cancelled = False

    @property
    def done(self) -> bool:
        return self._done_event.is_set()

    @property
    def status(self) -> str:
        return self._result.status

    def complete(self) -> None:
        """Signal the handle as done (called from tests)."""
        self._done_event.set()

    def cancel(self) -> bool:
        if self._done_event.is_set():
            return False
        self._cancelled = True
        return True

    async def wait(self, timeout: float | None = None) -> ToolResult:
        await asyncio.wait_for(self._done_event.wait(), timeout=timeout or 10.0)
        return self._result

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        if not self._done_event.is_set():
            raise RuntimeError("not done")
        return self._result


class FakeToolService:
    """Minimal ToolService that returns pre-configured handles."""

    def __init__(self) -> None:
        self._handles: dict[str, FakeRunHandle] = {}

    def register(self, tool: str, handle: FakeRunHandle) -> None:
        self._handles[tool] = handle

    async def submit(
        self,
        tool: str,
        input_files: list[str],
        output_dir: str,
        params: dict[str, Any] | None = None,
    ) -> FakeRunHandle:
        handle = self._handles.get(tool)
        if handle is None:
            raise RuntimeError(f"no handle registered for {tool}")
        return handle

    def list_tools(self) -> list[str]:
        return list(self._handles)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest.fixture
def fake_svc() -> FakeToolService:
    return FakeToolService()


@pytest_asyncio.fixture
async def manager(
    fake_svc: FakeToolService,
    tmp_path: Path,
    store: JobStore,
) -> JobManager:  # type: ignore[misc]
    return JobManager(
        service=fake_svc,
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )


# ---------------------------------------------------------------------------
# Task 6.3 – submit_step → wait → COMPLETED
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_step_pending_then_running(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(
        make_tool_result(tool="topfd", run_id="r1", status="completed")
    )
    fake_svc.register("topfd", handle)

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/data/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={"threads": 4}, thread_id=TH,
    )

    node = await store.get_node(ref.node_id)
    assert node is not None
    assert node.status == "RUNNING"
    assert node.run_id == "r1"

    handle.complete()
    await asyncio.sleep(0.05)  # let watcher finish

    node = await store.get_node(ref.node_id)
    assert node is not None
    assert node.status == "COMPLETED"
    assert node.frozen_at is not None


@pytest.mark.asyncio
async def test_submit_step_returns_jobref(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(run_id="r2", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    assert ref.node_id
    assert ref.root_id == ref.node_id  # root node
    assert ref.mode == "job"


@pytest.mark.asyncio
async def test_submit_step_failed(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(
        make_tool_result(
            run_id="r3",
            status="failed",
            output_files=(),
            error_code="NON_ZERO_EXIT",
            error_message="exit code 1",
        )
    )
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.wait_for(manager._await_node(ref.node_id), timeout=5.0)

    node = await store.get_node(ref.node_id)
    assert node is not None
    assert node.status == "FAILED"
    assert node.error_code == "NON_ZERO_EXIT"
    assert node.frozen_at is not None


# ---------------------------------------------------------------------------
# Task 6.3 – cancel
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_running_node(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(
        make_tool_result(
            run_id="r4",
            status="cancelled",
            output_files=(),
            cancelled_reason="user abort",
        )
    )
    fake_svc.register("msconvert", handle)

    ref = await manager.submit_step(
        tool="msconvert",
        input_specs=[InputSpec(path="/f.raw", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )

    cancelled = await manager.cancel(ref.node_id, reason="user abort")
    assert cancelled is True

    node = await store.get_node(ref.node_id)
    assert node is not None
    assert node.status == "CANCEL_REQUESTED"

    handle.complete()
    await asyncio.sleep(0.05)

    node = await store.get_node(ref.node_id)
    assert node is not None
    assert node.status == "CANCELLED"
    assert node.frozen_at is not None


@pytest.mark.asyncio
async def test_cancel_terminal_node_returns_false(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(run_id="r5", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    result = await manager.cancel(ref.node_id)
    assert result is False


# ---------------------------------------------------------------------------
# Task 6.3 – recover_jobs
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_recover_jobs_closes_orphan_as_lost(
    manager: JobManager,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """Non-terminal nodes without active handles → FAILED / LOST on recover.

    Rewritten (P0-3b): this asserted DETACHED, a state no new code writes — a node
    stuck there was never closed out. Recovery now finishes it, as LOST."""
    # Insert RUNNING node directly (simulating a crash before handle was registered)
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    from topdown_agent.runtime.models import NodeFact
    node = NodeFact(
        node_id="orphan",
        root_id="r1",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={},
        status="RUNNING",
    )
    await store.insert_node(node)
    await store.update_node_running("orphan", "old-run")

    report = await manager.recover_jobs()

    assert "orphan" in report.lost
    recovered = await store.get_node("orphan")
    assert recovered is not None
    assert recovered.status == "FAILED" and recovered.error_code == "LOST"
    assert recovered.frozen_at is not None


@pytest.mark.asyncio
async def test_recover_jobs_does_not_complete_a_run_from_its_outputs_alone(
    manager: JobManager,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """An orphaned node whose outputs look complete on disk, with no result record,
    is LOST — not COMPLETED.

    Rewritten (P0-3b, N0): this asserted "outputs verify complete -> COMPLETED". That
    replayed the verdict with the exit code taken as 0, so a run that was still
    going (or had died half-way) with its required files already written was called
    finished. Only a result record — written once the runner has the complete
    verdict — can say a run finished (DEC-012c §1)."""
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    from topdown_agent.runtime.models import NodeFact
    out = tmp_path / "toppic_out"
    out.mkdir()
    (out / "x_toppic_prsm.tsv").write_text("junk\n")
    (out / "x_toppic_proteoform.tsv").write_text("junk\n")
    await store.insert_node(NodeFact(
        node_id="orphan-done", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="toppic",
        inputs=[InputSpec(path="/x_ms2.msalign", input_type=InputType.PRIMARY, name="msalign")],
        params={}, status="RUNNING", output_dir=str(out)))
    await store.update_node_running("orphan-done", "old-run")

    report = await manager.recover_jobs()

    assert "orphan-done" in report.lost and "orphan-done" not in report.recovered_completed
    recovered = await store.get_node("orphan-done")
    assert recovered is not None
    assert recovered.status == "FAILED" and recovered.error_code == "LOST"


@pytest.mark.asyncio
async def test_recover_jobs_finishes_a_run_from_its_result_record(
    manager: JobManager,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """The replacement for the old "orphan finished while the backend was down"
    case: with the run's own result record the node is COMPLETED, with the products
    the record names."""
    import dataclasses

    from topdown_agent.runtime import run_records
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    from topdown_agent.runtime.models import NodeFact
    out = tmp_path / "toppic_out"
    out.mkdir()
    await store.insert_node(NodeFact(
        node_id="orphan-done", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="toppic", params={"a": 1}, status="RUNNING", output_dir=str(out)))
    await store.update_node_running("orphan-done", "old-run")
    await store.upsert_active_run("orphan-done", "old-run")
    done = make_tool_result(
        tool="toppic", run_id="old-run", output_dir=str(out),
        output_files=(str(out / "x_toppic_prsm.tsv"),), metadata={"prsm_count": 5})
    assert run_records.write_result_record(out, "old-run", dataclasses.asdict(done))

    report = await manager.recover_jobs()

    assert "orphan-done" in report.recovered_completed
    recovered = await store.get_node("orphan-done")
    assert recovered is not None
    assert recovered.status == "COMPLETED"
    assert recovered.output_files == [str(out / "x_toppic_prsm.tsv")]
    assert recovered.metadata.get("prsm_count") == 5


@pytest.mark.asyncio
async def test_a_recovered_run_rewrites_the_records_the_agent_reads(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """After a restart the node was COMPLETED in the database while its
    status.json still said RUNNING and its workflow's run.json PENDING — the
    agent read those with bash and ran the finished ProMex again.

    Rewritten (P0-3b): the finished run is now known from its result record, not
    from "the outputs are there"."""
    import dataclasses
    import json

    from topdown_agent.runtime import run_records
    from topdown_agent.runtime.models import NodeFact
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    group = tmp_path / "wf__g1"
    out = group / "promex_ms1"
    out.mkdir(parents=True)
    run_records.write_status(out, {"status": "RUNNING", "tool": "promex", "message": "87%"})
    run_records.write_run_manifest(group, {"job_group_id": "g1", "steps": [
        {"step_id": "promex_ms1", "tool": "promex", "status": "PENDING"}]})
    await store.insert_node(NodeFact(
        node_id="orphan-promex", root_id="r1", parent_node_id=None, job_group_id="g1",
        tool="promex", params={}, status="RUNNING", output_dir=str(out),
        metadata={"workflow_step_id": "promex_ms1"},
    ))
    await store.update_node_running("orphan-promex", "old-run")
    await store.upsert_active_run("orphan-promex", "old-run")
    run_records.write_result_record(out, "old-run", dataclasses.asdict(make_tool_result(
        tool="promex", run_id="old-run", output_dir=str(out),
        output_files=(str(out / "a.ms1ft"),))))

    await manager.recover_jobs()

    status = json.loads((out / ".run" / "status.json").read_text())
    assert status["status"] == "COMPLETED" and status["node_id"] == "orphan-promex"
    step = json.loads((group / ".run" / "run.json").read_text())["steps"][0]
    assert step["status"] == "COMPLETED" and step["node_id"] == "orphan-promex"


@pytest.mark.asyncio
async def test_recover_jobs_skips_active_handles(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """Nodes with active in-memory handles must not be DETACHED by recover."""
    handle = FakeRunHandle(make_tool_result(run_id="r6", status="completed"))
    fake_svc.register("topfd", handle)

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )

    report = await manager.recover_jobs()
    assert ref.node_id not in report.lost and ref.node_id not in report.force_failed

    handle.complete()
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_recover_jobs_mark_failed_policy(
    manager: JobManager,
    store: JobStore,
) -> None:
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    from topdown_agent.runtime.models import NodeFact
    node = NodeFact(
        node_id="stranded",
        root_id="r1",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={},
        status="PENDING",
    )
    await store.insert_node(node)

    report = await manager.recover_jobs()
    assert "stranded" in report.lost

    recovered = await store.get_node("stranded")
    assert recovered is not None
    assert recovered.status == "FAILED"
    assert recovered.frozen_at is not None
    # Rewritten (P0-3b): was RESTART_RECOVERY with params and output_dir wiped.
    assert recovered.error_code == "LOST"


def test_recovery_methods_drop_dead_policy_parameter() -> None:
    import inspect

    assert "policy" not in inspect.signature(JobManager.recover_jobs).parameters
    assert "policy" not in inspect.signature(JobManager.reconcile_orphans).parameters


async def _finalized_between_list_and_detach(
    store: JobStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A RUNNING node that another writer finalizes right after recovery listed it.

    The listing is a snapshot; the per-node write comes later. A second process
    sharing jobs.db (desk-T6 stress: an external job writer racing a restarting
    backend) freezes the node in between.
    """
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    from topdown_agent.runtime.models import NodeFact
    await store.insert_node(NodeFact(
        node_id="raced", root_id="r1", parent_node_id=None, job_group_id=None,
        tool="topfd", params={}, status="RUNNING",
    ))
    await store.update_node_running("raced", "run-raced")
    real_list = store.list_non_terminal_nodes

    async def list_then_other_writer_finalizes():
        nodes = await real_list()
        await store.finalize_node("raced", make_tool_result(run_id="run-raced"))
        return nodes

    monkeypatch.setattr(store, "list_non_terminal_nodes", list_then_other_writer_finalizes)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["recover_jobs", "reconcile_orphans"])
async def test_recovery_tolerates_node_finalized_after_listing(
    manager: JobManager,
    store: JobStore,
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
) -> None:
    """recover_jobs runs inside studio_entry's graph build: an escaping
    FrozenNodeError fails graph load and the backend never becomes ready."""
    await _finalized_between_list_and_detach(store, monkeypatch)

    report = await getattr(manager, entry)()

    assert "raced" not in report.lost and "raced" not in report.force_failed
    node = await store.get_node("raced")
    assert node is not None and node.status == "COMPLETED"


# ---------------------------------------------------------------------------
# Lineage queries
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_job_returns_node_fact(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(run_id="r7", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    job = await manager.get_job(ref.node_id)
    assert job is not None
    assert job.node_id == ref.node_id
    assert job.status == "COMPLETED"


@pytest.mark.asyncio
async def test_get_node_returns_summary(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(run_id="r8", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()
    await asyncio.sleep(0.05)

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    from topdown_agent.runtime.models import LineageNodeSummary
    summary = await manager.get_node(ref.node_id)
    assert isinstance(summary, LineageNodeSummary)


@pytest.mark.asyncio
async def test_resolve_node_files_outputs(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(
        make_tool_result(run_id="r9", status="completed", output_files=(str(_OUT / "f.msalign"),))
    )
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    outputs = await manager.resolve_node_files(ref.node_id, role=None)
    assert str(_OUT / "f.msalign") in outputs


@pytest.mark.asyncio
async def test_resolve_node_files_by_role(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(run_id="r10", status="completed"))
    fake_svc.register("toppic", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="toppic",
        input_specs=[
            InputSpec(path="/ms2.msalign", input_type=InputType.PRIMARY, name="msalign"),
            InputSpec(path="/db.fasta", input_type=InputType.EXTERNAL, name="fasta"),
        ],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    primary_files = await manager.resolve_node_files(ref.node_id, role=InputType.PRIMARY)
    assert primary_files == ["/ms2.msalign"]

    external_files = await manager.resolve_node_files(ref.node_id, role=InputType.EXTERNAL)
    assert external_files == ["/db.fasta"]


# ---------------------------------------------------------------------------
# export_agent_context
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_export_agent_context_failed_node(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(
        make_tool_result(
            run_id="r11",
            status="failed",
            output_files=(),
            error_code="NON_ZERO_EXIT",
            error_message="crash",
        )
    )
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    bundle = await manager.export_agent_context(ref.node_id)
    assert bundle.failure_summary is not None
    assert bundle.failure_summary["error_code"] == "NON_ZERO_EXIT"
    assert bundle.cancel_summary is None


# ---------------------------------------------------------------------------
# JSON sidecar
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_export_node_fact_json(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    import json

    handle = FakeRunHandle(make_tool_result(run_id="r12", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={"threads": 4}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    path = await manager.export_node_fact_json(ref.node_id)
    assert path is not None
    data = json.loads(Path(path).read_text())
    assert data["node_id"] == ref.node_id
    assert data["tool"] == "topfd"
    assert "params_fingerprint" in data


@pytest.mark.asyncio
async def test_sidecar_lands_in_output_dir(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
) -> None:
    """Sidecar co-locates with the node's per-thread output_dir, not the
    deployment-level workspace root."""
    out_dir = tmp_path / "thread_ws" / layout.PRODUCT_RUNS_DIR / "abc123"
    handle = FakeRunHandle(make_tool_result(run_id="r-od", status="completed", output_dir=str(out_dir)))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(out_dir),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    path = await manager.export_node_fact_json(ref.node_id)
    assert path == str(out_dir / ".node_fact.json")
    assert Path(path).is_file()


@pytest.mark.asyncio
async def test_sidecar_falls_back_when_no_output_dir(
    manager: JobManager,
    fake_svc: FakeToolService,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """When output_dir is unavailable, sidecar falls back to the deployment
    workspace root (tmp_path, the manager fixture's workspace_root)."""
    handle = FakeRunHandle(make_tool_result(run_id="r-nod", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    # Force the node to look like it has no output_dir.
    real_get_node = manager._store.get_node

    async def _patched(node_id: str):
        node = await real_get_node(node_id)
        if node is not None:
            object.__setattr__(node, "output_dir", None)
        return node

    monkeypatch.setattr(manager._store, "get_node", _patched)

    path = await manager.export_node_fact_json(ref.node_id)
    safe = Path(ref.node_id).name
    assert path == str(tmp_path / layout.PRODUCT_RUNS_DIR / safe / ".node_fact.json")
    assert Path(path).is_file()


def test_workspace_of_recognizes_product_runs_dir(tmp_path: Path) -> None:
    from topdown_agent.runtime.job_manager import _workspace_of

    ws = tmp_path / "ws"
    assert _workspace_of(str(ws / layout.PRODUCT_RUNS_DIR / "r-1" / "step")) == str(ws)
    assert _workspace_of(str(ws / "jobs" / "r-1")) is None


# ---------------------------------------------------------------------------
# submit_step must create the (single) v1 NodeRun row so the run-history
# endpoints + inspector have a row to read. (Versioning/rerun was removed;
# every node now has exactly one run at version=1.)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_submit_step_creates_v1_node_run(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    handle = FakeRunHandle(make_tool_result(tool="topfd", run_id="r-v1", status="completed"))
    fake_svc.register("topfd", handle)
    handle.complete()

    ref = await manager.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
        output_dir=str(tmp_path / "out"),
        params={"threads": 4}, thread_id=TH,
    )
    await asyncio.sleep(0.05)

    runs = await store.list_node_runs(ref.node_id)
    assert len(runs) == 1
    assert runs[0].version == 1
    assert runs[0].params == {"threads": 4}
    assert runs[0].status == "COMPLETED"

    node = await store.get_node(ref.node_id)
    assert node is not None and node.latest_run_id == runs[0].run_id


@pytest.mark.asyncio
async def test_submit_step_v1_marked_failed_on_submit_error(
    manager: JobManager,
    fake_svc: FakeToolService,
    store: JobStore,
    tmp_path: Path,
) -> None:
    """When ToolService.submit raises, the v1 row should mirror FAILED so the
    version-history panel matches the NodeFact terminal state."""
    # No handle registered for "topfd" → FakeToolService.submit raises.
    with pytest.raises(RuntimeError):
        await manager.submit_step(
            tool="topfd",
            input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY, name="spectrum")],
            output_dir=str(tmp_path / "out"),
            params={}, thread_id=TH,
        )

    failed = [n for n in await store.list_recent_nodes() if n.status == "FAILED"]
    assert len(failed) == 1
    runs = await store.list_node_runs(failed[0].node_id)
    assert len(runs) == 1
    assert runs[0].status == "FAILED"
    assert runs[0].error_code == "SUBMIT_FAILED"


@pytest.mark.asyncio
async def test_a_node_whose_run_row_cannot_be_written_is_not_left_pending(
    manager: JobManager,
    store: JobStore,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """pruk2026 PXD060431: insert_node_run failed after the node row was
    written; the node stayed PENDING for good and the goal, waiting for the
    thread's jobs, never took another turn."""
    await seed_thread(store, "t-orphan")
    import sqlite3

    async def broken(run):
        raise sqlite3.OperationalError("cannot start a transaction within a transaction")

    monkeypatch.setattr(store, "insert_node_run", broken)
    with pytest.raises(sqlite3.OperationalError):
        await manager.submit_step(
            tool="topfd",
            input_specs=[InputSpec(path="/f.mzML", input_type=InputType.PRIMARY,
                                   name="spectrum")],
            output_dir=str(tmp_path / "out"),
            params={},
            thread_id="t-orphan",
        )
    assert not await store.thread_has_active_jobs("t-orphan")
