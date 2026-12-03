"""P0-3b red/green cases B1, B4, B7, B8 (rule 17: red on the old code).

Written against the API that exists both before and after the change
(``JobManager.recover_jobs`` / ``reconcile_orphans``, ``JobStore``,
``AgentAdapter.submit_dag_oneshot``), so on the old commit they fail on the
*assertion* (the old wrong answer), not on a missing import.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, record_tab_run, seed_thread
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore

TH = "t-test"


class _Svc:
    """What recovery used to ask the service: 'are the required outputs on disk?'.
    It says yes — the situation N0 mistook for a finished run. The new code never asks."""

    async def verify_outputs(self, tool, output_dir, params, input_paths):
        return ((str(Path(output_dir) / "x_toppic_prsm.tsv"),), (), {})

    def list_tools(self):
        return []


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def manager(tmp_path: Path, store: JobStore) -> JobManager:  # type: ignore[misc]
    return JobManager(service=_Svc(), workspace_root=tmp_path, store=store,
                      lineage_store=LineageStore())


async def _running_node(store, node_id, out: Path, *, group=None, step=None, status="RUNNING"):
    await store.ensure_lineage_root("r1", "/f.raw", thread_id=TH)
    out.mkdir(parents=True, exist_ok=True)
    await store.insert_node(NodeFact(
        node_id=node_id, root_id="r1", parent_node_id=None, job_group_id=group,
        tool="toppic", params={"k": 1}, status="RUNNING", output_dir=str(out),
        metadata={"workflow_step_id": step} if step else {}))
    await store.update_node_running(node_id, f"run-{node_id}")
    await store.upsert_active_run(node_id, f"run-{node_id}")


def _outputs_complete(out: Path) -> None:
    (out / "x_toppic_prsm.tsv").write_text("junk\n")
    (out / "x_toppic_proteoform.tsv").write_text("junk\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("attempt", range(10))
async def test_b1_outputs_written_but_no_result_record_is_lost(
    manager: JobManager, store: JobStore, tmp_path: Path, attempt: int,
) -> None:
    """B1: the backend died after the products were written, before the run's
    result record: after the restart the node must not be COMPLETED."""
    out = tmp_path / f"out{attempt}"
    await _running_node(store, "n1", out)
    _outputs_complete(out)

    await manager.recover_jobs()

    node = await store.get_node("n1")
    assert node is not None
    assert node.status == "FAILED" and node.error_code == "LOST", (node.status, node.error_code)


@pytest.mark.asyncio
async def test_b4_monitor_does_not_complete_a_run_whose_watcher_died(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """B4 (logic half): the periodic monitor found a RUNNING node whose watcher
    died and whose outputs look complete; it used to call it COMPLETED while
    the process might still run."""
    out = tmp_path / "out"
    await _running_node(store, "n4", out)
    _outputs_complete(out)

    async def _done() -> None:
        return

    task = asyncio.ensure_future(_done())
    await asyncio.sleep(0)
    manager._watchers["n4"] = task

    await manager.reconcile_orphans()

    node = await store.get_node("n4")
    assert node is not None
    assert node.status == "FAILED" and node.error_code == "LOST", (node.status, node.error_code)


def _manifest(base: Path, group: str, steps: list[dict], **extra) -> None:
    (base / ".run").mkdir(parents=True, exist_ok=True)
    (base / ".run" / "run.json").write_text(json.dumps(
        {"job_group_id": group, "template_id": "t", "steps": steps, **extra}))


async def _tab_run(store: JobStore, group: str) -> str:
    run_id = f"tab-{group}"
    await record_tab_run(store, run_id=run_id, thread_id="th", panel="top-down", tab_id="tab", job_group_id=group,
        dag_snapshot={"steps": [], "edges": []})
    return run_id


async def _tab(store: JobStore, run_id: str) -> dict:
    row = await store.get_tab_run(run_id)
    assert row is not None
    return row


@pytest.mark.asyncio
async def test_b7a_execution_interrupted_tab_run_is_interrupted(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """B7 case 1: step 2 was running when the backend died, step 3 never began."""
    base = tmp_path / "wf"
    await _running_node(store, "a", base / "s1", group="g1", step="s1")
    await _running_node(store, "b", base / "s2", group="g1", step="s2")
    await store.finalize_node("a", __import__("topdown_agent.service.models", fromlist=["ToolResult"]).ToolResult(
        tool="toppic", run_id="run-a", status="completed", output_dir=str(base / "s1"),
        output_files=(), params_used={}, exit_code=0, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=60.0))
    _manifest(base, "g1", [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "a"},
        {"step_id": "s2", "tool": "toppic", "status": "PENDING"},
        {"step_id": "s3", "tool": "toppic", "status": "PENDING"}])
    run_id = await _tab_run(store, "g1")

    await manager.recover_jobs()

    row = await _tab(store, run_id)
    assert row["finished_at"] is not None
    assert row["aggregate_status"] == "INTERRUPTED"            # L3 §2.3: not a failure


@pytest.mark.asyncio
async def test_b7b_bookkeeping_interrupted_tab_run_is_completed(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """B7 case 2: every step finished; only the tab summary was never written."""
    from topdown_agent.service.models import ToolResult
    base = tmp_path / "wf"
    for nid, step in (("a", "s1"), ("b", "s2")):
        await _running_node(store, nid, base / step, group="g2", step=step)
        await store.finalize_node(nid, ToolResult(
            tool="toppic", run_id=f"run-{nid}", status="completed", output_dir=str(base / step),
            output_files=(), params_used={}, exit_code=0, started_at="2026-01-01T00:00:00Z",
            finished_at="2026-01-01T00:01:00Z", duration_seconds=60.0))
    _manifest(base, "g2", [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "a"},
        {"step_id": "s2", "tool": "toppic", "status": "COMPLETED", "node_id": "b"}])
    run_id = await _tab_run(store, "g2")

    await manager.recover_jobs()

    row = await _tab(store, run_id)
    assert row["finished_at"] is not None
    assert row["aggregate_status"] == "COMPLETED"


@pytest.mark.asyncio
async def test_b7c_unstarted_steps_are_skipped_and_the_run_interrupted(
    manager: JobManager, store: JobStore, tmp_path: Path,
) -> None:
    """B7 case 3: the runner died between steps; steps 2 and 3 have no node."""
    from topdown_agent.service.models import ToolResult
    base = tmp_path / "wf"
    await _running_node(store, "a", base / "s1", group="g3", step="s1")
    await store.finalize_node("a", ToolResult(
        tool="toppic", run_id="run-a", status="completed", output_dir=str(base / "s1"),
        output_files=(), params_used={}, exit_code=0, started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:01:00Z", duration_seconds=60.0))
    _manifest(base, "g3", [
        {"step_id": "s1", "tool": "toppic", "status": "COMPLETED", "node_id": "a"},
        {"step_id": "s2", "tool": "toppic", "status": "PENDING"},
        {"step_id": "s3", "tool": "toppic", "status": "PENDING"}])
    run_id = await _tab_run(store, "g3")

    await manager.recover_jobs()

    row = await _tab(store, run_id)
    assert row["finished_at"] is not None
    assert row["aggregate_status"] == "INTERRUPTED"
    steps = json.loads((base / ".run" / "run.json").read_text())["steps"]
    assert [s["status"] for s in steps] == ["COMPLETED", "SKIPPED", "SKIPPED"]


@pytest.mark.asyncio
async def test_b8_user_cancel_of_a_dag_run_summarises_as_cancelled(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    """B8: the user cancelled a step of a DAG run; the tab summary said FAILED."""
    await seed_thread(store, "t-cancel")
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    template = MagicMock()
    template.steps = []
    template.edges = []
    monkeypatch.setattr("topdown_agent.templates.loader.validate",
                        lambda dag_dict, origin="user", specs=None: template)

    async def cancelled_workflow(*args, **kwargs):
        # what dag_runner returns after a cancelled step: the step CANCELLED and failed_at set
        return WorkflowRef(
            job_group_id="g", template_id="t", output_dir="/tmp/out", head_node_id=None,
            tail_node_id=None, failed_at="s1",
            steps=[StepRun(step_id="s1", tool="msconvert", node_id="n1", status="CANCELLED",
                           output_dir="/tmp/out/s1", output_files=[])])

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", cancelled_workflow)
    fake_thread_store = MagicMock()
    fake_thread_store.initialize = AsyncMock(return_value=None)
    monkeypatch.setattr("topdown_agent.runtime.state_db.get_thread_store", lambda: fake_thread_store)
    adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]

    _, task = await adapter.submit_dag_oneshot(
        steps=[{"step_id": "s1", "tool": "msconvert"}], edges=[], raw_paths=[], fasta_path=None,
        overrides=None, idempotency_key=None, thread_id="t-cancel", panel="bottom-up",
        tab_id="tab-cancel")
    await task

    runs = await store.list_tab_runs(thread_id="t-cancel", panel="bottom-up", tab_id="tab-cancel")
    assert runs[0]["finished_at"] is not None
    assert runs[0]["aggregate_status"] == "CANCELLED"
