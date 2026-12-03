"""PF-3 through the real adapter path: a workflow whose step was refused at submit
(no node row) ends with its reason on the run's history row."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.helpers.state import seed_thread
from tests.runtime.test_closeout_redgreen import store  # noqa: F401  (fixture)
from topdown_agent.runtime.store import JobStore


@pytest.mark.asyncio
async def test_a_refused_step_keeps_its_reason_on_the_tab_run(
    store: JobStore, tmp_path: Path, monkeypatch,
) -> None:
    await seed_thread(store, "t-pf3")
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

    jm = MagicMock()
    jm._store = store
    adapter = AgentAdapter(jm, MagicMock(), tmp_path / "ws")
    template = MagicMock()
    template.steps = []
    template.edges = []
    monkeypatch.setattr("topdown_agent.templates.loader.validate",
                        lambda dag_dict, origin="user", specs=None: template)
    why = "map_over 'umpire' produced no shardable artifacts"

    async def workflow(*args, **kwargs):
        return WorkflowRef(
            job_group_id="g", template_id="t", output_dir="/tmp/out", head_node_id=None,
            tail_node_id=None, failed_at="s2",
            steps=[StepRun(step_id="s2", tool="rescore", node_id="", status="SUBMIT_FAILED",
                           output_dir="/tmp/out/s2", output_files=[], error=why),
                   StepRun(step_id="s3", tool="report", node_id="", status="SKIPPED",
                           output_dir="/tmp/out/s3", output_files=[], error="not run: upstream")])

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", workflow)
    fake_thread_store = MagicMock()
    fake_thread_store.initialize = AsyncMock(return_value=None)
    monkeypatch.setattr("topdown_agent.runtime.state_db.get_thread_store", lambda: fake_thread_store)
    adapter._alloc_output_dir = AsyncMock(return_value="/tmp/out")  # type: ignore[method-assign]

    _, task = await adapter.submit_dag_oneshot(
        steps=[{"step_id": "s2", "tool": "rescore"}], edges=[], raw_paths=[], fasta_path=None,
        overrides=None, idempotency_key=None, thread_id="t-pf3", panel="bottom-up", tab_id="tab-pf3")
    await task

    runs = await store.list_tab_runs(thread_id="t-pf3", panel="bottom-up", tab_id="tab-pf3")
    errors = runs[0]["step_errors"]
    assert errors["s2"] == {"tool": "rescore", "status": "SUBMIT_FAILED", "error": why}
    assert errors["s3"]["status"] == "SKIPPED"
