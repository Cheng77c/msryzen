"""submit_dag_oneshot keeps a run's inputs on its tab, not in any thread-wide pool.

The canvas shows a step's data as selected from the tab's own inputs (L9-W3): an agent
submission writes ``raw_paths`` / ``fasta_path`` onto the tab and registers no data
directory (``roots`` with ``origin='user'``) on the user's behalf.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.helpers.state import state_env


@pytest.mark.asyncio
async def test_submit_dag_keeps_inputs_on_the_tab_and_adds_no_data_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)

    from topdown_agent.api.deps import get_job_store, get_thread_store
    from topdown_agent.runtime.state_db import aclose_stores
    await aclose_stores()

    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef
    import topdown_agent.runtime.dag_runner as dr

    store = get_job_store()
    await store.initialize()
    thread_store = get_thread_store()
    await thread_store.initialize()

    thread_id = "t-expose"
    await thread_store.set_workspace(thread_id, str(tmp_path))

    fasta = tmp_path / "protein.fas"
    mzml = tmp_path / "sample.mzML"
    fasta.write_text(">x\nPEPTIDE\n")
    mzml.write_text("<mzML></mzML>")      # a closed file: the run is refused before it starts otherwise (P0-7)

    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    adapter._alloc_output_dir = AsyncMock(return_value=str(tmp_path / "out"))  # type: ignore[assignment]
    adapter.set_tab_raw_paths = AsyncMock(return_value=None)  # type: ignore[assignment]: a spy replaces the method

    async def fake_submit_workflow(*args, **kwargs):
        return WorkflowRef(
            job_group_id="gid", template_id="oneshot-xxx",
            output_dir=str(tmp_path), head_node_id=None, tail_node_id=None,
            steps=[StepRun(
                step_id="db", tool="philosopher-database", node_id="n1",
                status="COMPLETED", output_dir="/out",
            )],
            failed_at=None,
        )

    original = dr.submit_workflow
    dr.submit_workflow = fake_submit_workflow  # type: ignore[assignment]
    try:
        # The tab is updated synchronously inside submit_dag_oneshot (before the
        # background run task is created), so we don't await the task — just
        # cancel it to keep the test from leaving it pending.
        _pre_ref, task = await adapter.submit_dag_oneshot(
            steps=[{"step_id": "db", "tool": "philosopher-database"}],
            edges=[], raw_paths=[str(mzml)], fasta_path=str(fasta),
            overrides=None, idempotency_key=None,
            thread_id=thread_id, panel="bottom-up", tab_id="tab-1",
        )
        task.cancel()
    finally:
        dr.submit_workflow = original  # type: ignore[assignment]

    adapter.set_tab_raw_paths.assert_awaited_once()
    kw = adapter.set_tab_raw_paths.await_args.kwargs
    assert (kw["tab_id"], kw["raw_paths"], kw["fasta_path"]) == ("tab-1", [str(mzml)], str(fasta))
    assert await thread_store.data_roots(thread_id) == []

    # Close aiosqlite connections so pytest doesn't hang at teardown waiting
    # on the deps-cached stores' background threads.
    await aclose_stores()
