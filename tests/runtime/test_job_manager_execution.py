"""The run row keeps the execution record, not only the node's latest copy."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult

TH = "t-test"


class _Handle:
    def __init__(self, result: ToolResult) -> None:
        self._result = result
        self.run_id = result.run_id
        self.log_file: str | None = None
        self._done = asyncio.Event()

    @property
    def done(self) -> bool:
        return self._done.is_set()

    @property
    def status(self) -> str:
        return self._result.status

    def complete(self) -> None:
        self._done.set()

    def cancel(self) -> bool:
        return False

    async def wait(self, timeout: float | None = None) -> ToolResult:
        await asyncio.wait_for(self._done.wait(), timeout=timeout or 10.0)
        return self._result

    def get_progress(self) -> None:
        return None

    @property
    def result(self) -> ToolResult:
        return self._result


class _Svc:
    def __init__(self, handle: _Handle) -> None:
        self._handle = handle

    async def submit(self, tool, input_specs, output_dir, params=None, **kwargs):
        return self._handle


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    # aiosqlite runs each connection on a non-daemon thread; a store a failed
    # test left open (its traceback keeps it alive) blocks interpreter exit.
    await s.close()


@pytest.mark.asyncio
async def test_finalize_copies_the_execution_record_into_the_run_row(tmp_path: Path, store: JobStore) -> None:
    now = _utcnow()
    handle = _Handle(ToolResult(
        tool="topfd", run_id="run-1", status="completed",
        output_dir=str(tmp_path / "out"), output_files=(), params_used={},
        exit_code=0, started_at=now, finished_at=now, duration_seconds=1.0,
        metadata={"execution": {"argv": ["topfd", "a.mzML"]}},
    ))
    jm = JobManager(service=_Svc(handle), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    ref = await jm.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/data/a.mzML", input_type=InputType.PRIMARY, name="input_0")],
        output_dir=str(tmp_path / "out"), params={}, thread_id=TH
    )
    handle.complete()
    runs = []
    for _ in range(200):
        runs = await store.list_node_runs(ref.node_id)
        if runs and runs[-1].metadata.get("execution"):
            break
        await asyncio.sleep(0.02)
    assert runs[-1].metadata["execution"]["argv"] == ["topfd", "a.mzML"]
