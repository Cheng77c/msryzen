"""A finished node leaves its record in <node_dir>/.run/ for bash (design §10.1)."""
from __future__ import annotations

import asyncio
import json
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
    await s.close()


async def _run(tmp_path: Path, store: JobStore, out: Path, **result_kw) -> str:
    """Submit one topfd node, let its result land, wait for finalize."""
    now = _utcnow()
    handle = _Handle(ToolResult(
        tool="topfd", run_id="run-1", output_dir=str(out), output_files=(),
        params_used={}, started_at=now, finished_at=now, duration_seconds=1.5,
        **result_kw,
    ))
    jm = JobManager(service=_Svc(handle), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    ref = await jm.submit_step(
        tool="topfd",
        input_specs=[InputSpec(path="/data/a.mzML", input_type=InputType.PRIMARY, name="input_0")],
        output_dir=str(out), params={}, thread_id=TH
    )
    watcher = jm._watchers[ref.node_id]
    handle.complete()
    await asyncio.wait_for(watcher, timeout=10.0)
    return ref.node_id


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.asyncio
async def test_a_completed_node_writes_execution_facts_and_status(tmp_path: Path, store: JobStore) -> None:
    out = tmp_path / "out"
    out.mkdir()
    node_id = await _run(
        tmp_path, store, out, status="completed", exit_code=0,
        metadata={"execution": {"argv": ["topfd", "a.mzML"], "facts": {"facts_status": "ok"}}},
    )
    run = out / ".run"
    assert _read(run / "execution.json")["argv"] == ["topfd", "a.mzML"]
    assert _read(run / "facts.json") == {"facts_status": "ok"}
    status = _read(run / "status.json")
    assert status["status"] == "COMPLETED"
    assert status["tool"] == "topfd" and status["node_id"] == node_id
    assert status["exit_code"] == 0 and status["duration_seconds"] == 1.5
    assert status["started_at"] and status["finished_at"]
    assert status["error_code"] is None and status["error_message"] is None


@pytest.mark.asyncio
async def test_a_failed_node_writes_its_error_and_no_facts(tmp_path: Path, store: JobStore) -> None:
    out = tmp_path / "out"
    out.mkdir()
    await _run(
        tmp_path, store, out, status="failed", exit_code=2,
        error_code="NONZERO_EXIT", error_message="topfd exited 2",
        metadata={"execution": {"argv": ["topfd", "a.mzML"]}},
    )
    run = out / ".run"
    status = _read(run / "status.json")
    assert status["status"] == "FAILED"
    assert status["exit_code"] == 2 and status["error_code"] == "NONZERO_EXIT"
    assert status["error_message"] == "topfd exited 2"
    assert (run / "execution.json").is_file()
    assert not (run / "facts.json").exists()


@pytest.mark.asyncio
async def test_a_node_outside_any_workflow_writes_its_own_crate(tmp_path: Path, store: JobStore) -> None:
    out = tmp_path / "out"
    out.mkdir()
    node_id = await _run(tmp_path, store, out, status="completed", exit_code=0,
                         metadata={"execution": {"argv": ["topfd", "a.mzML"]}})
    crate = _read(out / "ro-crate-metadata.json")
    assert [e["@id"] for e in crate["@graph"] if e["@type"] == "CreateAction"] == [f"#run-{node_id}"]


@pytest.mark.asyncio
async def test_no_node_directory_means_nothing_is_created(tmp_path: Path, store: JobStore) -> None:
    out = tmp_path / "never-created"
    await _run(tmp_path, store, out, status="completed", exit_code=0,
               metadata={"execution": {"argv": ["topfd"]}})
    assert not out.exists()
