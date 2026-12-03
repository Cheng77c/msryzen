"""P0-7 A1 / A4 / A5 / A9 on the draft run path (single tool).

A refused draft stays a DRAFT: no run row, no PENDING flip, no process. A9: a workspace
pack needs its workspace, which the draft run used to drop.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.draft_manager import DraftManager
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import InputError, ToolResult, ToolServiceConfig
from topdown_agent.workspace import layout

TH = "t-test"


class _Handle:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.log_file = None

    def cancel(self) -> bool:
        return False

    def get_progress(self) -> None:
        return None

    @property
    def done(self) -> bool:
        return False

    @property
    def result(self) -> ToolResult:  # pragma: no cover
        raise RuntimeError("not yet")

    async def wait(self, timeout: float | None = None) -> ToolResult:  # pragma: no cover
        now = _utcnow()
        return ToolResult(tool="msconvert", run_id=self.run_id, status="completed",
                          output_dir="/x", output_files=(), params_used={}, exit_code=0,
                          started_at=now, finished_at=now, duration_seconds=0.1)


class _Svc:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.config = ToolServiceConfig()

    async def submit(self, tool: str, specs: list[Any], out: str, params: dict, **kw: Any):
        self.calls.append({"tool": tool, "out": out, **kw})
        return _Handle(f"run-{len(self.calls)}")

    def list_tools(self) -> list[str]:
        return ["msconvert"]


@pytest_asyncio.fixture
async def rig(tmp_path: Path):
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    yield store, svc, jm, DraftManager(store=store, job_manager=jm), tmp_path
    await store.close()


async def _draft(rig, raw: Path, where: str = f"{layout.PRODUCT_RUNS_DIR}/run-1"):
    store, _svc, _jm, dm, tmp = rig
    out = tmp / where
    out.mkdir(parents=True)
    return await dm.create_draft(
        parent_node_id="", tool="msconvert", dataset_path=str(raw), output_dir=str(out),
        input_specs=[InputSpec(path=str(raw), input_type=InputType.PRIMARY, name="spectra")],
        params={}, thread_id=TH)


async def _status(store: JobStore, node_id: str) -> str:
    node = await store.get_node(node_id)
    return node.status


def _good(path: Path) -> Path:
    path.write_bytes(b"<mzML><run></run></mzML>\n")
    return path


async def test_a_good_draft_runs_and_the_workspace_reaches_the_service(rig) -> None:
    """A9: the workspace is the parent of the output directory's `jobs` ancestor."""
    store, svc, jm, _dm, tmp = rig
    node = await _draft(rig, _good(tmp / "ok.mzML"))
    await jm.submit_from_draft(node.node_id)
    assert svc.calls and svc.calls[0]["workspace"] == str(tmp)


async def test_a_truncated_input_leaves_the_draft_untouched(rig) -> None:
    store, svc, jm, _dm, tmp = rig
    cut = tmp / "cut.mzML"
    cut.write_bytes(b'<mzML><run><spectrumList count="9"><spectrum index="0">')
    node = await _draft(rig, cut)
    with pytest.raises(InputError) as caught:
        await jm.submit_from_draft(node.node_id)
    assert [e.code for e in caught.value.errors] == ["INPUT_TRUNCATED"]
    assert str(cut) in str(caught.value)
    assert svc.calls == []
    assert await _status(store, node.node_id) == "DRAFT"
    assert await store.list_node_runs(node.node_id) == []


async def test_too_little_disk_leaves_the_draft_untouched(rig) -> None:
    store, svc, jm, _dm, tmp = rig
    svc.config = ToolServiceConfig(disk={"min_free_bytes": 1 << 60})
    node = await _draft(rig, _good(tmp / "ok.mzML"))
    with pytest.raises(InputError) as caught:
        await jm.submit_from_draft(node.node_id)
    assert [e.code for e in caught.value.errors] == ["DISK_LOW"]
    assert svc.calls == [] and await _status(store, node.node_id) == "DRAFT"


async def test_a_parents_product_is_not_checked_as_a_root_input(rig) -> None:
    """Only files that exist before the run: a step's inputs are other steps' products."""
    store, svc, jm, dm, tmp = rig
    root = await _draft(rig, _good(tmp / "ok.mzML"), where=f"{layout.PRODUCT_RUNS_DIR}/run-a")
    await store.update_node_running(root.node_id, "run-root")
    product = tmp / "not-written-yet.mzML"          # a product the parent "reported"
    await store.finalize_node(root.node_id, ToolResult(
        tool="msconvert", run_id="run-root", status="completed", output_dir=str(tmp),
        output_files=(str(product),), params_used={}, exit_code=0,
        started_at=_utcnow(), finished_at=_utcnow(), duration_seconds=0.1))
    out = tmp / layout.PRODUCT_RUNS_DIR / "run-b"
    out.mkdir(parents=True)
    child = await dm.create_draft(
        parent_node_id=root.node_id, tool="msconvert", output_dir=str(out), params={},
        input_specs=[InputSpec(path=str(product), input_type=InputType.PRIMARY, name="spectra",
                               source_node_id=root.node_id)], thread_id=TH)
    await jm.submit_from_draft(child.node_id)          # not refused as "INPUT_NOT_FOUND"
    assert svc.calls and svc.calls[-1]["tool"] == "msconvert"


async def test_a_missing_program_leaves_the_draft_untouched(tmp_path: Path) -> None:
    """A1 on the draft path: refused before a run row exists, the node stays a DRAFT."""
    from topdown_agent.service.models import ToolBinaryConfig
    from topdown_agent.service.service import ToolService
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    try:
        svc = ToolService(ToolServiceConfig(binaries={"msconvert": ToolBinaryConfig(
            binary="/nonexistent/msconvert", launcher="", version=None)}))
        jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        rig = (store, svc, jm, DraftManager(store=store, job_manager=jm), tmp_path)
        node = await _draft(rig, _good(tmp_path / "ok.mzML"))
        with pytest.raises(InputError) as caught:
            await jm.submit_from_draft(node.node_id)
        assert [e.code for e in caught.value.errors] == ["TOOL_UNAVAILABLE"]
        assert "/nonexistent/msconvert" in str(caught.value)
        assert await _status(store, node.node_id) == "DRAFT"
        assert await store.list_node_runs(node.node_id) == []
    finally:
        await store.close()


async def test_a_refused_draft_leaves_nothing_in_starting(rig) -> None:
    """The in-flight set the close-out sweep reads must not keep a refused draft."""
    store, svc, jm, _dm, tmp = rig
    svc.config = ToolServiceConfig(disk={"min_free_bytes": 1 << 60})
    node = await _draft(rig, _good(tmp / "ok.mzML"))
    with pytest.raises(InputError):
        await jm.submit_from_draft(node.node_id)
    assert node.node_id not in jm._starting and not jm._starting
    assert await _status(store, node.node_id) == "DRAFT"
