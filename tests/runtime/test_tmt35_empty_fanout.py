"""WIN-TMT35: a convert step that finishes without a product must not end the run
silently. Real ToolService + real JobManager + a stub msconvert that exits 0 and
writes nothing (the shape the Windows baseline hit: convert COMPLETED with no
files, then `map_over 'convert' produced no shardable artifacts`)."""
from __future__ import annotations

import stat
from pathlib import Path

import pytest
import pytest_asyncio

from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"


def _service(tmp_path: Path, convert_body: str) -> ToolService:
    stub = tmp_path / "msconvert-stub.sh"
    stub.write_text("#!/bin/sh\n" + convert_body)
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return ToolService(ToolServiceConfig(binaries={
        "msconvert": ToolBinaryConfig(binary=str(stub), launcher="", version=None),
        "percolator": ToolBinaryConfig(binary="/bin/true", launcher="", version=None),
    }))


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


async def _run(tmp_path: Path, store: JobStore, convert_body: str):
    raw = tmp_path / "data" / "xb10863.mzML"
    raw.parent.mkdir()
    raw.write_text('<?xml version="1.0"?><mzML/>')
    jm = JobManager(service=_service(tmp_path, convert_body), workspace_root=tmp_path,
                    store=store, lineage_store=LineageStore())
    template = _Template(
        id="tmt35-like",
        steps=[_Step("convert", "msconvert"), _Step("rescore", "percolator", map_over="convert")],
        edges=[_Edge("convert", "rescore")])
    ref = await submit_workflow(jm, template=template, raw_files=[str(raw)],
                                fasta_path=None, output_root=tmp_path / "out", thread_id=TH)
    return ref, jm


@pytest.mark.asyncio
async def test_empty_convert_is_a_failed_node_with_a_reason(tmp_path: Path, store: JobStore) -> None:
    # exits 0, writes nothing: the Windows tmt35 convert
    ref, _ = await _run(tmp_path, store, "exit 0\n")
    by = {s.step_id: s for s in ref.steps}
    assert ref.ok is False
    convert = by["convert"]
    # the failure sits on the step that produced nothing, as a node with a reason
    assert convert.status == "FAILED", [(s.step_id, s.status, s.error) for s in ref.steps]
    assert convert.node_id
    nodes = await store.list_nodes_by_job_group(ref.job_group_id)
    failed = [n for n in nodes if n.status == "FAILED"]
    assert failed, "no failed node row"
    assert by["rescore"].status == "SKIPPED" and by["rescore"].error


@pytest.mark.asyncio
async def test_fanout_refusal_names_what_the_upstream_left_behind(
        tmp_path: Path, store: JobStore) -> None:
    # convert "succeeds" with a .txt only (satisfies its required products, but a
    # .txt is a sidecar and spawns no shard): the refusal must say what it saw
    ref, _ = await _run(tmp_path, store,
                        'while [ $# -gt 0 ]; do [ "$1" = "-o" ] && o="$2"; shift; done\n'
                        'mkdir -p "$o"; echo x > "$o/summary.txt"\n')
    by = {s.step_id: s for s in ref.steps}
    assert by["convert"].status == "COMPLETED"
    rescore = by["rescore"]
    assert rescore.status == "SUBMIT_FAILED" and not rescore.node_id
    assert "no shardable artifacts" in rescore.error
    assert "summary.txt" in rescore.error, rescore.error


def test_fanout_reason_looks_at_the_folder_when_the_record_is_empty(tmp_path: Path) -> None:
    from topdown_agent.runtime.dag_runner import _fanout_saw
    (tmp_path / "convert").mkdir()
    assert "folder is empty" in _fanout_saw([], tmp_path / "convert")
    (tmp_path / "convert" / "xb10863.mzML").write_text("x")
    # a record that disagrees with the folder is the lead the reader needs
    assert "xb10863.mzML" in _fanout_saw([], tmp_path / "convert")
    assert _fanout_saw(["/o/a.txt"], tmp_path / "gone") == "it recorded only a.txt"
