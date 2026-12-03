"""P3-B1a: the edited tab's map_over through the REAL submit path — real ``ToolService``
(``submit`` → ``_prepare_inputs`` → staging → ``run_tool_process``), the real
``build_command`` of each spec run first, only the executable replaced by a stand-in
(DIA-Umpire writes Q1-Q3 mzML beside its input, as the real one does: PF-5)."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from tests.runtime.test_dag_runner import _Edge, _Step, _Template
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import service as service_mod
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService

#: The conversation every write here belongs to (lineage needs a registered thread).
TH = "t-p3-b1a-real-shard-submit"

UMPIRE = r"""
import sys, pathlib
out = pathlib.Path(sys.argv[1])
for src in sys.argv[2:]:
    s = pathlib.Path(src).name.split(".", 1)[0]
    for q in ("Q1", "Q2", "Q3"):
        (out / f"{s}_{q}.mzML").write_text("<mzML/>")
"""
SEARCH = r"""
import sys, pathlib
out, log = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
ins = [pathlib.Path(p) for p in sys.argv[3:] if p.endswith(".mzML")]
with log.open("a") as f:
    f.write(",".join(sorted(p.name for p in ins)) + "\n")
for p in ins:
    (out / (p.name.split(".", 1)[0] + ".pin")).write_text("pin")
    (out / (p.name.split(".", 1)[0] + ".pepXML")).write_text("<x/>")
"""


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


def _stub(real, script: str, log: Path | None = None):
    def build(params, inputs, output_root):
        real.build_command(params, inputs, output_root)            # the real builder runs first
        argv = [sys.executable, "-c", script, str(output_root)]
        if log is not None:
            argv.append(str(log))
        return argv + [str(getattr(i, "path", i)) for i in inputs]
    return dataclasses.replace(real, build_command=build, hooks={**real.hooks, "validate_inputs": lambda *a: None})


async def _run(tmp_path: Path, store: JobStore, monkeypatch, map_over: str | None):
    log = tmp_path / f"search-{map_over}.log"
    monkeypatch.setitem(service_mod.TOOL_SPECS, "diaumpire", _stub(service_mod.TOOL_SPECS["diaumpire"], UMPIRE))
    monkeypatch.setitem(service_mod.TOOL_SPECS, "msfragger-closed",
                        _stub(service_mod.TOOL_SPECS["msfragger-closed"], SEARCH, log))
    svc = ToolService(ToolServiceConfig(binaries={
        t: ToolBinaryConfig(binary=sys.executable, launcher="", version=None)
        for t in ("diaumpire", "msfragger-closed")}))
    raw = tmp_path / "data" / "run1.mzML"
    raw.parent.mkdir()
    raw.write_text("<mzML/>")
    fasta = tmp_path / "data" / "db.fasta"
    fasta.write_text(">sp|P1|X\nMKV\n")
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    template = _Template(
        id=f"b1a-real-{map_over}",
        steps=[_Step("umpire", "diaumpire"), _Step("search", "msfragger-closed", map_over=map_over)],
        edges=[_Edge("umpire", "search")])
    out = tmp_path / f"out-{map_over}"
    out.mkdir()
    ref = await submit_workflow(jm, template=template, raw_files=[str(raw)], fasta_path=str(fasta),
                                output_root=out, thread_id=TH)
    calls = log.read_text().splitlines() if log.exists() else []
    return ref, calls


@pytest.mark.asyncio
async def test_without_map_over_the_search_runs_once_over_all_three_files(tmp_path, store, monkeypatch):
    ref, calls = await _run(tmp_path, store, monkeypatch, None)
    assert calls == ["run1_Q1.mzML,run1_Q2.mzML,run1_Q3.mzML"], (calls, [(s.step_id, s.status, s.error) for s in ref.steps])


@pytest.mark.asyncio
async def test_with_map_over_the_search_runs_once_per_file_through_real_staging(tmp_path, store, monkeypatch):
    ref, calls = await _run(tmp_path, store, monkeypatch, "umpire")
    assert sorted(calls) == ["run1_Q1.mzML", "run1_Q2.mzML", "run1_Q3.mzML"], \
        (calls, [(s.step_id, s.status, s.error) for s in ref.steps])
    assert all(s.status == "COMPLETED" for s in ref.steps), [(s.step_id, s.status, s.error) for s in ref.steps]
    node = await store.get_node(next(s.node_id for s in ref.steps if s.step_id.startswith("search[")))
    assert node.metadata["map_over"] == "umpire"
