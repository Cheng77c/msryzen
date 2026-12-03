"""A finished workflow leaves ro-crate-metadata.json in its directory (design §10.5)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import pytest_asyncio

from tests.runtime.test_dag_runner_workspace import DAG, _Svc, _workspace
from tests.runtime.test_dag_runner_workspace import _confirmed  # noqa: F401  autouse: the program confirmed
from topdown_agent.runtime import provenance
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.service import registry
from topdown_agent.templates.loader import validate
from tests.helpers.state import make_job_store, seed_thread

TH = "t-test"

TWO_STEPS = {**DAG, "steps": [
    {"step_id": "s1", "tool": "ws-demo", "params": {"threads": 2}},
    {"step_id": "s2", "tool": "ws-demo", "params": {"threads": 1}},
]}


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


async def _run(tmp_path: Path, store: JobStore):
    ws = _workspace(tmp_path)
    view = registry.view(ws)
    jm = JobManager(service=_Svc(), workspace_root=tmp_path, store=store,
                    lineage_store=LineageStore())
    return await submit_workflow(
        jm, template=validate(TWO_STEPS, origin="user", specs=view.tools), raw_files=[],
        fasta_path=str(tmp_path / "db.fasta"), output_root=tmp_path / "out",
        specs=view.tools, workspace=str(ws), thread_id=TH
    )


@pytest.mark.asyncio
async def test_a_finished_workflow_writes_its_crate(tmp_path: Path, store: JobStore) -> None:
    ref = await _run(tmp_path, store)
    assert ref.ok, ref.steps
    crate = json.loads((Path(ref.output_dir) / "ro-crate-metadata.json").read_text())
    actions = [e for e in crate["@graph"] if e["@type"] == "CreateAction"]
    assert len(actions) == 2


@pytest.mark.asyncio
async def test_a_crate_that_cannot_be_built_does_not_touch_the_run(
        tmp_path: Path, store: JobStore, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(base):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    monkeypatch.setattr(provenance, "build_crate", boom)
    ref = await _run(tmp_path, store)
    assert ref.ok, ref.steps
    assert not (Path(ref.output_dir) / "ro-crate-metadata.json").exists()
