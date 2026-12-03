"""P0-6a fix round 1, DEC-043 s5: the small agent-side fixes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime.job_manager import JobManager, PipelineTables
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact

TID = "t-fix1"
CFG = {"configurable": {"thread_id": TID}}


class _Svc:
    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any):
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TOPDOWN_TEMPLATES_DIR", str(tmp_path / "tpl"))
    s = await make_job_store(tmp_path)
    jm = JobManager(service=_Svc(), workspace_root=tmp_path, store=s, lineage_store=LineageStore())
    yield AgentAdapter(jm, _Svc(), tmp_path)
    await s.close()


async def _edit(adapter, ops, **extra):
    tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    return json.loads(await tool.ainvoke({"ops": ops, **extra}, CFG))


@pytest.mark.asyncio
async def test_e2a_a_template_that_fails_after_the_write_is_applied_with_a_warning(
        adapter, monkeypatch, tmp_path: Path) -> None:
    """The document is already written when save_template's file write fails: the
    model must not be told INVALID_OP (it would retry and apply the batch twice)."""
    from topdown_agent.runtime.presets import store as presets_store

    monkeypatch.setenv("STUDIO_PRESETS_DIR", str(tmp_path / "global-presets"))
    created = await _edit(adapter, [{"op": "add_step", "step_id": "new1", "tool": "msconvert"}])
    assert created["ok"] is True, created
    tab_id = created["data"]["tab_id"]
    store = adapter._jm._store
    await seed_thread(store, TID, adapter._workspace_root)
    await store.ensure_lineage_root("root-e2a", "/data/e2a.raw", thread_id=TID)
    await store.insert_node(NodeFact(
        node_id="node-e2a", root_id="root-e2a", parent_node_id=None,
        job_group_id="grp-e2a", tool="msconvert", status="COMPLETED",
        params={"output_format": "mzML"},
        output_files=("/out/e2a.mzML",), finished_at="2026-11-26T00:00:00Z",
        metadata={
            "workflow_step_id": "new1", "tab_id": tab_id, "panel": "bottom-up",
            "execution": {"facts": {"spectra": {"count": 12}}},
        },
    ))

    def failing_issue(*a, **k):
        raise OSError(122, "Disk quota exceeded")
    monkeypatch.setattr(presets_store, "issue_preset", failing_issue)

    env = await _edit(adapter, [{"op": "set_params", "step_id": "new1", "params": {"output_format": "mzML"}},
                                {"op": "save_template", "template_id": "e2a"}], tab_id=tab_id)

    assert env["ok"] is True, env
    assert [w["code"] for w in env["data"]["warnings"]] == ["TEMPLATE_NOT_SAVED"]
    assert "Disk quota" in env["data"]["warnings"][0]["message"]
    doc = await adapter._jm._store.get_graph_doc(TID)
    assert [s["step_id"] for s in doc["tabs"][0]["steps"]] == ["new1"]    # applied exactly once
    assert doc["tabs"][0]["steps"][0]["params"]["output_format"] == "mzML"


@pytest.mark.asyncio
async def test_finished_runs_are_forgotten_by_the_tables() -> None:
    t = PipelineTables()

    async def done():
        return 1

    async def forever():
        await asyncio.sleep(3600)

    live = asyncio.create_task(forever())
    t.add_task("live", live)
    for i in range(PipelineTables.KEEP_FINISHED + 50):
        task = asyncio.create_task(done())
        await task
        t.add_task(f"g{i}", task)
        t.pipeline_idem[f"th:k{i}"] = ({"job_group_id": f"g{i}"}, task)
    assert "live" in t.tasks, "a run still going is never dropped"
    assert len(t.tasks) <= PipelineTables.KEEP_FINISHED + 1
    assert f"g{PipelineTables.KEEP_FINISHED + 49}" in t.tasks            # the newest stays
    assert "g0" not in t.tasks and "th:k0" not in t.pipeline_idem        # the oldest went, key too
    live.cancel()
    await asyncio.gather(live, return_exceptions=True)


def test_the_unversioned_draft_writers_are_gone() -> None:
    """P0-6c (DEC-054): the five deprecated, caller-less adapter writers were deleted."""
    for name in ("save_draft_dag", "save_draft_dag_v2", "undo_agent_canvas_edit",
                 "edit_canvas_node", "load_template_to_canvas"):
        assert not hasattr(AgentAdapter, name), name
