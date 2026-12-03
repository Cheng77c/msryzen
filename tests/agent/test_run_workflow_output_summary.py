"""Fix 2 red/green tests: run_workflow surfaces output_summary on COMPLETED."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import run_records
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact

TID = "t-summary"
CFG = {"configurable": {"thread_id": TID}}


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


@pytest_asyncio.fixture
async def adapter(tmp_path: Path) -> AgentAdapter:  # type: ignore[misc]
    store = await make_job_store(tmp_path)
    jm = JobManager(
        service=_FakeService(), workspace_root=tmp_path,
        store=store, lineage_store=LineageStore(),
    )
    yield AgentAdapter(jm, _FakeService(), tmp_path)
    await store.close()


async def _prepare_finished_run(
    adapter: AgentAdapter,
    monkeypatch: pytest.MonkeyPatch,
    node_dir: Path,
    facts_payload: dict[str, Any] | None,
) -> dict:
    edit_tool = next(t for t in build_agent_tools(adapter) if t.name == "edit_workflow")
    edited = json.loads(await edit_tool.ainvoke(
        {"ops": [{"op": "add_step", "step_id": "search", "tool": "msconvert"}]}, CFG))
    tab_id = edited["data"]["tab_id"]

    if facts_payload is not None:
        rdir = run_records.run_dir(node_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "facts.json").write_text(json.dumps(facts_payload), encoding="utf-8")

    node = NodeFact(
        node_id="nd-1", root_id="rt-1", parent_node_id=None,
        job_group_id="grp-1", tool="msconvert",
        params={}, output_dir=str(node_dir),
        status="COMPLETED", output_files=[],
    )
    step = SimpleNamespace(
        step_id="search", tool="msconvert", node_id="nd-1",
        status="COMPLETED", error=None, output_files=(),
    )
    ref = SimpleNamespace(
        job_group_id="grp-1", status="COMPLETED",
        output_dir=str(node_dir.parent), failed_at=None, steps=[step],
    )
    async def _fake_submit(**kwargs: Any):
        async def _done() -> Any:
            return ref

        return (
            {"job_group_id": "grp-1", "node_id": "nd-1", "root_id": "rt-1",
             "template_id": "oneshot-abc", "output_dir": str(node_dir.parent)},
            asyncio.create_task(_done()),
        )

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _fake_submit)
    monkeypatch.setattr(adapter, "query_job_group", AsyncMock(return_value=[node]))

    run_tool = next(t for t in build_agent_tools(adapter) if t.name == "run_workflow")
    return json.loads(await run_tool.ainvoke(
        {"action": "start", "tab_id": tab_id, "scope": "all", "wait": True}, CFG))


@pytest.mark.asyncio
async def test_run_workflow_flags_zero_record_artifact_without_failing(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    node_dir = tmp_path / "run-zero" / "search"
    facts_payload = {
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [{"path": str(node_dir / "out.pep.xml"), "type": "pepxml",
                       "records": 0, "counted": True}],
            "total_records": 0,
            "zero_record_files": [str(node_dir / "out.pep.xml")],
            "uncounted_files": [],
            "has_zero_records": True,
            "all_zero_records": True,
            "status_note": "artifact exists but has 0 records: out.pep.xml",
        },
    }
    env = await _prepare_finished_run(adapter, monkeypatch, node_dir, facts_payload)
    assert env["ok"] is True
    assert env["status"] == "COMPLETED"
    assert "artifact exists but has 0 records" in env["message"]
    assert "out.pep.xml" in env["message"]
    assert "output_summary" in env["data"]


@pytest.mark.asyncio
async def test_run_workflow_reports_nonzero_and_uncounted_summaries(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    node_ok = tmp_path / "run-ok" / "search"
    env_ok = await _prepare_finished_run(adapter, monkeypatch, node_ok, {
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [{"path": str(node_ok / "res.tsv"), "type": "tsv",
                       "records": 7, "counted": True}],
            "total_records": 7,
            "zero_record_files": [],
            "uncounted_files": [],
            "has_zero_records": False,
            "all_zero_records": False,
            "status_note": "res.tsv: 7 records",
        },
    })
    assert env_ok["ok"] is True and env_ok["status"] == "COMPLETED"
    assert "7 records" in env_ok["message"]
    assert "0 records" not in env_ok["message"]
    assert env_ok["data"]["output_summary"]

    node_cap = tmp_path / "run-cap" / "search"
    env_cap = await _prepare_finished_run(adapter, monkeypatch, node_cap, {
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [{"path": str(node_cap / "huge.tsv"), "type": "tsv",
                       "records": None, "counted": False, "uncounted_reason": "size_limit"}],
            "total_records": None,
            "zero_record_files": [],
            "uncounted_files": [{"path": str(node_cap / "huge.tsv"), "reason": "size_limit"}],
            "has_zero_records": False,
            "all_zero_records": False,
            "status_note": "huge.tsv: not counted (size_limit)",
        },
    })
    assert env_cap["ok"] is True and env_cap["status"] == "COMPLETED"
    assert "not counted" in env_cap["message"]
    assert "0 records" not in env_cap["message"]


@pytest.mark.asyncio
async def test_run_workflow_optional_zero_record_uses_neutral_note_not_suspected_failure(
    adapter: AgentAdapter, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    node_opt = tmp_path / "run-opt-zero" / "search"
    env_opt = await _prepare_finished_run(adapter, monkeypatch, node_opt, {
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [
                {"path": str(node_opt / "main.tsv"), "type": "tsv",
                 "records": 5, "counted": True, "required": True},
                {"path": str(node_opt / "aux.tsv"), "type": "tsv",
                 "records": 0, "counted": True, "required": False},
            ],
            "total_records": 5,
            "zero_record_files": [],
            "uncounted_files": [],
            "has_zero_records": False,
            "all_zero_records": False,
            "status_note": "main.tsv: 5 records; aux.tsv: 0 records",
        },
    })
    assert env_opt["ok"] is True and env_opt["status"] == "COMPLETED"
    assert "artifact exists but has 0 records" not in env_opt["message"]
    assert "5 records" in env_opt["message"]
    assert "aux.tsv: 0 records" in env_opt["message"]

    node_neutral = tmp_path / "run-neutral-zero" / "search"
    env_neutral = await _prepare_finished_run(adapter, monkeypatch, node_neutral, {
        "schema": 2,
        "facts_status": "ok",
        "output_summary": {
            "files": [
                {"path": str(node_neutral / "only.tsv"), "type": "tsv",
                 "records": 0, "counted": True, "required": False},
            ],
            "total_records": 0,
            "zero_record_files": [],
            "uncounted_files": [],
            "has_zero_records": False,
            "all_zero_records": True,
            "status_note": "only.tsv: 0 records",
        },
    })
    assert env_neutral["ok"] is True and env_neutral["status"] == "COMPLETED"
    assert "artifact exists but has 0 records" not in env_neutral["message"]
    assert "only.tsv: 0 records" in env_neutral["message"]
