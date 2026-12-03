"""Fix #5 tests: [RUN_ACTIVE] clarifies single-tab lock scope and concurrent independent tab guidance."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests import _trust_doubles
from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.runtime import run_table
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore


class _FakeService:
    async def submit(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError

    def list_tools(self) -> list[str]:
        return []

    def locate(self, spec: Any) -> tuple[str, str | None]:
        return "/bin/true", None


def test_run_active_message_keeps_legacy_phrase_and_explains_tab_scope() -> None:
    exc = run_table.RunActive("tab-1", run_id="r-1", job_group_id="jg-1", state="RUNNING")
    msg = str(exc)
    assert "[RUN_ACTIVE]" in msg
    assert "该流程已有运行在进行，请等待或先取消" in msg
    assert "当前标签页" in msg
    assert "独立标签页" in msg
    assert "切勿误取消" in msg

    waiting = run_table.RunActive("tab-1", run_id="r-2", job_group_id="jg-2", state=run_table.NEEDS_DECISION)
    assert run_table.RUN_WAITING_MESSAGE in str(waiting)


@pytest.mark.asyncio
async def test_run_workflow_returns_run_active_with_parallel_tab_guidance(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    _trust_doubles.confirm(monkeypatch, tmp_path / "trust", _trust_doubles.STAND_IN)
    store = await make_job_store(tmp_path)
    await seed_thread(store, "th-active", tmp_path)
    try:
        jm = JobManager(service=_FakeService(), workspace_root=tmp_path, store=store, lineage_store=LineageStore())
        adapter = AgentAdapter(jm, _FakeService(), tmp_path)

        raw_file = tmp_path / "sample.raw"
        raw_file.write_bytes(b"RAW")
        cfg = {"configurable": {"thread_id": "th-active"}}
        tools = {t.name: t for t in build_agent_tools(adapter)}
        edited = json.loads(await tools["edit_workflow"].ainvoke(
            {"new_tab": True, "ops": [{"op": "add_step", "step_id": "s1", "tool": "msconvert"}]}, cfg,
        ))
        assert edited["ok"] is True, edited
        tid = edited["data"]["tab_id"]

        await store.create_run(
            run_id="run-1", job_group_id="jg-running", thread_id="th-active",
            panel="bottom-up", tab_id=tid, plan={},
        )
        await store.transition_run(run_id="run-1", to="RUNNING")

        raw = await tools["run_workflow"].ainvoke(
            {"action": "start", "tab_id": tid, "datasets": [str(raw_file)]}, cfg,
        )
        env = json.loads(raw)
        assert env["ok"] is False, env
        assert env["error_code"] == "RUN_ACTIVE", env
        assert "retryable" not in env
        assert env["data"]["tab_id"] == tid
        assert env["data"]["job_group_id"] == "jg-running"
        assert "该流程已有运行在进行，请等待或先取消" in env["message"]
        assert "new_tab=true" in env["next_step"]
        assert "tab_ids=" in env["next_step"]
        assert "切勿误取消" in env["message"] and "切勿误取消" in env["next_step"]
    finally:
        await store.close()
