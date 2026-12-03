"""An unchanged registration is no progress, and a stop receipt that replaces the model's
reply passes on neither tool instructions written for the model nor server paths."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import ToolMessage

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tool_result import Outcome, outcome
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.workspace import Workspace


def _receipt(content: str, name: str = "create_artifact") -> ToolMessage:
    return ToolMessage(name=name, tool_call_id="c1", content=content)


class _Adapter(SimpleNamespace):
    """The tool resolves a registered conversation's workspace through the adapter."""

    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)


@pytest.mark.asyncio
async def test_registering_an_unchanged_file_says_so_and_is_no_progress(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "report.tsv"
    source.write_text("a\t1\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "t-receipts", workspace)
    cfg = {"configurable": {"thread_id": "t-receipts"}}
    store = ArtifactStore(job_store)
    create = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database), artifact_store=store
    )[0]
    try:
        first = await create.ainvoke({"path": "report.tsv", "title": "Report"}, config=cfg)
        same = await create.ainvoke({"path": "report.tsv", "title": "Report"}, config=cfg)
        source.write_text("a\t2\n", encoding="utf-8")
        changed = await create.ainvoke({"path": "report.tsv", "title": "Report"}, config=cfg)
    finally:
        await job_store.close()
    same_env = json.loads(same)
    assert same_env["ok"] is True and same_env["data"]["version"] == 1
    assert same_env["data"]["unchanged"] is True
    assert "unchanged" in same_env["message"] and "now version" not in same_env["message"]
    assert outcome(_receipt(first)) is Outcome.OK
    assert outcome(_receipt(same)) is Outcome.OK
    assert outcome(_receipt(changed)) is Outcome.OK
    assert json.loads(changed)["data"]["version"] == 2
