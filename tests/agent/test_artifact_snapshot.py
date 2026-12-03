"""Artifact version 1 is a snapshot, not the live workspace file (B27).

v1 used to be registered as the workspace file itself: the agent rewrote that
file, v1 changed with it, and "revert to v1" restored nothing.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.workspace import Workspace, layout


class _Adapter(SimpleNamespace):
    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))

    async def path_context(self, thread_id: str, *, elevated_paths: tuple[str, ...] = ()):
        from topdown_agent.workspace.paths import path_context

        return await path_context(thread_id, self._database, elevated_paths=elevated_paths)


CONFIG = {"configurable": {"thread_id": "thread-1"}}


@pytest.mark.asyncio
async def test_overwriting_the_source_leaves_version_1_unchanged(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "notes.md"
    source.write_text("original\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    adapter = _Adapter(_workspace_root=workspace, _database=job_store.database)
    tools = {t.name: t for t in build_artifact_tools(adapter, artifact_store=store)}
    try:
        created = json.loads(await tools["create_artifact"].ainvoke(
            {"path": "notes.md", "title": "Notes"}, config=CONFIG))
        artifact_id = created["data"]["artifact_id"]
        source.write_text("rewritten by the agent\n", encoding="utf-8")
        v1 = await store.get(artifact_id, 1)
        edited = json.loads(await tools["edit_artifact"].ainvoke(
            {"artifact_id": artifact_id, "old_string": "original",
             "new_string": "edited"}, config=CONFIG))
        versions = await store.list_versions(artifact_id)
    finally:
        await job_store.close()

    assert created["ok"] is True and created["data"]["version"] == 1
    assert Path(v1.path) == workspace / layout.ARTIFACTS_DIR / artifact_id / "v1-notes.md"
    assert Path(v1.path).read_text(encoding="utf-8") == "original\n"
    assert v1.sha256 == created["data"]["sha256"]
    # The next version builds on what was published, not on the rewritten file.
    assert edited["ok"] is True, edited
    assert Path(versions[1].path).read_text(encoding="utf-8") == "edited\n"
    assert Path(versions[0].path).read_text(encoding="utf-8") == "original\n"


@pytest.mark.asyncio
async def test_a_versioned_source_name_is_not_prefixed_twice(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "v3-report.md").write_text("x\n", encoding="utf-8")
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    create = build_artifact_tools(
        _Adapter(_workspace_root=workspace, _database=job_store.database),
        artifact_store=store,
    )[0]
    try:
        created = json.loads(await create.ainvoke(
            {"path": "v3-report.md", "title": "Report"}, config=CONFIG))
        record = await store.get(created["data"]["artifact_id"], 1)
    finally:
        await job_store.close()
    assert Path(record.path).name == "v1-report.md"
