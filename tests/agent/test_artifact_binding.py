"""B11: an artifact stays tied to the workspace file it was published from.

The two panels used to disagree — the artifact panel showed version 3 while the
file panel still showed the file as it stood at registration. `edit_artifact`
now writes the new version back onto that file.

What it must not undo is B27 (see test_artifact_snapshot.py): every version's
`path` still points at an immutable snapshot under `.artifacts/`, so writing
the workspace file cannot change any stored version. The write-back is refused
unless the file still holds bytes this artifact itself published — which is
also what keeps a user's own edit, and a file that has been moved away, safe.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.workspace import Workspace, layout


class _Adapter(SimpleNamespace):
    async def get_workspace_for_thread(self, thread_id: str) -> Workspace:
        return Workspace(workspace_root=str(self._workspace_root))


CONFIG = {"configurable": {"thread_id": "thread-1"}}


@pytest_asyncio.fixture
async def bench(tmp_path: Path):  # type: ignore[no-untyped-def]
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    job_store = await make_job_store(tmp_path)
    await seed_thread(job_store, "thread-1", workspace)
    store = ArtifactStore(job_store)
    from topdown_agent.runtime.thread_store import ThreadStore
    from topdown_agent.workspace import WorkspaceResolver

    adapter = _Adapter(_workspace_root=workspace)
    adapter.path_context = WorkspaceResolver(ThreadStore(job_store.database)).path_context
    tools = {
        tool.name: tool
        for tool in [
            *build_artifact_tools(adapter, artifact_store=store),
            *build_file_tools(adapter),
        ]
    }
    try:
        yield SimpleNamespace(workspace=workspace, store=store, tools=tools)
    finally:
        await job_store.close()


async def _publish(bench, name: str, body: str) -> str:
    """Register a workspace file — the ordinary, bound path."""
    (bench.workspace / name).write_text(body, encoding="utf-8")
    created = json.loads(
        await bench.tools["create_artifact"].ainvoke(
            {"path": name, "title": name}, config=CONFIG
        )
    )
    assert created["ok"] is True, created
    return created["data"]["artifact_id"]


async def _register_pending(bench, name: str, body: str) -> str:
    """Register the way everything before migration 016 was registered.

    No source binding, and `path` pointing at the live workspace file — the
    exact shape of the rows migration 016 leaves in the 'pending' state.
    """
    source = bench.workspace / name
    source.write_text(body, encoding="utf-8")
    data = source.read_bytes()
    record = await bench.store.register(
        thread_id="thread-1",
        title=name,
        kind="markdown",
        mime="text/markdown",
        path=source,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
    )
    return record.artifact_id


async def _move(bench, source: str, destination: str) -> str:
    """The real move_file tool — the one that says nothing about artifacts."""
    moved = await bench.tools["move_file"].ainvoke(
        {"source_path": source, "destination_path": destination}, config=CONFIG
    )
    assert "Moved" in moved, moved
    return moved


async def _edit(bench, artifact_id: str, old: str, new: str) -> dict:
    return json.loads(
        await bench.tools["edit_artifact"].ainvoke(
            {"artifact_id": artifact_id, "old_string": old, "new_string": new},
            config=CONFIG,
        )
    )


# --- the tear itself -------------------------------------------------------


@pytest.mark.asyncio
async def test_editing_a_bound_artifact_rewrites_the_workspace_file(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")

    await _edit(bench, artifact_id, "original", "edited")

    assert (bench.workspace / "notes.md").read_text(encoding="utf-8") == "edited\n"


@pytest.mark.asyncio
async def test_a_bound_edit_says_the_workspace_file_was_updated(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")

    edited = await _edit(bench, artifact_id, "original", "edited")

    assert "workspace file was updated" in edited["message"]


# --- the B27 boundary: versions stay snapshots ------------------------------


@pytest.mark.asyncio
async def test_a_bound_edit_still_stores_the_version_as_a_snapshot(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")

    await _edit(bench, artifact_id, "original", "edited")

    versions = await bench.store.list_versions(artifact_id)
    assert Path(versions[1].path) == (
        bench.workspace / layout.ARTIFACTS_DIR / artifact_id / "v2-notes.md"
    )


@pytest.mark.asyncio
async def test_a_bound_edit_leaves_version_1_holding_its_original_content(
    bench,
) -> None:
    """The reason v1 is a snapshot at all: reverting to it must restore it."""
    artifact_id = await _publish(bench, "notes.md", "original\n")

    await _edit(bench, artifact_id, "original", "edited")

    versions = await bench.store.list_versions(artifact_id)
    assert Path(versions[0].path).read_text(encoding="utf-8") == "original\n"


# --- an artifact with no binding behaves exactly as it did before ----------


@pytest.mark.asyncio
async def test_a_pending_artifact_leaves_the_workspace_file_alone(bench) -> None:
    artifact_id = await _register_pending(bench, "legacy.md", "legacy body\n")

    await _edit(bench, artifact_id, "legacy body", "legacy changed")

    assert (bench.workspace / "legacy.md").read_text(
        encoding="utf-8"
    ) == "legacy body\n"


@pytest.mark.asyncio
async def test_a_pending_artifact_still_gains_a_version(bench) -> None:
    artifact_id = await _register_pending(bench, "legacy.md", "legacy body\n")

    await _edit(bench, artifact_id, "legacy body", "legacy changed")

    versions = await bench.store.list_versions(artifact_id)
    assert Path(versions[1].path).read_text(
        encoding="utf-8"
    ) == "legacy changed\n"


@pytest.mark.asyncio
async def test_a_pending_edit_reports_nothing_about_a_workspace_file(bench) -> None:
    artifact_id = await _register_pending(bench, "legacy.md", "legacy body\n")

    edited = await _edit(bench, artifact_id, "legacy body", "legacy changed")

    assert edited["message"] == "Created artifact version 2."


# --- scenario 1: the user edited the source themselves ---------------------


@pytest.mark.asyncio
async def test_a_source_changed_outside_the_artifact_is_not_overwritten(
    bench,
) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")
    (bench.workspace / "notes.md").write_text("the user's own draft\n", encoding="utf-8")

    await _edit(bench, artifact_id, "original", "edited")

    assert (bench.workspace / "notes.md").read_text(
        encoding="utf-8"
    ) == "the user's own draft\n"


@pytest.mark.asyncio
async def test_the_edit_reports_a_source_changed_outside_the_artifact(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")
    (bench.workspace / "notes.md").write_text("the user's own draft\n", encoding="utf-8")

    edited = await _edit(bench, artifact_id, "original", "edited")

    assert "changed outside this artifact" in edited["message"]


# --- scenario 2: the source was moved or deleted ---------------------------


@pytest.mark.asyncio
async def test_a_moved_source_is_not_recreated_at_its_old_path(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")
    await _move(bench, "notes.md", "renamed.md")

    await _edit(bench, artifact_id, "original", "edited")

    assert not (bench.workspace / "notes.md").exists()


@pytest.mark.asyncio
async def test_a_moved_source_is_left_untouched_at_its_new_path(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")
    await _move(bench, "notes.md", "renamed.md")

    await _edit(bench, artifact_id, "original", "edited")

    assert (bench.workspace / "renamed.md").read_text(
        encoding="utf-8"
    ) == "original\n"


@pytest.mark.asyncio
async def test_the_edit_reports_a_source_that_no_longer_exists(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "original\n")
    (bench.workspace / "notes.md").unlink()

    edited = await _edit(bench, artifact_id, "original", "edited")

    assert "no longer exists" in edited["message"]


@pytest.mark.asyncio
async def test_a_moved_source_still_produces_a_new_version(bench) -> None:
    """Losing the file loses the write-back, not the artifact."""
    artifact_id = await _publish(bench, "notes.md", "original\n")
    (bench.workspace / "notes.md").unlink()

    edited = await _edit(bench, artifact_id, "original", "edited")

    assert edited["data"]["version"] == 2


# --- scenario 4: one file published twice --------------------------------
# Publishing the same file again versions its artifact (one card, not two),
# so the file keeps a single owner and edits keep writing back to it.


@pytest.mark.asyncio
async def test_publishing_a_file_again_keeps_one_artifact(bench) -> None:
    first = await _publish(bench, "shared.md", "original\n")
    again = await _publish(bench, "shared.md", "changed\n")

    assert again == first
    assert [v.version for v in await bench.store.list_versions(first)] == [1, 2]


@pytest.mark.asyncio
async def test_a_republished_artifact_still_writes_back(bench) -> None:
    first = await _publish(bench, "shared.md", "original\n")
    await _publish(bench, "shared.md", "original\n")

    await _edit(bench, first, "original", "edited")

    record = await bench.store.get(first)
    assert record.source_state == "bound"
    assert (bench.workspace / "shared.md").read_text(encoding="utf-8") == "edited\n"


# --- a stored snapshot is never a binding target ---------------------------


@pytest.mark.asyncio
async def test_registering_a_stored_snapshot_binds_nothing(bench) -> None:
    published = await _publish(bench, "notes.md", "original\n")

    republished = await _publish_path(
        bench, f"{layout.ARTIFACTS_DIR}/{published}/v1-notes.md"
    )

    record = await bench.store.get(republished)
    assert record.source_state == "none"


@pytest.mark.asyncio
async def test_editing_a_republished_snapshot_leaves_the_stored_version_alone(
    bench,
) -> None:
    published = await _publish(bench, "notes.md", "original\n")
    snapshot = bench.workspace / layout.ARTIFACTS_DIR / published / "v1-notes.md"
    republished = await _publish_path(bench, f"{layout.ARTIFACTS_DIR}/{published}/v1-notes.md")

    await _edit(bench, republished, "original", "edited")

    assert snapshot.read_text(encoding="utf-8") == "original\n"


async def _publish_path(bench, path: str) -> str:
    created = json.loads(
        await bench.tools["create_artifact"].ainvoke(
            {"path": path, "title": "Republished"}, config=CONFIG
        )
    )
    assert created["ok"] is True, created
    return created["data"]["artifact_id"]


# --- a write-back lost to a crash ------------------------------------------


@pytest.mark.asyncio
async def test_a_write_back_lost_to_a_crash_is_repaired_by_the_next_edit(
    bench,
) -> None:
    """The version row and the file write are not one transaction.

    A crash between them leaves the file holding the previous version. That is
    still this artifact's own output, so the next edit recognises it and
    finishes the job instead of refusing as if a user had edited the file.
    """
    artifact_id = await _publish(bench, "notes.md", "original\n")
    await _edit(bench, artifact_id, "original", "edited")
    # Stand in for the crash: version 2 is recorded, the file write never ran.
    (bench.workspace / "notes.md").write_text("original\n", encoding="utf-8")

    await _edit(bench, artifact_id, "edited", "final")

    assert (bench.workspace / "notes.md").read_text(encoding="utf-8") == "final\n"


# --- two edits at once ------------------------------------------------------


@pytest.mark.asyncio
async def test_two_edits_of_one_artifact_do_not_collide(bench) -> None:
    """Both land as versions instead of racing for the same version number."""
    artifact_id = await _publish(bench, "notes.md", "alpha\nbeta\n")

    await asyncio.gather(
        _edit(bench, artifact_id, "alpha", "A"),
        _edit(bench, artifact_id, "beta", "B"),
    )

    versions = await bench.store.list_versions(artifact_id)
    assert [version.version for version in versions] == [1, 2, 3]


@pytest.mark.asyncio
async def test_two_edits_at_once_both_reach_the_workspace_file(bench) -> None:
    artifact_id = await _publish(bench, "notes.md", "alpha\nbeta\n")

    await asyncio.gather(
        _edit(bench, artifact_id, "alpha", "A"),
        _edit(bench, artifact_id, "beta", "B"),
    )

    assert (bench.workspace / "notes.md").read_text(encoding="utf-8") == "A\nB\n"
