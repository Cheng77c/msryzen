from __future__ import annotations

from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.artifact_store import ArtifactStore


@pytest.mark.asyncio
async def test_unchanged_content_is_reused_and_changed_content_is_versioned(
    tmp_path: Path,
) -> None:
    job_store = await make_job_store(tmp_path)
    store = ArtifactStore(job_store)
    path = await seed_thread(job_store, "thread-1") / "report.txt"
    path.write_text("one", encoding="utf-8")
    try:
        first = await store.register(
            thread_id="thread-1",
            title="Report",
            kind="text",
            mime="text/plain",
            path=path,
            sha256="hash-one",
            bytes=3,
        )
        duplicate = await store.register(
            thread_id="thread-1",
            title="Report",
            kind="text",
            mime="text/plain",
            path=path,
            sha256="hash-one",
            bytes=3,
        )
        changed = await store.register(
            thread_id="thread-1",
            title="Report",
            kind="text",
            mime="text/plain",
            path=path,
            sha256="hash-two",
            bytes=3,
        )
        versions = await store.list_versions(first.artifact_id)
    finally:
        await job_store.close()

    assert duplicate == first
    assert changed.artifact_id == first.artifact_id
    assert changed.version == 2
    assert [record.version for record in versions] == [1, 2]
