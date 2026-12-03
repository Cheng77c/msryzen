"""B11: reverting an artifact also walks the bound workspace file back.

`revert_artifact` only deleted version rows. The artifact panel dropped to
version 1 while the workspace file kept the content of the version that had
just been discarded — the same tear the edit path had, in the other direction.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from topdown_agent.agent import permissions
from topdown_agent.api.deps import get_artifact_store, get_thread_store
from topdown_agent.workspace import layout, ledger

THREAD = "thread-1"


@pytest.fixture(autouse=True)
def _threads_have_a_workspace(api_client: TestClient, tmp_path: Path) -> None:
    """Artifacts resolve against the thread's own workspace; there is no deployment fallback."""
    async def register(thread_id: str) -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace(thread_id, str(tmp_path))

    for thread_id in (THREAD,):
        api_client.portal.call(register, thread_id)


def _snapshot(workspace: Path, artifact_id: str, version: int, body: str) -> Path:
    path = workspace / layout.ARTIFACTS_DIR / artifact_id / f"v{version}-report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not text mode: the assertions compare served bytes, and text mode
    # writes "\r\n" on Windows.
    path.write_bytes(body.encode("utf-8"))
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def _two_versions(workspace: Path, bound: bool) -> str:
    """An artifact at version 2, with the workspace file holding version 2."""
    store = get_artifact_store()
    source = workspace / "report.md"
    source.write_bytes(b"v1 body\n")  # bytes: must hash equal to the snapshot
    artifact_id = uuid4().hex
    first = _snapshot(workspace, artifact_id, 1, "v1 body\n")
    await store.register(
        thread_id=THREAD,
        title="report.md",
        kind="markdown",
        mime="text/markdown",
        path=first,
        sha256=_sha(first),
        bytes=first.stat().st_size,
        artifact_id=artifact_id,
        source_path=source if bound else None,
        source_state="bound" if bound else "pending",
    )
    second = _snapshot(workspace, artifact_id, 2, "v2 body\n")
    await store.add_version(
        artifact_id,
        path=second,
        sha256=_sha(second),
        bytes=second.stat().st_size,
    )
    # What editing a bound artifact leaves behind.
    source.write_bytes(b"v2 body\n")
    return artifact_id


def _revert(api_client: TestClient, artifact_id: str):
    return api_client.delete(
        f"/artifacts/{artifact_id}/versions",
        params={"after_version": 1, "thread_id": THREAD},
    )


def test_reverting_restores_the_bound_workspace_file(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)

    _revert(api_client, artifact_id)

    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "v1 body\n"


def test_reverting_reports_that_the_source_was_synced(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)

    response = _revert(api_client, artifact_id)

    assert response.json()["source_sync"] == "synced"


def test_reverting_serves_version_1_content_again(
    api_client: TestClient, tmp_path: Path
) -> None:
    """The point of keeping every version as its own snapshot (B27)."""
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)

    _revert(api_client, artifact_id)

    served = api_client.get(
        f"/artifacts/{artifact_id}", params={"thread_id": THREAD}
    )
    assert served.content == b"v1 body\n"


def test_reverting_leaves_an_independently_modified_source_alone(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)
    (tmp_path / "report.md").write_text("the user's own draft\n", encoding="utf-8")

    _revert(api_client, artifact_id)

    assert (tmp_path / "report.md").read_text(
        encoding="utf-8"
    ) == "the user's own draft\n"


def test_reverting_reports_an_independently_modified_source(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)
    (tmp_path / "report.md").write_text("the user's own draft\n", encoding="utf-8")

    response = _revert(api_client, artifact_id)

    assert response.json()["source_sync"] == "diverged"


def test_reverting_a_pending_artifact_does_not_touch_the_workspace_file(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, False)

    _revert(api_client, artifact_id)

    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "v2 body\n"


def test_reverting_a_pending_artifact_reports_no_binding(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, False)

    response = _revert(api_client, artifact_id)

    assert response.json()["source_sync"] == "unbound"


def test_reverting_synced_artifact_records_write_ledger_and_allows_subsequent_edit(
    api_client: TestClient, tmp_path: Path
) -> None:
    artifact_id = api_client.portal.call(_two_versions, tmp_path, True)

    response = _revert(api_client, artifact_id)

    assert response.status_code == 200
    assert response.json()["source_sync"] == "synced"
    assert [(r.rel, r.by) for r in ledger.read_written(tmp_path, THREAD)] == [
        ("report.md", "revert_artifact")
    ]
    assert not (layout.thread_state_dir(tmp_path, THREAD) / layout.READ_FINGERPRINTS_NAME).exists()
    verdict = permissions.decide(
        "edit_artifact",
        {"artifact_id": artifact_id, "old_string": "v1", "new_string": "v2"},
        {"approval_mode": "auto"},
        workspace_root=str(tmp_path),
        thread_id=THREAD,
    )
    assert verdict.behavior == "allow"


def test_reverting_diverged_or_pending_artifact_skips_write_ledger(
    api_client: TestClient, tmp_path: Path
) -> None:
    diverged_id = api_client.portal.call(_two_versions, tmp_path, True)
    (tmp_path / "report.md").write_text("user edit\n", encoding="utf-8")
    assert _revert(api_client, diverged_id).json()["source_sync"] == "diverged"
    assert ledger.read_written(tmp_path, THREAD) == []

    pending_id = api_client.portal.call(_two_versions, tmp_path, False)
    assert _revert(api_client, pending_id).json()["source_sync"] == "unbound"
    assert ledger.read_written(tmp_path, THREAD) == []
