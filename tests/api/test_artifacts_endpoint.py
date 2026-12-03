from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests._links import symlink_or_skip
from topdown_agent.api.deps import get_artifact_store, get_thread_store


@pytest.fixture(autouse=True)
def _threads_have_a_workspace(api_client: TestClient, tmp_path: Path) -> None:
    """Artifacts resolve against the thread's own workspace; there is no deployment fallback."""
    async def register(thread_id: str) -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace(thread_id, str(tmp_path))

    for thread_id in ("thread-1", "thread-2"):
        api_client.portal.call(register, thread_id)


async def _register(path: Path, *, thread_id: str = "thread-1"):
    data = path.read_bytes()
    return await get_artifact_store().register(
        thread_id=thread_id,
        title="report.txt",
        kind="text",
        mime="text/plain",
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        bytes=len(data),
    )


def test_an_unknown_artifact_is_not_found(api_client: TestClient) -> None:
    response = api_client.get(
        "/artifacts/does-not-exist", params={"thread_id": "thread-1"}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "artifact not found"


def test_an_artifact_is_served_only_to_its_thread(
    api_client: TestClient, tmp_path: Path
) -> None:
    path = tmp_path / "report.txt"
    path.write_bytes(b"artifact bytes")
    record = api_client.portal.call(_register, path)

    hidden = api_client.get(
        f"/artifacts/{record.artifact_id}", params={"thread_id": "thread-2"}
    )
    response = api_client.get(
        f"/artifacts/{record.artifact_id}", params={"thread_id": "thread-1"}
    )

    assert hidden.status_code == 404
    assert response.status_code == 200
    assert response.content == b"artifact bytes"
    assert response.headers["content-type"].startswith("text/plain")
    assert "report.txt" in response.headers["content-disposition"]


def test_a_registered_path_that_becomes_an_external_symlink_is_refused(
    api_client: TestClient, tmp_path: Path
) -> None:
    path = tmp_path / "report.txt"
    path.write_text("safe", encoding="utf-8")
    record = api_client.portal.call(_register, path)
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("secret", encoding="utf-8")
    path.unlink()
    symlink_or_skip(path, outside)
    try:
        response = api_client.get(
            f"/artifacts/{record.artifact_id}",
            params={"thread_id": "thread-1"},
        )
    finally:
        outside.unlink()

    assert response.status_code == 404


def test_historical_versions_remain_downloadable(
    api_client: TestClient, tmp_path: Path
) -> None:
    first_path = tmp_path / "v1.txt"
    second_path = tmp_path / "v2.txt"
    first_path.write_bytes(b"version one")
    second_path.write_bytes(b"version two")
    first = api_client.portal.call(_register, first_path)

    async def add_second():
        return await get_artifact_store().add_version(
            first.artifact_id,
            path=second_path,
            sha256=hashlib.sha256(second_path.read_bytes()).hexdigest(),
            bytes=second_path.stat().st_size,
        )

    api_client.portal.call(add_second)
    old = api_client.get(
        f"/artifacts/{first.artifact_id}",
        params={"version": 1, "thread_id": "thread-1"},
    )
    current = api_client.get(
        f"/artifacts/{first.artifact_id}",
        params={"thread_id": "thread-1"},
    )

    assert old.content == b"version one"
    assert current.content == b"version two"

    reverted = api_client.delete(
        f"/artifacts/{first.artifact_id}/versions",
        params={"after_version": 1, "thread_id": "thread-1"},
    )
    removed = api_client.get(
        f"/artifacts/{first.artifact_id}",
        params={"version": 2, "thread_id": "thread-1"},
    )

    assert reverted.status_code == 200
    assert reverted.json()["artifact"]["version"] == 1
    assert removed.status_code == 404
