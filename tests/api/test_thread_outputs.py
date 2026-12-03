"""GET /thread-outputs (design tab-session-naming-a §3): this conversation's registered products."""
from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from topdown_agent.api import artifacts
from topdown_agent.api.deps import get_artifact_store, get_thread_store


@pytest.fixture(autouse=True)
def _threads_have_a_workspace(api_client: TestClient, tmp_path: Path) -> None:
    """Artifacts resolve against the thread's own workspace; there is no deployment fallback."""
    async def register(thread_id: str) -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace(thread_id, str(tmp_path))

    for thread_id in ("t-1", "t-2"):
        api_client.portal.call(register, thread_id)


async def _register(path: Path, *, thread_id: str, title: str | None = None, data: bytes | None = None):
    if data is not None:
        path.write_bytes(data)
    raw = path.read_bytes()
    return await get_artifact_store().register(
        thread_id=thread_id, title=title or path.name, kind="html", mime="text/html", path=path,
        sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))


def test_a_thread_with_no_products_gets_an_empty_list(api_client: TestClient) -> None:
    assert api_client.get("/thread-outputs", params={"thread_id": "t-none"}).json() == {
        "outputs": [], "total": 0}


def test_products_newest_first_with_fields_and_latest_version(api_client: TestClient, tmp_path: Path) -> None:
    a, b = tmp_path / "a.html", tmp_path / "b.html"
    first = api_client.portal.call(partial(_register, a, thread_id="t-1", data=b"v1"))
    api_client.portal.call(partial(_register, b, thread_id="t-1", data=b"bb"))
    api_client.portal.call(partial(_register, a, thread_id="t-1", data=b"v2 changed"))      # a.html -> version 2, newest
    body = api_client.get("/thread-outputs", params={"thread_id": "t-1"}).json()
    assert body["total"] == 2
    assert [o["title"] for o in body["outputs"]] == ["a.html", "b.html"]
    top = body["outputs"][0]
    assert (top["artifact_id"], top["version"], top["type"], top["path"]) == (first.artifact_id, 2, "html", "a.html")
    assert top["updated_at"] and top["url"].startswith(f"/artifacts/{first.artifact_id}?version=2")
    assert "/" not in top["path"] and str(tmp_path) not in str(body)       # never an absolute path


def test_at_most_twenty_but_total_counts_all(api_client: TestClient, tmp_path: Path) -> None:
    for i in range(23):
        api_client.portal.call(partial(_register, tmp_path / f"f{i:02d}.html", thread_id="t-1", data=f"x{i}".encode()))
    body = api_client.get("/thread-outputs", params={"thread_id": "t-1"}).json()
    assert len(body["outputs"]) == 20 and body["total"] == 23
    assert body["outputs"][0]["title"] == "f22.html"


def test_other_conversations_products_never_appear(api_client: TestClient, tmp_path: Path) -> None:
    api_client.portal.call(partial(_register, tmp_path / "mine.html", thread_id="t-1", data=b"1"))
    api_client.portal.call(partial(_register, tmp_path / "theirs.html", thread_id="t-2", data=b"2"))
    mine = api_client.get("/thread-outputs", params={"thread_id": "t-1"}).json()
    theirs = api_client.get("/thread-outputs", params={"thread_id": "t-2"}).json()
    assert [o["title"] for o in mine["outputs"]] == ["mine.html"] and mine["total"] == 1
    assert [o["title"] for o in theirs["outputs"]] == ["theirs.html"] and theirs["total"] == 1
    assert api_client.get("/thread-outputs", params={"thread_id": ""}).json() == {"outputs": [], "total": 0}
    assert api_client.get("/thread-outputs").json() == {"outputs": [], "total": 0}


@pytest.mark.parametrize("kind,expected", [
    ("nested", "subdir/report.html"),
    ("outside", "report.html"),
    ("parent_segments", "report.html"),
    ("outside_link", "report.html"),
    ("link_loop", "report.html"),
])
def test_output_path_is_relative_only_when_its_resolved_location_is_in_the_workspace(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, expected: str
) -> None:
    if kind == "nested":
        path = tmp_path / "subdir" / "report.html"
    elif kind == "outside":
        path = tmp_path.parent / "elsewhere" / "report.html"
    elif kind == "parent_segments":
        path = tmp_path / "subdir" / ".." / ".." / "elsewhere" / "report.html"
    elif kind == "outside_link":
        link = tmp_path / "shortcut"
        link.symlink_to(tmp_path.parent, target_is_directory=True)
        path = link / "report.html"
    else:
        link = tmp_path / "loop"
        link.symlink_to("loop", target_is_directory=True)
        path = link / "report.html"
    record = SimpleNamespace(source_path=str(path), path="", kind="html", mime="text/html",
                             created_at="now", descriptor=lambda: {"title": "report"})
    store = SimpleNamespace(list_for_thread=AsyncMock(return_value=([record], 1)))
    monkeypatch.setattr(artifacts, "get_artifact_store", lambda: store)

    body = api_client.get("/thread-outputs", params={"thread_id": "t-1"}).json()
    assert body["outputs"][0]["path"] == expected
