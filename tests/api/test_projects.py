"""/projects — sidebar project registrations (kept even when a project has no thread)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def test_projects_empty_by_default(api_client: TestClient) -> None:
    r = api_client.get("/projects")
    assert r.status_code == 200
    assert r.json() == []


def test_add_project_lists_resolved_path_once(api_client: TestClient, tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    link = tmp_path / "link"
    link.symlink_to(proj)
    # A symlink to the same folder resolves to the same project; adding again is a no-op.
    first = api_client.post("/projects", json={"path": str(proj)}).json()
    r = api_client.post("/projects", json={"path": str(link)})
    assert r.status_code == 201
    # Re-adding keeps the original registration time.
    assert r.json() == first
    assert first["path"] == str(proj.resolve())
    assert api_client.get("/projects").json() == [first]


def test_add_project_keeps_insertion_order(api_client: TestClient, tmp_path: Path) -> None:
    for name in ("b", "a"):
        (tmp_path / name).mkdir()
        api_client.post("/projects", json={"path": str(tmp_path / name)})
    assert [p["path"] for p in api_client.get("/projects").json()] == [
        str((tmp_path / "b").resolve()), str((tmp_path / "a").resolve()),
    ]


def test_add_project_rejects_missing_file_and_empty(api_client: TestClient, tmp_path: Path) -> None:
    f = tmp_path / "x.txt"
    f.write_text("x")
    r = api_client.post("/projects", json={"path": "/no/such/dir"})
    assert r.status_code == 400 and "does not exist" in r.json()["error"]
    r = api_client.post("/projects", json={"path": str(f)})
    assert r.status_code == 400 and "not a directory" in r.json()["error"]
    r = api_client.post("/projects", json={})
    assert r.status_code == 400
    assert api_client.get("/projects").json() == []


def test_remove_project_keeps_folder_and_thread_workspace(
    api_client: TestClient, tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    proj.mkdir()
    api_client.post("/projects", json={"path": str(proj)})
    api_client.put("/threads/t1/workspace", json={"path": str(proj)})
    r = api_client.delete("/projects", params={"path": str(proj.resolve())})
    assert r.status_code == 200
    assert api_client.get("/projects").json() == []
    assert proj.is_dir()
    assert api_client.get("/thread-workspaces").json() == {"t1": str(proj.resolve())}


def test_remove_project_requires_path(api_client: TestClient) -> None:
    assert api_client.delete("/projects").status_code == 400
