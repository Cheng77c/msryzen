"""POST /threads/{id}/data-roots and the workspace lock (L9-W3; U-019 Q-4, Q-5)."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from topdown_agent.runtime.state_db import studio_db_path


def _ws(api_client: TestClient, tmp_path: Path, thread_id: str = "t1") -> Path:
    ws = tmp_path / "proj"
    ws.mkdir(exist_ok=True)
    assert api_client.put(f"/threads/{thread_id}/workspace", json={"path": str(ws)}).status_code == 200
    return ws.resolve()


def _external_roots(tmp_path: Path) -> list[tuple[str, str]]:
    with sqlite3.connect(f"{Path(studio_db_path()).as_uri()}?mode=ro", uri=True) as conn:
        return conn.execute(
            "SELECT abs_path, origin FROM roots WHERE kind = 'external' ORDER BY abs_path").fetchall()


@pytest.mark.parametrize("case, expect", [
    ("inside", "skipped"),
    ("raw_file", "parent"),
    ("bruker_d", "parent"),
    ("plain_dir", "itself"),
])
def test_post_data_roots_registers_the_data_directory(
    api_client: TestClient, tmp_path: Path, case: str, expect: str,
) -> None:
    ws = _ws(api_client, tmp_path)
    data = (tmp_path / "data").resolve()
    data.mkdir()
    if case == "inside":
        target = ws / "in" / "a.raw"
        target.parent.mkdir()
        target.write_text("x")
    elif case == "raw_file":
        target = data / "a.raw"
        target.write_text("x")
    elif case == "bruker_d":
        target = data / "run.d"
        target.mkdir()
        (target / "analysis.tdf").write_text("x")
    else:
        target = data / "plates"
        target.mkdir()
    r = api_client.post("/threads/t1/data-roots", json={"paths": [str(target)]})
    assert r.status_code == 201, r.text
    want = {"skipped": [], "parent": [str(target.parent)], "itself": [str(target)]}[expect]
    assert r.json()["data_roots"] == want
    assert _external_roots(tmp_path) == [(p, "user") for p in want]
    assert api_client.get("/threads/t1").json()["data_roots"] == want


def test_post_data_roots_refuses_the_filesystem_root(api_client: TestClient, tmp_path: Path) -> None:
    _ws(api_client, tmp_path)
    r = api_client.post("/threads/t1/data-roots", json={"paths": ["/"]})
    assert r.status_code == 400
    assert _external_roots(tmp_path) == []


def test_post_data_roots_needs_a_workspace(api_client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    r = api_client.post("/threads/no-ws/data-roots", json={"paths": [str(tmp_path / "data")]})
    assert r.status_code == 409
    assert r.json()["code"] == "WORKSPACE_NOT_SELECTED"


def test_get_thread_has_data_roots_and_no_exposures(api_client: TestClient, tmp_path: Path) -> None:
    _ws(api_client, tmp_path)
    body = api_client.get("/threads/t1").json()
    assert body["data_roots"] == []
    assert "exposures" not in body and "exposure_dirs" not in body
    assert api_client.post("/threads/t1/exposures", json={"paths": [str(tmp_path)]}).status_code in (404, 405)


def test_changing_the_workspace_after_messages_is_409(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.api import thread_messages

    first = _ws(api_client, tmp_path)
    other = tmp_path / "other"
    other.mkdir()

    async def tip(thread_id: str) -> str | None:
        return "checkpoint-1"

    monkeypatch.setattr(thread_messages, "thread_tip", tip)
    Path(studio_db_path()).with_name("checkpoints.db").touch()
    r = api_client.put("/threads/t1/workspace", json={"path": str(other)})
    assert r.status_code == 409
    assert api_client.get("/threads/t1").json()["workspace"] == str(first)
    # selecting the same folder again is not a change
    assert api_client.put("/threads/t1/workspace", json={"path": str(first)}).status_code == 200


def test_changing_the_workspace_before_messages_is_allowed(api_client: TestClient, tmp_path: Path) -> None:
    _ws(api_client, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    r = api_client.put("/threads/t1/workspace", json={"path": str(other)})
    assert r.status_code == 200 and r.json()["workspace"] == str(other.resolve())


def test_selecting_a_workspace_adds_nothing_to_the_customer_directory(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    (ws / "a.raw").write_text("x")
    before = sorted(p.name for p in ws.iterdir())
    _ws(api_client, tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    api_client.post("/threads/t1/data-roots", json={"paths": [str(data)]})
    after = sorted(p.name for p in ws.iterdir() if p.name != ".msryzen")
    assert after == before


@pytest.mark.parametrize("root", ["/", "//", "/.", "/tmp/.."])
def test_workspace_and_project_refuse_the_filesystem_root(api_client: TestClient, root: str) -> None:
    """The whole machine is never a workspace: check_write would allow every path (L9 §3.1)."""
    r = api_client.put("/threads/t1/workspace", json={"path": root})
    assert r.status_code == 400 and "filesystem root" in r.json()["error"]
    assert api_client.get("/threads/t1").json()["workspace"] is None
    r = api_client.post("/projects", json={"path": root})
    assert r.status_code == 400 and "filesystem root" in r.json()["error"]
    assert api_client.get("/projects").json() == []


def test_a_wide_workspace_or_project_is_warned(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    r = api_client.put("/threads/t1/workspace", json={"path": str(home)})
    assert r.status_code == 200, r.text
    assert [w["code"] for w in r.json()["warnings"]] == ["WIDE_DIRECTORY"]
    r = api_client.post("/projects", json={"path": str(home)})
    assert r.status_code == 201, r.text
    assert [w["code"] for w in r.json()["warnings"]] == ["WIDE_DIRECTORY"]
    narrow = home / "proj"
    narrow.mkdir()
    assert "warnings" not in api_client.put("/threads/t2/workspace", json={"path": str(narrow)}).json()


def test_post_data_roots_resolves_relative_paths_against_the_workspace(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not against the backend's working directory; a relative path that leaves the workspace is refused."""
    ws = _ws(api_client, tmp_path)
    cwd = tmp_path / "cwd"
    for base in (ws, cwd):
        (base / "in").mkdir(parents=True)
        (base / "in" / "a.raw").write_text("x")
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(cwd)
    r = api_client.post("/threads/t1/data-roots", json={"paths": ["in/a.raw"]})
    assert r.status_code == 201, r.text
    assert r.json()["data_roots"] == []
    r = api_client.post("/threads/t1/data-roots", json={"paths": ["../data"]})
    assert r.status_code == 400 and "outside the workspace" in r.json()["error"]
    assert _external_roots(tmp_path) == []


@pytest.mark.parametrize("slash_root", ["/", "//", "\\\\", "///"])
def test_directory_error_and_data_roots_reject_pure_slashes_even_when_missing(
    slash_root: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pure slash/backslash strings report filesystem root even if Path.exists() is False (Win '//')."""
    from topdown_agent.api import threads as threads_api

    monkeypatch.setattr(threads_api.Path, "exists", lambda _self: False)
    err = threads_api._directory_error(slash_root)
    assert err is not None and "filesystem root" in err[0]

    roots, root_err = threads_api._data_directories([slash_root], str(tmp_path))
    assert roots == [] and root_err is not None and "filesystem root" in root_err
