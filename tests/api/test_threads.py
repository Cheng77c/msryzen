"""/threads/{id} router — workspace PUT + data-roots POST + GET."""
from __future__ import annotations

import inspect
from pathlib import Path

from fastapi.testclient import TestClient

from topdown_agent.api import threads as threads_api


def test_get_thread_unknown_returns_empty_config(api_client: TestClient) -> None:
    r = api_client.get("/threads/never-created")
    assert r.status_code == 200
    # panel_type default ("top-down") added in OQ-2 backend persistence.
    assert r.json() == {
        "thread_id": "never-created",
        "workspace": None,
        "data_roots": [],
        "panel_type": "top-down",
    }


def test_put_workspace_creates_record(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    r = api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    assert r.status_code == 200
    body = r.json()
    assert body["thread_id"] == "t1"
    assert body["workspace"] == str(ws.resolve())

    # GET should now reflect the workspace
    r2 = api_client.get("/threads/t1")
    assert r2.status_code == 200
    assert r2.json()["workspace"] == str(ws.resolve())


def test_put_workspace_twice_updates_value(
    api_client: TestClient, tmp_path: Path,
) -> None:
    first = tmp_path / "a"
    second = tmp_path / "b"
    first.mkdir()
    second.mkdir()
    api_client.put("/threads/t1/workspace", json={"path": str(first)})
    r = api_client.put("/threads/t1/workspace", json={"path": str(second)})
    assert r.status_code == 200
    assert r.json()["workspace"] == str(second.resolve())


def test_put_workspace_rejects_missing_path(api_client: TestClient) -> None:
    r = api_client.put("/threads/t1/workspace", json={"path": "/no/such/dir"})
    assert r.status_code == 400
    assert "does not exist" in r.json()["error"]


def test_put_workspace_rejects_file_not_dir(
    api_client: TestClient, tmp_path: Path,
) -> None:
    f = tmp_path / "oops.txt"
    f.write_text("x")
    r = api_client.put("/threads/t1/workspace", json={"path": str(f)})
    assert r.status_code == 400
    assert "not a directory" in r.json()["error"]


def test_put_workspace_rejects_empty_body(api_client: TestClient) -> None:
    r = api_client.put("/threads/t1/workspace", json={})
    assert r.status_code == 400
    assert "path" in r.json()["error"]


# ── Exposures ──────────────────────────────────────────────────────────────

def test_post_data_roots_requires_workspace(api_client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "data").mkdir()
    r = api_client.post("/threads/t1/data-roots", json={"paths": [str(tmp_path / "data")]})
    assert r.status_code == 409


def test_post_data_roots_batch_with_a_bad_path_registers_nothing(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    good = tmp_path / "data"
    good.mkdir()
    r = api_client.post("/threads/t1/data-roots", json={"paths": [str(good), str(tmp_path / "nope")]})
    assert r.status_code == 400 and "does not exist" in r.json()["error"]
    assert api_client.get("/threads/t1").json()["data_roots"] == []


def test_post_data_roots_rejects_empty_or_malformed_list(api_client: TestClient, tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    for body in ({"paths": []}, {"paths": [""]}, {"paths": "x"}, {}):
        assert api_client.post("/threads/t1/data-roots", json=body).status_code == 400


def test_two_workspaces_keep_their_own_data_roots(api_client: TestClient, tmp_path: Path) -> None:
    wsa = tmp_path / "a"
    wsb = tmp_path / "b"
    wsa.mkdir()
    wsb.mkdir()
    api_client.put("/threads/t-a/workspace", json={"path": str(wsa)})
    api_client.put("/threads/t-b/workspace", json={"path": str(wsb)})
    data = tmp_path / "data"
    data.mkdir()
    api_client.post("/threads/t-a/data-roots", json={"paths": [str(data)]})
    assert api_client.get("/threads/t-a").json()["data_roots"] == [str(data.resolve())]
    assert api_client.get("/threads/t-b").json()["data_roots"] == []


def test_thread_workspaces_lists_only_threads_with_a_workspace(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    assert api_client.get("/thread-workspaces").json() == {}
    api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    # no workspace, no row: the panel preference is refused and nothing is listed
    assert api_client.patch("/threads/t2", json={"panel_type": "top-down"}).status_code == 409
    assert api_client.get("/thread-workspaces").json() == {"t1": str(ws.resolve())}


def test_post_data_roots_stores_the_resolved_directory(api_client: TestClient, tmp_path: Path) -> None:
    """A link is resolved when the directory is added; what is stored is the real directory."""
    ws = tmp_path / "ws"
    ws.mkdir()
    api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    r = api_client.post("/threads/t1/data-roots", json={"paths": [str(link)]})
    assert r.status_code == 201
    assert r.json()["data_roots"] == [str(real.resolve())]


def test_post_data_roots_warns_when_the_directory_is_the_home_directory(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    api_client.put("/threads/t1/workspace", json={"path": str(ws)})
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    wide = api_client.post("/threads/t1/data-roots", json={"paths": [str(home)]})
    assert wide.status_code == 201
    assert wide.json()["warnings"][0]["code"] == "WIDE_DIRECTORY"
    narrow = tmp_path / "data" / "plates"
    narrow.mkdir(parents=True)
    assert "warnings" not in api_client.post("/threads/t1/data-roots", json={"paths": [str(narrow)]}).json()


def test_long_workspace_path_is_accepted_regardless_of_platform(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    """Linux-only deployment drops the Windows 259-char path-length gate."""
    monkeypatch.setattr(threads_api.sys, "platform", "win32")
    deep = tmp_path
    while len(str(deep)) <= 260:
        deep = deep / ("d" * 40)
    deep.mkdir(parents=True)

    put_resp = api_client.put("/threads/t-long/workspace", json={"path": str(deep)})
    assert put_resp.status_code == 200, put_resp.text
    assert put_resp.json()["workspace"] == str(deep.resolve())

    proj_resp = api_client.post("/projects", json={"path": str(deep)})
    assert proj_resp.status_code == 201, proj_resp.text
    assert proj_resp.json()["path"] == str(deep.resolve())

    assert not hasattr(threads_api, "_path_length_error")
    assert "windows" not in inspect.signature(threads_api._directory_error).parameters


def test_thread_workspaces_isolates_by_owned_header_in_demo_mode(
    api_client: TestClient, tmp_path: Path, monkeypatch,
) -> None:
    import json

    a = "11111111-1111-4111-8111-111111111111"
    b = "22222222-2222-4222-8222-222222222222"
    wsa = tmp_path / "ws-a"
    wsb = tmp_path / "ws-b"
    wsa.mkdir()
    wsb.mkdir()
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    assert api_client.put(f"/threads/{a}/workspace", json={"path": str(wsa)}).status_code == 200
    assert api_client.put(f"/threads/{b}/workspace", json={"path": str(wsb)}).status_code == 200

    cfg = tmp_path / "demo-presets.json"
    cfg.write_text(json.dumps({"workspace_root": str(tmp_path / "copies"), "presets": []}), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg))

    assert api_client.get("/thread-workspaces").json() == {}
    assert api_client.get("/thread-workspaces", headers={"x-owned-threads": json.dumps([a])}).json() == {
        a: str(wsa.resolve()),
    }
