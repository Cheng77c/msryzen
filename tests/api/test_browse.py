"""POST /list-dir and GET /browse-default — web file-tree picker backend."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient


# ── /browse-default ────────────────────────────────────────────────────────

def test_browse_default_prefers_env_override(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    override = tmp_path / "start-here"
    override.mkdir()
    monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(override))
    r = api_client.get("/browse-default")
    assert r.status_code == 200
    assert r.json()["path"] == str(override.resolve())


def test_browse_default_names_the_studio_workspace_separately(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The working-directory picker opens on the deployment's workspace even
    when TOPDOWN_BROWSE_DEFAULT points file pickers at a data root."""
    data_root = tmp_path / "data-root"
    data_root.mkdir()
    monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(data_root))
    # STUDIO_WORKSPACE is set by the api_client fixture to tmp_path
    r = api_client.get("/browse-default")
    assert r.json() == {
        "path": str(data_root.resolve()),
        "workspace": str(tmp_path.resolve()),
    }

    monkeypatch.setenv("STUDIO_WORKSPACE", "/nope/missing")
    assert api_client.get("/browse-default").json()["workspace"] is None


def test_browse_default_falls_back_to_studio_workspace(
    api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TOPDOWN_BROWSE_DEFAULT", raising=False)
    # STUDIO_WORKSPACE is already set by the api_client fixture to tmp_path
    r = api_client.get("/browse-default")
    assert r.json()["path"] == str(tmp_path.resolve())


def test_browse_default_returns_root_when_nothing_exists(
    api_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TOPDOWN_BROWSE_DEFAULT", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", "/nope/missing")
    monkeypatch.setenv("HOME", "/also/missing")
    r = api_client.get("/browse-default")
    assert r.json()["path"] == "/"


# ── /list-dir happy paths ──────────────────────────────────────────────────

def test_list_dir_any_readable_path(
    api_client: TestClient, tmp_path: Path,
) -> None:
    """No whitelist — any readable directory works."""
    target = tmp_path / "browse"
    target.mkdir()
    (target / "a.txt").write_text("x")
    (target / "sub").mkdir()
    r = api_client.post("/list-dir", json={"path": str(target)})
    assert r.status_code == 200
    assert r.json()["path"] == str(target.resolve())
    names = [e["name"] for e in r.json()["entries"]]
    assert names == ["sub", "a.txt"]


def test_list_dir_dirs_first_then_files_case_insensitive(
    api_client: TestClient, tmp_path: Path,
) -> None:
    target = tmp_path / "browse"
    target.mkdir()
    (target / "b.txt").write_text("x")
    (target / "A").mkdir()
    (target / "a.mzML").write_text("y" * 42)
    (target / "Z").mkdir()
    r = api_client.post("/list-dir", json={"path": str(target)})
    names = [e["name"] for e in r.json()["entries"]]
    assert names == ["A", "Z", "a.mzML", "b.txt"]


def test_list_dir_omits_file_size(api_client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "spec.mzML").write_text("hello world")
    r = api_client.post("/list-dir", json={"path": str(tmp_path)})
    entry = next(e for e in r.json()["entries"] if e["name"] == "spec.mzML")
    assert entry == {"name": "spec.mzML", "is_dir": False}
    assert "size" not in entry


def test_list_dir_hides_dotfiles(api_client: TestClient, tmp_path: Path) -> None:
    target = tmp_path / "browse"
    target.mkdir()
    (target / ".env").write_text("x")
    (target / "visible").write_text("x")
    r = api_client.post("/list-dir", json={"path": str(target)})
    names = [e["name"] for e in r.json()["entries"]]
    assert names == ["visible"]


# ── Error paths ────────────────────────────────────────────────────────────

def test_list_dir_missing_path(api_client: TestClient, tmp_path: Path) -> None:
    r = api_client.post("/list-dir", json={"path": str(tmp_path / "nope")})
    assert r.status_code == 400
    assert "does not exist" in r.json()["error"]


def test_list_dir_not_a_directory(
    api_client: TestClient, tmp_path: Path,
) -> None:
    f = tmp_path / "file.txt"
    f.write_text("x")
    r = api_client.post("/list-dir", json={"path": str(f)})
    assert r.status_code == 400
    assert "not a directory" in r.json()["error"]


def test_list_dir_rejects_empty_body(api_client: TestClient) -> None:
    r = api_client.post("/list-dir", json={})
    assert r.status_code == 400
    assert "path" in r.json()["error"]


def test_list_dir_omits_size_by_default_and_reports_it_when_asked(
    api_client: TestClient, tmp_path: Path,
) -> None:
    """每项一次 stat 在 NFS / bind-mount 上会拖垮大目录，所以默认关掉；
    「文件」标签页要大小与修改时间那两列，显式传 stat=true 才付这个代价。"""
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    plain = api_client.post("/list-dir", json={"path": str(tmp_path)}).json()
    with_stat = api_client.post(
        "/list-dir", json={"path": str(tmp_path), "stat": True},
    ).json()

    assert all("size" not in e for e in plain["entries"])
    by_name = {e["name"]: e for e in with_stat["entries"]}
    assert by_name["a.txt"]["size"] == 5
    assert by_name["a.txt"]["mtime"] > 0
    assert by_name["sub"]["is_dir"] is True


# ── Windows path with a stray leading slash ────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("/C:\\Users\\x", "C:\\Users\\x"),
    ("/C:/Users/x", "C:/Users/x"),
    ("/D:\\", "D:\\"),
    ("/C:", "C:"),
    ("/C:\\Users\\14175\\OneDrive\\文档\\Topdown", "C:\\Users\\14175\\OneDrive\\文档\\Topdown"),
    # untouched: real Windows, UNC, POSIX, and POSIX names that merely contain a colon
    ("C:\\Users\\x", "C:\\Users\\x"),
    ("\\\\server\\share\\x", "\\\\server\\share\\x"),
    ("/data/x", "/data/x"),
    ("/C:x/y", "/C:x/y"),
])
def test_strip_slashed_drive(raw: str, expected: str) -> None:
    from topdown_agent.api.browse import _strip_slashed_drive
    assert _strip_slashed_drive(raw) == expected

