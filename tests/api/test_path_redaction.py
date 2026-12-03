"""Out-of-bounds and failed path requests never name the server's directories (L4 §8.1, D1).

Every test gives the thread a workspace whose path holds a unique marker directory name, sends
an input that the endpoint refuses (or cannot serve), and checks the response body: neither the
marker, nor the test's own temporary directory name, nor the absolute directory above it may
appear in it (the last two catch an echo cut short before the marker; under xdist the temporary
path is long enough that a 64-character echo ends inside the test's directory name). A body that
echoes a resolved path, a root, or an OS error that carries the file name fails here.
"""
from __future__ import annotations

import hashlib
import logging
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests._links import symlink_or_skip
from tests.helpers.state import seed_thread
from topdown_agent.path_bounds import PathBoundsError, resolve_within
from topdown_agent.runtime.models import NodeFact, _utcnow


@pytest.fixture
def marked(api_client: TestClient, tmp_path: Path,
           monkeypatch: pytest.MonkeyPatch) -> tuple[tuple[str, ...], Path, Path]:
    """``(hidden names, workspace, outside)``: thread ``t-mark`` works in ``<tmp>/<marker>/ws``;
    the deployment workspace is ``<tmp>/<marker>``, so ``outside`` is under no read root."""
    marker = f"srvroot-{uuid.uuid4().hex[:12]}"
    ws = tmp_path / marker / "ws"
    ws.mkdir(parents=True)
    from topdown_agent.runtime import state_db

    # the state stays where the client's stores opened it; only the deployment workspace moves
    monkeypatch.setenv("STUDIO_STATE_DIR", str(state_db.state_dir()))
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / marker))
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret", encoding="utf-8")
    r = api_client.put("/threads/t-mark/workspace", json={"path": str(ws)})
    assert r.status_code == 200, r.text
    return (marker, tmp_path.name, str(tmp_path.parent)), ws, outside


def _assert_hidden(response, hidden: tuple[str, ...], status: int | None) -> None:
    if status is not None:
        assert response.status_code == status, response.text
    for name in hidden:
        assert name not in response.text, response.text


# ── the source: path_bounds ───────────────────────────────────────────────────

def test_resolve_within_names_only_what_was_refused(tmp_path: Path) -> None:
    root = tmp_path / "srvroot-unit" / "root"
    root.mkdir(parents=True)
    with pytest.raises(PathBoundsError) as caught:
        resolve_within(root, root / ".." / "x", "upload directory")
    assert str(caught.value) == "upload directory is outside the allowed directory"
    assert caught.value.what == "upload directory"


def test_resolve_within_logs_the_full_values(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    root = tmp_path / "root"
    root.mkdir()
    with caplog.at_level(logging.INFO, logger="topdown_agent.path_bounds"), pytest.raises(PathBoundsError):
        resolve_within(root, tmp_path / "other", "chunk dir")
    assert any(str(root) in r.getMessage() and str(tmp_path / "other") in r.getMessage()
               for r in caplog.records), caplog.text


def test_an_upload_directory_linked_outside_is_refused_without_the_root(
    api_client: TestClient, marked,
) -> None:
    hidden, ws, outside = marked
    symlink_or_skip(ws / "uploads", outside)
    r = api_client.post("/uploads", params={"thread_id": "t-mark"},
                        files={"file": ("a.mzML", b"x", "application/octet-stream")})
    _assert_hidden(r, hidden, 400)


# ── the exit: app-level handler ───────────────────────────────────────────────

def test_an_unhandled_bounds_error_answers_path_out_of_bounds(
    api_client: TestClient, marked, caplog: pytest.LogCaptureFixture,
) -> None:
    hidden, ws, outside = marked
    (ws / "uploads").mkdir()
    symlink_or_skip(ws / "uploads" / ".capacity-lock", outside / "lock")
    with caplog.at_level(logging.INFO):
        r = api_client.post(
            "/uploads", params={"thread_id": "t-mark"},
            files={"file": ("a.mzML", b"x", "application/octet-stream")},
            data={"chunk": "0", "totalChunks": "1", "uploadId": "abcdef012345"},
        )
    _assert_hidden(r, hidden, 400)
    assert r.json() == {"code": "PATH_OUT_OF_BOUNDS",
                        "message": "capacity lock is outside the allowed directory",
                        "what": "capacity lock"}
    assert any("/uploads" in rec.getMessage() for rec in caplog.records), caplog.text


# ── the endpoints ────────────────────────────────────────────────────────────

def _seed_node(api_client: TestClient, ws: Path, files: list[str]) -> str:
    from topdown_agent.api.deps import get_job_store

    store = get_job_store()

    async def go() -> None:
        await seed_thread(store, "t-mark", ws)
        await store.ensure_lineage_root("r-mark", str(ws), thread_id="t-mark")
        await store.insert_node(NodeFact(
            node_id="n-mark", root_id="r-mark", parent_node_id=None, job_group_id=None,
            tool="msconvert", params={}, status="COMPLETED", submitted_at=_utcnow(),
            output_files=files,
        ))
    assert api_client.portal is not None
    api_client.portal.call(go)
    return "n-mark"


def test_node_output_link_leading_outside_hides_the_root(api_client: TestClient, marked) -> None:
    hidden, ws, outside = marked
    link = ws / "out" / "link.txt"
    link.parent.mkdir()
    symlink_or_skip(link, outside / "secret.txt")
    node = _seed_node(api_client, ws, [str(link)])
    r = api_client.get("/node-output", params={"node_id": node, "path": str(link)})
    _assert_hidden(r, hidden, 403)


def test_node_output_missing_file_hides_the_root(api_client: TestClient, marked) -> None:
    hidden, ws, _ = marked
    ghost = ws / "out" / "ghost.txt"
    node = _seed_node(api_client, ws, [str(ghost)])
    r = api_client.get("/node-output", params={"node_id": node, "path": str(ghost)})
    _assert_hidden(r, hidden, 404)


def test_node_output_table_refusal_hides_the_root(api_client: TestClient, marked) -> None:
    hidden, ws, _ = marked
    table = ws / "a.tsv"
    table.write_text("h1\th2\nr1\tx\n", encoding="utf-8")
    node = _seed_node(api_client, ws, [str(table)])
    r = api_client.get("/node-output", params={"node_id": node, "path": str(table), "lines": 1})
    _assert_hidden(r, hidden, 400)


@pytest.mark.parametrize("case", ["traversal", "link", "absolute"])
def test_workspace_file_out_of_bounds_hides_the_root(api_client: TestClient, marked, case: str) -> None:
    hidden, ws, outside = marked
    path = str(outside / "secret.txt")
    if case == "traversal":
        path = str(ws / ".." / ".." / "elsewhere" / "secret.txt")
    elif case == "link":
        path = str(ws / "link.txt")
        symlink_or_skip(ws / "link.txt", outside / "secret.txt")
    r = api_client.get("/workspace-file", params={"thread_id": "t-mark", "path": path})
    _assert_hidden(r, hidden, 403)


@pytest.mark.parametrize(("name", "content", "status"), [
    ("blob.bin", b"MZ\x00\x00binary", 415),
    ("absent.txt", None, 404),
])
def test_workspace_file_relative_input_never_shows_the_resolved_path(
    api_client: TestClient, marked, monkeypatch: pytest.MonkeyPatch,
    name: str, content: bytes | None, status: int,
) -> None:
    hidden, ws, _ = marked
    if content is not None:
        (ws / name).write_bytes(content)
    monkeypatch.chdir(ws)
    r = api_client.get("/workspace-file", params={"thread_id": "t-mark", "path": name})
    _assert_hidden(r, hidden, status)


@pytest.mark.parametrize(("name", "make_file"), [("absent", False), ("plain.txt", True)])
def test_list_dir_relative_input_never_shows_the_resolved_path(
    api_client: TestClient, marked, monkeypatch: pytest.MonkeyPatch, name: str, make_file: bool,
) -> None:
    hidden, ws, _ = marked
    if make_file:
        (ws / name).write_text("x", encoding="utf-8")
    monkeypatch.chdir(ws)
    r = api_client.post("/list-dir", json={"path": name})
    _assert_hidden(r, hidden, 400)


def test_log_content_outside_the_roots_hides_the_root(api_client: TestClient, marked) -> None:
    hidden, ws, outside = marked
    run = ws / "run"
    run.mkdir()
    symlink_or_skip(run / "tool_stdout.log", outside / "secret.txt")
    for output_dir in (str(outside), str(ws / ".." / ".." / "elsewhere"), str(run)):
        r = api_client.get("/log-content", params={"output_dir": output_dir, "thread_id": "t-mark"})
        _assert_hidden(r, hidden, 403)


def test_artifact_moved_outside_hides_the_root(api_client: TestClient, marked) -> None:
    from topdown_agent.api.deps import get_artifact_store

    hidden, ws, outside = marked
    path = ws / "report.txt"
    path.write_bytes(b"report")

    async def register():
        return await get_artifact_store().register(
            thread_id="t-mark", title="report.txt", kind="text", mime="text/plain", path=path,
            sha256=hashlib.sha256(b"report").hexdigest(), bytes=6)
    record = api_client.portal.call(register)
    path.unlink()
    symlink_or_skip(path, outside / "secret.txt")
    r = api_client.get(f"/artifacts/{record.artifact_id}", params={"thread_id": "t-mark"})
    _assert_hidden(r, hidden, 404)
