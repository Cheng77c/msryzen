"""P0-1: five path-escape repros (SEC-1..SEC-5). Every target lives under tmp_path."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from tests.api.conftest import portal_run
from tests.helpers.state import seed_thread
from topdown_agent.runtime.models import NodeFact, _utcnow


# ── SEC-1: /uploads uploadId ────────────────────────────────────────────────


@pytest.fixture
def upload_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """UPLOAD_DIR is 3 levels below ``sb``; ``sb/victim`` is what an escape would hit."""
    sb = tmp_path / "sb"
    root = sb / "a" / "b" / "uploads"
    root.mkdir(parents=True)
    victim = sb / "victim"
    victim.mkdir()
    (victim / "precious.txt").write_text("keep me")
    monkeypatch.setenv("UPLOAD_DIR", str(root))
    return root, victim


class TestUploadId:
    def test_traversal_upload_id_is_refused_and_victim_survives(
        self, api_client: TestClient, upload_sandbox,
    ) -> None:
        root, victim = upload_sandbox
        r = api_client.post(
            "/uploads",
            files={"file": ("x.mzML", b"payload", "application/octet-stream")},
            data={"chunk": "0", "totalChunks": "1", "filename": "x.mzML",
                  "uploadId": "../../../victim"},
        )
        assert r.status_code == 400, r.text
        assert (victim / "precious.txt").read_text() == "keep me"
        assert not (victim / "chunk-00000").exists()

    @pytest.mark.parametrize("bad", ["../x", "a/b", "..", "a\\b", "x" * 65, "a b"])
    def test_malformed_upload_id_is_400(self, api_client: TestClient, upload_sandbox, bad) -> None:
        r = api_client.post(
            "/uploads",
            files={"file": ("x.mzML", b"p", "application/octet-stream")},
            data={"chunk": "1", "totalChunks": "3", "filename": "x.mzML", "uploadId": bad},
        )
        assert r.status_code == 400, r.text

    def test_server_issued_id_resumes_and_merges(self, api_client: TestClient, upload_sandbox) -> None:
        root, _ = upload_sandbox
        parts = [b"aa", b"bb", b"cc"]
        uid = None
        for i, part in enumerate(parts):
            data = {"chunk": str(i), "totalChunks": "3", "filename": "big.fasta"}
            if uid:
                data["uploadId"] = uid
            r = api_client.post("/uploads", files={"file": ("p", part, "application/octet-stream")}, data=data)
            assert r.status_code == 200, r.text
            uid = r.json()["uploadId"]
        assert uid and len(uid) >= 12
        assert Path(r.json()["path"]).read_bytes() == b"aabbcc"
        assert Path(r.json()["path"]).is_relative_to(root)
        assert not (root / ".chunks" / uid).exists()


# ── SEC-2: template id on the preset-backed save route ──────────────────────


class TestTemplateSaveId:
    @pytest.mark.parametrize("bad", ["MyTpl", "a b", "-lead", "x" * 65, "..x"])
    def test_id_must_be_a_preset_id(self, api_client: TestClient, tmp_path: Path, bad: str) -> None:
        r = api_client.post(f"/api/templates/{bad}", json={"thread_id": "t-x", "scope": "global"})
        assert r.status_code == 400, r.text
        assert not list(tmp_path.rglob("*.yaml"))

    def test_escaping_template_id_is_refused(self, api_client: TestClient, tmp_path: Path) -> None:
        r = api_client.post("/api/templates/..%2F..%2Fpwn", json={"thread_id": "t-x", "scope": "global"})
        assert r.status_code in (400, 404), r.text
        assert not list(tmp_path.rglob("*pwn*"))

    def test_dag_save_no_longer_exists(self, api_client: TestClient) -> None:
        assert api_client.post("/dag/save", json={"id": "my-tpl_1", "steps": []}).status_code in (404, 405)


# ── SEC-4: /log-content tool / output_dir ───────────────────────────────────


class TestLogContent:
    def test_tool_traversal_does_not_read_outside_run_dir(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        run = tmp_path / "run"
        run.mkdir()
        (tmp_path / "secret_stdout.log").write_text("TOP SECRET")
        r = api_client.get("/log-content", params={"output_dir": str(run), "tool": "../secret"})
        assert "TOP SECRET" not in r.text

    @pytest.mark.parametrize("bad", ["../../x", "../secret", "a/b", "/etc/x", ".."])
    def test_tool_traversal_is_400(self, api_client: TestClient, tmp_path: Path, bad: str) -> None:
        run = tmp_path / "run"
        run.mkdir()
        r = api_client.get("/log-content", params={"output_dir": str(run), "tool": bad})
        assert r.status_code == 400, r.text
        assert "tool" in r.json()["error"]

    def test_tool_with_dash_still_works(self, api_client: TestClient, tmp_path: Path) -> None:
        run = tmp_path / "run"
        run.mkdir()
        (run / "msfragger-closed_stdout.log").write_text("ok\n")
        r = api_client.get("/log-content", params={"output_dir": str(run), "tool": "msfragger-closed"})
        assert r.status_code == 200 and r.json()["lines"] == ["ok"]

    def test_output_dir_outside_roots_is_refused(
        self, api_client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        ws = tmp_path / "ws"
        ws.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "x_stdout.log").write_text("TOP SECRET")
        monkeypatch.setenv("STUDIO_WORKSPACE", str(ws))
        r = api_client.get("/log-content", params={"output_dir": str(outside)})
        assert "TOP SECRET" not in r.text
        assert r.status_code == 403

    def test_log_symlink_pointing_out_is_not_followed(
        self, api_client: TestClient, tmp_path: Path,
    ) -> None:
        run = tmp_path / "run"
        run.mkdir()
        target = tmp_path.parent / f"{tmp_path.name}-secret.txt"
        target.write_text("TOP SECRET")
        try:
            (run / "x_stdout.log").symlink_to(target)
            r = api_client.get("/log-content", params={"output_dir": str(run)})
            assert "TOP SECRET" not in r.text
        finally:
            target.unlink(missing_ok=True)

    def test_normal_log_still_read(self, api_client: TestClient, tmp_path: Path) -> None:
        run = tmp_path / "run" / "attempt-01"
        run.mkdir(parents=True)
        (run / "msconvert_stdout.log").write_text("hello\n")
        r = api_client.get("/log-content", params={"output_dir": str(tmp_path / "run"), "tool": "msconvert"})
        assert r.status_code == 200 and r.json()["lines"] == ["hello"]


# ── SEC-5: /node-output symlink ─────────────────────────────────────────────


def _seed(store, out_dir: Path, out_file: Path) -> str:
    async def _go():
        await seed_thread(store, "t-1")
        await store.ensure_lineage_root("r-1", str(out_dir), thread_id="t-1")
        await store.insert_node(NodeFact(
            node_id="n-1", root_id="r-1", parent_node_id=None, job_group_id=None,
            tool="msconvert", params={}, status="COMPLETED", submitted_at=_utcnow(),
            output_dir=str(out_dir), output_files=[str(out_file)],
        ))
    portal_run(_go)
    return "n-1"


class TestNodeOutputSymlink:
    def test_symlink_to_outside_file_is_refused(self, api_client: TestClient, tmp_path: Path) -> None:
        from topdown_agent.api import deps
        out_dir = tmp_path / "ws" / "jobs" / "n1"
        out_dir.mkdir(parents=True)
        # outside STUDIO_WORKSPACE (= tmp_path), like /etc/hostname would be
        secret = tmp_path.parent / f"{tmp_path.name}-elsewhere.txt"
        secret.write_text("TOP SECRET")
        link = out_dir / "result.txt"
        link.symlink_to(secret)
        try:
            nid = _seed(deps.get_job_store(), out_dir, link)
            r = api_client.get("/node-output", params={"node_id": nid, "path": str(link)})
            assert "TOP SECRET" not in r.text
            assert r.status_code == 403
        finally:
            secret.unlink(missing_ok=True)

    def test_real_file_in_output_dir_still_readable(self, api_client: TestClient, tmp_path: Path) -> None:
        from topdown_agent.api import deps
        out_dir = tmp_path / "ws" / "jobs" / "n1"
        out_dir.mkdir(parents=True)
        f = out_dir / "result.txt"
        f.write_text("fine\n")
        nid = _seed(deps.get_job_store(), out_dir, f)
        r = api_client.get("/node-output", params={"node_id": nid, "path": str(f)})
        assert r.status_code == 200 and r.json()["preview"] == "fine"
