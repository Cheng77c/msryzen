"""P0-1b: every identifier that becomes a path component is sanitised the same way, on
every platform, and a refusal is a 400 with a code, never a 500.

Windows-shaped payloads are tried on Linux on purpose: the rule is not allowed to depend on
the host's path syntax (``\\`` is a separator on Windows, a letter on Linux).
"""
from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from tests.helpers.state import seed_thread
from topdown_agent.path_bounds import PathBoundsError, check_ident, check_path_text

BAD_IDS = [
    "valid\n", "CON", "con", "PRN", "AUX", "NUL", "COM1", "com9", "LPT1", "lpt9",
    "a\x00b", "x" * 5000, "x" * 65, "a/b", "a\\b", "..", ".", "..\\..\\x", "../x",
    "C:\\x", "C:x", "\\\\host\\share\\x", "//host/share/x", "a b", "a.", "", "%2e%2e",
]
# the quoting keeps the id one URL segment; "" and "/" forms cannot be put in a path at all
URL_IDS = [quote(b, safe="") for b in BAD_IDS if b and "/" not in b and b not in (".", "..")]


class TestLibrary:
    @pytest.mark.parametrize("bad", BAD_IDS)
    def test_check_ident_refuses(self, bad) -> None:
        with pytest.raises(PathBoundsError):
            check_ident(bad, "id")

    @pytest.mark.parametrize("bad", ["a\x00b", "x" * 5000])
    def test_check_path_text_refuses_nul_and_long(self, bad) -> None:
        with pytest.raises(PathBoundsError):
            check_path_text(bad, "path")

    def test_refusal_does_not_echo_the_whole_payload(self) -> None:
        with pytest.raises(PathBoundsError) as ei:
            check_ident("x" * 5000, "id")
        assert len(str(ei.value)) < 300

    def test_check_path_text_keeps_both_separators_and_drive_letters(self) -> None:
        for ok in ("a/b.txt", "..\\x", "C:\\x", "\\\\host\\share\\x"):
            assert check_path_text(ok, "path") == ok


@pytest.fixture(autouse=True)
def _drop_cached_sweep_manager():
    """The sweep manager is cached process-wide; one built here must not outlive this test's db."""
    from topdown_agent.api.deps import clear_sweep_manager
    clear_sweep_manager()
    yield
    clear_sweep_manager()


@pytest.fixture
def ws_thread(api_client: TestClient, tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("hi\n")
    assert api_client.put("/threads/t-1b/workspace", json={"path": str(ws)}).status_code == 200
    return ws


class TestGoal:
    @pytest.mark.parametrize("bad", URL_IDS)
    @pytest.mark.parametrize("method", ["get", "put", "patch", "delete"])
    def test_bad_thread_id_is_400(self, api_client: TestClient, method, bad) -> None:
        kw = {"json": {"objective": "x", "status": "paused"}} if method in ("put", "patch") else {}
        r = getattr(api_client, method)(f"/threads/{bad}/goal", **kw)
        assert r.status_code == 400, (method, bad[:20], r.status_code, r.text[:200])

    def test_good_id_still_works(self, api_client: TestClient) -> None:
        assert api_client.get("/threads/t-1b/goal").status_code == 200


class TestAutosearch:
    ROUTES = [
        ("get", "/autosearch/{}"), ("get", "/autosearch/{}/cycles"), ("get", "/autosearch/{}/log"),
        ("get", "/autosearch/{}/scratch"), ("get", "/autosearch/{}/config"),
        ("get", "/autosearch/{}/results"), ("get", "/autosearch/{}/trials"),
        ("get", "/autosearch/{}/steering"),
        ("post", "/autosearch/{}/pause"), ("delete", "/autosearch/{}"),
    ]

    @pytest.mark.parametrize("bad", URL_IDS)
    @pytest.mark.parametrize("method,tmpl", ROUTES)
    def test_bad_run_id_is_400(self, api_client: TestClient, method, tmpl, bad) -> None:
        r = getattr(api_client, method)(tmpl.format(bad))
        assert r.status_code == 400, (tmpl, bad[:20], r.status_code, r.text[:200])

    def test_unknown_but_well_formed_run_is_still_404(self, api_client: TestClient) -> None:
        assert api_client.get("/autosearch/autosearch-0123456789").status_code == 404

    def test_refusal_carries_a_code_and_a_short_detail(self, api_client: TestClient) -> None:
        r = api_client.get("/autosearch/" + "x" * 5000)
        assert r.status_code == 400
        d = r.json()["detail"]
        assert d["code"] == "BAD_IDENTIFIER" and len(r.text) < 400, r.text[:200]

    def test_trailing_newline_is_refused(self, api_client: TestClient) -> None:
        assert api_client.get("/autosearch/valid%0A").status_code == 400
        assert api_client.get("/threads/valid%0A/goal").status_code == 400

    def test_a_legacy_run_id_does_not_break_the_listing(self, api_client: TestClient) -> None:
        """A run stored under an id the sanitiser now refuses must not turn the list into a 500;
        opening it answers with a clear 400."""
        from topdown_agent.api.deps import get_job_store
        from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

        async def seed():
            js = get_job_store()
            await js.initialize()
            await seed_thread(js, "t1")
            await ExperimentalistStore(js).insert_run("legacy.run.v1", "{}", state="COMPLETED", thread_id="t1")
            await ExperimentalistStore(js).insert_run("legacy.running.v1", "{}", state="RUNNING", thread_id="t1")
        assert api_client.portal is not None
        api_client.portal.call(seed)
        listing = api_client.get("/autosearch")
        assert listing.status_code == 200
        assert {"legacy.run.v1", "legacy.running.v1"} <= {x["run_id"] for x in listing.json()["runs"]}
        r = api_client.get("/autosearch/legacy.run.v1")
        assert r.status_code == 400 and "legacy.run.v1" in r.text


class TestWorkspaceFile:
    @pytest.mark.parametrize("bad", ["a\x00b", "x" * 5000, "C:\\x", "\\\\host\\share\\x", "..\\..\\x"])
    def test_bad_path_is_refused_not_a_crash(self, api_client: TestClient, ws_thread, bad) -> None:
        r = api_client.get("/workspace-file", params={"thread_id": "t-1b", "path": bad})
        assert r.status_code in (400, 403, 404), (bad[:20], r.status_code, r.text[:200])

    @pytest.mark.parametrize("bad", ["a\x00b", "x" * 5000])
    def test_nul_and_long_path_is_400(self, api_client: TestClient, ws_thread, bad) -> None:
        r = api_client.get("/workspace-file", params={"thread_id": "t-1b", "path": bad})
        assert r.status_code == 400, (bad[:20], r.status_code, r.text[:200])

    @pytest.mark.parametrize("bad", ["..\\..\\x", "a\x00b", "C:\\x", "x" * 65])
    def test_bad_thread_id_is_400(self, api_client: TestClient, ws_thread, bad) -> None:
        r = api_client.get("/workspace-file", params={"thread_id": bad, "path": str(ws_thread / "hello.txt")})
        assert r.status_code == 400, (bad[:20], r.status_code, r.text[:200])

    def test_name_too_long_for_the_file_system_is_400(self, api_client: TestClient, ws_thread) -> None:
        r = api_client.get("/workspace-file", params={"thread_id": "t-1b", "path": str(ws_thread / ("a" * 256))})
        assert r.status_code == 400, (r.status_code, r.text[:200])
        assert r.json().get("code") == "BAD_IDENTIFIER" and len(r.text) < 400, r.text[:300]

    def test_good_read_still_works(self, api_client: TestClient, ws_thread) -> None:
        r = api_client.get("/workspace-file", params={"thread_id": "t-1b", "path": str(ws_thread / "hello.txt")})
        assert r.status_code == 200, r.text


class TestUploadsFilename:
    def test_overlong_filename_is_400(self, api_client: TestClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
        r = api_client.post("/uploads", files={"file": ("x.mzML", b"p", "application/octet-stream")},
                            data={"filename": "a" * 5000 + ".mzML"})
        assert r.status_code == 400, (r.status_code, r.text[:200])

    @pytest.mark.parametrize("name", ["CON.mzML", "nul.mzML", "Com1.mzML", "LPT9.txt.mzML"])
    def test_device_names_are_refused(self, api_client: TestClient, tmp_path, monkeypatch, name) -> None:
        monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
        r = api_client.post("/uploads", files={"file": ("x.mzML", b"p", "application/octet-stream")},
                            data={"filename": name})
        assert r.status_code == 400, (name, r.status_code, r.text[:200])

    def test_good_filename_still_works(self, api_client: TestClient, tmp_path, monkeypatch) -> None:
        monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "up"))
        r = api_client.post("/uploads", files={"file": ("x.mzML", b"p", "application/octet-stream")},
                            data={"filename": "ok.mzML"})
        assert r.status_code == 200, r.text


class TestDagSubmitWithoutWorkspace:
    def test_thread_without_workspace_is_a_4xx_with_a_code(self, api_client: TestClient, tmp_path) -> None:
        raw = tmp_path / "a.mzML"
        raw.write_bytes(b"<mzML></mzML>")
        r = api_client.post("/dag/submit", json={
            "thread_id": "t-no-ws", "steps": [{"step_id": "a", "tool": "msconvert", "params": {}}],
            "edges": [], "raw_paths": [str(raw)]})
        assert r.status_code in (400, 409), (r.status_code, r.text[:300])
        assert r.json().get("error_code") == "WORKSPACE_NOT_SELECTED", r.text[:300]
