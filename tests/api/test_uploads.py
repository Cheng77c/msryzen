"""Black-box tests for /uploads — single-shot + chunked protocols."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def test_single_shot_upload_lands_file(api_client: TestClient, tmp_path: Path) -> None:
    payload = b"dummy mzML content"
    r = api_client.post(
        "/uploads",
        files={"file": ("sample.mzML", payload, "application/octet-stream")},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["filename"] == "sample.mzML"
    assert body["size_bytes"] == len(payload)
    # File actually exists on disk at returned path
    dest = Path(body["path"])
    assert dest.exists()
    assert dest.read_bytes() == payload
    # Path is under STUDIO_WORKSPACE/uploads
    assert str(dest).startswith(str(tmp_path))


def test_rejects_disallowed_extension(api_client: TestClient) -> None:
    r = api_client.post(
        "/uploads",
        files={"file": ("malware.exe", b"x", "application/octet-stream")},
    )
    assert r.status_code == 400
    assert "Unsupported" in r.json()["error"]


def test_filename_override_via_form_field(api_client: TestClient) -> None:
    r = api_client.post(
        "/uploads",
        files={"file": ("upstream.bin", b"abc", "application/octet-stream")},
        data={"filename": "actual.mzML"},
    )
    assert r.status_code == 200
    assert r.json()["filename"] == "actual.mzML"


def test_filename_sanitization_strips_unsafe_chars(
    api_client: TestClient,
) -> None:
    r = api_client.post(
        "/uploads",
        files={
            "file": (
                "../../etc/passwd name with spaces.mzML",
                b"x",
                "application/octet-stream",
            )
        },
    )
    assert r.status_code == 200
    # No traversal; the rest of the name is the user's (spaces kept, P3-C1)
    safe = r.json()["filename"]
    assert "/" not in safe
    assert ".." not in safe
    assert safe == "passwd name with spaces.mzML"


def test_chunked_upload_assembles_full_file(
    api_client: TestClient, tmp_path: Path
) -> None:
    # Three chunks totaling 30 bytes
    chunks = [b"aaaaaaaaaa", b"bbbbbbbbbb", b"cccccccccc"]
    total = len(chunks)
    upload_id: str | None = None

    for i, chunk in enumerate(chunks):
        data = {"chunk": str(i), "totalChunks": str(total)}
        if upload_id:
            data["uploadId"] = upload_id
        r = api_client.post(
            "/uploads",
            files={"file": (f"part{i}.bin", chunk, "application/octet-stream")},
            data={**data, "filename": "big.fasta"},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        upload_id = body["uploadId"]
        if i < total - 1:
            assert body["received"] is True
            assert "path" not in body
        else:
            assert body["path"]
            assert body["size_bytes"] == 30
            merged = Path(body["path"]).read_bytes()
            assert merged == b"".join(chunks)


def test_chunked_upload_rejects_missing_uploadId_on_non_first_chunk(
    api_client: TestClient,
) -> None:
    r = api_client.post(
        "/uploads",
        files={"file": ("tail.bin", b"x", "application/octet-stream")},
        data={"chunk": "1", "totalChunks": "2", "filename": "late.mzML"},
    )
    assert r.status_code == 400
    assert "uploadId" in r.json()["error"]


def test_chunked_cleanup_removes_temp_dir(
    api_client: TestClient, tmp_path: Path
) -> None:
    chunks = [b"1" * 5, b"2" * 5]
    upload_id = None
    for i, c in enumerate(chunks):
        data = {"chunk": str(i), "totalChunks": str(len(chunks))}
        if upload_id:
            data["uploadId"] = upload_id
        r = api_client.post(
            "/uploads",
            files={"file": (f"p{i}", c, "application/octet-stream")},
            data={**data, "filename": "check.fa"},
        )
        upload_id = r.json()["uploadId"]
    # .chunks/{uploadId} should be gone; final file present
    chunks_dir = tmp_path / "uploads" / ".chunks" / upload_id
    assert not chunks_dir.exists()
