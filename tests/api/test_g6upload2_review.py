"""Isolated reproductions of the upload review's existing acceptance checks."""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.api.conftest import api_client
from tests.api.test_demo_examples import DEMO, examples


@pytest.fixture
def demo(examples, monkeypatch):
    from topdown_agent.api import uploads
    monkeypatch.setattr(uploads.shutil, "disk_usage", lambda _: SimpleNamespace(
        free=100 * 1024**3, total=200 * 1024**3, used=100 * 1024**3))
    return examples


def post(client, thread, payload=b"data", filename="sample.fasta", **fields):
    return client.post(
        "/uploads", params={"thread_id": thread},
        files={"file": (filename, payload, "application/octet-stream")}, data=fields,
    )


def test_partial_hard_link_does_not_change_completed_example(demo):
    client, config, _, _ = demo
    example_file = config.parent / "example-workspace" / "existing.fasta"
    example_file.write_bytes(b"orig")
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "hardlink"
    partial.mkdir(parents=True)
    os.link(example_file, partial / "file.part")
    (partial / "metadata.json").write_text(json.dumps({
        "name": "sample.fasta", "total": 2, "declared": 8, "received": 4, "next": 1,
    }), encoding="utf-8")
    response = post(client, DEMO, b"more", chunk="1", totalChunks="2", uploadId="hardlink", totalSize="8")
    assert example_file.read_bytes() == b"orig", f"status={response.status_code}, example={example_file.read_bytes()!r}"


def test_preexisting_partial_and_matching_metadata_are_not_owned(demo):
    client, config, _, _ = demo
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "preexisting"
    partial.mkdir(parents=True)
    part = partial / "file.part"
    part.write_bytes(b"orig")
    identity = part.stat()
    (partial / "metadata.json").write_text(json.dumps({
        "name": "sample.fasta", "total": 2, "declared": 8, "received": 4, "next": 1,
        "device": identity.st_dev, "inode": identity.st_ino,
    }), encoding="utf-8")
    response = post(client, DEMO, b"more", chunk="1", totalChunks="2", uploadId="preexisting", totalSize="8")
    assert response.status_code == 400, response.text
    assert not partial.exists()
    assert not (config.parent / "live-workspace" / "uploads" / "preexisting" / "sample.fasta").exists()
    assert post(client, DEMO, b"one", chunk="0", totalChunks="2", uploadId="cross-worker", totalSize="6").status_code == 200
    script = """
import io, json, sys
from pathlib import Path
from types import SimpleNamespace
from topdown_agent.api import uploads
uploads.shutil.disk_usage = lambda _: SimpleNamespace(free=100 * 1024**3)
status, body = uploads._demo_store(Path(sys.argv[1]), 'sample.fasta', io.BytesIO(b'two'), 1, 2, 'cross-worker', 6)
print(json.dumps({'status': status, 'body': body}))
"""
    root = config.parent / "live-workspace" / "uploads"
    result = subprocess.run([sys.executable, "-c", script, str(root)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    completed = json.loads(result.stdout)
    assert completed["status"] == 200, completed
    assert Path(completed["body"]["path"]).read_bytes() == b"onetwo"


def test_ownership_registry_cannot_be_inside_the_workspace(demo, monkeypatch):
    from topdown_agent.workspace import upload_partials
    client, config, _, _ = demo
    workspace = config.parent / "live-workspace"
    monkeypatch.setattr(upload_partials.tempfile, "gettempdir", lambda: str(workspace))
    response = post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId="inside", totalSize="2")
    assert response.status_code >= 400, response.text
    assert not (workspace / "uploads" / ".chunks" / "inside").exists()


def test_invalid_later_chunk_releases_its_concurrent_slot(demo):
    client, config, _, _ = demo
    for i in range(3):
        response = post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId=f"slot{i}", totalSize="2")
        assert response.status_code == 200, response.text
    invalid = post(client, DEMO, b"2", filename="bad.unknownextension", chunk="1", totalChunks="2", uploadId="slot0", totalSize="2")
    assert invalid.status_code == 400
    next_upload = post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId="next", totalSize="2")
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "slot0"
    assert next_upload.status_code == 200, f"status={next_upload.status_code}, partial_exists={partial.exists()}"


def test_expiry_does_not_remove_a_chunk_currently_being_received(demo):
    client, config, _, _ = demo
    first = post(client, DEMO, b"one", chunk="0", totalChunks="2", uploadId="slow", totalSize="6")
    assert first.status_code == 200, first.text
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "slow"
    old = time.time() - 3599
    os.utime(partial, (old, old))

    async def exercise():
        started = asyncio.Event()
        resume = asyncio.Event()
        boundary = "rvupload1-test-boundary"
        fields = {"chunk": "1", "totalChunks": "2", "uploadId": "slow", "totalSize": "6"}
        prefix = b"".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
            for key, value in fields.items()
        ) + f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.fasta"\r\nContent-Type: application/octet-stream\r\n\r\nt'.encode()

        async def body():
            yield prefix
            started.set()
            await resume.wait()
            yield f"wo\r\n--{boundary}--\r\n".encode()

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://testserver") as visitor:
            pending = asyncio.create_task(visitor.post(
                "/uploads", params={"thread_id": DEMO}, content=body(),
                headers={"content-type": f"multipart/form-data; boundary={boundary}"},
            ))
            await asyncio.wait_for(started.wait(), 10)
            # Advance the partial's age past the expiry boundary while the
            # next request is already being received.
            expired = time.time() - 3601
            os.utime(partial, (expired, expired))
            other = await visitor.post(
                "/uploads", params={"thread_id": DEMO},
                files={"file": ("other.fasta", b"1", "application/octet-stream")},
                data={"chunk": "0", "totalChunks": "2", "uploadId": "other", "totalSize": "2"},
            )
            resume.set()
            return other, await asyncio.wait_for(pending, 10)

    other, last = client.portal.call(exercise)
    assert other.status_code == 200, other.text
    assert last.status_code == 200, f"status={last.status_code}, response={last.text}, partial_exists={partial.exists()}"


def test_replaced_partial_is_not_appended_or_completed(demo):
    client, config, _, _ = demo
    first = post(client, DEMO, b"one", chunk="0", totalChunks="2", uploadId="replace", totalSize="6")
    assert first.status_code == 200
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "replace"
    replacement = partial / "replacement"
    replacement.write_bytes(b"new")
    os.replace(replacement, partial / "file.part")
    last = post(client, DEMO, b"two", chunk="1", totalChunks="2", uploadId="replace", totalSize="6")
    assert last.status_code == 400, last.text
    assert not partial.exists()


def test_partial_replaced_during_final_chunk_is_not_merged(demo, monkeypatch):
    from topdown_agent.api import uploads
    client, config, _, _ = demo
    assert post(client, DEMO, b"one", chunk="0", totalChunks="2", uploadId="merge-change", totalSize="6").status_code == 200
    partial = config.parent / "live-workspace" / "uploads" / ".chunks" / "merge-change"
    replacement = partial / "replacement"
    replacement.write_bytes(b"xxxxxx")
    copy = uploads.shutil.copyfileobj

    def replace_after_copy(*args, **kwargs):
        copy(*args, **kwargs)
        os.replace(replacement, partial / "file.part")

    monkeypatch.setattr(uploads.shutil, "copyfileobj", replace_after_copy)
    response = post(client, DEMO, b"two", chunk="1", totalChunks="2", uploadId="merge-change", totalSize="6")
    assert response.status_code == 400, response.text
    assert not partial.exists()
    assert not (config.parent / "live-workspace" / "uploads" / "merge-change" / "sample.fasta").exists()


def test_invalid_chunk_field_releases_existing_upload(demo):
    client, config, _, _ = demo
    assert post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId="bad-field", totalSize="2").status_code == 200
    response = post(client, DEMO, b"2", chunk="invalid", totalChunks="2", uploadId="bad-field", totalSize="2")
    assert response.status_code in (400, 422)
    assert not (config.parent / "live-workspace" / "uploads" / ".chunks" / "bad-field").exists()


def test_mismatched_query_and_form_ids_release_the_form_upload(demo):
    client, config, _, _ = demo
    assert post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId="form-id", totalSize="2").status_code == 200
    response = client.post("/uploads", params={"thread_id": DEMO, "uploadId": "different-id"},
                           files={"file": ("sample.fasta", b"2", "application/octet-stream")},
                           data={"chunk": "1", "totalChunks": "2", "uploadId": "form-id", "totalSize": "2"})
    assert response.status_code == 400
    assert not (config.parent / "live-workspace" / "uploads" / ".chunks" / "form-id").exists()


def test_demo_content_length_is_rejected_before_receiving(demo):
    client, _, _, _ = demo

    async def exercise():
        received = False
        async def body():
            nonlocal received
            received = True
            yield b"not a multipart body"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://testserver") as visitor:
            response = await visitor.post(
                "/uploads", params={"thread_id": DEMO}, content=body(),
                headers={"content-type": "multipart/form-data; boundary=x", "content-length": str(7 * 1024 * 1024)},
            )
        return response, received

    response, received = client.portal.call(exercise)
    assert response.status_code == 413, response.text
    assert not received


def test_demo_streamed_request_is_limited_while_receiving(demo):
    client, _, _, _ = demo

    async def exercise():
        async def body():
            yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="sample.fasta"\r\n\r\n'
            for _ in range(7):
                yield b"x" * (1024 * 1024)
            yield b"\r\n--x--\r\n"

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://testserver") as visitor:
            return await visitor.post("/uploads", params={"thread_id": DEMO}, content=body(),
                                      headers={"content-type": "multipart/form-data; boundary=x"})

    response = client.portal.call(exercise)
    assert response.status_code == 413, response.text


def test_rejected_content_length_cleans_upload_named_in_query(demo):
    client, config, _, _ = demo
    assert post(client, DEMO, b"1", chunk="0", totalChunks="2", uploadId="oversize", totalSize="2").status_code == 200

    async def exercise():
        async def body():
            yield b"invalid"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://testserver") as visitor:
            return await visitor.post("/uploads", params={"thread_id": DEMO, "uploadId": "oversize"},
                                      content=body(), headers={"content-type": "multipart/form-data; boundary=x",
                                                               "content-length": str(7 * 1024 * 1024)})

    response = client.portal.call(exercise)
    assert response.status_code == 413
    assert not (config.parent / "live-workspace" / "uploads" / ".chunks" / "oversize").exists()
