"""A visitor can start with a private workspace in a demo deployment."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.api.conftest import api_client
from topdown_agent.api.thread_gate import ThreadWriteGate


A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
C = "cccccccc-cccc-4ccc-8ccc-cccccccccccc"
D = "dddddddd-dddd-4ddd-8ddd-dddddddddddd"
E = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"


@pytest.mark.parametrize("configuration", ["empty", "preset_only", "registered"])
def test_visitor_workspace_path(api_client, tmp_path, monkeypatch, configuration):
    from topdown_agent.api.deps import get_thread_store

    client = api_client
    configured = configuration == "registered"
    has_shared = configuration != "empty"
    # Keep the project and shared data outside the deployment and configuration
    # roots, as in deployments which mount data separately.
    project = tmp_path.parent / (tmp_path.name + "-project")
    shared = tmp_path.parent / (tmp_path.name + "-shared")
    candidate = tmp_path.parent / (tmp_path.name + "-candidate")
    for path in (project, shared, candidate):
        path.mkdir()
        (path / "sample.txt").write_text("sample", encoding="utf-8")
    config = tmp_path / "demo-config.json"
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    ordinary_post = client.post("/threads/66666666-6666-4666-8666-666666666666/workspace")
    assert ordinary_post.status_code == 405 and ordinary_post.json() == {"detail": "Method Not Allowed"}
    presets = [{"id": "sample", "title": {"zh": "示例", "en": "Example"},
                "description": {"zh": "说明", "en": "Description"}, "duration_minutes": 1,
                "workspace": str(shared), "prompt_file": str(tmp_path / "prompt.txt")}] if has_shared else []
    config.write_text(json.dumps({"workspace_root": str(tmp_path), "presets": presets}), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    monkeypatch.delenv("TOPDOWN_BROWSE_DEFAULT", raising=False)
    if configured:
        monkeypatch.setenv("TOPDOWN_BROWSE_DEFAULT", str(shared))
        client.portal.call(get_thread_store().initialize)
        client.portal.call(get_thread_store().add_project, str(project))

    def listing(path, thread_id=A):
        return client.post("/list-dir", json={"path": str(path), "thread_id": thread_id})

    def upload(thread_id=A):
        return client.post("/uploads", params={"thread_id": thread_id},
                           files={"file": ("sample.mzML", b"sample", "application/octet-stream")})

    # LangGraph's registration alone does not create a row in our workspace DB.
    before = client.get(f"/threads/{A}")
    no_row_shared = listing(shared)
    upload_before = upload()
    assert client.patch(f"/threads/{A}", json={"panel_type": "top-down"}).status_code == 409  # no workspace yet
    parent = listing(tmp_path)
    shared_before = listing(shared)
    projects_before = client.get("/projects")
    selected = client.put(f"/threads/{C}/workspace", json={"path": str(project)})
    claimed_again = client.put(f"/threads/{D}/workspace", json={"path": str(project)})
    unregistered = client.put(f"/threads/{E}/workspace", json={"path": str(candidate)})
    shared_claim = client.put("/threads/99999999-9999-4999-8999-999999999999/workspace", json={"path": str(shared)})
    add = client.post("/projects", json={"path": str(candidate)})
    print("ENTRY_MATRIX " + json.dumps({
        "configuration": configuration,
        "ordinary_post": ordinary_post.status_code,
        "initial_workspace": before.json().get("workspace"),
        "shared_without_local_row": no_row_shared.status_code,
        "upload_before_workspace": upload_before.status_code,
        "default_parent": parent.status_code,
        "shared_with_local_row": shared_before.status_code,
        "project_count": len(projects_before.json()),
        "select_project": selected.status_code,
        "select_same_project_again": claimed_again.status_code,
        "select_unregistered_nonempty": unregistered.status_code,
        "select_shared_as_workspace": shared_claim.status_code,
        "add_project": add.status_code,
        "add_project_code": add.json().get("code"),
    }, sort_keys=True))

    if os.environ.get("DEMOBROWSE_NEGATIVE_CONTROL"):
        async def refuse_claim(*args, **kwargs):
            return None
        monkeypatch.setattr(get_thread_store(), "claim_demo_workspace", refuse_claim)

    # Model a host with sufficient free space without lowering DEMO_DISK_RESERVE.
    from topdown_agent.api import uploads
    disk_usage = uploads.shutil.disk_usage
    monkeypatch.setattr(uploads.shutil, "disk_usage", lambda path: disk_usage(path)._replace(free=20 * 1024**3))

    created = client.post(f"/threads/{A}/workspace")
    assert created.status_code == 200, created.text
    own = Path(created.json()["workspace"])
    assert own == tmp_path / ".studio-demo-workspaces" / A
    assert own.is_dir()
    assert client.get(f"/threads/{A}").json()["workspace"] == str(own)
    assert client.portal.call(get_thread_store().is_demo, A)
    assert client.post(f"/threads/{A}/workspace").json()["workspace"] == str(own)

    other = client.post(f"/threads/{B}/workspace")
    assert other.status_code == 200, other.text
    other_path = Path(other.json()["workspace"])
    (other_path / "private.txt").write_text("private", encoding="utf-8")
    assert listing(own).status_code == 200
    assert listing(own.parent).status_code == 403
    assert listing(other_path).status_code == 403
    assert listing(shared).status_code == (200 if has_shared else 403)
    uploaded = upload()
    assert uploaded.status_code == 200, uploaded.text
    assert Path(uploaded.json()["path"]).is_relative_to(own)

    # Exercise the real write gate and an in-process stand-in for LangGraph;
    # the test does not call a model or claim a completed agent run.
    app = FastAPI()

    @app.post("/threads/{thread_id}/runs/stream")
    async def send(thread_id: str, request: Request):
        return {"thread_id": thread_id, "input": (await request.json())["input"]}

    from topdown_agent.api.demo_presets import DemoRunGate

    class Scheduler:
        claimed_root = None
        claimed_limit = None
        entered = []
        left = []

        async def enter(self, config, thread_id):
            self.entered.append(thread_id)

        async def leave(self, thread_id):
            self.left.append(thread_id)

    scheduler = Scheduler()
    app.add_middleware(ThreadWriteGate)
    app.add_middleware(DemoRunGate, scheduler=lambda: scheduler)
    with TestClient(app) as stream:
        message = {"messages": [{"type": "human", "content": "Summarize my data"}]}
        sent = stream.post(f"/threads/{A}/runs/stream", json={"input": message})
        assert sent.status_code == 200 and sent.json()["input"] == message
        assert scheduler.entered == [A] and scheduler.left == [A]

    # Concurrent allocation is idempotent and never adopts an existing path.
    concurrent_id = "ffffffff-ffff-4fff-8fff-ffffffffffff"
    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(lambda _: client.post(f"/threads/{concurrent_id}/workspace"), range(2)))
    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json()["workspace"] == responses[1].json()["workspace"]
    occupied_id = "12345678-1234-4234-8234-123456789abc"
    occupied = own.parent / occupied_id
    occupied.mkdir()
    (occupied / "keep.txt").write_text("keep", encoding="utf-8")
    assert client.post(f"/threads/{occupied_id}/workspace").status_code != 200
    assert (occupied / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert client.post("/threads/not-a-uuid/workspace").status_code == 400
    assert client.post("/projects", json={"path": str(candidate)}).status_code == 403
    if configured:
        assert client.post(f"/threads/{C}/workspace").status_code == 409
        assert client.get(f"/threads/{C}").json()["workspace"] == str(project)

    # A substituted managed root is not used as a destination.
    alternate_root = tmp_path / "alternate"
    alternate_root.mkdir()
    destination = tmp_path.parent / (tmp_path.name + "-destination")
    destination.mkdir()
    (alternate_root / ".studio-demo-workspaces").symlink_to(destination, target_is_directory=True)
    config.write_text(json.dumps({"workspace_root": str(alternate_root), "presets": []}), encoding="utf-8")
    symlink_id = "01234567-0123-4123-8123-0123456789ab"
    assert client.post(f"/threads/{symlink_id}/workspace").status_code != 200
    assert not (destination / symlink_id).exists()

    monkeypatch.delenv("STUDIO_DEMO_PRESETS")
    assert client.post("/threads/01234567-0123-4123-8123-0123456789ac/workspace").status_code == 405
