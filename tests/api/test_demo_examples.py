from __future__ import annotations

import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from topdown_agent.api.thread_gate import ThreadWriteGate

EXAMPLE = "11111111-1111-1111-1111-111111111111"
ORDINARY = "22222222-2222-2222-2222-222222222222"
DEMO = "33333333-3333-3333-3333-333333333333"


@pytest.fixture
def examples(api_client, tmp_path, monkeypatch):
    from topdown_agent.runtime import deletion_gate, thread_title

    deletion_gate.clear()
    async def fake_title(*args, **kwargs):
        return None
    monkeypatch.setattr(thread_title, "write", fake_title)
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    example_workspace = tmp_path / "example-workspace"
    ordinary_workspace = tmp_path / "ordinary-workspace"
    live_workspace = tmp_path / "live-workspace"
    for workspace in (example_workspace, ordinary_workspace, live_workspace):
        workspace.mkdir()
    for thread_id, workspace in ((EXAMPLE, example_workspace), (ORDINARY, ordinary_workspace),
                                 (DEMO, live_workspace)):
        response = api_client.put(f"/threads/{thread_id}/workspace", json={"path": str(workspace)})
        assert response.status_code == 200, response.text
    from topdown_agent.api.deps import get_thread_store
    api_client.portal.call(get_thread_store().mark_demo, DEMO, str(live_workspace))
    manifests = []
    for thread_id, workspace in ((EXAMPLE, example_workspace), (ORDINARY, ordinary_workspace)):
        response = api_client.post("/sample-manifests", json={
            "project": str(workspace), "name": "sample", "rows": [{"file": "sample.mzML"}],
            "origin": "agent", "thread_id": thread_id,
        })
        assert response.status_code == 200, response.text
        manifests.append(response.json()["manifest_id"])
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("A synthetic request.", encoding="utf-8")
    config = tmp_path / "presets.json"
    data = {
        "workspace_root": str(tmp_path / "copies"),
        "presets": [
            {"id": "live", "title": {"zh": "实时", "en": "Live"},
             "description": {"zh": "实时说明", "en": "Live description"},
             "duration_minutes": 3, "prompt_file": str(prompt), "workspace": str(live_workspace),
             "note": {"zh": "长任务，可能只完成部分步骤", "en": "Long task; partial completion is possible"}},
            {"id": "finished", "kind": "example", "thread_id": EXAMPLE,
             "title": {"zh": "已完成", "en": "Completed"},
             "description": {"zh": "完整过程", "en": "Complete process"},
             "duration_minutes": 7, "model": {"zh": "模型甲", "en": "Model A"}},
            {"id": "minimal", "kind": "example", "thread_id": "example-minimal",
             "title": {"zh": "示例", "en": "Example"},
             "description": {"zh": "说明", "en": "Description"}},
        ],
    }
    config.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(config))
    yield api_client, config, data, manifests
    deletion_gate.clear()


def test_listing_publishes_example_fields_and_live_note_without_paths(examples):
    client, config, data, _ = examples
    response = client.get("/demo-presets")
    assert response.status_code == 200, response.text
    live, example, minimal = response.json()["presets"]
    assert live["note"] == data["presets"][0]["note"]
    assert example == data["presets"][1]
    assert minimal == data["presets"][2]
    for path in (config, config.parent, data["presets"][0]["workspace"]):
        assert str(path) not in response.text


@pytest.mark.parametrize("method,path,body", [
    ("POST", f"/threads/{EXAMPLE}/runs", {"assistant_id": "agent", "input": {}}),
    ("POST", f"/threads/{EXAMPLE}/runs/stream", {"command": {"resume": {"approved": True}}}),
    ("POST", f"/threads/{EXAMPLE}/runs/wait", {"input": {"messages": ["message"]}}),
    ("POST", f"/threads/{EXAMPLE}/state", {"values": {"messages": []}}),
    ("PATCH", f"/threads/{EXAMPLE}", {"panel_type": "bottom-up"}),
    ("POST", f"/threads/{EXAMPLE}/title", {"title": "changed"}),
    ("POST", f"/threads/{EXAMPLE}/delete", {"confirmed": True}),
    ("DELETE", f"/threads/{EXAMPLE}", None),
    ("POST", f"/threads/{EXAMPLE}/runs/run-1/cancel", {}),
    ("POST", "/threads", {"thread_id": EXAMPLE}),
    ("POST", f"/api/presets?thread_id={ORDINARY}", {"thread_id": EXAMPLE}),
    ("POST", "/demo-presets/finished/start", {}),
])
def test_example_writes_are_refused(examples, method, path, body):
    client, _, _, _ = examples
    response = client.request(method, path, json=body)
    assert response.status_code == 403, (method, path, response.status_code, response.text)
    assert response.json().get("message") or response.json().get("error") or response.json().get("detail")


@pytest.mark.parametrize("body", [{}, {"thread_id": ORDINARY}, {"thread_id": EXAMPLE}])
def test_example_manifest_cannot_be_confirmed_by_omitting_or_changing_thread(examples, body):
    client, _, _, manifests = examples
    path = f"/sample-manifests/{manifests[0]}/versions/1/confirm"
    response = client.post(path, json=body)
    assert response.status_code == 403, response.text
    assert client.get(f"/sample-manifests/{manifests[0]}/versions/1").json()["status"] == "proposed"


def test_reads_normal_sessions_and_no_examples_keep_working(examples):
    client, config, data, manifests = examples
    response = client.get(f"/threads/{EXAMPLE}")
    assert response.status_code == 200 and response.json()["thread_id"] == EXAMPLE
    assert client.get(f"/sample-manifests/{manifests[0]}/versions/1").status_code == 200
    for thread_id in (ORDINARY, DEMO):
        response = client.patch(f"/threads/{thread_id}", json={"panel_type": "bottom-up"})
        assert response.status_code == 200, response.text
    assert client.post(f"/sample-manifests/{manifests[1]}/versions/1/confirm", json={}).status_code == 200
    data["presets"] = data["presets"][:1]
    config.write_text(json.dumps(data), encoding="utf-8")
    assert client.patch(f"/threads/{EXAMPLE}", json={"panel_type": "bottom-up"}).status_code == 200


def test_post_history_and_checkpoint_reads_remain_available(examples):
    app = FastAPI()

    @app.post("/threads/{thread_id}/history")
    @app.post("/threads/{thread_id}/state/checkpoint")
    async def read(thread_id: str):
        return {"thread_id": thread_id}

    app.add_middleware(ThreadWriteGate)
    client = TestClient(app)
    for suffix in ("history", "state/checkpoint"):
        response = client.post(f"/threads/{EXAMPLE}/{suffix}", json={})
        assert response.status_code == 200 and response.json()["thread_id"] == EXAMPLE


def test_node_write_uses_server_side_thread_association(examples, monkeypatch):
    app = FastAPI()

    @app.patch("/nodes/{node_id}/tags")
    async def patch_node(node_id: str):
        return {"node_id": node_id}

    async def node_thread(path):
        return EXAMPLE

    monkeypatch.setattr(ThreadWriteGate, "_node_thread", staticmethod(node_thread))
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).patch("/nodes/node-1/tags", json={"thread_id": ORDINARY})
    assert response.status_code == 403, response.text


def test_run_decision_uses_server_side_thread_association(examples, monkeypatch):
    from topdown_agent.api import deps

    class Store:
        async def get_run(self, *, job_group_id):
            return {"thread_id": EXAMPLE}

    monkeypatch.setattr(deps, "get_job_store", lambda: Store())
    app = FastAPI()

    @app.post("/dag/runs/{job_group_id}/decision")
    async def decide(job_group_id: str):
        return {"job_group_id": job_group_id}

    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post("/dag/runs/group-1/decision", json={"thread_id": ORDINARY})
    assert response.status_code == 403, response.text


@pytest.mark.parametrize("operation", ["run", "delete"])
def test_batch_node_writes_use_server_side_thread_associations(examples, monkeypatch, operation):
    app = FastAPI()

    @app.post("/nodes/batch/{operation}")
    async def batch(operation: str):
        return {"operation": operation}

    async def node_thread(path):
        return EXAMPLE if "/example-node" in path else ORDINARY

    monkeypatch.setattr(ThreadWriteGate, "_node_thread", staticmethod(node_thread))
    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post(f"/nodes/batch/{operation}", json={
        "node_ids": ["ordinary-node", "example-node"], "thread_id": ORDINARY,
    })
    assert response.status_code == 403, response.text


@pytest.mark.parametrize("suffix", ["resume"])
def test_autosearch_write_uses_server_side_thread_association(examples, monkeypatch, suffix):
    from topdown_agent.api import deps

    class Store:
        async def get_run(self, run_id):
            return {"thread_id": EXAMPLE}

    class Manager:
        _store = Store()

    async def manager():
        return Manager()

    monkeypatch.setattr(deps, "get_sweep_manager", manager)
    app = FastAPI()

    @app.post("/autosearch/{run_id}/{suffix:path}")
    async def update(run_id: str, suffix: str):
        return {"run_id": run_id, "suffix": suffix}

    app.add_middleware(ThreadWriteGate)
    response = TestClient(app).post(f"/autosearch/run-1/{suffix}", json={"thread_id": ORDINARY})
    assert response.status_code == 403, response.text


def test_comparison_read_remains_available_but_default_write_is_refused(examples):
    app = FastAPI()

    @app.get("/dag-compare")
    async def compare(thread_id: str, write: bool = True):
        return {"thread_id": thread_id, "write": write}

    app.add_middleware(ThreadWriteGate)
    client = TestClient(app)
    assert client.get("/dag-compare", params={"thread_id": EXAMPLE, "write": "false"}).status_code == 200
    assert client.get("/dag-compare", params={"thread_id": EXAMPLE}).status_code == 403
    assert client.get("/dag-compare", params={"thread_id": EXAMPLE, "write": "true"}).status_code == 403


def test_read_only_post_routes_remain_available(examples):
    app = FastAPI()

    @app.post("/dag/preflight")
    @app.post("/list-dir")
    async def read():
        return {"ok": True}

    app.add_middleware(ThreadWriteGate)
    client = TestClient(app)
    for path in ("/dag/preflight", "/list-dir"):
        assert client.post(path, json={"thread_id": EXAMPLE}).status_code == 200


@pytest.mark.parametrize("content_type", [None, "text/plain", "multipart/form-data; boundary=placeholder"])
def test_json_write_cannot_avoid_the_example_check_with_content_type(examples, content_type):
    app = FastAPI()

    @app.post("/drafts")
    async def write(request: Request):
        return await request.json()

    app.add_middleware(ThreadWriteGate)
    headers = {"content-type": content_type} if content_type else {}
    response = TestClient(app).post("/drafts", content=json.dumps({"thread_id": EXAMPLE}), headers=headers)
    assert response.status_code == 403, response.text
