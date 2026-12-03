"""Isolated review reproductions for 8e1bb836; all data are generated under tmp_path.
Run from the reviewed checkout with PYTHONPATH pointing to it. No live services are used.
"""
import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from topdown_agent.api import thread_gate, visualize as api_visualize
from topdown_agent.runtime import deletion_gate
from topdown_agent.service import viewer_client as vc, viewer_stage as vs
from topdown_agent.workspace import layout, read_roots



def _example_app(tmp_path, monkeypatch):
    run = tmp_path / "demo" / layout.PRODUCT_RUNS_DIR / "r1"
    own = run / "step" / "diann"
    own.mkdir(parents=True)
    (own / "result.tsv").write_text("result", encoding="utf-8")
    input_file = run / "input.mzML"
    input_file.write_text("input", encoding="utf-8")
    node = NS(node_id="n-demo", root_id="root-demo", status="COMPLETED", tool="diann",
              output_dir=str(own), output_files=[str(own / "result.tsv")], job_group_id=None,
              inputs=[NS(path=str(input_file), source_node_id=None)], metadata={})
    store = NS(get_node=AsyncMock(return_value=node))
    monkeypatch.setattr(api_visualize, "get_job_store", lambda: store)
    sent = []
    def fake_create(**kwargs):
        sent.append(kwargs)
        return {"case_id": "stub-case", "url": "http://viewer.invalid:7000/agent-import-cases/stub-case"}
    monkeypatch.setattr(vc, "start_format_adaptation", fake_create)
    monkeypatch.setattr(thread_gate.ThreadWriteGate, "_node_thread", AsyncMock(return_value="demo-example"))
    app = FastAPI()
    app.include_router(api_visualize.router)
    app.add_middleware(thread_gate.ThreadWriteGate)
    return app, run, sent


def test_demo_example_cannot_create_adaptation_or_stage(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", "1")
    monkeypatch.setattr(read_roots, "example_ids", AsyncMock(return_value={"demo-example"}))
    app, run, sent = _example_app(tmp_path, monkeypatch)
    response = TestClient(app).post("/visualize/adapt", json={"node_id": "n-demo"})
    created = (run / ".viewer-stage" / "n-demo-adapt" / "source" / "outputs" / "result.tsv").exists()
    assert response.status_code == 403, f"status={response.status_code}, staged={created}, service_calls={len(sent)}"


def test_deleting_thread_cannot_create_adaptation(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    app, run, sent = _example_app(tmp_path, monkeypatch)
    deletion_gate.mark("demo-example")
    try:
        response = TestClient(app).post("/visualize/adapt", json={"node_id": "n-demo"})
    finally:
        deletion_gate.unmark("demo-example")
    created = (run / ".viewer-stage" / "n-demo-adapt" / "source" / "outputs" / "result.tsv").exists()
    assert response.status_code == 409, f"status={response.status_code}, staged={created}, service_calls={len(sent)}"


def test_explicit_recipe_for_native_node_is_honored(tmp_path, monkeypatch):
    node = NS(node_id="n1", root_id="r", status="COMPLETED", tool="msconvert",
              output_dir=str(tmp_path), output_files=[], job_group_id=None, inputs=[], metadata={})
    monkeypatch.setattr(api_visualize, "get_job_store", lambda: NS(get_node=AsyncMock(return_value=node), get_root_thread=AsyncMock(return_value="t")))
    monkeypatch.setattr(api_visualize, "_thread_scope", AsyncMock(return_value=vs.SessionScope("t", str(tmp_path))))
    calls = []
    monkeypatch.setattr(vc, "prepare", lambda **kwargs: (calls.append("native") or {"url": "http://viewer.invalid/native"}))
    monkeypatch.setattr(vc, "match_import_recipe", lambda *args, **kwargs: {"recipe_id": "explicit", "version": 1})
    monkeypatch.setattr(vc, "prepare_with_recipe", lambda **kwargs: (calls.append("recipe") or {"url": "http://viewer.invalid/recipe"}))
    response = asyncio.run(api_visualize.visualize(api_visualize.VisualizeIn(node_id="n1", recipe_id="explicit")))
    assert calls == ["recipe"], f"calls={calls}; body={response.body.decode()}"


def test_adapt_path_filesystem_check_does_not_block_event_loop(tmp_path, monkeypatch):
    path = tmp_path / "input"
    path.mkdir()
    original = Path.is_dir
    def slow_is_dir(self):
        if self == path:
            time.sleep(0.25)
        return original(self)
    monkeypatch.setattr(Path, "is_dir", slow_is_dir)
    from topdown_agent.agent import sensitive_paths
    from topdown_agent.workspace.paths import PathContext, RootRef
    monkeypatch.setattr(sensitive_paths, "sensitive_reference", lambda *a, **k: None)
    monkeypatch.setattr(api_visualize, "_thread_scope", AsyncMock(return_value=vs.SessionScope("t", str(tmp_path))))
    ctx = PathContext("t", RootRef("ws", tmp_path), {"ws": tmp_path}, None)
    monkeypatch.setattr(api_visualize, "path_context", AsyncMock(return_value=ctx))
    monkeypatch.setattr(vc, "start_format_adaptation", lambda **kwargs: {"case_id": "stub", "url": "http://viewer.invalid/case"})
    async def scenario():
        timings = []
        async def tick():
            start = time.monotonic()
            await asyncio.sleep(0.01)
            timings.append(time.monotonic() - start)
        task = asyncio.create_task(tick())
        await asyncio.sleep(0)
        response = await api_visualize.visualize_adapt(api_visualize.VisualizeAdaptIn(source_path=str(path), thread_id="t"))
        await task
        return response, timings[0]
    response, lag = asyncio.run(scenario())
    assert lag < 0.12, f"event-loop timer delayed {lag:.3f}s while is_dir blocks; status={response.status_code}"


def test_new_write_route_is_classified():
    assert "POST /visualize/adapt" in thread_gate.ROUTES


def test_malformed_recipe_response_does_not_break_node_artifacts(tmp_path, monkeypatch):
    from topdown_agent.api import node_output
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer.invalid:7000")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://viewer.invalid:7000")
    vc._RECIPE_PROBE_CACHE.clear()
    node = NS(node_id="n1", root_id="r", status="COMPLETED", tool="diann",
              output_dir=str(tmp_path), output_files=[], job_group_id=None, inputs=[], metadata={})
    monkeypatch.setattr(node_output, "get_job_store", lambda: NS(get_node=AsyncMock(return_value=node)))
    monkeypatch.setattr(node_output, "_workspace_of", AsyncMock(return_value=str(tmp_path)))
    monkeypatch.setattr(node_output, "allowed_read_roots", AsyncMock(return_value=[tmp_path]))
    monkeypatch.setattr(node_output.registry, "view", lambda *_: NS(tools={}, disabled={}))
    monkeypatch.setattr(node_output.artifact_types, "load", lambda: {})
    class BadResponse:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b"<html>temporary gateway response</html>"
    monkeypatch.setattr(vc.urllib.request, "urlopen", lambda *a, **kw: BadResponse())
    app = FastAPI()
    app.include_router(node_output.router)
    response = TestClient(app, raise_server_exceptions=False).get("/node-artifacts", params={"node_id": "n1"})
    assert response.status_code == 200, f"node-artifacts returned {response.status_code} for malformed viewer response"


def test_explicit_recipe_lookup_unreachable_is_not_reported_as_success(tmp_path, monkeypatch):
    node = NS(node_id="n1", root_id="r", status="COMPLETED", tool="diann",
              output_dir=str(tmp_path), output_files=[], job_group_id=None, inputs=[], metadata={})
    monkeypatch.setattr(api_visualize, "get_job_store", lambda: NS(get_node=AsyncMock(return_value=node)))
    def unreachable(*args, **kwargs):
        raise vc.ViewerError("offline", code="VIEWER_UNREACHABLE", retryable=True)
    monkeypatch.setattr(vc, "match_import_recipe", unreachable)
    response = asyncio.run(api_visualize.visualize(api_visualize.VisualizeIn(node_id="n1", recipe_id="known")))
    assert response.status_code == 502, f"status={response.status_code}, body={response.body.decode()}"



def test_running_node_does_not_offer_recipe(tmp_path, monkeypatch):
    from topdown_agent.api import node_output
    product = tmp_path / 'result.tsv'
    product.write_text('result', encoding='utf-8')
    node = NS(node_id='n1', root_id='r', status='RUNNING', tool='diann',
              output_dir=str(tmp_path), output_files=[str(product)], job_group_id=None,
              inputs=[], metadata={})
    monkeypatch.setattr(node_output, 'get_job_store', lambda: NS(get_node=AsyncMock(return_value=node)))
    monkeypatch.setattr(node_output, '_workspace_of', AsyncMock(return_value=str(tmp_path)))
    monkeypatch.setattr(node_output, 'allowed_read_roots', AsyncMock(return_value=[tmp_path]))
    monkeypatch.setattr(node_output.registry, 'view', lambda *_: NS(tools={}, disabled={}))
    monkeypatch.setattr(node_output.artifact_types, 'load', lambda: {})
    monkeypatch.setattr(vc, 'node_candidates', lambda _: [])
    monkeypatch.setattr(vc, 'probe_node_recipe_and_adapt', lambda _: ({'recipe_id': 'r', 'name': 'diann'}, False))
    app = FastAPI()
    app.include_router(node_output.router)
    result = TestClient(app).get('/node-artifacts', params={'node_id': 'n1'}).json()
    assert result['recipe_available'] is False


def test_adapt_direct_path_requires_session(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(vc, 'start_format_adaptation', lambda **kwargs: (sent.append(kwargs) or {'case_id': 'x', 'url': 'http://viewer.invalid/'}))
    response = asyncio.run(api_visualize.visualize_adapt(api_visualize.VisualizeAdaptIn(source_path=str(tmp_path))))
    assert response.status_code == 400
    assert not sent


def test_empty_explicit_recipe_id_is_a_parameter_error(tmp_path, monkeypatch):
    node = NS(node_id='n1', root_id='r', status='COMPLETED', tool='msconvert',
              output_dir=str(tmp_path), output_files=[], job_group_id=None, inputs=[], metadata={})
    monkeypatch.setattr(api_visualize, 'get_job_store', lambda: NS(get_node=AsyncMock(return_value=node)))
    monkeypatch.setattr(api_visualize, '_node_scope', AsyncMock(return_value=vs.SessionScope('t', str(tmp_path))))
    monkeypatch.setattr(vs, 'plan_import', AsyncMock(return_value=([(str(tmp_path), None)], None)))
    sent = []
    monkeypatch.setattr(vc, 'prepare', lambda **kwargs: (sent.append(kwargs) or {'url': 'http://viewer.invalid/native'}))
    response = asyncio.run(api_visualize.visualize(api_visualize.VisualizeIn(node_id='n1', recipe_id='')))
    assert response.status_code == 400
    assert not sent
