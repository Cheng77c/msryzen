"""Isolated review reproductions for 8e1bb836; all data are generated under tmp_path.
Run from the reviewed checkout with PYTHONPATH pointing to it. No live services are used.
"""
import asyncio
import json
import os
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
from topdown_agent.workspace import layout


def _link_directory(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if os.name == "nt" and getattr(exc, "winerror", None) == 1314:
            pytest.skip("directory symlinks require an unavailable Windows privilege")
        raise


def test_autosearch_rejects_other_workspace_input_via_symlinked_parent(tmp_path):
    session_a = tmp_path / "session-a"
    session_b = tmp_path / "session-b"
    run = session_a / "autosearch" / "r1"
    trial = run / "final" / "trial-1"
    trial.mkdir(parents=True)
    (run / "trials").mkdir()
    (trial / "result.tsv").write_text("own result", encoding="utf-8")
    session_b.mkdir()
    (session_b / "other.mzML").write_text("other session", encoding="utf-8")
    _link_directory(session_a / "input-alias", session_b)
    source = session_a / "input-alias" / "other.mzML"
    (run / "config.json").write_text(json.dumps({"mzml_path": str(source)}), encoding="utf-8")
    scope = vs.SessionScope("a", str(session_a))
    try:
        candidates, reason = vs._decide_path(str(trial), [(str(trial), "TD_TOPPIC_NATIVE")], scope)
    except PermissionError:
        candidates, reason = [], "outside session"
    staged = Path(candidates[0][0]) if candidates else None
    copied = staged / "msconvert" / "other.mzML" if staged else None
    assert copied is None or not copied.exists(), f"other-session input copied: {copied}; reason={reason}"


def test_adaptation_stage_rejects_symlinked_destination(tmp_path):
    run = tmp_path / "session-a" / layout.PRODUCT_RUNS_DIR / "run1"
    own = run / "step" / "diann"
    own.mkdir(parents=True)
    (own / "result.tsv").write_text("own result", encoding="utf-8")
    input_file = run / "input.mzML"
    input_file.write_text("own input", encoding="utf-8")
    other = tmp_path / "session-b"
    other.mkdir()
    _link_directory(run / ".viewer-stage", other)
    node = NS(node_id="n1", output_dir=str(own), output_files=[], tool="diann")
    error = None
    try:
        vs._build_adaptation_stage(node, [str(input_file)], vs.SessionScope("t1", str(run)))
    except OSError as exc:
        error = str(exc)
    written = other / "n1-adapt" / "source" / "outputs" / "result.tsv"
    assert not written.exists(), f"file created in other session: {written}; error={error}"


def test_ambiguous_tool_family_does_not_choose_other_recipe():
    recipes = [
        {"recipe_id": "closed", "name": "FragPipe Closed Search", "version": 1},
        {"recipe_id": "open", "name": "FragPipe Open Search", "version": 5},
    ]
    chosen = vc.match_import_recipe("msfragger-closed", recipes=recipes)
    assert chosen is None or chosen["recipe_id"] == "closed", f"wrong selection: {chosen}"


def test_older_failed_probe_does_not_override_newer_success(monkeypatch):
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer.invalid:7000")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://viewer.invalid:7000")
    vc._RECIPE_PROBE_CACHE.clear()
    started, release = threading.Event(), threading.Event()
    count = 0
    lock = threading.Lock()
    recipe = {"recipe_id": "diann", "name": "diann", "version": 1}
    def request(*args, **kwargs):
        nonlocal count
        with lock:
            count += 1
            index = count
        if index == 1:
            started.set()
            assert release.wait(3)
            raise vc.ViewerError("temporary error", code="VIEWER_UNREACHABLE")
        return 200, [recipe]
    monkeypatch.setattr(vc, "_request", request)
    node = NS(output_dir="/data/example", tool="diann")
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(vc.probe_node_recipe_and_adapt, node)
        assert started.wait(3)
        new = pool.submit(vc.probe_node_recipe_and_adapt, node)
        assert new.result(timeout=3)[0] == recipe
        release.set()
        old.result(timeout=3)
    cached = vc.probe_node_recipe_and_adapt(node)
    assert cached[0] == recipe, f"older failure replaced the successful cached recipe: {cached}"


def test_real_autosearch_layout_stages_recorded_spectra(tmp_path):
    """SweepManager writes run/config.yaml; ExecuteStage writes final/<id>/config.json."""
    ws = tmp_path / "workspace"
    mzml = ws / "input" / "sample.mzML"
    mzml.parent.mkdir(parents=True)
    mzml.write_text("mzml", encoding="utf-8")
    run = ws / layout.PRODUCT_RUNS_DIR / "run1"
    trial = run / "final" / "t-123"
    trial.mkdir(parents=True)
    (run / "config.yaml").write_text(json.dumps({"mzml_path": str(mzml)}), encoding="utf-8")
    (trial / "config.json").write_text(json.dumps({"config": {}, "split": "full"}), encoding="utf-8")
    (trial / "result.tsv").write_text("result", encoding="utf-8")
    candidates, reason = asyncio.run(vs.plan_path_import(str(trial), "TD_TOPPIC_NATIVE", [(str(trial), "TD_TOPPIC_NATIVE")], vs.SessionScope("t1", str(ws))))
    staged = Path(candidates[0][0])
    assert (staged / "msconvert" / "sample.mzML").is_file(), f"returned {candidates}, reason={reason}; missing staged mzML"


def test_unknown_adaptation_data_type_is_rejected(monkeypatch):
    sent = []
    monkeypatch.setenv("VIEWER_TD_URL", "http://viewer.invalid:7000")
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "http://viewer.invalid:7000")
    def fake_request(method, url, payload=None, timeout=30.0):
        sent.append(payload)
        return 201, {"case_id": "stub", "status": "CREATED", "version": 1}
    monkeypatch.setattr(vc, "_request", fake_request)
    with pytest.raises((ValueError, vc.ViewerError)):
        vc.start_format_adaptation(source_path="/example", format_name="example", data_type="TOP_DONW")



def test_adaptation_stage_rejects_nested_link(tmp_path):
    run = tmp_path / 'a' / layout.PRODUCT_RUNS_DIR / 'run1'
    own = run / 'step' / 'diann'
    own.mkdir(parents=True)
    (own / 'result.tsv').write_text('result')
    source = run / 'input.mzML'
    source.write_text('source')
    other = tmp_path / 'b'
    other.mkdir()
    stage = run / '.viewer-stage' / 'n1-adapt'
    stage.mkdir(parents=True)
    _link_directory(stage / 'source', other)
    node = NS(node_id='n1', output_dir=str(own), output_files=[], tool='diann')
    try:
        vs._build_adaptation_stage(node, [str(source)], vs.SessionScope('t1', str(run)))
    except OSError:
        pass
    assert not list(other.iterdir())


def test_tied_clock_still_keeps_newer_success(monkeypatch):
    monkeypatch.setenv('VIEWER_TD_URL', 'http://viewer.invalid:7000')
    monkeypatch.setenv('VIEWER_TD_PUBLIC_BASE_URL', 'http://viewer.invalid:7000')
    monkeypatch.setattr(vc, 'time', NS(monotonic=lambda: 1.0))
    vc._RECIPE_PROBE_CACHE.clear()
    started, release = threading.Event(), threading.Event()
    calls = 0
    lock = threading.Lock()
    recipe = {'recipe_id': 'diann', 'name': 'diann', 'version': 1}
    def request(*args, **kwargs):
        nonlocal calls
        with lock:
            calls += 1
            index = calls
        if index == 1:
            started.set()
            assert release.wait(3)
            raise vc.ViewerError('offline', code='VIEWER_UNREACHABLE')
        return 200, [recipe]
    monkeypatch.setattr(vc, '_request', request)
    node = NS(output_dir='/data/example', tool='diann')
    with ThreadPoolExecutor(max_workers=2) as pool:
        old = pool.submit(vc.probe_node_recipe_and_adapt, node)
        assert started.wait(3)
        assert pool.submit(vc.probe_node_recipe_and_adapt, node).result(timeout=3)[0] == recipe
        release.set()
        old.result(timeout=3)
    assert vc.probe_node_recipe_and_adapt(node)[0] == recipe


def test_malformed_recipe_version_becomes_viewer_error():
    with pytest.raises(vc.ViewerError):
        vc.match_import_recipe('diann', recipes=[{'recipe_id': 'diann', 'name': 'diann', 'version': 'invalid'}])


def test_connection_reset_becomes_viewer_unreachable(monkeypatch):
    def reset(*args, **kwargs):
        raise ConnectionResetError('connection closed')
    monkeypatch.setattr(vc.urllib.request, 'urlopen', reset)
    with pytest.raises(vc.ViewerError) as exc:
        vc._request('GET', 'http://viewer.invalid/recipes')
    assert exc.value.code == 'VIEWER_UNREACHABLE'


def test_owned_run_cannot_acquire_scope_through_linked_ancestor(tmp_path):
    workspace = tmp_path / 'session-a'
    workspace.mkdir()
    other = tmp_path / 'session-b'
    other.mkdir()
    own = other / layout.PRODUCT_RUNS_DIR / 'run' / 'step'
    own.mkdir(parents=True)
    _link_directory(workspace / 'alias', other)
    node = NS(root_id='r1', output_dir=str(workspace / 'alias' / layout.PRODUCT_RUNS_DIR / 'run' / 'step'))
    store = NS(get_root_thread=AsyncMock(return_value='t1'))
    scope = vs.SessionScope('t1', str(workspace))
    with pytest.raises(PermissionError):
        asyncio.run(scope.include_node(store, node))
