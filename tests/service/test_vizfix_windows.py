"""Host-independent checks for the project's Windows path and junction rules."""
import inspect
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from topdown_agent import path_bounds
from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout


def test_junction_stage_is_rejected_and_windows_paths_are_compared_case_insensitively(tmp_path, monkeypatch):
    assert path_bounds.str_within(r'C:\工作区', r'c:\工作区\数据\结果.mzML', windows=True)
    assert not path_bounds.str_within(r'C:\工作区', r'c:\工作区2\数据.mzML', windows=True)
    run = tmp_path / 'workspace' / layout.PRODUCT_RUNS_DIR / 'run'
    own = run / 'step' / 'tool'
    own.mkdir(parents=True)
    (own / 'output.tsv').write_text('output', encoding='utf-8')
    source = run / 'input.mzML'
    source.write_text('input', encoding='utf-8')
    stage_root = run / '.viewer-stage'
    stage_root.mkdir()
    original = path_bounds.is_link_or_junction
    monkeypatch.setattr(path_bounds, 'is_link_or_junction',
                        lambda path: Path(path) == stage_root or original(path))
    node = NS(node_id='n1', output_dir=str(own), output_files=[], tool='tool')
    args = [node, [str(source)]]
    if 'scope' in inspect.signature(vs._build_adaptation_stage).parameters:
        args.append(vs.SessionScope('t1', str(run)))
    with pytest.raises(PermissionError):
        vs._build_adaptation_stage(*args)
    assert not (stage_root / 'n1-adapt').exists()


def test_windows_run_path_components_ignore_case(tmp_path):
    run = tmp_path / 'WORKSPACE' / layout.PRODUCT_RUNS_DIR / 'run'
    own = run / 'step'
    own.mkdir(parents=True)
    assert vs._run_root(str(own)) == run


def test_windows_autosearch_run_components_ignore_case(tmp_path, monkeypatch):
    run = tmp_path / 'workspace' / 'run'
    trial = run / 'FINAL' / 'trial'
    trial.mkdir(parents=True)
    (run / 'config.yaml').write_text('mzml_path: sample.mzML\n', encoding='utf-8')
    scope = vs.SessionScope('t1', str(tmp_path))
    monkeypatch.setattr(vs.os.path, 'normcase', lambda value: str(value).lower())
    assert vs._autosearch_run_dir(trial, scope) == run


def test_windows_thread_component_matches_case_insensitively(tmp_path, monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    run = tmp_path / 'workspace' / layout.PRODUCT_RUNS_DIR / 'run'
    own = run / 'step'
    own.mkdir(parents=True)
    monkeypatch.setattr(vs, '_run_root', lambda _: run)
    monkeypatch.setattr(vs.os.path, 'normcase', lambda value: str(value).lower())
    scope = vs.SessionScope('t1', str(tmp_path))
    node = NS(root_id='r1', output_dir=str(own))
    asyncio.run(scope.include_node(NS(get_root_thread=AsyncMock(return_value='t1')), node))
    with pytest.raises(PermissionError):
        asyncio.run(scope.include_node(NS(get_root_thread=AsyncMock(return_value='t2')), node))
