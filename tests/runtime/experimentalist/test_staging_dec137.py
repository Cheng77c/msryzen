"""Pipeline staging follows the same ownership and fixed-root rules as the runner."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from topdown_agent.runtime.experimentalist.stages.execute import ExecuteStage
from topdown_agent.service import staging


def setup_case(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    src, feature = data / 'x_ms2.msalign', data / 'x_ms2.feature'
    src.write_text('SPECTRA')
    feature.write_text('FEATURE')
    return SimpleNamespace(msalign_path=src, feature_path=feature, work_root=tmp_path / 'work',
                           _lock_for=lambda key: nullcontext())


def test_pipeline_can_restage_an_existing_copy(tmp_path, monkeypatch):
    case = setup_case(tmp_path)
    monkeypatch.setattr(staging, 'pipeline_mode', lambda: 'copy')
    first = ExecuteStage._toppic_input(case)
    again = ExecuteStage._toppic_input(case)
    assert first == again and again.read_text() == 'SPECTRA'
    assert again.with_suffix('.feature').read_text() == 'FEATURE'
    assert case.msalign_path.read_text() == 'SPECTRA'


def test_pipeline_staging_parent_cannot_escape_work_root(tmp_path):
    case = setup_case(tmp_path)
    case.work_root.mkdir()
    outside = tmp_path / 'outside'
    outside.mkdir()
    (case.work_root / 'inputs').symlink_to(outside, target_is_directory=True)
    with pytest.raises(staging.RemovalRefused):
        ExecuteStage._toppic_input(case)
    assert list(outside.iterdir()) == []
