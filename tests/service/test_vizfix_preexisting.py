import os
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace import layout


def test_existing_stage_link_is_rejected_before_any_copy(tmp_path):
    workspace = tmp_path / 'a'
    run = workspace / layout.PRODUCT_RUNS_DIR / 'run'
    own = run / 'step' / 'tool'
    own.mkdir(parents=True)
    (own / 'result.tsv').write_text('result', encoding='utf-8')
    source = run / 'input.mzML'
    source.write_text('input', encoding='utf-8')
    other = tmp_path / 'b'
    other.mkdir()
    stage = run / '.viewer-stage' / 'n1-adapt'
    stage.mkdir(parents=True)
    try:
        (stage / 'unrelated').symlink_to(other, target_is_directory=True)
    except OSError as exc:
        if os.name == 'nt' and getattr(exc, 'winerror', None) == 1314:
            pytest.skip('directory symlinks require an unavailable Windows privilege')
        raise
    node = NS(node_id='n1', output_dir=str(own), output_files=[], tool='tool')
    with pytest.raises(PermissionError):
        vs._build_adaptation_stage(node, [str(source)], vs.SessionScope('t1', str(workspace)))
    assert not (stage / 'source' / 'outputs' / 'result.tsv').exists()
    assert not list(other.iterdir())


@pytest.mark.parametrize("entry", ["validate", "adapt_path"])
def test_a_path_inside_a_viewer_stage_is_refused_up_front(tmp_path, entry):
    """A caller cannot hand the viewer (or the adapter) a staging directory directly (X-QN3 follow-up)."""
    workspace = tmp_path / 'a'
    stage = workspace / layout.PRODUCT_RUNS_DIR / 'run' / '.viewer-stage' / 'n1'
    stage.mkdir(parents=True)
    (stage / 'result.tsv').write_text('result', encoding='utf-8')
    scope = vs.SessionScope('t1', str(workspace))
    call = vs.validate_source_directory if entry == "validate" else vs._build_path_adaptation_stage
    with pytest.raises(PermissionError):
        call(str(stage), scope)
    assert not (stage / 'source').exists()
