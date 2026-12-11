"""Per-suite tests split from tests/service/test_input_protection.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_input_protection import _file, _snapshot, _stub_run
from topdown_agent.service.executors.script import dry_run
from topdown_agent.service.specs import TOOL_SPECS


def _pepxml(path: Path, base: Path) -> Path:
    return _file(path, f'<msms_run_summary base_name="{base}/s1" raw_data="mzML"/>')

def test_ptmprophet_leaves_the_upstream_dir_untouched(tmp_path):
    up = tmp_path / "peptideprophet"
    pep = _pepxml(up / "interact-s1.pep.xml", up)
    mz = _file(tmp_path / "in" / "s1.mzML", "spectra")
    out = tmp_path / "ptm"
    before, after = _stub_run(tmp_path, TOOL_SPECS["ptmprophet"], {}, [pep, mz], out, up)
    assert before == after, f"上游目录变了: {set(after) ^ set(before)}"
    before_dry = _snapshot(up)
    dry_run(TOOL_SPECS["ptmprophet"], {}, (pep, mz), out)
    assert before_dry == _snapshot(up)

def test_ptmprophet_node_dir_is_self_contained(tmp_path):
    """Both pepXML and mzML live in the node dir and pepXML base_name points to the node dir."""
    up = tmp_path / "peptideprophet"
    pep = _pepxml(up / "interact-s1.pep.xml", up)
    mz = _file(tmp_path / "in" / "s1.mzML", "spectra")
    out = tmp_path / "ptm"
    out.mkdir()
    argv = list(dry_run(TOOL_SPECS["ptmprophet"], {}, (pep, mz), out).inner_argv)
    handed = Path(argv[-2])
    assert handed.parent == out and not handed.is_symlink()
    assert (out / "s1.mzML").exists()
    assert f'base_name="{out}/s1"' in handed.read_text()
    assert up not in handed.parents
