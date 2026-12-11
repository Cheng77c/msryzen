"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_a_truncated_mzml_says_the_input_was_cut(tmp_path: Path) -> None:
    f = tmp_path / "a.mzML"
    f.write_text('<mzML><run><spectrumList count="9"><spectrum index="0"></spectrum></spectrumList>')
    spectra = compute_facts(TOOL_SPECS["msconvert"], output_files=_outputs("msconvert", tmp_path),
                            input_paths=(), params={})["spectra"]
    assert spectra["coverage"]["complete"] is False and spectra["coverage"]["why"] == "truncated_input"
