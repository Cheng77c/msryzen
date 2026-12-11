"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_msconvert_counts_the_scans_an_mzxml_holds(tmp_path: Path) -> None:
    # The header says 77; the file holds 5. The count is what the file holds (P4).
    (tmp_path / "s.mzXML").write_text(
        '<?xml version="1.0"?><mzXML><msRun scanCount="77" startTime="PT0S">'
        + '<scan num="1"><peaks/></scan>' * 5 + "</msRun></mzXML>")
    facts = compute_facts(TOOL_SPECS["msconvert"], output_files=_outputs("msconvert", tmp_path),
                          input_paths=(), params={})
    assert facts["spectra"]["count"] == 5
    assert "truncated" not in facts["spectra"]
