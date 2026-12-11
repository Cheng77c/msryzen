"""Per-suite tests split from tests/service/test_facts_r1_agent.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_method_is_named_on_both_fdr_routes(tmp_path: Path) -> None:
    (tmp_path / "psm.tsv").write_text("Spectrum\na\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\na\n")
    (tmp_path / "protein.tsv").write_text("Protein\na\n")
    f = compute_facts(TOOL_SPECS["philosopher-report"],
                      output_files=_outputs("philosopher-report", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert f["psm"]["method"] == "philosopher filter"
