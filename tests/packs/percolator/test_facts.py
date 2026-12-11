"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_a_dia_search_sums_every_rank_pepxml(tmp_path: Path) -> None:
    """DIA writes per-rank pepXML files; facts sum across all ranks rather than counting only rank 1."""
    one = "<x>\n" + "<spectrum_query/>\n" * 3 + "</x>\n"
    (tmp_path / "interact-s_rank1.pep.xml").write_text(one)
    (tmp_path / "interact-s_rank2.pep.xml").write_text("<x>\n<spectrum_query/>\n</x>\n")
    facts = compute_facts(TOOL_SPECS["percolator-to-pepxml"],
                          output_files=_outputs("percolator-to-pepxml", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 4 and len(facts["psm"]["files"]) == 2

def test_percolator_counts_targets_not_decoys(tmp_path: Path) -> None:
    """Only target PSMs are counted using the pattern even when decoy_psms.tsv sorts first."""
    (tmp_path / "target_psms.tsv").write_text("PSMId\tq-value\n" + "t\t0.001\n" * 5)
    (tmp_path / "decoy_psms.tsv").write_text("PSMId\tq-value\n" + "d\t0.5\n" * 40)
    facts = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                          input_paths=(), params={"only_psms": True})
    assert facts["psm"]["count"] == 5
    assert [Path(f).name for f in facts["psm"]["files"]] == ["target_psms.tsv"]

def test_percolator_count_is_all_hits_not_cut_at_test_fdr(tmp_path: Path) -> None:
    """target_psms.tsv lists every scored PSM with its q-value; --testFDR does not cut it."""
    (tmp_path / "target_psms.tsv").write_text("PSMId\tq-value\n" + "t\t0.5\n" * 5)
    facts = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                          input_paths=(), params={"test_fdr": 0.02, "only_psms": True})
    assert facts["psm"]["count"] == 5
    assert facts["psm"]["scope"] == "all_hits" and "fdr" not in facts["psm"]
