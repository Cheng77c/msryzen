"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs, v1_of
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_database_decoy_fact(tmp_path: Path) -> None:
    fa = tmp_path / "db.fasta"
    fa.write_text(">sp|P1|A\nPEPTIDE\n>rev_sp|P1|A\nEDITPEP\n")
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(str(fa),),
                      params={"decoy_prefix": "rev_"})
    assert f["database"]["has_decoys"] is True

def test_database_passed_as_a_param_is_a_fact_too(tmp_path: Path) -> None:
    # msfragger takes its FASTA through database_path, never through input_paths.
    fa = tmp_path / "db.fas"
    fa.write_text(">sp|P1|A\nPEPTIDE\n>rev_sp|P1|A\nEDITPEP\n")
    f = compute_facts(TOOL_SPECS["msfragger-closed"], output_files=(), input_paths=(),
                      params={"database_path": str(fa), "decoy_prefix": "rev_"})
    assert v1_of(f["database"]) == {"file": str(fa), "has_decoys": True, "decoy_prefix": "rev_",
                             "records": 2, "header_examples": ["sp|P1|A", "rev_sp|P1|A"]}

def test_msfragger_counts_only_its_pepxml_not_the_pin(tmp_path: Path) -> None:
    (tmp_path / "s.pepXML").write_text("<x>\n<spectrum_query/>\n<spectrum_query/>\n</x>\n")
    (tmp_path / "s.pin").write_text("SpecId\tLabel\na\t1\n")
    (tmp_path / "fragger.params").write_text("database_name = db.fas\n")
    facts = compute_facts(TOOL_SPECS["msfragger-closed"],
                          output_files=_outputs("msfragger-closed", tmp_path),
                          input_paths=(), params={})
    assert facts["psm"]["count"] == 2
    assert [Path(f).name for f in facts["psm"]["files"]] == ["s.pepXML"]
