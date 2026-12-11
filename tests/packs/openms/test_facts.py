"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.helpers.tool_dirs import tool_dir
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_decoy_database_fasta_fact_counts_records_targets_and_decoys() -> None:
    """decoy-database counts are reported via fasta facts from the example FASTA (8 target + 8 DECOY_)."""
    out = tool_dir("decoy-database") / "example/input_target_decoy.fasta"
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "DECOY_", "decoy_string_position": "prefix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (16, 8, 8)
    assert f["fasta"]["decoy_tag"] == "DECOY_"
    assert f["fasta"]["decoy_position"] == "prefix"

def test_a_target_only_database_is_a_fact_not_an_error(tmp_path: Path) -> None:
    """Target-only FASTA reports decoy count 0 as a fact rather than failing."""
    out = tmp_path / "db_target_decoy.fasta"
    out.write_text(">P1\nPEPTIDE\n>P2\nMSEQ\n")
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "DECOY_", "decoy_string_position": "prefix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (2, 2, 0)

def test_suffix_tagged_decoys_are_counted_too(tmp_path: Path) -> None:
    """Recognize suffix-tagged decoys when decoy_string_position=suffix."""
    out = tmp_path / "db_target_decoy.fasta"
    out.write_text(">P1\nPEPTIDE\n>P1_rev\nEDITPEP\n>P2\nMSEQ\n>P2_rev\nQESM\n")
    f = compute_facts(TOOL_SPECS["decoy-database"], output_files=(str(out),), input_paths=(),
                      params={"decoy_string": "_rev", "decoy_string_position": "suffix"})
    assert f["facts_status"] == "ok"
    assert (f["fasta"]["records"], f["fasta"]["target"], f["fasta"]["decoy"]) == (4, 2, 2)
    assert f["fasta"]["decoy_position"] == "suffix"
