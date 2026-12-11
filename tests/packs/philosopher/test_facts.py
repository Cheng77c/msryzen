"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _case_facts, _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_protxml_count_excludes_the_summary_and_group_elements(tmp_path: Path) -> None:
    (tmp_path / "combined.prot.xml").write_text(
        '<protein_summary>\n<protein_group group_number="1">\n'
        '<protein name="A" probability="1"/>\n<protein name="B" probability="0.9"/>\n'
        "</protein_group>\n</protein_summary>\n")
    facts = compute_facts(TOOL_SPECS["proteinprophet"],
                          output_files=_outputs("proteinprophet", tmp_path),
                          input_paths=(), params={})
    assert facts["proteins"]["count"] == 2

def test_philosopher_database_fasta_fact_uses_the_decoy_prefix_param(tmp_path: Path) -> None:
    (tmp_path / "2026-05-12-decoys-mydb.fas").write_text(
        ">sp|P1|A\nPEPTIDE\n>sp|P2|B\nMSEQ\n>rev_sp|P1|A\nEDITPEP\n>rev_sp|P2|B\nQESM\n")
    facts = compute_facts(TOOL_SPECS["philosopher-database"],
                          output_files=_outputs("philosopher-database", tmp_path),
                          input_paths=(), params={"decoy_prefix": "rev_"})
    assert facts["facts_status"] == "ok"
    assert (facts["fasta"]["records"], facts["fasta"]["target"], facts["fasta"]["decoy"]) == (4, 2, 2)
    assert facts["fasta"]["decoy_tag"] == "rev_"

def test_freequant_reports_how_many_psms_got_an_intensity(tmp_path: Path) -> None:
    """quantified_psms counts rows with Intensity > 0 (two of three rows)."""
    facts = _case_facts("freequant", tmp_path)
    assert (facts["psm"]["count"], facts["psm"]["nonzero"]) == (3, 2)

def test_labelquant_reports_how_many_reporter_channels_landed(tmp_path: Path) -> None:
    """channel_count equals the number of recognized reporter ion channel columns in psm.tsv."""
    facts = _case_facts("labelquant", tmp_path)
    assert facts["psm"]["columns"] == 2

def test_fdr_filtered_counts_carry_scope_and_the_threshold(tmp_path: Path) -> None:
    (tmp_path / "psm.tsv").write_text("Spectrum\n" + "a\n" * 3)
    (tmp_path / "peptide.tsv").write_text("Peptide\n" + "a\n" * 2)
    (tmp_path / "protein.tsv").write_text("Protein\n" + "a\n")
    facts = compute_facts(TOOL_SPECS["philosopher-report"],
                          output_files=_outputs("philosopher-report", tmp_path),
                          input_paths=(), params={"psm_fdr": 0.05})
    assert facts["psm"]["scope"] == "fdr_filtered" and facts["psm"]["fdr"] == 0.05
    # not set by the run -> the param default is the cut-off in force
    assert facts["peptides"]["fdr"] == 0.01 and facts["proteins"]["scope"] == "fdr_filtered"

def test_peptideprophet_description_says_no_fdr_cutoff() -> None:
    from topdown_agent.service.specs import TOOL_SPECS
    summary = TOOL_SPECS["peptideprophet"].summary
    assert "no FDR cut-off" in summary and "FDR filtering is a separate" in summary

def test_protein_fdr_is_not_claimed_when_inference_is_off(tmp_path: Path) -> None:
    """inference=False -> `philosopher filter` runs without --prot, so the
    protein table has no protein-level cut and must not carry fdr=protein_fdr."""
    (tmp_path / "protein.tsv").write_text("Protein\n" + "a\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\n" + "a\n")
    out = _outputs("philosopher-report", tmp_path)
    off = compute_facts(TOOL_SPECS["philosopher-report"], output_files=out, input_paths=(),
                        params={"inference": False})
    assert off["proteins"]["scope"] == "psm_peptide_fdr_only" and "fdr" not in off["proteins"]
    assert off["peptides"]["scope"] == "fdr_filtered" and off["peptides"]["fdr"] == 0.01
    on = compute_facts(TOOL_SPECS["philosopher-report"], output_files=out, input_paths=(),
                       params={})
    assert on["proteins"]["scope"] == "fdr_filtered" and on["proteins"]["fdr"] == 0.01
