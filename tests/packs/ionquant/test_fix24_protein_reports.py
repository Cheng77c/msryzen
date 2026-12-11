"""Per-suite tests split from tests/service/test_fix24_protein_reports.py."""
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_ionquant_single_sample_protein_table_has_positive_value_basis(tmp_path):
    path = tmp_path / "protein.tsv"
    path.write_text("Protein\tProtein ID\tTotal Intensity\nP1\ti1\t8\nP2\ti2\t0\nP1\ti1\t3\n")
    fact = compute_facts(TOOL_SPECS["ionquant"], output_files=(str(path),),
                         input_paths=(), params={})["proteins"]
    assert fact["proteins"] == 1
    assert fact["column"] == "Total Intensity" and fact["protein_key"] == "Protein ID"
    assert fact["per_file"][str(path)]["proteins"] == 1
    assert [s["path"] for s in fact["source"]["files"]] == [str(path)]
