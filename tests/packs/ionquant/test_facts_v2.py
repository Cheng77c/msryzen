"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_ionquant_roles_are_not_added_up(tmp_path: Path) -> None:
    (tmp_path / "combined_ion.tsv").write_text("Ion\n" + "x\n" * 7)
    for exp, n in (("e1", 4), ("e2", 6)):
        (tmp_path / exp).mkdir()
        (tmp_path / exp / "ion.tsv").write_text("Ion\n" + "y\n" * n)
    ions = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                         input_paths=(), params={})["ions"]
    assert ions["count"] == 7 and ions["by_role"] == {"combined_ion.tsv": 7, "ion.tsv": 10}
    assert ions["coverage"]["rows_read"] == 17 and ions["coverage"]["files_read"] == 3

def test_a_combined_table_without_sample_columns_is_reported_in_coverage(tmp_path: Path) -> None:
    out = tmp_path / "out"
    (out / "e1").mkdir(parents=True)
    (out / "combined_protein.tsv").write_text(
        "Protein\tProtein ID\ta MaxLFQ Intensity\nP1\ti1\t5\n")
    (out / "e1" / "combined_protein.tsv").write_text("Protein\tProtein ID\nP1\ti1\n")
    prot = compute_facts(TOOL_SPECS["ionquant"],
                         output_files=(str(out / "combined_protein.tsv"),
                                       str(out / "e1" / "combined_protein.tsv")),
                         input_paths=(), params={})["proteins"]
    cov = prot["coverage"]
    assert cov["files_considered"] == 2 and cov["files_read"] == 1 and cov["complete"] is False
    assert cov["why"] == "missing_column:sample_suffix" and prot["proteins"] == 1
