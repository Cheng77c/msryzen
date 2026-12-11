"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_diann_protein_groups_equal_the_pg_matrix_rows(tmp_path: Path) -> None:
    (tmp_path / "report.tsv").write_text("Run\tPrecursor\n" + "r\tp\n" * 7)
    (tmp_path / "report.pg_matrix.tsv").write_text("Protein.Group\tx.mzML\n" + "P\t1\n" * 4)
    (tmp_path / "report.pr_matrix.tsv").write_text("Precursor\tx\n" + "p\t1\n" * 9)
    facts = compute_facts(TOOL_SPECS["diann"], output_files=_outputs("diann", tmp_path),
                          input_paths=(), params={})
    assert facts["facts_status"] == "ok"
    assert facts["protein_groups"]["count"] == 4
    assert [Path(f).name for f in facts["protein_groups"]["files"]] == ["report.pg_matrix.tsv"]
    assert facts["precursors"]["count"] == 7

def test_diann_pg_matrix_is_optional_for_the_run_verdict() -> None:
    decl = {o.pattern: o for o in TOOL_SPECS["diann"].outputs}
    assert decl["report.pg_matrix.tsv"].required is False
    assert decl["report.tsv"].required is True
