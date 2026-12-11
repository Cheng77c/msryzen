"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_ionquant_counts_ion_tables_in_both_layouts(tmp_path: Path) -> None:
    """Single-exp writes output_dir/ion.tsv; multi-exp adds <exp>/ion.tsv and combined_ion.tsv.

    Other combined_* tables are excluded. In multi-exp runs, ions.count uses combined_ion.tsv
    to avoid double-counting across per-experiment and combined tables; both roles appear in by_role.
    """
    (tmp_path / "combined_ion.tsv").write_text("Ion\n" + "x\n" * 4)
    (tmp_path / "combined_protein.tsv").write_text("Protein\n" + "p\n" * 9)
    (tmp_path / "ion.tsv").write_text("Ion\n" + "y\n" * 3)
    (tmp_path / "exp1").mkdir()
    (tmp_path / "exp1" / "ion.tsv").write_text("Ion\n" + "z\n" * 2)
    facts = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                          input_paths=(), params={})
    assert facts["ions"]["count"] == 4 and len(facts["ions"]["files"]) == 3
    assert facts["ions"]["by_role"] == {"combined_ion.tsv": 4, "ion.tsv": 5}

def test_ionquant_single_experiment_ion_count_is_unchanged(tmp_path: Path) -> None:
    """Single-exp ion.tsv-only count stays equal to the table row count."""
    (tmp_path / "ion.tsv").write_text("Ion\n" + "y\n" * 3)
    f = compute_facts(TOOL_SPECS["ionquant"], output_files=_outputs("ionquant", tmp_path),
                      input_paths=(), params={})
    assert f["ions"]["count"] == 3 and f["ions"]["by_role"] == {"ion.tsv": 3}
