"""FIX-Q: Percolator's PSM count comes from a PSM-level table, peptide rows are labelled peptides.

Without --only-psms, ``target_psms.tsv`` holds one row per *peptide* (FragPipe keeps the name).
"""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS

HEAD = "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds\n"


def _table(path: Path, qs: list[float]) -> None:
    path.write_text(HEAD + "".join(f"s{i}\t1\t{q}\t0.01\tK.PEP{i}.R\tP\n" for i, q in enumerate(qs)))


def _facts(tmp_path: Path, **params) -> dict:
    spec = TOOL_SPECS["percolator"]
    return compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                         params=params)


def test_default_run_also_writes_a_psm_level_table(tmp_path: Path) -> None:
    cmd = TOOL_SPECS["percolator"].build_command({}, (tmp_path / "a.pin",), tmp_path)
    assert cmd[cmd.index("--results-peptides") + 1] == str(tmp_path / "target_psms.tsv")
    assert cmd[cmd.index("--results-psms") + 1] == str(tmp_path / "psm_level_target.tsv")
    assert "--only-psms" not in cmd


def test_psm_count_comes_from_the_psm_level_table_not_the_peptide_one(tmp_path: Path) -> None:
    _table(tmp_path / "target_psms.tsv", [0.001, 0.2, 0.4])                # peptides
    _table(tmp_path / "psm_level_target.tsv", [0.001] * 7 + [0.3] * 3)     # PSMs
    f = _facts(tmp_path)
    assert (f["psm_fdr"]["rows"], f["psm_fdr"]["target_at_q"]) == (10, 7)
    assert f["psm"]["count"] == 10
    assert "psm_level_target.tsv" in f["psm_fdr"]["file"]
    assert (f["peptide_fdr"]["rows"], f["peptide_fdr"]["target_at_q"]) == (3, 1)


def test_only_psms_run_counts_target_psms_and_has_no_peptide_fact(tmp_path: Path) -> None:
    _table(tmp_path / "target_psms.tsv", [0.001] * 4 + [0.5])
    f = _facts(tmp_path, only_psms=True)
    assert (f["psm_fdr"]["rows"], f["psm_fdr"]["target_at_q"]) == (5, 4)
    assert "peptide_fdr" not in f


def test_peptide_only_output_gives_no_psm_count(tmp_path: Path) -> None:
    _table(tmp_path / "target_psms.tsv", [0.001, 0.2])
    f = _facts(tmp_path)
    assert "psm_fdr" not in f and "psm" not in f
    assert f["peptide_fdr"]["target_at_q"] == 1


def test_test_fdr_text_does_not_claim_the_table_is_cut() -> None:
    d = TOOL_SPECS["percolator"].param_defs["test_fdr"].description
    assert "already cut" not in d
    assert "peptide" in TOOL_SPECS["percolator"].param_defs["only_psms"].description
