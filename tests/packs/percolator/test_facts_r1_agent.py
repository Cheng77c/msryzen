"""Per-suite tests split from tests/service/test_facts_r1_agent.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_facts import _outputs
from tests.service.test_facts_r1_agent import _PERC_HEAD
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def _perc(tmp_path: Path, qs: list[float]) -> dict:
    rows = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\tsp|P{i}|X_HUMAN;\n" for i, q in enumerate(qs))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + rows)
    return compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                         input_paths=(), params={"only_psms": True})

def _perc_rows(tmp_path: Path, rows: list[tuple[float, str]]) -> dict:
    body = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + body)
    return compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                         input_paths=(), params={"only_psms": True})

def _legacy_psm_facts(tmp_path: Path, rows: list[tuple[float, str]]) -> dict:
    """A toolpack-style ``psm`` fact (``protein_column``, no ``decoy:`` block) over the same table."""
    from dataclasses import replace
    body = "".join(f"s.{i}\t0\t{q}\t0.03\tK.PEP{i}.R\t{prot}\n" for i, (q, prot) in enumerate(rows))
    (tmp_path / "target_psms.tsv").write_text(_PERC_HEAD + body)
    spec = replace(TOOL_SPECS["percolator"], facts={"psm_fdr": {
        "kind": "psm", "output_type": "percolator_tsv", "pattern": "target_psms.tsv",
        "q_column": "q-value", "protein_column": "proteinIds", "q_threshold": 0.01}})
    return compute_facts(spec, output_files=_outputs("percolator", tmp_path), input_paths=(),
                         params={})

def test_percolator_reports_how_many_targets_pass_q(tmp_path: Path) -> None:
    f = _perc(tmp_path, [0.5, 0.2, 0.005, 0.01, 0.02])
    assert f["facts_status"] == "ok"
    assert f["psm"]["count"] == 5 and f["psm"]["scope"] == "all_hits"
    assert f["psm_fdr"]["target_at_q"] == 2 and f["psm_fdr"]["q_threshold"] == 0.01
    assert f["psm_fdr"]["scope"] == "fdr_filtered" and f["psm_fdr"]["method"] == "percolator"

def test_percolator_all_q_above_cutoff_is_zero_not_the_row_count(tmp_path: Path) -> None:
    """91 rows all with q > 0.01 must report qualified count 0, not 91."""
    f = _perc(tmp_path, [0.037037] * 91)
    assert f["psm"]["count"] == 91
    assert f["psm_fdr"]["target_at_q"] == 0

def test_percolator_count_is_not_cut_at_200000_rows(tmp_path: Path) -> None:
    n = 200_050
    f = _perc_rows(tmp_path, [(0.005, "sp|P1|X_HUMAN")] * n)
    assert f["psm_fdr"]["rows"] == n
    assert f["psm_fdr"]["target_at_q"] == n

def test_target_with_rev_inside_the_protein_id_is_not_taken_for_a_decoy(tmp_path: Path) -> None:
    f = _legacy_psm_facts(tmp_path, [(0.005, "protein_rev_domain"), (0.005, "sp|P1|rev_kinase_HUMAN"),
                                     (0.005, "rev_P1"), (0.005, "rev_P1,rev_P2"),
                                     (0.005, "rev_P1,sp|P2|X_HUMAN")])
    # only the two ids that are decoys by prefix (every protein of the row) drop out
    assert f["psm_fdr"]["target_at_q"] == 3
    assert f["psm_fdr"]["decoy"] == 2 and f["psm_fdr"]["target"] == 3

def test_percolator_target_table_gives_no_decoy_numbers(tmp_path: Path) -> None:
    """target_psms.tsv holds no decoy rows by definition: `decoy: 0` read as 'the library had no
    decoys' or 'FDR is 0'. Declared `by: none`, the fact says so instead of reporting a zero."""
    f = _perc_rows(tmp_path, [(0.005, "sp|P1|X_HUMAN"), (0.5, "sp|P2|X_HUMAN")])
    p = f["psm_fdr"]
    assert p["target_at_q"] == 1 and p["rows"] == 2 and p["decoy_status"] == "not_in_product"
    assert not {"decoy", "target", "fdr_estimate", "decoy_at_q"} & set(p)

def test_percolator_table_without_q_column_is_not_reported_as_ok(tmp_path: Path) -> None:
    (tmp_path / "target_psms.tsv").write_text("PSMId\tscore\tpeptide\tproteinIds\ns.1\t0\tK.A.R\tP1\n")
    f = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert "psm_fdr" not in f and f["facts_status"] != "ok"

def test_percolator_zero_byte_table_is_not_reported_as_ok(tmp_path: Path) -> None:
    (tmp_path / "target_psms.tsv").write_text("")
    f = compute_facts(TOOL_SPECS["percolator"], output_files=_outputs("percolator", tmp_path),
                      input_paths=(), params={"only_psms": True})
    assert "psm_fdr" not in f and f["facts_status"] != "ok"

def test_percolator_header_only_table_is_a_real_zero(tmp_path: Path) -> None:
    f = _perc_rows(tmp_path, [])
    assert f["psm_fdr"]["target_at_q"] == 0 and f["facts_status"] == "ok"
