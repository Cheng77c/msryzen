"""Per-suite tests split from tests/service/test_facts_v2.py."""
from __future__ import annotations

import shutil
from pathlib import Path

from tests.service.test_facts import _outputs
from tests.service.test_facts_v2 import PRSM
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_toppic_counts_the_main_table_not_the_single_variant(tmp_path: Path) -> None:
    # The real PrSM table (14 PrSMs, 4 proteins) written as the main table and again as _single.
    for name in ("a_toppic_prsm.tsv", "a_toppic_prsm_single.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                      input_paths=(), params={})
    ident = f["identifications"]
    assert (ident["count"], ident["proteins"]) == (14, 4)
    assert ident["file"].endswith("a_toppic_prsm.tsv") and "files" not in ident
    assert ident["coverage"]["files_read"] == 1 and ident["coverage"]["rows_read"] == 14

def test_toppic_main_table_is_found_even_when_the_single_one_sorts_first(tmp_path: Path) -> None:
    for name in ("a_toppic_prsm_single.tsv", "b_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    out = _outputs("toppic", tmp_path)
    assert out[0].endswith("a_toppic_prsm_single.tsv")        # the order the tool left them in
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=out, input_paths=(),
                          params={})["identifications"]
    assert ident["file"].endswith("b_toppic_prsm.tsv") and ident["count"] == 14

def test_toppic_two_samples_are_summed_and_proteins_are_a_union(tmp_path: Path) -> None:
    for name in ("a_toppic_prsm.tsv", "b_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / name)
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                          input_paths=(), params={})["identifications"]
    assert ident["count"] == 28 and ident["proteins"] == 4          # same 4 proteins in both
    assert {v["count"] for v in ident["per_file"].values()} == {14}
    assert ident["coverage"]["files_read"] == 2 and ident["coverage"]["rows_read"] == 28

def test_features_no_longer_count_blank_lines(tmp_path: Path) -> None:
    """v1 changed deliberately (design 2.9): `lines - 1` counted blank lines; now data rows only."""
    (tmp_path / "s_ms1.feature").write_text("ID\tMass\n1\t1000\n\n2\t2000\n\n")
    f = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path),
                      input_paths=(), params={})
    assert "features" in f and f["features"]["count"] == 2

def test_spectra_of_several_inputs_are_summed(tmp_path: Path) -> None:
    """v1 changed deliberately (G4-1 de-dup basis): the first msalign file only -> all of them."""
    (tmp_path / "a_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 3)
    (tmp_path / "b_ms2.msalign").write_text("BEGIN IONS\nEND IONS\n" * 2)
    sp = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path),
                       input_paths=(), params={})["spectra"]
    assert sp["count"] == 5 and sorted(sp["files"].values()) == [2, 3]

def test_identifications_of_several_samples_are_summed(tmp_path: Path) -> None:
    for n in ("a_toppic_prsm.tsv", "b_toppic_prsm.tsv", "c_toppic_prsm.tsv"):
        shutil.copy(PRSM, tmp_path / n)
    ident = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path),
                          input_paths=(), params={})["identifications"]
    assert ident["count"] == 42 and ident["proteins"] == 4
