"""Per-suite tests split from tests/service/test_facts.py."""
from __future__ import annotations

import shutil
from pathlib import Path

from tests.service.test_facts import REPO, _outputs
from topdown_agent.service.facts import compute_facts
from topdown_agent.service.specs import TOOL_SPECS


def test_toppic_counts_its_own_prsm_table(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    prsm = tmp_path / "x_toppic_prsm.tsv"
    shutil.copy(src, prsm)
    f = compute_facts(TOOL_SPECS["toppic"], output_files=(str(prsm),), input_paths=(), params={})
    assert f["identifications"]["count"] == 14 and f["identifications"]["proteins"] == 4

def test_zero_spectra_is_a_fact_not_a_failure(tmp_path: Path) -> None:
    (tmp_path / "s_ms2.msalign").write_text("")
    f = compute_facts(TOOL_SPECS["topfd"], output_files=_outputs("topfd", tmp_path), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["spectra"]["count"] == 0

def test_toppic_proteoforms_counted_from_the_proteoform_table(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform.tsv").write_text(
        header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\nx\t3\tP3\nx\t4\tP3\n")
    (tmp_path / "x_toppic_proteoform_single.tsv").write_text(header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\n")
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path), input_paths=(), params={})
    assert f["identifications"]["count"] == 14 and f["identifications"]["proteins"] == 4
    assert f["identifications"]["file"].endswith("x_toppic_prsm.tsv")
    assert "_toppic_prsm.tsv" in f["identifications"]["basis"]
    assert f["proteoforms"]["count"] == 3 and f["proteoforms"]["proteins"] == 2
    assert f["proteoforms"]["file"].endswith("x_toppic_proteoform_single.tsv")
    assert "_toppic_proteoform_single.tsv" in f["proteoforms"]["basis"]
    assert "蛋白形式" in f["proteoforms"]["basis"]

def test_toppic_legacy_without_single_omits_proteoforms(tmp_path: Path) -> None:
    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform.tsv").write_text(header + "x\t0\tP1\nx\t1\tP1\nx\t2\tP2\n")
    f = compute_facts(TOOL_SPECS["toppic"], output_files=_outputs("toppic", tmp_path), input_paths=(), params={})
    assert f["facts_status"] == "ok" and f["identifications"]["count"] == 14
    assert "proteoforms" not in f

def test_identifications_basis_comes_from_tool_yaml_with_generic_fallback(tmp_path: Path) -> None:
    from dataclasses import replace

    from topdown_agent.service.declarative import contract_facts

    src = REPO / "tests/fixtures/seed_cases/toppic-index-race/reference/healthy_prsm.tsv"
    shutil.copy(src, tmp_path / "x_toppic_prsm.tsv")
    header = "Data file name\tPrsm ID\tProtein accession\n"
    (tmp_path / "x_toppic_proteoform_single.tsv").write_text(header + "x\t0\tP1\n")
    out = _outputs("toppic", tmp_path)
    default_pf = compute_facts(TOOL_SPECS["toppic"], output_files=out, input_paths=(), params={})["proteoforms"]
    assert default_pf["basis"] == TOOL_SPECS["toppic"].facts["proteoforms"]["basis"]
    custom = replace(TOOL_SPECS["toppic"], facts={
        **TOOL_SPECS["toppic"].facts,
        "proteoforms": {**TOOL_SPECS["toppic"].facts["proteoforms"], "basis": "custom yaml basis"},
    })
    got_custom = compute_facts(custom, output_files=out, input_paths=(), params={})
    assert got_custom["proteoforms"]["basis"] == "custom yaml basis"
    no_basis_conf = {k: v for k, v in TOOL_SPECS["toppic"].facts["proteoforms"].items() if k != "basis"}
    no_basis = replace(TOOL_SPECS["toppic"], facts={**TOOL_SPECS["toppic"].facts, "proteoforms": no_basis_conf})
    got = compute_facts(no_basis, output_files=out, input_paths=(), params={})
    assert got["proteoforms"]["basis"].startswith("各匹配表的数据行数（不含表头与空行）")
    declared = contract_facts({"contract": {"facts": {
        "identifications": {"output_type": "ic_tsv", "parser": "ic_tsv",
                            "pattern": "*_IcTarget.tsv", "basis": "custom"}
    }}})
    assert declared["identifications"]["basis"] == "custom"
