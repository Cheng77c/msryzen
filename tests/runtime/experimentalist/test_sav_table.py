"""Tests for offline single amino acid variant (SAV) mass-shift annotation."""
from __future__ import annotations

import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest


def _sav():
    return importlib.import_module("topdown_agent.runtime.experimentalist.sav_table")


def test_sav_table_covers_all_directed_aa_pairs_with_accurate_deltas() -> None:
    sav = _sav()
    assert len(sav.AA_MONOISOTOPIC_MASSES) == 20
    assert len(sav.SAV_DELTA_MASSES) == 20 * 19
    assert sav.SAV_DELTA_MASSES[("G", "A")] == pytest.approx(14.015650, abs=1e-4)
    assert sav.SAV_DELTA_MASSES[("D", "E")] == pytest.approx(14.015650, abs=1e-4)
    assert sav.SAV_DELTA_MASSES[("E", "D")] == pytest.approx(-14.015650, abs=1e-4)
    assert sav.SAV_DELTA_MASSES[("G", "S")] == pytest.approx(30.010565, abs=1e-4)
    assert sav.SAV_DELTA_MASSES[("G", "W")] == pytest.approx(129.057849, abs=1e-4)


def test_plus_14_lists_methylation_ambiguity_and_sav_candidates() -> None:
    sav = _sav()
    ann = sav.annotate_mass_shift(14.0157, tolerance_da=0.02, count=5)
    labels = {m.label for m in ann.substitutions}
    assert {"G→A", "D→E", "S→T", "N→Q", "V→I", "V→L"} <= labels
    ptm_names = {p.name.lower() for p in ann.ptm_ambiguities}
    ptm_ids = {p.ptm_id for p in ann.ptm_ambiguities}
    assert "methyl" in ptm_ids or any("methyl" in n for n in ptm_names)
    assert ann.status == "未经验证"


def test_outside_tolerance_does_not_match() -> None:
    sav = _sav()
    near_miss = {m.label for m in sav.match_substitutions(14.0360, tolerance_da=0.02)}
    assert "G→A" not in near_miss
    assert sav.match_substitutions(14.0157, tolerance_da=0.00001) == ()
    assert sav.match_substitutions(12.5000, tolerance_da=0.02) == ()
    assert sav.match_substitutions(200.0, tolerance_da=0.02) == ()


def test_no_position_matches_all_and_residues_filter_narrows_candidates() -> None:
    sav = _sav()
    all_matches = sav.match_substitutions(14.0157, tolerance_da=0.02, residues=None)
    filtered = sav.match_substitutions(14.0157, tolerance_da=0.02, residues=("G", "K"))
    assert len(all_matches) >= 6
    assert [m.label for m in filtered] == ["G→A"]


def test_extract_shift_intervals_from_tsv(tmp_path: Path) -> None:
    sav = _sav()
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession",
        "Database protein sequence", "Proteoform",
        "Unexpected modifications", "Proteoform-level Q-value",
    ])
    rows = [
        cols,
        "f\t1\tP1\tMKDALGG\tM.K(DA)[+14.0157]LGG\t+14.0157:[3-4]\t0.0",
        "f\t2\tP2\tMKSTGG\tM.KSTGG\t+30.0106:[5]\t0.0",
        "f\t3\tDECOY_P3\tMKGGGG\tM.K(GGGG)[+14.0157]\t+14.0157:[3-6]\t0.0",
    ]
    tsv = tmp_path / "pf.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    intervals = sav.extract_shift_intervals_from_tsv(tsv, roots=(tmp_path,))
    obs_14 = [res for m, res in intervals if abs(m - 14.0157) <= 0.02]
    obs_30 = [res for m, res in intervals if abs(m - 30.0106) <= 0.02]
    assert obs_14 and obs_14[0] == frozenset({"D", "A"})
    assert obs_30 and obs_30[0] == frozenset({"G"})


def test_format_sav_annotations_marks_unverified_and_ambiguity() -> None:
    sav = _sav()
    text = sav.format_sav_annotations([(14.0157, 4), (30.0106, 3)])
    assert "G→A" in text and "D→E" in text
    assert "Methylation" in text
    assert "G→S" in text
    assert "无位置信息" in text
    assert "未经验证" in text
    assert sav.format_sav_annotations([]) == ""


def test_unexplained_clusters_retains_dictionary_ptm_overlaps() -> None:
    sav = _sav()
    st = SimpleNamespace(
        metric_history={
            "_shift_masses": [14.0157, 14.0157, 14.0157, 14.0157, 15.9949, 15.9950, 15.9948, 15.9949],
        },
    )
    clusters = sav.unexplained_clusters(st)
    masses = [m for m, _ in clusters]
    assert any(abs(m - 14.0157) <= 0.02 for m in masses)
    assert any(abs(m - 15.9949) <= 0.02 for m in masses)
    text = sav.format_sav_annotations(clusters)
    assert "Methylation" in text and "G→A" in text and "D→E" in text
    assert "Oxidation" in text and "F→Y" in text and "A→S" in text
    assert "同质量歧义" in text
    assert "未经验证" in text


def test_all_k_interval_omits_sav_without_unpositioned_fallback() -> None:
    sav = _sav()
    assert sav.format_sav_annotations([(30.0106, 4)], observations=[(30.0106, frozenset({"K"}))]) == ""


def test_bracketed_modifications_stripped_before_residue_extraction(tmp_path: Path) -> None:
    sav = _sav()
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession",
        "Database protein sequence", "Proteoform",
        "Unexpected modifications", "Proteoform-level Q-value",
    ])
    rows = [
        cols,
        "f\t1\tP1\tMKKA\tM.(K[Acetyl]K)[+30.0106]A.R\t-\t0.0",
        "f\t2\tP2\tMKKA\tM.K[Acetyl]KA.R\t+30.0106:[2-3]\t0.0",
        "f\t3\tP3\tMK[Acetyl]KA\tM.K[Acetyl]KA.R\t+14.0157:[3-4]\t0.0",
    ]
    tsv = tmp_path / "bracket_mods.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    intervals = sav.extract_shift_intervals_from_tsv(tsv, roots=(tmp_path,))
    obs_30 = [res for m, res in intervals if abs(m - 30.0106) <= 0.02]
    assert len(obs_30) == 2
    assert all(res == frozenset({"K"}) for res in obs_30)
    obs_14 = [res for m, res in intervals if abs(m - 14.0157) <= 0.02]
    assert obs_14 and obs_14[0] == frozenset({"K", "A"})
    assert sav.format_sav_annotations([(30.0106, 4)], observations=intervals) == ""
    assert sav.match_substitutions(30.0106, tolerance_da=0.02, residues="K[Acetyl]K") == ()


def test_unexplained_clusters_excludes_isotope_shifts_and_keeps_sav_shifts() -> None:
    sav = _sav()
    masses = [-0.99] * 5 + [1.00235] * 4 + [-2.0047] * 4 + [-76.03] * 11
    clusters = sav.unexplained_clusters(SimpleNamespace(metric_history={"_shift_masses": masses}))
    assert clusters == ((-76.03, 11),)

    text = "累计搜索报告 16 个未知质量偏移。反复出现但无法解释的质量：-0.9900×5、-76.0300×11。"
    text_clusters = sav.unexplained_clusters(SimpleNamespace(metric_history={"_shift_evidence": text}))
    assert len(text_clusters) == 1
    assert text_clusters[0][0] == pytest.approx(-76.03)
    assert text_clusters[0][1] == 11
