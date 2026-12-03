"""Tests for ``analyze_mspathfindert_results`` — Informed Proteomics ID analyzer."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_mspathfindert_results
from topdown_agent.analysis.mspathfindert import (
    FDR_STATUS_NO_RESULTS,
    FDR_STATUS_TARGET_DECOY_MERGED,
    FDR_STATUS_TARGET_ONLY,
)
from tests.analysis._helpers import has_metric, metric_value, metrics_by_id


_HEADER = (
    "Scan\tPre\tSequence\tPost\tModifications\tComposition\tProteinName\t"
    "ProteinDesc\tProteinLength\tStart\tEnd\tCharge\tMostAbundantIsotopeMz\t"
    "Mass\tMs1Features\t#MatchedFragments\tProbability\tSpecEValue\tEValue"
)
_HEADER_TDA = _HEADER + "\tQValue\tPepQValue"


def _row(
    scan: int,
    protein: str,
    charge: int,
    sev: float,
    qv: float | None = None,
    *,
    modifications: str = "",
    matched_frag: int = 10,
    probability: float = 0.99,
    ms1_features: int = 1,
    start: int = 10,
    end: int = 20,
    protein_length: int = 100,
) -> str:
    base = (
        f"{scan}\tA\tACDEFGHIK\tA\t{modifications}\tC1H1N1\t{protein}\tdescription\t"
        f"{protein_length}\t{start}\t{end}\t{charge}\t500.0\t1500.0\t{ms1_features}\t"
        f"{matched_frag}\t{probability}\t{sev}\t{sev * 10}"
    )
    if qv is not None:
        base += f"\t{qv}\t{qv}"
    return base


def _write_target(out: Path, stem: str, rows: list[str]) -> None:
    p = out / f"{stem}_IcTarget.tsv"
    p.write_text(_HEADER + "\n" + "\n".join(rows) + "\n")


def _write_tda(out: Path, stem: str, rows: list[str]) -> None:
    p = out / f"{stem}_IcTda.tsv"
    p.write_text(_HEADER_TDA + "\n" + "\n".join(rows) + "\n")


# ── happy path: _IcTda exists ────────────────────────────────────────────────


def test_ictda_pass_with_qvalue_cutoff(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.005),
        _row(300, "sp|P03|HUMAN", 4, 1e-2, qv=0.05),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert r.error is None
    assert r.file_type == "ictda"
    assert metric_value(r, "prsm_total") == 3
    assert metric_value(r, "prsm_pass_count") == 2
    assert metric_value(r, "unique_proteins_total") == 3
    assert metric_value(r, "unique_proteins_pass") == 2
    assert r.profile["fdr_status"] == FDR_STATUS_TARGET_DECOY_MERGED


def test_zero_pass_does_not_raise(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-2, qv=0.5),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert r.error is None
    assert metric_value(r, "prsm_pass_count") == 0


def test_zero_total_emits_no_results_status(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert metric_value(r, "prsm_total") == 0
    assert r.profile["fdr_status"] == FDR_STATUS_NO_RESULTS


# ── fallback: _IcTda missing → _IcTarget only ────────────────────────────────


def test_fallback_to_ictarget_when_tda_missing(tmp_path: Path) -> None:
    _write_target(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10),
        _row(200, "sp|P02|HUMAN", 7, 1e-5),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert r.file_type == "ictarget_only"
    assert metric_value(r, "prsm_total") == 2
    assert r.profile["fdr_status"] == FDR_STATUS_TARGET_ONLY


def test_no_result_files_returns_error(tmp_path: Path) -> None:
    r = analyze_mspathfindert_results(str(tmp_path), "missing")
    assert r.error is not None


# ── new fields exercised: probability / matched fragments / coverage ─────────


def test_probability_and_matched_fragments_emitted(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001,
             probability=0.95, matched_frag=12),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.005,
             probability=0.88, matched_frag=8),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert metric_value(r, "probability_median") is not None
    assert metric_value(r, "matched_fragments_median") is not None


def test_sequence_coverage_median_emitted(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001,
             start=10, end=29, protein_length=100),  # coverage = 20/100 = 0.2
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert metric_value(r, "sequence_coverage_median") == pytest.approx(0.20, abs=1e-4)


def test_top_modifications_emitted(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001,
             modifications="Acetyl 1;Phospho 5"),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.005,
             modifications="Phospho 8"),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    mods = metric_value(r, "top_modifications")
    assert mods is not None
    assert mods.get("Phospho", 0) == 2
    assert mods.get("Acetyl", 0) == 1


def test_ms1_features_per_prsm_median_emitted(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001, ms1_features=3),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.005, ms1_features=2),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    assert metric_value(r, "ms1_features_per_prsm_median") is not None


def test_charge_summary_emitted(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.005),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    summary = metric_value(r, "precursor_charge_summary")
    assert summary is not None
    assert summary["min"] == 5
    assert summary["max"] == 7
    assert summary["n_unique"] == 2


# ── integration with real PoC outputs ────────────────────────────────────────


def test_real_poc_outputs_analyzed_correctly() -> None:
    """If PoC outputs still on disk from earlier wine run, exercise live data."""
    poc_dir = Path("/tmp/ip_wine_test")
    if not (poc_dir / "test_IcTarget.tsv").exists():
        pytest.skip("PoC outputs not available")
    r = analyze_mspathfindert_results(str(poc_dir), "test")
    assert metric_value(r, "prsm_total") >= 1


def test_ictda_declares_qvalue_constraint_and_context_metrics_are_null(tmp_path: Path) -> None:
    _write_tda(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10, qv=0.001),
        _row(200, "sp|P02|HUMAN", 7, 1e-5, qv=0.02),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    by_id = metrics_by_id(r)
    assert by_id["prsm_pass_count"].constraint == {"fdr": 0.01, "level": "prsm"}
    assert by_id["unique_proteins_pass"].constraint == {"fdr": 0.01, "level": "prsm"}
    assert by_id["prsm_total"].constraint is None
    assert by_id["unique_proteins_total"].constraint is None
    assert by_id["speceval_summary"].constraint is None


def test_ictarget_only_leaves_constraints_null(tmp_path: Path) -> None:
    _write_target(tmp_path, "sample", [
        _row(100, "sp|P01|HUMAN", 5, 1e-10),
        _row(200, "sp|P02|HUMAN", 7, 1e-5),
    ])
    r = analyze_mspathfindert_results(str(tmp_path), "sample", qvalue_cutoff=0.01)
    by_id = metrics_by_id(r)
    assert by_id["prsm_pass_count"].constraint is None
    assert by_id["unique_proteins_pass"].constraint is None
    assert by_id["prsm_total"].constraint is None
