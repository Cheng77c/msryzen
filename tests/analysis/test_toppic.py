from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_toppic_results
from tests.analysis._helpers import has_metric, metric_value, metrics_by_id

# ---------------------------------------------------------------------------
# Minimal synthetic TSV
# ---------------------------------------------------------------------------

_HEADER_COLS = "\t".join([
    "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
    "Retention time", "Charge", "Precursor mass", "Adjusted precursor mass",
    "Protein accession", "Protein description", "First residue", "Last residue",
    "Proteoform", "Proteoform mass", "Protein N-terminal form",
    "Unexpected modifications", "Proteoform ID",
    "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
])

_TARGET_ROW = "\t".join([
    "/data/st.msalign", "0", "0", "ETD", "1",
    "1.0", "10", "10000.0", "10001.0",
    "PROT_A", "Protein Alpha", "1", "100",
    "MPEPTIDE", "10001.0", "M-acetylation",
    "0", "PF_1",
    "1e-15", "0.001", "0.005",
])

_DECOY_ROW = "\t".join([
    "/data/st.msalign", "1", "1", "ETD", "2",
    "1.5", "8", "8000.0", "8001.0",
    "DECOY_PROT_X", "Decoy Protein X", "1", "80",
    "MPEPTIDE", "8001.0", "M-acetylation",
    "1", "PF_DECOY",
    "0.5", "0.5", "0.6",
])

_MINIMAL_TSV = f"""\
**** Parameters ****
Search type:              TARGET+DECOY
Error tolerance for matching masses: 15 ppm
Maximum number of unexpected modifications: 1
Spectrum-level cutoff type: FDR
**** Parameters ****

{_HEADER_COLS}
{_TARGET_ROW}
{_DECOY_ROW}
"""

_EVALUE_HEADER_COLS = "\t".join([
    "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
    "Retention time", "#peaks", "Charge", "Precursor mass", "Adjusted precursor mass",
    "Proteoform ID", "Feature intensity", "Feature score", "Feature apex time",
    "#Protein hits", "Protein accession", "Protein description", "First residue", "Last residue",
    "Special amino acids", "Proteoform", "Proteoform mass", "Protein N-terminal form",
    "#unexpected modifications", "#variable PTMs", "MIScore", "#matched peaks",
    "#matched fragment ions", "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
])

_EVALUE_ROW_1 = "\t".join([
    "/data/st.msalign", "0", "250", "CID", "518",
    "1074.85", "32", "12", "6250.53049", "6250.58049",
    "0", "3.620e+09", "56.043624", "899.75",
    "1", "sp|P62892|RL39_MOUSE", "RL39_MOUSE description",
    "1", "51", "",
    ".(MSSHKTFR)[-152.0700]IKRFLAKKQKQNRPIPQWIRMKTGNKIRYNSKRRHWRRTKLGL.", "6250.58049", "NONE",
    "1", "0", "-", "5", "5", "7.76848e-05", "-", "-",
])

_EVALUE_ROW_2 = "\t".join([
    "/data/st.msalign", "1", "336", "CID", "690",
    "1416.11", "20", "11", "6410.5187", "6410.5537",
    "2", "6.123e+06", "-1000", "1419.75",
    "1", "sp|P02319|HSP1_MOUSE", "HSP1 description",
    "4", "50", "",
    "R.YRCCRSKS(...)RSYTIRCKK.Y", "6410.5537", "NONE",
    "1", "0", "-", "6", "5", "0.00697837396", "-", "-",
])

_EVALUE_ROW_3 = "\t".join([
    "/data/st.msalign", "2", "374", "CID", "766",
    "1575.17", "27", "11", "6393.58564", "6393.58564",
    "1", "1.135e+08", "52.6863869", "1537.64",
    "1", "sp|P02319|HSP1_MOUSE", "HSP1 description",
    "4", "50", "",
    "R.YRCCRSKS(...)RSYTIRCKK.Y", "6393.58564", "NONE",
    "1", "0", "-", "9", "7", "0.000771759054", "-", "-",
])

_EVALUE_TSV = f"""\
**** Parameters ****
Search type:              TARGET
Error tolerance for matching masses: 22.5 ppm
Maximum number of unexpected modifications: 1
Spectrum-level cutoff type: EVALUE
Spectrum-level cutoff value: 0.01
Proteoform-level cutoff type: EVALUE
Proteoform-level cutoff value: 0.01
**** Parameters ****

{_EVALUE_HEADER_COLS}
{_EVALUE_ROW_1}
{_EVALUE_ROW_2}
{_EVALUE_ROW_3}
"""


@pytest.fixture
def minimal_tsv(tmp_path: Path) -> Path:
    f = tmp_path / "prsm_single.tsv"
    f.write_text(_MINIMAL_TSV)
    return f


@pytest.fixture
def evalue_tsv(tmp_path: Path) -> Path:
    f = tmp_path / "prsm_single_evalue.tsv"
    f.write_text(_EVALUE_TSV)
    return f


# ---------------------------------------------------------------------------
# Unit tests (synthetic fixture)
# ---------------------------------------------------------------------------

def test_params_parsed_into_raw_params(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    assert r.error is None
    p = r.raw_params["toppic_params"]
    assert p["search_type"] == "TARGET+DECOY"
    assert p["error_tol_ppm"] == pytest.approx(15.0)
    assert p["num_shift"] == 1
    assert p["cutoff_type"] == "FDR"


def test_prsm_total(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    # total includes only target rows; decoy is skipped per analyzer contract
    assert metric_value(r, "prsm_total") == 1


def test_prsm_pass_count(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    # only target row passes Q <= 0.01
    assert metric_value(r, "prsm_pass_count") == 1


def test_evalue_summary_is_string(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    summary = metric_value(r, "prsm_evalue_summary")
    assert summary is not None
    assert "min/p5/p50/p95/max" in summary


def test_top_proteins_excludes_decoy(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    top = metric_value(r, "top_proteins_by_prsm")
    assert top is not None
    accs = [p["accession"] for p in top]
    assert all(not a.startswith("DECOY_") for a in accs)


def test_file_not_found() -> None:
    r = analyze_toppic_results("/nonexistent/path.tsv")
    assert r.error is not None


def test_evalue_cutoff_counts_evalue_passing_rows(evalue_tsv: Path) -> None:
    r = analyze_toppic_results(str(evalue_tsv))
    assert r.error is None
    assert r.raw_params["toppic_params"]["spectrum_cutoff_type"] == "EVALUE"
    assert metric_value(r, "prsm_pass_count") == 3
    assert metric_value(r, "protein_pass_count") == 2


def test_precursor_correction_emitted_on_drift(tmp_path: Path) -> None:
    """Verify the precursor_correction_ppm metric captures large drifts even
    though we no longer emit a SYSTEMATIC_MASS_SHIFT warning."""
    cols = "\t".join([
        "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
        "Retention time", "Charge", "Precursor mass", "Adjusted precursor mass",
        "Protein accession", "Protein description", "First residue", "Last residue",
        "Proteoform", "Proteoform mass", "Protein N-terminal form",
        "Unexpected modifications", "Proteoform ID",
        "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
    ])
    row = "\t".join([
        "/data/st.msalign", "0", "0", "HCD", "1",
        "1.0", "10", "10000.0", "10030.0",
        "PROT_A", "Protein Alpha", "1", "100",
        "MPEPTIDE", "10030.0", "NONE",
        "0", "PF_1",
        "1e-8", "-", "-",
    ])
    path = tmp_path / "shift.tsv"
    path.write_text(
        "\n".join([
            "**** Parameters ****",
            "Search type: TARGET",
            "Error tolerance for matching masses: 15 ppm",
            "Maximum number of unexpected modifications: 1",
            "Spectrum-level cutoff type: EVALUE",
            "Spectrum-level cutoff value: 0.01",
            "Proteoform-level cutoff type: EVALUE",
            "Proteoform-level cutoff value: 0.01",
            "**** Parameters ****",
            "",
            cols,
            row,
        ]) + "\n"
    )
    r = analyze_toppic_results(str(path))
    assert metric_value(r, "precursor_correction_mean_ppm") == pytest.approx(3000.0, abs=0.1)


# ---------------------------------------------------------------------------
# Integration test (real demo data)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_toppic_demo(demo_toppic_prsm_single: Path) -> None:
    r = analyze_toppic_results(str(demo_toppic_prsm_single))
    assert r.error is None
    by_id = metrics_by_id(r)
    # demo fixture has 134 target rows
    assert by_id["prsm_total"].value == 134
    assert r.raw_params["toppic_params"]["search_type"] == "TARGET+DECOY"
    assert by_id["prsm_pass_count"].value > 0
    assert isinstance(by_id["top_proteins_by_prsm"].value, list)


def test_result_contains_profile_no_ptm(tmp_path: Path) -> None:
    tsv = tmp_path / "r.tsv"
    tsv.write_text(_MINIMAL_TSV, encoding="utf-8")
    out = analyze_toppic_results(str(tsv))
    assert out.profile.get("ptm_mode") == "no_ptm"


def test_result_contains_profile_ptm_light(tmp_path: Path) -> None:
    mod_line = "Common modification file name:              \t/data/mods.txt\n"
    tsv_text = _MINIMAL_TSV.replace(
        "**** Parameters ****\n\n",
        f"{mod_line}**** Parameters ****\n\n",
        1,
    )
    tsv = tmp_path / "r.tsv"
    tsv.write_text(tsv_text, encoding="utf-8")
    out = analyze_toppic_results(str(tsv))
    assert out.profile.get("ptm_mode") == "ptm_light"


def test_profile_override_forces_profile(tmp_path: Path) -> None:
    tsv = tmp_path / "r.tsv"
    tsv.write_text(_MINIMAL_TSV, encoding="utf-8")
    out = analyze_toppic_results(str(tsv), profile_override="ptm_heavy")
    assert out.profile.get("ptm_mode") == "ptm_heavy"


def test_top_proteins_limit(tmp_path: Path) -> None:
    tsv = tmp_path / "r.tsv"
    tsv.write_text(_MINIMAL_TSV, encoding="utf-8")
    out = analyze_toppic_results(str(tsv), top_proteins_limit=5)
    top = metric_value(out, "top_proteins_by_prsm")
    assert len(top) <= 5


def test_quality_metric_constraints_fdr_mode(minimal_tsv: Path) -> None:
    r = analyze_toppic_results(str(minimal_tsv))
    by_id = metrics_by_id(r)
    assert by_id["prsm_pass_count"].constraint == {"fdr": 0.01, "level": "spectrum"}
    assert by_id["protein_pass_count"].constraint == {"fdr": 0.01, "level": "spectrum"}
    assert by_id["proteoform_pass_count"].constraint == {"fdr": 0.01, "level": "proteoform"}
    assert by_id["prsm_total"].constraint is None
    assert by_id["prsm_evalue_summary"].constraint is None
    assert by_id["top_proteins_by_prsm"].constraint is None


def test_quality_metric_constraints_evalue_mode_and_yield(evalue_tsv: Path) -> None:
    r = analyze_toppic_results(str(evalue_tsv), mzml_ms2_count=100)
    by_id = metrics_by_id(r)
    assert by_id["prsm_pass_count"].constraint == {"evalue": 0.01, "level": "spectrum"}
    assert by_id["protein_pass_count"].constraint == {"evalue": 0.01, "level": "spectrum"}
    assert by_id["proteoform_pass_count"].constraint == {"evalue": 0.01, "level": "proteoform"}
    assert by_id["prsm_yield_ratio"].constraint == {"evalue": 0.01, "level": "spectrum"}
    assert by_id["prsm_total"].constraint is None
    assert by_id["proteoform_per_prsm_ratio"].constraint is None
