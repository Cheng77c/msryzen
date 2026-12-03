from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_toppic_proteoforms
from tests.analysis._helpers import metric_value, metrics_by_id

# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------

_COLS = "\t".join([
    "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
    "Retention time", "#peaks", "Charge", "Precursor mass", "Adjusted precursor mass",
    "Proteoform ID", "Feature intensity", "Feature score", "Feature apex time",
    "#Protein hits", "Protein accession", "Protein description",
    "First residue", "Last residue", "Special amino acids",
    "Proteoform", "Proteoform mass", "Protein N-terminal form",
    "#unexpected modifications", "#variable PTMs", "MIScore",
    "#matched peaks", "#matched fragment ions",
    "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
])


def _target_row(prsm_id, acc, ev, q_pf, nterm="NONE", n_unexp=0,
                adj_mass=10001.0, pf_mass=10001.0):
    return "\t".join([
        "/data/st.msalign", str(prsm_id), str(prsm_id), "ETD",
        str(prsm_id * 2), "10.0", "50", "10",
        str(pf_mass), str(adj_mass),
        str(prsm_id), "1e8", "55.0", "10.0",
        "1", acc, f"Protein {acc}",
        "1", "100", "",
        "MPEPTIDE", str(pf_mass), nterm,
        str(n_unexp), "0", "-", "20", "15",
        str(ev), "0.0", str(q_pf),
    ])


_MINIMAL_TSV = f"""\
**** Parameters ****
Search type:              TARGET+DECOY
Error tolerance for matching masses: 15 ppm
Maximum number of unexpected modifications: 1
Spectrum-level cutoff type: FDR
**** Parameters ****

{_COLS}
{_target_row(2, "PROT_A", "1e-15", "0.0", nterm="NONE",         n_unexp=0)}
{_target_row(3, "PROT_B", "5e-3",  "0.0", nterm="NME",          n_unexp=1)}
{_target_row(4, "PROT_A", "0.2",   "0.5", nterm="NONE",         n_unexp=0)}
"""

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

{_COLS}
{_target_row(2, "PROT_A", "7.7e-05", "-", nterm="NONE", n_unexp=1, adj_mass=10001.0, pf_mass=10001.0)}
{_target_row(3, "PROT_B", "6.9e-03", "-", nterm="NME", n_unexp=1, adj_mass=10002.0, pf_mass=10002.0)}
{_target_row(4, "PROT_A", "0.2", "-", nterm="NONE", n_unexp=0, adj_mass=10003.0, pf_mass=10003.0)}
"""


@pytest.fixture
def minimal_proteoform_tsv(tmp_path: Path) -> Path:
    f = tmp_path / "proteoform_single.tsv"
    f.write_text(_MINIMAL_TSV)
    return f


@pytest.fixture
def evalue_proteoform_tsv(tmp_path: Path) -> Path:
    f = tmp_path / "proteoform_single_evalue.tsv"
    f.write_text(_EVALUE_TSV)
    return f


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_proteoform_total(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    assert r.error is None
    # 3 non-decoy rows total
    assert metric_value(r, "proteoform_total") == 3


def test_proteoform_pass_count(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    # rows 0 and 1 pass q_pf <= 0.01
    assert metric_value(r, "proteoform_pass_count") == 2


def test_unique_proteins(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    assert metric_value(r, "unique_proteins_pass") == 2  # PROT_A and PROT_B


def test_evalue_summary_is_string(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    summary = metric_value(r, "proteoform_evalue_summary")
    assert summary is not None
    assert "min/p5/p50/p95/max" in summary


def test_nterm_distribution(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    nterm = metric_value(r, "nterm_form_distribution")
    assert nterm is not None
    assert nterm.get("NONE", 0) == 1
    assert nterm.get("NME", 0) == 1


def test_params_parsed_into_raw_params(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    p = r.raw_params["toppic_params"]
    assert p["search_type"] == "TARGET+DECOY"
    assert p["error_tol_ppm"] == pytest.approx(15.0)


def test_top_proteins_excludes_decoy(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv))
    top = metric_value(r, "top_proteins_by_proteoform_count")
    assert top is not None
    accs = [p["accession"] for p in top]
    assert "PROT_A" in accs
    assert "PROT_B" in accs
    assert all(not a.startswith("DECOY_") for a in accs)


def test_file_not_found() -> None:
    r = analyze_toppic_proteoforms("/nonexistent/path.tsv")
    assert r.error is not None


def test_evalue_cutoff_counts_evalue_passing_proteoforms(evalue_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(evalue_proteoform_tsv))
    assert r.error is None
    assert r.raw_params["toppic_params"]["proteoform_cutoff_type"] == "EVALUE"
    assert metric_value(r, "proteoform_pass_count") == 2
    assert metric_value(r, "unique_proteins_pass") == 2


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_proteoform_demo(demo_toppic_proteoform_single: Path) -> None:
    r = analyze_toppic_proteoforms(str(demo_toppic_proteoform_single))
    assert r.error is None
    by_id = metrics_by_id(r)
    assert by_id["proteoform_total"].value == 53
    assert by_id["proteoform_pass_count"].value > 0
    assert by_id["unique_proteins_pass"].value > 0
    assert "nterm_form_distribution" in by_id
    assert "top_proteins_by_proteoform_count" in by_id
    assert isinstance(by_id["top_proteins_by_proteoform_count"].value, list)
    assert by_id["top_proteins_by_proteoform_count"].value
    assert r.raw_params["toppic_params"]["search_type"] == "TARGET+DECOY"


def test_proteoform_result_contains_profile(tmp_path: Path) -> None:
    tsv = tmp_path / "r.tsv"
    tsv.write_text(_MINIMAL_TSV, encoding="utf-8")
    out = analyze_toppic_proteoforms(str(tsv))
    assert out.profile.get("ptm_mode") == "no_ptm"


def test_proteoform_profile_override(tmp_path: Path) -> None:
    tsv = tmp_path / "r.tsv"
    tsv.write_text(_MINIMAL_TSV, encoding="utf-8")
    out = analyze_toppic_proteoforms(str(tsv), profile_override="ptm_heavy")
    assert out.profile.get("ptm_mode") == "ptm_heavy"


def test_proteoform_metric_constraints_fdr_mode(minimal_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(minimal_proteoform_tsv), mzml_ms2_count=50)
    by_id = metrics_by_id(r)
    assert by_id["proteoform_pass_count"].constraint == {"fdr": 0.01, "level": "proteoform"}
    assert by_id["unique_proteins_pass"].constraint == {"fdr": 0.01, "level": "proteoform"}
    assert by_id["proteoform_yield_ratio"].constraint == {"fdr": 0.01, "level": "proteoform"}
    assert by_id["proteoform_total"].constraint is None
    assert by_id["avg_proteoforms_per_protein"].constraint is None
    assert by_id["nterm_form_distribution"].constraint is None


def test_proteoform_metric_constraints_evalue_mode(evalue_proteoform_tsv: Path) -> None:
    r = analyze_toppic_proteoforms(str(evalue_proteoform_tsv))
    by_id = metrics_by_id(r)
    assert by_id["proteoform_pass_count"].constraint == {"evalue": 0.01, "level": "proteoform"}
    assert by_id["unique_proteins_pass"].constraint == {"evalue": 0.01, "level": "proteoform"}
    assert by_id["proteoform_total"].constraint is None


def _build_full_proteoform_tsv(
    tmp_path: Path,
    *,
    miscore_threshold: str = "0.15",
    name: str = "full_pf.tsv",
) -> Path:
    cols = "\t".join([
        "Data file name", "Prsm ID", "Spectrum ID", "Fragmentation", "Scan(s)",
        "Retention time", "#peaks", "Charge", "Precursor mass", "Adjusted precursor mass",
        "Proteoform ID", "Feature intensity", "Feature score", "Feature apex time",
        "#Protein hits", "Protein accession", "Protein description",
        "First residue", "Last residue", "Special amino acids",
        "Database protein sequence", "Proteoform", "Proteoform mass",
        "Protein N-terminal form", "Previous amino acid", "Next amino acid",
        "# Unexpected modifications", "Unexpected modifications",
        "# Variable PTMs", "MIScore", "#matched peaks", "#matched fragment ions",
        "E-value", "Spectrum-level Q-value", "Proteoform-level Q-value",
    ])

    def row(
        pid: int, acc: str, first: int, last: int, prev_aa: str, next_aa: str,
        nterm: str, n_unexp: int, n_var: int, miscore: str, q_pf: str,
    ) -> str:
        return "\t".join([
            "/data/st.msalign", str(pid), str(pid), "HCD", str(pid * 10), "5.0",
            "40", "8", "10000.0", "10000.0", str(pid), "1e7", "50.0", "5.0",
            "1", acc, f"Protein {acc}", str(first), str(last), "",
            "M" + "A" * 20, "M.AAAA.K", "10000.0", nterm, prev_aa, next_aa,
            str(n_unexp), "+15.9949:[5]" if n_unexp else "-", str(n_var), miscore,
            "20", "15", "1e-10", "0.0", q_pf,
        ])

    lines = [
        "**** Parameters ****",
        "Search type:              TARGET+DECOY",
        "Error tolerance for matching masses: 15 ppm",
        "Localization with MIScore:      YES",
        f"MIScore threshold:              {miscore_threshold}",
        "Proteoform-level cutoff type: FDR",
        "Proteoform-level cutoff value: 0.01",
        "**** Parameters ****",
        "",
        cols,
        # Passing: COMPLETE (both "-" and NME from residue 2 with prev "M")
        row(1, "P1", 1, 21, "-", "-", "NONE", 0, 0, "-", "0.0"),
        row(2, "P2", 2, 21, "M", "-", "NME", 0, 1, "Oxidation:[M10:88.5%]", "0.0"),
        row(3, "P3", 2, 21, "M", "-", "NME_ACETYLATION", 0, 1, "Phospho:[S12:12.0%;T14:5.0%]", "0.005"),
        # Passing: PREFIX mixed row (localized variable PTM + unlocalized unexpected shift)
        row(4, "P4", 1, 15, "-", "K", "M_ACETYLATION", 1, 1, "Acetyl:[K5:90.0%]", "0.0"),
        # Passing: SUFFIX unexpected shift only
        row(5, "P5", 5, 21, "R", "-", "NONE", 1, 0, "-", "0.0"),
        # Passing: INTERNAL pure variable PTM localized by MIScore
        row(6, "P6", 4, 16, "K", "R", "NONE", 0, 1, "0.72", "0.0"),
        # Failing FDR and DECOY: must not be counted
        row(7, "P7", 4, 16, "K", "R", "NONE", 1, 0, "Oxidation:[M5:99.0%]", "0.25"),
        row(8, "DECOY_P8", 1, 21, "-", "-", "NONE", 1, 0, "Oxidation:[M5:99.0%]", "0.0"),
    ]
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_truncation_nterm_and_miscore_counts(tmp_path: Path) -> None:
    tsv = _build_full_proteoform_tsv(tmp_path, miscore_threshold="0.15")
    r = analyze_toppic_proteoforms(str(tsv))
    assert r.error is None
    by_id = metrics_by_id(r)
    assert by_id["proteoform_pass_count"].value == 6
    assert by_id["proteoform_type_distribution"].value == {
        "COMPLETE": 3, "PREFIX": 1, "SUFFIX": 1, "INTERNAL": 1,
    }
    assert by_id["proteoform_type_complete_count"].value == 3
    assert by_id["proteoform_type_prefix_count"].value == 1
    assert by_id["proteoform_type_suffix_count"].value == 1
    assert by_id["proteoform_type_internal_count"].value == 1
    assert by_id["nterm_form_none_count"].value == 3
    assert by_id["nterm_form_nme_count"].value == 1
    assert by_id["nterm_form_nme_acetylation_count"].value == 1
    assert by_id["nterm_form_m_acetylation_count"].value == 1
    assert by_id["modified_proteoform_count"].value == 5
    # P2 and P6 have n_unexp==0 and MIScore >= 0.15; mixed row P4 (n_unexp==1) is excluded.
    assert by_id["miscore_localized_proteoform_count"].value == 2


def test_miscore_threshold_from_header_filters_localized(tmp_path: Path) -> None:
    tsv = _build_full_proteoform_tsv(tmp_path, miscore_threshold="0.80", name="strict_pf.tsv")
    r = analyze_toppic_proteoforms(str(tsv))
    by_id = metrics_by_id(r)
    assert by_id["modified_proteoform_count"].value == 5
    # With threshold 0.80, only P2 (88.5%) passes; P6 (0.72) no longer passes
    assert by_id["miscore_localized_proteoform_count"].value == 1


def test_miscore_excludes_mixed_rows_with_unexpected_shifts(tmp_path: Path) -> None:
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession", "Protein N-terminal form",
        "# Unexpected modifications", "Unexpected modifications", "# Variable PTMs",
        "MIScore", "Proteoform-level Q-value",
    ])
    rows = [
        "**** Parameters ****",
        "MIScore threshold: 0.15",
        "Proteoform-level cutoff type: FDR",
        "Proteoform-level cutoff value: 0.01",
        "**** Parameters ****",
        "",
        cols,
        # Pure variable PTM with passing MIScore -> localized
        "d\t1\tP_VAR\tNONE\t0\t-\t1\tOxidation:[M5:95.0%]\t0.0",
        # Mixed row: passing variable MIScore plus 1 unexpected shift -> NOT localized
        "d\t2\tP_MIXED\tNONE\t1\t+30.0106:[2]\t1\tAcetyl:[K5:95.0%]\t0.0",
        # Unexpected shift only even with synthetic score -> NOT localized
        "d\t3\tP_UNEXP\tNONE\t1\t+14.0157:[3]\t0\tShift:[K2:95.0%]\t0.0",
        # Pure variable PTM below threshold -> NOT localized
        "d\t4\tP_LOW\tNONE\t0\t-\t1\tPhospho:[S4:10.0%]\t0.0",
    ]
    tsv = tmp_path / "mixed.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    by_id = metrics_by_id(analyze_toppic_proteoforms(str(tsv)))
    assert by_id["modified_proteoform_count"].value == 4
    assert by_id["miscore_localized_proteoform_count"].value == 1


def test_nterm_counts_emitted_when_truncation_columns_missing(tmp_path: Path) -> None:
    cols = "\t".join([
        "Data file name", "Prsm ID", "Protein accession",
        "Protein N-terminal form", "# Unexpected modifications",
        "# Variable PTMs", "MIScore", "Proteoform-level Q-value",
    ])
    rows = [
        "**** Parameters ****",
        "Proteoform-level cutoff type: FDR",
        "Proteoform-level cutoff value: 0.01",
        "**** Parameters ****",
        "",
        cols,
        "d\t1\tP1\tNONE\t0\t0\t-\t0.0",
        "d\t2\tP2\tNME\t0\t0\t-\t0.0",
        "d\t3\tP3\tNME_ACETYLATION\t0\t0\t-\t0.0",
        "d\t4\tP4\tM_ACETYLATION\t0\t0\t-\t0.0",
    ]
    tsv = tmp_path / "nterm_only.tsv"
    tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
    by_id = metrics_by_id(analyze_toppic_proteoforms(str(tsv)))
    assert "proteoform_type_complete_count" not in by_id
    assert by_id["nterm_form_none_count"].value == 1
    assert by_id["nterm_form_nme_count"].value == 1
    assert by_id["nterm_form_nme_acetylation_count"].value == 1
    assert by_id["nterm_form_m_acetylation_count"].value == 1

