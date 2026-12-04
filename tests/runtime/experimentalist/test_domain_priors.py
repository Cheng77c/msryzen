"""TDD tests for domain_priors, intact-PTM prior filtering, and observed variable-PTM counting."""
from __future__ import annotations

from pathlib import Path

from topdown_agent.runtime.experimentalist import domain_priors, ptm_evidence
from topdown_agent.runtime.experimentalist.ptm_prior import PtmPriorSnapshot


def test_compute_fasta_stats_counts_cys_and_max_mass(tmp_path: Path) -> None:
    fasta = tmp_path / "histones.fasta"
    fasta.write_text(
        ">sp|P68431|H31_HUMAN\n"
        "MARTKQTARKSTGGKAPRKQLATKAARKSAPATGGVKKPHRYRPGTVALREIRRYQKSTELLIR"
        "KLPFQRLVREIAQDFKTDLRFQSSAVMALQEACEAYLVGLFEDTNLCAIHAKRVTIMPKDIQLARRIRGERA\n"
        ">sp|P62805|H4_HUMAN\n"
        "MSGRGKGGKGLGKGGAKRHRKVLRDNIQGITKPAIRRLARRGGVKRISGLIYEETRGVLKVFLENVIRDAVTYTEHAKRKTVTAMDVVYALKRQGRTLYGFGG\n"
        ">sp|P62807|H2B1C_HUMAN\n"
        "MPEPAKSAPAPKKGSKKAVTKAQKKDGKKRKRSRKESYSVYVYKVLKQVHPDTGISSKAMGIM"
        "NSFVNDIFERIAGEASRLAHYNKRSTITSREIQTSVRLLLPGELAKHAVSEGTKAVTKYTSSK\n",
        encoding="utf-8",
    )
    stats = domain_priors.compute_fasta_stats(fasta)
    assert stats["n_proteins"] == 3
    assert stats["cys_protein_fraction"] == 1 / 3
    assert stats["max_seq_len"] == 136
    assert 15000.0 < stats["max_mass_da"] < 15200.0

    missing_stats = domain_priors.compute_fasta_stats(tmp_path / "missing.fasta")
    assert missing_stats == {
        "n_proteins": 0, "cys_protein_fraction": 0.0,
        "max_seq_len": 0, "max_mass_da": 0.0, "median_mass_da": 0.0,
    }

    empty_fasta = tmp_path / "empty.fasta"
    empty_fasta.write_text("", encoding="utf-8")
    assert domain_priors.compute_fasta_stats(empty_fasta)["n_proteins"] == 0


def test_diagnostic_topfd_knobs_gates_healthy_vs_degraded() -> None:
    # Missing or stub diagnostics preserve legacy behavior (None = no filter).
    assert domain_priors.diagnostic_topfd_knobs(None, None) is None
    assert domain_priors.diagnostic_topfd_knobs({"feature_total_rows": 100.0}, None) is None

    # Healthy real-data diagnostics skip TopFD tuning (empty allowed set).
    healthy = {"deconv_coverage": 0.99, "median_peaks_per_spectrum": 125.0}
    small_fasta = {"n_proteins": 185, "cys_protein_fraction": 0.4, "max_seq_len": 300, "max_mass_da": 33355.5}
    assert domain_priors.diagnostic_topfd_knobs(healthy, small_fasta) == set()

    # Low deconvolution coverage triggers precursor/feature recovery knobs.
    low_cov = {"deconv_coverage": 0.72, "median_peaks_per_spectrum": 120.0}
    assert domain_priors.diagnostic_topfd_knobs(low_cov, small_fasta) == {
        "ms_one_sn_ratio", "ecscore_cutoff", "single_scan_noise",
    }

    # Noisy MS2 triggers MS2 denoising knobs.
    noisy_ms2 = {"deconv_coverage": 0.95, "median_peaks_per_spectrum": 240.0}
    assert domain_priors.diagnostic_topfd_knobs(noisy_ms2, small_fasta) == {
        "ms_two_sn_ratio", "env_cnn_cutoff",
    }

    # Sparse MS2 triggers fragment retention knobs.
    sparse_ms2 = {"deconv_coverage": 0.95, "median_peaks_per_spectrum": 25.0}
    assert domain_priors.diagnostic_topfd_knobs(sparse_ms2, small_fasta) == {
        "disable_frag_num_filtering", "ms_two_sn_ratio",
    }

    # Heavy proteins (>45 kDa) trigger max_mass and max_charge.
    heavy_fasta = {"n_proteins": 10, "cys_protein_fraction": 0.5, "max_seq_len": 500, "max_mass_da": 55580.5}
    assert domain_priors.diagnostic_topfd_knobs(healthy, heavy_fasta) == {
        "max_mass", "max_charge",
    }


def test_should_try_fixed_mod_checks_cys_fraction() -> None:
    assert domain_priors.should_try_fixed_mod(None) is True
    assert domain_priors.should_try_fixed_mod({"n_proteins": 0, "cys_protein_fraction": 0.0}) is True
    assert domain_priors.should_try_fixed_mod({"n_proteins": 100, "cys_protein_fraction": 0.05}) is False
    assert domain_priors.should_try_fixed_mod({"n_proteins": 100, "cys_protein_fraction": 0.15}) is True


def test_ptm_prior_variable_ptm_ids_excludes_tryptic_remnants(tmp_path: Path) -> None:
    def _search(_q: str) -> dict:
        return {"results": [
            {"accession": "P1", "features": [{"description": "Ubiquitination; GlyGly lysine"}]},
            {"accession": "P2", "features": [{"description": "Ubiquitination; SUMOylation"}]},
            {"accession": "P3", "features": [{"description": "N6-acetyllysine; Phosphoserine"}]},
        ]}

    snap = PtmPriorSnapshot.build(
        query="q", snapshot_path=tmp_path / "prior.json", search_fn=_search,
    )
    assert "ubiquitin" in snap.known_ptms()
    assert "sumo" in snap.known_ptms()
    var_ids = snap.variable_ptm_ids(max_candidates=6)
    assert "ubiquitin" not in var_ids
    assert "sumo" not in var_ids
    assert var_ids == ["acetyl", "phospho"]


def test_count_named_ptm_ids_maps_toppic_variable_ptms_to_dictionary_ids(tmp_path: Path) -> None:
    tsv = tmp_path / "var_proteoform.tsv"
    header = (
        "Protein database file:\tdb.fasta\n"
        "Data file name\tPrSM ID\tSpectrum ID\tProtein accession\t"
        "Proteoform\tProteoform mass\t#unexpected modifications\tUnexpected modifications\t"
        "MIScore\tVariable PTMs\tProteoform-level Q-value\n"
    )
    rows = [
        # Target passing rows with various variable PTM formats:
        "d\t0\t1\tsp|P68431|H31_HUMAN\t[Acetyl]-ARTK\t15000.0\t0\t\t-\t"
        "Acetylation any;Methylation:[25-51]\t0.001\n",
        "d\t1\t2\tsp|P62805|H4_HUMAN\tSGRGK\t11000.0\t0\t\t-\t"
        "Acetylation N-term:[1-5];Dimethylation:[20-24];Methylation:[9-39]\t0.002\n",
        "d\t2\t3\tsp|P16403|H12_HUMAN\tSETAP\t21000.0\t0\t\t-\t"
        "Trimethylation:[1-47];Trimethylation:[52-76]\t0.005\n",
        "d\t3\t4\tsp|P0C0S8|H2A1_HUMAN\tSGRGK\t14000.0\t0\t\t-\tPhosphorylation:[1-10]\t0.008\n",
        # Decoy row must be ignored:
        "d\t4\t5\tDECOY_sp|P68431|H31_HUMAN\tARTK\t15000.0\t0\t\t-\tPhosphorylation:[1-10]\t0.001\n",
        # >1% FDR row must be ignored:
        "d\t5\t6\tsp|P68431|H31_HUMAN\tARTK\t15000.0\t0\t\t-\tPhosphorylation:[1-10]\t0.05\n",
    ]
    tsv.write_text(header + "".join(rows), encoding="utf-8")

    counts = ptm_evidence.count_named_ptm_ids(tsv, roots=(tmp_path,))
    assert counts == {
        "acetyl": 2,
        "methyl": 2,
        "dimethyl": 1,
        "trimethyl": 1,
        "phospho": 1,
    }


def test_upstream_first_topfd_reason_and_heavy_fasta_matrix(tmp_path: Path) -> None:
    fasta = tmp_path / "heavy_targeted.fasta"
    # Median length 550 aa (~61.1 kDa) > 50 kDa and max > 45 kDa.
    fasta.write_text(
        ">sp|P1|BIG1\n" + ("A" * 520) + "\n"
        ">sp|P2|BIG2\n" + ("M" * 550) + "\n"
        ">sp|P3|BIG3\n" + ("G" * 600) + "\n",
        encoding="utf-8",
    )
    heavy_stats = domain_priors.compute_fasta_stats(fasta)
    assert heavy_stats["median_mass_da"] > 50000.0
    assert domain_priors.prioritizes_heavy_topfd(heavy_stats) is True
    assert domain_priors.upstream_first_topfd_reason({"deconv_coverage": 0.95}, heavy_stats) is not None

    # Whole-proteome Swiss-Prot: huge max_mass but ~41 kDa median + healthy coverage must NOT trigger.
    swissprot_stats = {
        "n_proteins": 20000, "cys_protein_fraction": 0.9,
        "max_seq_len": 30000, "max_mass_da": 3333768.0, "median_mass_da": 41000.0,
    }
    assert domain_priors.prioritizes_heavy_topfd(swissprot_stats) is False
    assert domain_priors.upstream_first_topfd_reason({"deconv_coverage": 0.95}, swissprot_stats) is None
    # Heavy FASTA with degraded coverage (< 0.85) triggers.
    assert domain_priors.upstream_first_topfd_reason({"deconv_coverage": 0.72}, swissprot_stats) is not None
    # Severe low coverage (< 0.50) triggers regardless of FASTA mass.
    histone_stats = {
        "n_proteins": 185, "cys_protein_fraction": 0.4,
        "max_seq_len": 300, "max_mass_da": 33355.5, "median_mass_da": 15000.0,
    }
    assert domain_priors.upstream_first_topfd_reason({"deconv_coverage": 0.35}, histone_stats) is not None
    assert domain_priors.upstream_first_topfd_reason({"deconv_coverage": 0.99}, histone_stats) is None
