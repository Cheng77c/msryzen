"""Unit tests for topdown_agent.analysis.run_features (migrated from L11-S3a experience_store)."""
from __future__ import annotations

import pytest


def test_bucket_spectra_count_boundaries() -> None:
    from topdown_agent.analysis.run_features import bucket_spectra_count

    assert bucket_spectra_count(None) is None
    assert bucket_spectra_count(True) is None
    assert bucket_spectra_count("not-a-number") is None
    assert bucket_spectra_count(0) == "lt1k"
    assert bucket_spectra_count(999) == "lt1k"
    assert bucket_spectra_count(1000) == "1k_10k"
    assert bucket_spectra_count(9999) == "1k_10k"
    assert bucket_spectra_count(10000) == "10k_100k"
    assert bucket_spectra_count(99999) == "10k_100k"
    assert bucket_spectra_count(100000) == "ge100k"


def test_extract_run_features_from_mzml_analysis() -> None:
    from topdown_agent.analysis.run_features import extract_run_features

    analysis = {
        "profile": {"instrument_class": "orbitrap"},
        "metrics": [
            {"id": "ms1_count", "value": 200},
            {"id": "ms2_count", "value": 4800},
        ],
    }
    assert extract_run_features(analysis) == {
        "instrument_class": "orbitrap",
        "spectra_bucket": "1k_10k",
        "ptm_mode": None,
    }


def test_extract_run_features_from_proteoform_analysis() -> None:
    from topdown_agent.analysis.run_features import extract_run_features

    analysis = {
        "profile": {"ptm_mode": "ptm_heavy"},
        "metrics": [{"id": "prsm_count", "value": 88}],
    }
    assert extract_run_features(analysis) == {
        "instrument_class": None,
        "spectra_bucket": None,
        "ptm_mode": "ptm_heavy",
    }


def test_extract_run_features_none_analysis() -> None:
    from topdown_agent.analysis.run_features import extract_run_features

    assert extract_run_features(None) == {
        "instrument_class": None,
        "spectra_bucket": None,
        "ptm_mode": None,
    }


@pytest.mark.parametrize(
    ("metrics", "expected_bucket"),
    [
        ([{"id": "ms1_count", "value": 5000}], "1k_10k"),
        ([{"id": "ms2_spectrum_blocks", "value": 12000}, {"id": "feature_count", "value": 450}], "10k_100k"),
        ([{"id": "total_blocks", "value": 12000}], "10k_100k"),
        ([{"id": "ms2_count", "value": 2500}, {"id": "ms2_spectrum_blocks", "value": 50000}], "1k_10k"),
        ([{"id": "ms2_spectrum_blocks", "value": 500}, {"id": "ms1_count", "value": 50000}], "lt1k"),
        ([{"id": "prsm_pass_count", "value": 120}], None),
    ],
)
def test_extract_run_features_metric_priority(metrics: list[dict], expected_bucket: str | None) -> None:
    from topdown_agent.analysis.run_features import extract_run_features

    feats = extract_run_features({"profile": {"ptm_mode": "ptm_light"}, "metrics": metrics})
    assert feats["spectra_bucket"] == expected_bucket
    assert feats["ptm_mode"] == "ptm_light"


def test_analysis_package_reexports_run_features() -> None:
    import topdown_agent.analysis as analysis_pkg

    assert callable(analysis_pkg.bucket_spectra_count)
    assert callable(analysis_pkg.extract_run_features)
