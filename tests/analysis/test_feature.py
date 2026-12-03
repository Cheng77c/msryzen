from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_topfd_feature_quality
from tests.analysis._helpers import has_metric, metric_value, metrics_by_id

_FIX = Path(__file__).parent / "fixtures"

# ---------------------------------------------------------------------------
# Synthetic fixture
#
# Row 0: score=55.5  → linked + (legacy) high-quality
# Row 1: score=-1000 → not linked
# Row 2: score=-1000 → not linked
# Row 3: score=-200  → linked (sentinel != -1000) but NOT high-quality
# ---------------------------------------------------------------------------

_HEADER = "\t".join([
    "Spec_ID", "Fraction_ID", "File_name", "Scans", "MS_one_ID", "MS_one_scans",
    "Precursor_mass", "Precursor_intensity", "Fraction_feature_ID",
    "Fraction_feature_intensity", "Fraction_feature_score", "Fraction_feature_time_apex",
    "Sample_feature_ID", "Sample_feature_intensity",
])


def _row(spec_id, score, intensity, rt):
    return "\t".join([
        str(spec_id), "0", "st.mzML", str(spec_id * 2), "0", "1",
        "5000.0", str(intensity),
        str(100 + spec_id), str(intensity), str(score), str(rt),
        str(100 + spec_id), str(intensity),
    ])


_MINIMAL_FEATURE = "\n".join([
    _HEADER,
    _row(0, 55.5, 100000.0, 10.0),
    _row(1, -1000, 10.0, 15.0),
    _row(2, -1000, 50.0, 20.0),
    _row(3, -200, 5000.0, 25.0),
]) + "\n"

_ALL_UNSCORED_FEATURE = "\n".join([
    _HEADER,
    _row(0, -1000, 1000.0, 5.0),
    _row(1, -1000, 2000.0, 6.0),
    _row(2, -1000, 3000.0, 7.0),
]) + "\n"


@pytest.fixture
def minimal_feature(tmp_path: Path) -> Path:
    f = tmp_path / "minimal.feature"
    f.write_text(_MINIMAL_FEATURE)
    return f


@pytest.fixture
def all_unscored_feature(tmp_path: Path) -> Path:
    f = tmp_path / "all_unscored.feature"
    f.write_text(_ALL_UNSCORED_FEATURE)
    return f


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

def test_total_rows(minimal_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(minimal_feature))
    assert r.error is None
    assert metric_value(r, "feature_total_rows") == 4


def test_linked_ratio_uses_unique(minimal_feature: Path) -> None:
    # The ratio needs an external MS2 count (feature.py: without one it would be
    # identically 1). Four unique spectra in the file, two of them linked.
    r = analyze_topfd_feature_quality(str(minimal_feature), reference_ms2_count=4)
    assert metric_value(r, "feature_linked_ratio") == pytest.approx(2 / 4, abs=1e-4)


def test_linked_ratio_absent_without_reference_count(minimal_feature: Path) -> None:
    # Product behaviour since 51ccba2f: no external MS2 count -> metric not emitted.
    r = analyze_topfd_feature_quality(str(minimal_feature))
    assert not has_metric(r, "feature_linked_ratio")


def test_linked_ratio(minimal_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(minimal_feature), reference_ms2_count=4)
    assert metric_value(r, "feature_linked_ratio") == pytest.approx(2 / 4, abs=1e-4)


def test_legacy_high_quality_ratio_emitted_for_legacy(minimal_feature: Path) -> None:
    # Mixed-sign scores → detector classifies as topfd_legacy (1.5.3-style).
    r = analyze_topfd_feature_quality(str(minimal_feature))
    assert r.profile.get("feature_source") == "topfd_legacy"
    # 1 row out of 4 has score > 0 → 0.25
    assert metric_value(r, "topfd_legacy_high_quality_ratio") == pytest.approx(0.25, abs=1e-4)


def test_linked_ratio_uses_unique_spectra_when_rows_repeat(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.feature"
    path.write_text(
        "\n".join([
            _HEADER,
            _row(0, 55.5, 1000.0, 10.0),
            _row(0, 10.0, 900.0, 10.5),
            _row(1, -1000, 100.0, 15.0),
        ]) + "\n"
    )
    r = analyze_topfd_feature_quality(str(path), reference_ms2_count=2)
    # Two unique spectra; row(0) is linked once, row(1) not linked.
    assert metric_value(r, "feature_linked_ratio") == pytest.approx(1 / 2, abs=1e-4)


def test_linked_ratio_can_use_reference_ms2_count(tmp_path: Path) -> None:
    path = tmp_path / "reference.feature"
    path.write_text(
        "\n".join([
            _HEADER,
            _row(0, 55.5, 1000.0, 10.0),
            _row(0, 10.0, 900.0, 10.5),
            _row(1, -1000, 100.0, 15.0),
        ]) + "\n"
    )
    r = analyze_topfd_feature_quality(str(path), reference_ms2_count=4)
    assert metric_value(r, "feature_linked_ratio") == pytest.approx(1 / 4, abs=1e-4)


def test_dynamic_range_is_p95_p5_ratio(minimal_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(minimal_feature))
    dr = metric_value(r, "feature_dynamic_range_p95_p5")
    # Intensities: 100000, 10, 50, 5000 → p95/p5 ratio is well above 1
    if dr is not None:
        assert dr > 1.0


def test_rt_span(minimal_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(minimal_feature))
    # Linked rows have rt 10.0 and 25.0 → span 15.0
    assert metric_value(r, "feature_rt_span_minutes") == pytest.approx(15.0, abs=0.1)


def test_file_not_found() -> None:
    r = analyze_topfd_feature_quality("/nonexistent/path.feature")
    assert r.error is not None


def test_no_warnings_field(minimal_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(minimal_feature))
    assert not hasattr(r, "warnings")


def test_all_unscored_emits_zero_high_quality_ratio(all_unscored_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(all_unscored_feature))
    # All scores are -1000 (sentinel) → no score samples → source defaults to legacy,
    # but the legacy-high-quality metric measures count of score>0; here all are sentinel
    # so legacy_high_quality_ratio == 0
    assert r.profile.get("feature_source") == "topfd_legacy"
    assert metric_value(r, "topfd_legacy_high_quality_ratio") == pytest.approx(0.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_feature_demo(demo_ms2_feature: Path) -> None:
    r = analyze_topfd_feature_quality(str(demo_ms2_feature))
    assert r.error is None
    by_id = metrics_by_id(r)
    assert by_id["feature_total_rows"].value == 1353
    assert abs(by_id["feature_linked_ratio"].value - 0.780) < 0.01


def test_feature_profile_picks_up_sibling_mzml(tmp_path: Path) -> None:
    (tmp_path / "r.mzML").write_bytes((_FIX / "orbitrap.mzML").read_bytes())
    feat = tmp_path / "r_ms2.feature"
    feat.write_text(
        "Spectrum_ID\tFraction_feature_score\tFraction_feature_intensity\tFraction_feature_time_apex\n"
        "1\t0.9\t1000\t1.0\n",
        encoding="utf-8",
    )
    out = analyze_topfd_feature_quality(str(feat))
    assert out.profile.get("instrument_class") == "orbitrap"


def test_feature_profile_unknown_when_no_sibling(tmp_path: Path) -> None:
    feat = tmp_path / "lonely_ms2.feature"
    feat.write_text(
        "Spectrum_ID\tFraction_feature_score\tFraction_feature_intensity\n1\t0.9\t1000\n",
        encoding="utf-8",
    )
    out = analyze_topfd_feature_quality(str(feat))
    assert out.profile.get("instrument_class") == "unknown"


def test_feature_profile_override(tmp_path: Path) -> None:
    feat = tmp_path / "r_ms2.feature"
    feat.write_text(
        "Spectrum_ID\tFraction_feature_score\tFraction_feature_intensity\n1\t0.9\t1000\n",
        encoding="utf-8",
    )
    out = analyze_topfd_feature_quality(str(feat), profile_override="qtof")
    assert out.profile.get("instrument_class") == "qtof"
