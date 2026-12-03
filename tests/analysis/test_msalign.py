from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_msalign_quality
from tests.analysis._helpers import metric_value, metrics_by_id

_FIX = Path(__file__).parent / "fixtures"

# ---------------------------------------------------------------------------
# Minimal synthetic msalign (3 blocks: 1 with peaks, 1 empty, 1 with peaks)
# ---------------------------------------------------------------------------

_MINIMAL_MSALIGN = """\
#TopFD 1.5.3
#Number of MS1 scans:     2
#Number of MS/MS scans:   3
#MS/MS signal/noise ratio: 5
#Maximum charge:          30

BEGIN IONS
ID=0
PRECURSOR_MASS=5845.81072
1387.11\t767.38\t7
END IONS

BEGIN IONS
ID=1
PRECURSOR_MASS=10000.0
END IONS

BEGIN IONS
ID=2
PRECURSOR_MASS=20000.0
1000.0\t500.0\t5
2000.0\t300.0\t3
END IONS
"""

_TRUNCATED_MSALIGN = """\
#Number of MS/MS scans:   2

BEGIN IONS
ID=0
PRECURSOR_MASS=5000.0
1000.0\t300.0\t5
END IONS

BEGIN IONS
ID=1
PRECURSOR_MASS=8000.0
1500.0\t400.0\t3
"""  # missing END IONS at end


@pytest.fixture
def minimal_msalign(tmp_path: Path) -> Path:
    f = tmp_path / "minimal.msalign"
    f.write_text(_MINIMAL_MSALIGN)
    return f


@pytest.fixture
def truncated_msalign(tmp_path: Path) -> Path:
    f = tmp_path / "truncated.msalign"
    f.write_text(_TRUNCATED_MSALIGN)
    return f


# ---------------------------------------------------------------------------
# Unit tests (synthetic fixture)
# ---------------------------------------------------------------------------

def test_total_blocks(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign))
    assert r.error is None
    assert metric_value(r, "total_blocks") == 3


def test_deconv_coverage_from_header(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign))
    # ms2_scans header = 3, nonempty_blocks = 2 → coverage = 2/3
    assert metric_value(r, "deconv_coverage") == pytest.approx(2 / 3, abs=1e-4)


def test_topfd_params_in_raw_params(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign))
    assert r.raw_params["ms2_sn"] == pytest.approx(5.0)
    assert r.raw_params["max_charge"] == 30


def test_precursor_mass_summary_contains_median(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign))
    summary = metric_value(r, "precursor_mass_summary")
    assert summary is not None
    assert summary.startswith("min/p5/p50/p95/max:")
    # min/max bounds visible — interpolated percentiles fall between them.
    assert "5845" in summary
    assert "20000" in summary


def test_peaks_per_spectrum_summary(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign))
    peaks = metric_value(r, "peaks_per_spectrum_summary")
    assert peaks is not None
    assert "min/p5/p50/p95/max" in peaks


def test_truncated_file_no_crash(truncated_msalign: Path) -> None:
    r = analyze_msalign_quality(str(truncated_msalign))
    assert r.error is None
    assert metric_value(r, "total_blocks") == 1


def test_mzml_ms2_count_takes_priority(minimal_msalign: Path) -> None:
    r = analyze_msalign_quality(str(minimal_msalign), mzml_ms2_count=10)
    # mzml_ms2_count=10 supersedes header ms2_scans=3; nonempty_blocks=2 → 2/10
    assert metric_value(r, "deconv_coverage") == pytest.approx(2 / 10, abs=1e-4)
    cov_metric = metrics_by_id(r)["deconv_coverage"]
    assert cov_metric.context["denominator_source"] == "mzml_ms2_count"
    assert cov_metric.context["denominator"] == 10


def test_mzml_ms2_count_fallback_no_header(tmp_path: Path) -> None:
    content = """\
#TopFD 1.5.3

BEGIN IONS
ID=0
PRECURSOR_MASS=5000.0
END IONS

BEGIN IONS
ID=1
PRECURSOR_MASS=6000.0
END IONS

BEGIN IONS
ID=2
PRECURSOR_MASS=7000.0
END IONS
"""
    f = tmp_path / "no_header.msalign"
    f.write_text(content)
    r = analyze_msalign_quality(str(f), mzml_ms2_count=10)
    # All blocks are empty → coverage 0
    assert metric_value(r, "deconv_coverage") == pytest.approx(0.0, abs=1e-4)


def test_file_not_found() -> None:
    r = analyze_msalign_quality("/nonexistent/path.msalign")
    assert r.error is not None


# ---------------------------------------------------------------------------
# Integration test (real demo data)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_msalign_demo(demo_msalign: Path) -> None:
    r = analyze_msalign_quality(str(demo_msalign))
    assert r.error is None
    by_id = metrics_by_id(r)
    assert by_id["total_blocks"].value == 1381
    assert r.raw_params["ms2_scans"] == 1381
    assert by_id["deconv_coverage"].value == pytest.approx(
        (1381 - 404) / 1381, abs=1e-4,
    )


# ---------------------------------------------------------------------------
# Profile / instrument_class tests
# ---------------------------------------------------------------------------

_MINIMAL_MSALIGN_PROFILE = """\
# Number of MS1 scans: 1
# Number of MS/MS scans: 1
# Maximum charge: 30
# MS/MS signal/noise ratio: 1

BEGIN IONS
ID=1
SCANS=1
PRECURSOR_MASS=15000.0
100.0 10 1
200.0 10 1
END IONS
"""


def test_msalign_profile_picks_up_sibling_mzml(tmp_path: Path) -> None:
    (tmp_path / "r.mzML").write_bytes((_FIX / "orbitrap.mzML").read_bytes())
    msa = tmp_path / "r_ms2.msalign"
    msa.write_text(_MINIMAL_MSALIGN_PROFILE, encoding="utf-8")
    out = analyze_msalign_quality(str(msa))
    assert out.profile.get("instrument_class") == "orbitrap"


def test_msalign_profile_override(tmp_path: Path) -> None:
    msa = tmp_path / "r_ms2.msalign"
    msa.write_text(_MINIMAL_MSALIGN_PROFILE, encoding="utf-8")
    out = analyze_msalign_quality(str(msa), profile_override="qtof")
    assert out.profile.get("instrument_class") == "qtof"
