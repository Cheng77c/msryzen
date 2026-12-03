from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from topdown_agent.analysis import analyze_mzml_quality
from topdown_agent.analysis.axes import (
    CHROMATOGRAPHY,
    DYNAMIC_SAMPLING,
    ION_SOURCE,
    MS1_SIGNALS,
    MS2_SIGNALS,
)
from tests.analysis._helpers import (
    has_metric,
    metric_axes,
    metric_value,
    metrics_by_id,
)

# ---------------------------------------------------------------------------
# Minimal synthetic mzML (1 MS1 + 1 MS2 with CID)
# ---------------------------------------------------------------------------

_MINIMAL_MZML = textwrap.dedent("""\
<?xml version="1.0" encoding="utf-8"?>
<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">
  <mzML>
    <run>
      <spectrumList count="2" defaultDataProcessingRef="dp">
        <spectrum index="0" id="scan=1" defaultArrayLength="0">
          <cvParam accession="MS:1000511" name="ms level" value="1"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="0.5" unitName="minute"/>
            </scan>
          </scanList>
        </spectrum>
        <spectrum index="1" id="scan=2" defaultArrayLength="0">
          <cvParam accession="MS:1000511" name="ms level" value="2"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="1.0" unitName="minute"/>
            </scan>
          </scanList>
          <precursorList count="1">
            <precursor>
              <selectedIonList count="1">
                <selectedIon>
                  <cvParam accession="MS:1000041" name="charge state" value="3"/>
                </selectedIon>
              </selectedIonList>
              <activation>
                <cvParam accession="MS:1000133" name="collision-induced dissociation"/>
              </activation>
            </precursor>
          </precursorList>
        </spectrum>
      </spectrumList>
    </run>
  </mzML>
</indexedmzML>
""")

_HCD_ONLY_MZML = textwrap.dedent("""\
<?xml version="1.0" encoding="utf-8"?>
<indexedmzML xmlns="http://psi.hupo.org/ms/mzml">
  <mzML>
    <run>
      <spectrumList count="2" defaultDataProcessingRef="dp">
        <spectrum index="0" id="scan=1" defaultArrayLength="0">
          <cvParam accession="MS:1000511" name="ms level" value="1"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="0.5" unitName="minute"/>
            </scan>
          </scanList>
        </spectrum>
        <spectrum index="1" id="scan=2" defaultArrayLength="0">
          <cvParam accession="MS:1000511" name="ms level" value="2"/>
          <scanList count="1">
            <scan>
              <cvParam accession="MS:1000016" name="scan start time" value="1.0" unitName="minute"/>
            </scan>
          </scanList>
          <precursorList count="1">
            <precursor>
              <activation>
                <cvParam accession="MS:1000422" name="beam-type collision-induced dissociation"/>
              </activation>
            </precursor>
          </precursorList>
        </spectrum>
      </spectrumList>
    </run>
  </mzML>
</indexedmzML>
""")


@pytest.fixture
def minimal_mzml(tmp_path: Path) -> Path:
    f = tmp_path / "minimal.mzML"
    f.write_text(_MINIMAL_MZML)
    return f


@pytest.fixture
def hcd_only_mzml(tmp_path: Path) -> Path:
    f = tmp_path / "hcd_only.mzML"
    f.write_text(_HCD_ONLY_MZML)
    return f


# ---------------------------------------------------------------------------
# Unit tests (synthetic fixture)
# ---------------------------------------------------------------------------

def test_basic_counts(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    assert r.error is None
    assert r.file_type == "mzml"
    assert metric_value(r, "ms1_count") == 1
    assert metric_value(r, "ms2_count") == 1


def test_ms1_ratio(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    assert metric_value(r, "ms1_ms2_ratio") == pytest.approx(0.5, abs=1e-4)


def test_activation_methods_metric(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    methods = metric_value(r, "activation_methods")
    assert methods is not None
    assert "CID" in methods
    assert methods["CID"] == pytest.approx(1.0, abs=1e-4)


def test_charge_summary_emitted(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    summary = metric_value(r, "ms2_charge_summary")
    assert summary is not None
    assert summary["mode"] == 3
    assert summary["median"] == 3
    assert summary["n_unique"] == 1
    assert "+3" in summary["top"]


def test_axes_tagged(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    axes = metric_axes(r)
    # Minimal fixture exercises 3 axes: counts (DYNAMIC_SAMPLING),
    # gradient (CHROMATOGRAPHY), activation+charge (ION_SOURCE).
    assert DYNAMIC_SAMPLING in axes
    assert CHROMATOGRAPHY in axes
    assert ION_SOURCE in axes


def test_hcd_only_has_no_charge_summary(hcd_only_mzml: Path) -> None:
    r = analyze_mzml_quality(str(hcd_only_mzml))
    # No selectedIon charge state in fixture → charge summary absent.
    assert not has_metric(r, "ms2_charge_summary")
    methods = metric_value(r, "activation_methods")
    assert methods is not None and "HCD" in methods


def test_gradient_minutes(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    assert metric_value(r, "gradient_minutes") == pytest.approx(0.5, abs=1e-4)


def test_file_not_found() -> None:
    r = analyze_mzml_quality("/nonexistent/path.mzML")
    assert r.error is not None


def test_empty_file(tmp_path: Path) -> None:
    f = tmp_path / "empty.mzML"
    f.write_text("")
    r = analyze_mzml_quality(str(f))
    assert r.error is not None


def test_no_warnings_or_summary_fields(minimal_mzml: Path) -> None:
    r = analyze_mzml_quality(str(minimal_mzml))
    # The new contract has no warnings or summary attributes.
    assert not hasattr(r, "warnings")
    assert not hasattr(r, "summary")


# ---------------------------------------------------------------------------
# Integration test (real demo data)
# ---------------------------------------------------------------------------

_FIX = Path(__file__).parent / "fixtures"


def test_mzml_profile_orbitrap() -> None:
    out = analyze_mzml_quality(str(_FIX / "orbitrap.mzML"))
    assert out.profile.get("instrument_class") == "orbitrap"


def test_mzml_profile_unknown() -> None:
    out = analyze_mzml_quality(str(_FIX / "unknown_instrument.mzML"))
    assert out.profile.get("instrument_class") == "unknown"


def test_mzml_profile_override() -> None:
    out = analyze_mzml_quality(
        str(_FIX / "orbitrap.mzML"), profile_override="qtof",
    )
    assert out.profile.get("instrument_class") == "qtof"


@pytest.mark.integration
def test_mzml_demo(demo_mzml: Path) -> None:
    r = analyze_mzml_quality(str(demo_mzml))
    assert r.error is None
    by_id = metrics_by_id(r)
    assert by_id["ms1_count"].value == 1418
    assert by_id["ms2_count"].value == 1381
    assert abs(by_id["ms1_ms2_ratio"].value - 0.507) < 0.01
    assert "gradient_minutes" in by_id
    assert by_id["gradient_minutes"].value > 0
