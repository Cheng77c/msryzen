"""A retention-time unit claim is checked against the sampled values before conversion starts."""
import pytest

from tests.service.test_transition_streaming import source_table
from topdown_agent.service import library_conversion as conversion

N = 400


def scaled_source(tmp_path, retention, *, metadata=False):
    rows = len(retention)
    return source_table(tmp_path, metadata=metadata, changes={
        "ModifiedPeptide": [f"PEPTIDE{i % 50}K" for i in range(rows)],
        "PrecursorCharge": [2] * rows, "PrecursorMz": [400.25] * rows,
        "Tr_recalibrated": retention, "ProductMz": [200.5 + i for i in range(rows)],
        "LibraryIntensity": [0.5] * rows, "Decoy": [False] * rows})


def normalised(rows=N):
    # About a quarter below zero, the shape of an index-scale retention column.
    return [-60.0 + 260.0 * i / rows for i in range(rows)]


@pytest.mark.parametrize("unit", ["minutes", "seconds"])
def test_physical_unit_with_many_negative_values_is_refused_with_advice(tmp_path, unit):
    source = scaled_source(tmp_path, normalised())
    output = tmp_path / "converted.tsv"
    with pytest.raises(ValueError) as refused:
        conversion.convert_library(source, output, rt_unit=unit, rt_basis="producer notes")
    message = str(refused.value)
    assert "irt" in message and "negative" in message and unit in message
    assert "min" in message.lower() and "median" in message.lower()
    assert not output.exists() and not conversion.state_dir(output).exists()


def test_irt_declaration_converts_and_reports_the_sample(tmp_path):
    source = scaled_source(tmp_path, normalised())
    receipt = conversion.convert_library(source, tmp_path / "converted.tsv", rt_unit="irt",
                                         rt_basis="producer notes")
    sample = receipt["rt_sample"]
    assert sample["count"] == N and sample["min"] == pytest.approx(-60.0)
    assert 0.2 < sample["negative_fraction"] < 0.3
    assert sample["min"] <= sample["p01"] <= sample["median"] <= sample["p99"] <= sample["max"]


def test_clean_minutes_receipt_carries_the_sample(tmp_path):
    source = scaled_source(tmp_path, [1.0 + 0.1 * i for i in range(N)], metadata=True)
    receipt = conversion.convert_library(source, tmp_path / "converted.tsv")
    assert receipt["rt_sample"]["negative_fraction"] == 0
    assert receipt["rt_sample"]["median"] == pytest.approx(21.0, abs=0.2)


def test_string_retention_column_keeps_the_numeric_value_error(tmp_path):
    source = scaled_source(tmp_path, [str(float(i)) for i in range(N)], metadata=True)
    with pytest.raises(ValueError) as refused:
        conversion.convert_library(source, tmp_path / "converted.tsv", rt_unit="minutes",
                                   rt_basis="producer notes")
    assert "numeric source value" in str(refused.value)
    assert "must be real number" not in str(refused.value)


@pytest.mark.parametrize("unit", ["minutes", "seconds"])
def test_minor_negative_outliers_fail_preflight_consistently_with_row_validation(tmp_path, unit):
    # 1 negative outlier out of 500 (0.2% <= 1%): preflight must refuse BEFORE creating state_dir or streaming rows.
    retention = [-0.05] + [10.0 + 7.0 * i for i in range(499)]
    source = scaled_source(tmp_path, retention)
    output = tmp_path / "converted.tsv"
    with pytest.raises(ValueError) as refused:
        conversion.convert_library(source, output, rt_unit=unit, rt_basis="producer notes")
    msg = str(refused.value).lower()
    assert unit in msg and "nonnegative" in msg and "outlier" in msg
    assert "transition row" not in msg
    assert not output.exists() and not conversion.state_dir(output).exists()


@pytest.mark.parametrize("retention,basis", [
    ([-0.05] + [10.0 + 7.0 * i for i in range(499)], "negative values seen"),
    ([-0.05] + [10.0 + 7.0 * i for i in range(499)], "1 negative value (-0.05) excluded physical seconds; no source metadata"),
    ([-0.05] + [10.0 + 7.0 * i for i in range(499)], "producer notes"),
    ([1.0 + 0.5 * i for i in range(N)], "Sampled values look normalized"),
])
def test_sporadic_or_zero_negative_metadata_less_cannot_claim_irt_without_calibration_docs(tmp_path, retention, basis):
    source = scaled_source(tmp_path, retention)
    output = tmp_path / "converted.tsv"
    with pytest.raises(ValueError) as refused:
        conversion.convert_library(source, output, rt_unit="irt", rt_basis=basis)
    msg = str(refused.value).lower()
    assert "irt" in msg and ("calibration" in msg or "producer" in msg)
    assert not output.exists() and not conversion.state_dir(output).exists()


def test_documented_external_calibration_allows_nonnegative_irt_and_marks_unverified_metadata(tmp_path):
    source = scaled_source(tmp_path, [5.0 + 0.25 * i for i in range(N)])
    receipt = conversion.convert_library(
        source, tmp_path / "calibrated_irt.tsv", rt_unit="irt",
        rt_basis="Spectronaut producer specification: Biognosys CiRT calibration scale")
    assert receipt["source_rt_unit_declared"] is False
    assert "no rt unit metadata" in receipt["rt_unit_assumption"].lower()
