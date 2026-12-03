"""A missing RT unit is answered with the measured retention-time range."""
import pytest

from tests.service.test_conversion_rt_scale import normalised, scaled_source
from topdown_agent.service import library_conversion as conversion

N = 400


def refusal(tmp_path, retention):
    source = scaled_source(tmp_path, retention)
    output = tmp_path / "converted.tsv"
    with pytest.raises(ValueError) as refused:
        conversion.convert_library(source, output)
    assert not output.exists() and not conversion.state_dir(output).exists()
    return str(refused.value)


def test_negative_values_are_reported_as_incompatible_with_seconds_and_minutes(tmp_path):
    message = refusal(tmp_path, normalised())
    assert "-60" in message and "199" in message           # measured min and max
    assert f"{N} sampled" in message                       # sample size
    assert "negative" in message and "23" in message       # negative share (about 23%)
    assert "not compatible with seconds or minutes" in message
    assert "cannot be told" not in message
    assert "rt_unit" in message and "rt_basis" in message  # the unit is still declared explicitly


def test_nonnegative_values_keep_the_cannot_decide_wording(tmp_path):
    message = refusal(tmp_path, [1.0 + 0.5 * i for i in range(N)])
    assert "1" in message and "200.5" in message
    assert f"{N} sampled" in message
    assert "cannot be told" in message
    assert "not compatible" not in message


def test_nonnumeric_retention_column_adds_no_range(tmp_path):
    message = refusal(tmp_path, [str(float(i)) for i in range(N)])
    assert "sampled" not in message and "RT unit must be one of" in message


def test_many_negatives_without_metadata_permits_irt_with_sampled_basis(tmp_path):
    # Unscaled index/iRT column (~25% negative, min=-50.0, max=180.0).
    retention = [-50.0 + 0.5 * i for i in range(100)] + [180.0 * (i + 1) / (N - 100) for i in range(N - 100)]
    message = refusal(tmp_path, retention)
    low = message.lower()
    assert "not compatible with seconds or minutes" in message
    assert "without rescaling" in low
    assert "sampled negative" in low and "rt_basis" in message and "irt" in message
    source = scaled_source(tmp_path, retention)
    output = tmp_path / "converted.tsv"
    receipt = conversion.convert_library(
        source, output, rt_unit="irt",
        rt_basis="Sampled RTs min -50, max 180, 25% negative; physical seconds/minutes excluded; no unit metadata in source.")
    assert receipt["source_rows"] == receipt["output_rows"] == N
    assert receipt["rt_sample"]["negative_fraction"] == pytest.approx(100 / N)
    assert receipt["source_rt_unit_declared"] is False
    assert "no rt unit metadata" in receipt["rt_unit_assumption"].lower()
    assert "irt" in receipt["rt_unit_assumption"].lower()
    assert receipt["engine_read_verified"] is False


def test_declared_metadata_records_declared_true_without_assumption_note(tmp_path):
    source = scaled_source(tmp_path, [1.0 + 0.1 * i for i in range(N)], metadata=True)
    receipt = conversion.convert_library(source, tmp_path / "declared.tsv")
    assert receipt["source_rt_unit_declared"] is True
    assert "rt_unit_assumption" not in receipt


def test_minor_negative_tail_within_limit_prompts_outlier_inspection(tmp_path):
    # 1 outlier negative out of 400 (0.25% <= _RT_NEGATIVE_LIMIT=1%) must not tell caller to declare irt.
    retention = [-1.0] + [1.0 + 0.1 * i for i in range(N - 1)]
    message = refusal(tmp_path, retention)
    low = message.lower()
    assert "not compatible" in message
    assert "outlier" in low
    assert "nonnegative" in low
    assert "declare rt_unit='irt'" not in low
