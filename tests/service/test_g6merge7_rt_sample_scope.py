"""g6merge7 (rvR3 P2-3): the missing-unit refusal says where its sample comes from: the first batch
of each sampled row group, not the whole column."""
from tests.service.test_conversion_rt_scale import normalised
from tests.service.test_conversion_rt_unit_missing import refusal


def test_the_refusal_names_the_sampling_scope(tmp_path):
    message = refusal(tmp_path, normalised())
    assert "first batch of each sampled row group" in message, message
