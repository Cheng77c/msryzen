import pytest
from langchain_core.messages import AIMessage

from topdown_agent.obs.usage import Usage, read_usage


@pytest.mark.parametrize("as_dict", [False, True])
def test_read_usage_leaves_cache_reconciliation_to_the_caller(as_dict):
    metadata = {
        "input_tokens": 200,
        "output_tokens": 3,
        "total_tokens": 203,
        "input_token_details": {"cache_read": 700, "cache_creation": 100},
    }
    message = {"type": "ai", "usage_metadata": metadata} if as_dict else AIMessage(
        content="", usage_metadata=metadata,
    )
    assert read_usage(message) == Usage(
        input_tokens=200, output_tokens=3, cache_read_tokens=700, cache_write_tokens=100, cache_supported=True,
    )


@pytest.mark.parametrize("value", [None, True, "900", float("nan"), float("inf"), float("-inf")])
def test_read_usage_cleans_non_numeric_and_non_finite_counts(value):
    message = {"usage_metadata": {
        "input_tokens": value,
        "output_tokens": 2.5,
        "input_token_details": {"cache_read": value, "cache_creation": value},
    }}
    assert read_usage(message) == Usage(output_tokens=2.5, cache_supported=True)


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (None, Usage()),
        ([], Usage()),
        ({"input_token_details": []}, Usage(cache_supported=False)),
    ],
)
def test_read_usage_defaults_missing_counts_to_zero(metadata, expected):
    assert read_usage({"usage_metadata": metadata}) == expected
