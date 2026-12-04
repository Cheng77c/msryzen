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


def test_read_usage_marks_cache_creation_only_and_explicit_zero_as_supported():
    turn1 = {
        "type": "ai",
        "usage_metadata": {
            "input_tokens": 19581,
            "output_tokens": 1,
            "input_token_details": {"cache_creation": 2897},
        },
    }
    assert read_usage(turn1) == Usage(
        input_tokens=19581,
        output_tokens=1,
        cache_read_tokens=0,
        cache_write_tokens=2897,
        cache_supported=True,
    )

    openai_zero = {
        "type": "ai",
        "usage_metadata": {
            "input_tokens": 6995,
            "output_tokens": 5,
            "input_token_details": {"cache_creation": 0, "cache_read": 0},
        },
    }
    assert read_usage(openai_zero) == Usage(
        input_tokens=6995,
        output_tokens=5,
        cache_read_tokens=0,
        cache_write_tokens=0,
        cache_supported=True,
    )


@pytest.mark.parametrize(
    ("response_metadata", "expected"),
    [
        (
            {
                "token_usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 20,
                    "prompt_tokens_details": {"cached_tokens": 600},
                }
            },
            Usage(input_tokens=1000, output_tokens=20, cache_read_tokens=600, cache_supported=True),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 15,
                    "prompt_cache_hit_tokens": 800,
                    "prompt_cache_miss_tokens": 400,
                }
            },
            Usage(input_tokens=1200, output_tokens=15, cache_read_tokens=800, cache_supported=True),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 1200,
                    "completion_tokens": 15,
                    "prompt_cache_miss_tokens": 1200,
                }
            },
            Usage(input_tokens=1200, output_tokens=15, cache_read_tokens=0, cache_supported=True),
        ),
        (
            {
                "usage": {
                    "input_tokens": 500,
                    "output_tokens": 25,
                    "cache_read_input_tokens": 4000,
                    "cache_creation_input_tokens": 1000,
                }
            },
            Usage(
                input_tokens=500,
                output_tokens=25,
                cache_read_tokens=4000,
                cache_write_tokens=1000,
                cache_supported=True,
                cache_exclusive=True,
            ),
        ),
        (
            {
                "usage": {
                    "input_tokens": 300,
                    "output_tokens": 10,
                    "cache_read_input_tokens": None,
                    "cache_creation_input_tokens": None,
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_supported=False),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "prompt_tokens_details": None,
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_supported=False),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {},
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_supported=False),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"audio_tokens": 0},
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_supported=False),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": None},
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_supported=False),
        ),
        (
            {
                "token_usage": {
                    "prompt_tokens": 300,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            },
            Usage(input_tokens=300, output_tokens=10, cache_read_tokens=0, cache_supported=True),
        ),
    ],
    ids=[
        "openai-prompt-tokens-details",
        "deepseek-prompt-cache-hit",
        "deepseek-prompt-cache-miss-only",
        "anthropic-raw-usage",
        "anthropic-null-cache-fields",
        "openai-null-prompt-details",
        "openai-empty-prompt-details",
        "openai-audio-only-prompt-details",
        "openai-null-cached-tokens",
        "openai-zero-cached-tokens",
    ],
)
def test_read_usage_falls_back_to_response_metadata(response_metadata, expected):
    assert read_usage({"type": "ai", "response_metadata": response_metadata}) == expected
    assert read_usage(AIMessage(content="", response_metadata=response_metadata)) == expected


def test_read_usage_prefers_usage_metadata_over_response_metadata():
    msg = {
        "type": "ai",
        "usage_metadata": {
            "input_tokens": 19581,
            "output_tokens": 1,
            "input_token_details": {"cache_read": 16667, "cache_creation": 2897},
        },
        "response_metadata": {
            "usage": {
                "input_tokens": 17,
                "output_tokens": 99,
                "cache_read_input_tokens": 1,
                "cache_creation_input_tokens": 2,
            }
        },
    }
    assert read_usage(msg) == Usage(
        input_tokens=19581,
        output_tokens=1,
        cache_read_tokens=16667,
        cache_write_tokens=2897,
        cache_supported=True,
    )


def test_effective_input_tokens_normalizes_external_and_inclusive_cache():
    from topdown_agent.obs.usage import effective_input_tokens

    assert effective_input_tokens(
        Usage(input_tokens=500, cache_read_tokens=4000, cache_write_tokens=1000)
    ) == 5500
    assert effective_input_tokens(
        Usage(input_tokens=19581, cache_read_tokens=16667, cache_write_tokens=2897)
    ) == 19581
    assert effective_input_tokens(
        Usage(input_tokens=19581, cache_read_tokens=19564, cache_write_tokens=0)
    ) == 19581
    assert effective_input_tokens(Usage(input_tokens=-5, cache_read_tokens=0, cache_write_tokens=0)) == 0

    raw_anthropic = read_usage({
        "type": "ai",
        "response_metadata": {
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 25,
                "cache_read_input_tokens": 3000,
                "cache_creation_input_tokens": 1000,
            }
        },
    })
    assert effective_input_tokens(raw_anthropic) == 9000
