"""Token budgets (continuation and goal) do not book input served from the prompt cache."""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from topdown_agent.agent import continuation
from topdown_agent.agent import goal as goal_mode
from topdown_agent.obs.usage import read_usage
from tests.agent.test_goal_caps import _Spy, _goal, _run
from tests.agent.test_continuation_review_a2 import CFG, decision, setup_graph, state  # noqa: F401
from tests.helpers.state import state_env


def _ai(inp, out, cache=None, **extra):
    usage = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    if cache is not None:
        usage["input_token_details"] = {"cache_read": cache, **extra}
    return AIMessage(content="x", usage_metadata=usage)


def test_cached_input_is_not_booked_and_output_is():
    assert goal_mode.tokens_for_budget(read_usage(_ai(1000, 50, cache=900))) == 150
    assert goal_mode.turn_usage([_ai(1000, 50, cache=900)])[1] == 1050   # display total unchanged


@pytest.mark.parametrize(("cache", "hit"), [(-10, 0), (float("nan"), 0), ("900", 0),
                                          (True, 0), (float("inf"), 0)])
def test_abnormal_cache_values_never_go_negative(cache, hit):
    # Raw (checkpoint-shaped) dicts: these values cannot pass AIMessage validation.
    m = {"type": "ai", "usage_metadata": {"input_tokens": 1000, "output_tokens": 50,
                                          "input_token_details": {"cache_read": cache}}}
    assert goal_mode.cache_hit_tokens(read_usage(m)) == hit
    assert goal_mode.tokens_for_budget(read_usage(m)) == 1050 - hit >= 50


def test_external_and_raw_anthropic_cache_exclusive_budget_accounting():
    external = {
        "type": "ai",
        "usage_metadata": {
            "input_tokens": 1000,
            "output_tokens": 50,
            "input_token_details": {"cache_read": 5000},
        },
    }
    assert goal_mode.cache_hit_tokens(read_usage(external)) == 5000
    assert goal_mode.tokens_for_budget(read_usage(external)) == 1050

    raw_anthropic = {
        "type": "ai",
        "response_metadata": {
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 25,
                "cache_read_input_tokens": 3000,
                "cache_creation_input_tokens": 1000,
            }
        },
    }
    raw_usage = read_usage(raw_anthropic)
    assert raw_usage.cache_exclusive is True
    assert goal_mode.cache_hit_tokens(raw_usage) == 3000
    assert goal_mode.tokens_for_budget(raw_usage) == 6025
    assert goal_mode.turn_usage([raw_anthropic]) == (1, 9025)


pytestmark_goal = pytest.mark.asyncio


@pytest.fixture
def _goals(tmp_path, monkeypatch):
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(test_request_scope, "database_for", lambda _cp: state_db.get_job_store().database)


@pytest.mark.parametrize(("cache", "expected"), [(300, 2 * 100), (None, 2 * 400)])
async def test_goal_graph_books_uncached_input_only(tmp_path, monkeypatch, _goals, cache, expected):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-cache", max_tokens=10**9)
    replies = []
    for i in range(2):
        m = AIMessage(content="", id=f"look{i}", tool_calls=[{"name": "find_tools", "args": {
            "op": "search", "query": "q"}, "id": f"tc-{i}", "type": "tool_call"}],
            usage_metadata={"input_tokens": 400, "output_tokens": 0, "total_tokens": 400,
                            **({"input_token_details": {"cache_read": cache}} if cache else {})})
        replies.append(m)
    replies.append(AIMessage(content="done", id="fin"))
    await _run(tmp_path, replies, "t-cache")
    assert goal_mode.load("t-cache")["tokens"] == expected
