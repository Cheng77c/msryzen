"""Declared context window: single compaction formula driven by CompactionSettings."""
import pytest

from tests.helpers.state import state_env
from topdown_agent.agent import compaction as _compaction
from topdown_agent.config.settings import CompactionSettings


def test_one_million_window_and_unconfigured_window_use_single_formula():
    expected = {
        "trigger_tokens": 200_000,
        "target_tokens": 41_750,
        "tail_tokens": 10_000,
        "user_budget_tokens": 20_000,
        "max_summary_tokens": 8_000,
        "bypass_tokens": 300_000,
    }
    assert _compaction.compute_compaction_budgets(1_000_000) == expected
    assert _compaction.compute_compaction_budgets(None) == expected


def test_trigger_cap_and_default_window_override_apply_to_single_formula():
    capped = _compaction.compute_compaction_budgets(
        1_000_000, settings=CompactionSettings(trigger_cap_tokens=150_000),
    )
    assert capped["trigger_tokens"] == 150_000
    assert capped["target_tokens"] == int(150_000 * 0.20875)
    assert capped["bypass_tokens"] == 225_000

    custom_default = _compaction.compute_compaction_budgets(
        None, settings=CompactionSettings(default_window_tokens=200_000),
    )
    assert custom_default["trigger_tokens"] == 160_000
    assert custom_default["target_tokens"] == int(160_000 * 0.20875)
    assert custom_default["bypass_tokens"] == 190_000


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (32_000, {
            "trigger_tokens": 25_600, "target_tokens": 5_344,
            "tail_tokens": 2_137, "user_budget_tokens": 3_206,
            "max_summary_tokens": 1_336, "bypass_tokens": 30_400,
        }),
        (64_000, {
            "trigger_tokens": 51_200, "target_tokens": 10_688,
            "tail_tokens": 4_275, "user_budget_tokens": 6_412,
            "max_summary_tokens": 2_672, "bypass_tokens": 60_800,
        }),
        (128_000, {
            "trigger_tokens": 102_400, "target_tokens": 21_376,
            "tail_tokens": 8_550, "user_budget_tokens": 12_825,
            "max_summary_tokens": 5_344, "bypass_tokens": 121_600,
        }),
        (200_000, {
            "trigger_tokens": 160_000, "target_tokens": 33_400,
            "tail_tokens": 10_000, "user_budget_tokens": 20_000,
            "max_summary_tokens": 8_000, "bypass_tokens": 190_000,
        }),
        (1_000_000, {
            "trigger_tokens": 200_000, "target_tokens": 41_750,
            "tail_tokens": 10_000, "user_budget_tokens": 20_000,
            "max_summary_tokens": 8_000, "bypass_tokens": 300_000,
        }),
    ],
)
def test_declared_windows_follow_single_formula(window, expected):
    from langchain_core.messages.utils import count_tokens_approximately

    b = _compaction.compute_compaction_budgets(window)
    assert b == expected
    assert b["tail_tokens"] <= b["target_tokens"] // 2
    assert b["tail_tokens"] + b["user_budget_tokens"] <= b["target_tokens"]
    assert b["max_summary_tokens"] <= int(b["target_tokens"] * 0.25)
    assert b["trigger_tokens"] < b["bypass_tokens"] < window

    # History exceeding trigger always yields cut > 0 under split_tail + alignment.
    per_msg_chars = max(200, int((b["trigger_tokens"] * 4) / 20))
    msgs = [HumanMessage(content="m" * per_msg_chars, id=f"u{i}") for i in range(25)]
    head, _ = _compaction.split_tail(
        msgs, tail_tokens=b["tail_tokens"], min_messages=8, token_counter=count_tokens_approximately,
    )
    assert _compaction.align_to_turn_boundary(msgs, len(head)) > 0


# ── real compact node, fake summary model ───────────────────────────────────
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_context_model_and_cache import _dummy_adapter, _FakeSummaryModel
from tests.models.conftest import FAKE_KEY, OPENAI_RECORD, env_getter, record_dict
from topdown_agent.agent.graph import _make_compact_node
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.secrets import write_secret


def _history(rounds: int) -> list[Any]:
    msgs: list[Any] = []
    for i in range(rounds):
        msgs.append(HumanMessage(content=f"turn-{i}", id=f"h-{i}"))
        msgs.append(AIMessage(content="", id=f"a-{i}", tool_calls=[
            {"id": f"tc-{i}", "name": "run_shell", "args": {"cmd": "echo ok"}}]))
        msgs.append(ToolMessage(content=f"row-{i}\n" + "x" * 7_500, tool_call_id=f"tc-{i}",
                                name="run_shell", id=f"tm-{i}"))
    return msgs


@pytest.mark.asyncio
async def test_compact_node_holds_until_80_percent_of_declared_window(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "state"
    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    raw = record_dict(OPENAI_RECORD, model="m-200k")
    raw["capabilities"]["context_window"] = 200_000
    rec = ModelRecord.model_validate(raw)
    cfg = ModelsConfig.model_construct(version=1, models={"main": rec})
    factory.activate(cfg, state_dir=state_dir, env_getter=env_getter)
    try:
        compact = _make_compact_node(summary_model=_FakeSummaryModel(),
                                     adapter=_dummy_adapter(tmp_path), rescue_hook=None)
        _compaction.clear_cooldowns()

        below = await compact({"messages": _history(78), "context": {}},
                              {"configurable": {"thread_id": "t-below"}})
        assert below["context"]["compaction_limits"]["trigger_tokens"] == 160_000
        assert "compaction" not in below["context"]

        reminder = await compact({"messages": _history(90), "context": {}},
                                 {"configurable": {"thread_id": "t-above"}})
        assert reminder["context"].get("pre_compact_memory_reminder") == "pending"
        above = await compact({"messages": _history(90), "context": reminder["context"]},
                              {"configurable": {"thread_id": "t-above"}})
        assert "compaction" in above["context"]
        from langchain_core.messages.utils import count_tokens_approximately
        assert count_tokens_approximately(above["llm_input_messages"]) < 160_000
    finally:
        factory.activate(None, state_dir=state_dir, env_getter=env_getter)
