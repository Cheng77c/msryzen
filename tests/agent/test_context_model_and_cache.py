"""Tests for model-following compaction/context limits (Part 1) and prompt caching (Part 2)."""
from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from tests.helpers.state import state_env
from topdown_agent.agent import compaction as _compaction
from topdown_agent.agent.graph import _make_compact_node
from topdown_agent.config.settings import CompactionSettings
from topdown_agent.models import factory
from topdown_agent.models.config import ModelRecord, ModelsConfig
from topdown_agent.models.secrets import write_secret

# ── Helpers ──────────────────────────────────────────────────────────────────


class _FakeSummaryModel:
    def __init__(self, reply: str = "## 分析目标与意图\n已压缩摘要") -> None:
        self.reply = reply
        self.calls: list[list[Any]] = []

    async def ainvoke(self, prompt: list[Any], config: dict | None = None) -> AIMessage:
        self.calls.append(prompt)
        return AIMessage(content=self.reply)


def _dummy_adapter(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)

    async def _tree(*_a, **_kw):
        return None

    return SimpleNamespace(
        _workspace_root=ws,
        _resolver=None,
        build_tree_context_cached=_tree,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Part 1: Context Management Following Active Model & Mid-Thread Model Switch
# ══════════════════════════════════════════════════════════════════════════════


def test_compaction_budgets_none_uses_default_window_single_formula():
    cs = CompactionSettings()
    budgets = _compaction.compute_compaction_budgets(None)
    expected_trigger = min(int(cs.default_window_tokens * cs.trigger_ratio), cs.trigger_cap_tokens)
    assert budgets == {
        "trigger_tokens": expected_trigger,
        "target_tokens": int(expected_trigger * cs.target_ratio),
        "tail_tokens": cs.tail_tokens,
        "user_budget_tokens": cs.user_verbatim_tokens,
        "max_summary_tokens": cs.max_summary_tokens,
        "bypass_tokens": int(expected_trigger * cs.bypass_ratio),
    }


@pytest.mark.parametrize("window", [32_000, 64_000, 96_000, 128_000])
def test_small_windows_follow_single_formula_and_cap_subbudgets(window: int):
    cs = CompactionSettings()
    budgets = _compaction.compute_compaction_budgets(window)
    expected_trigger = int(window * cs.trigger_ratio)
    expected_target = int(expected_trigger * cs.target_ratio)
    assert budgets["trigger_tokens"] == expected_trigger < window
    assert budgets["target_tokens"] == expected_target < budgets["trigger_tokens"]
    assert budgets["tail_tokens"] <= expected_target // 2
    assert budgets["tail_tokens"] + budgets["user_budget_tokens"] <= expected_target
    assert budgets["max_summary_tokens"] <= int(expected_target * 0.25)
    assert budgets["trigger_tokens"] < budgets["bypass_tokens"] < window


def test_large_windows_scale_up_monotonically():
    b128 = _compaction.compute_compaction_budgets(128_000)
    b200 = _compaction.compute_compaction_budgets(200_000)
    b256 = _compaction.compute_compaction_budgets(256_000)
    b1m = _compaction.compute_compaction_budgets(1_000_000)

    assert b128["trigger_tokens"] == 102_400
    assert b128["trigger_tokens"] < b200["trigger_tokens"] < b256["trigger_tokens"]
    assert b256["trigger_tokens"] == b1m["trigger_tokens"] == 200_000  # default trigger cap
    assert b128["target_tokens"] < b200["target_tokens"] < b256["target_tokens"]
    assert b256["target_tokens"] == b1m["target_tokens"] == 41_750
    assert b128["tail_tokens"] <= b200["tail_tokens"] == b256["tail_tokens"] == b1m["tail_tokens"] == 10_000
    assert b200["user_budget_tokens"] == b256["user_budget_tokens"] == b1m["user_budget_tokens"] == 20_000
    assert b200["max_summary_tokens"] == b256["max_summary_tokens"] == b1m["max_summary_tokens"] == 8_000


def test_frontend_window_defaults_match_backend_single_formula():
    ts_src = (
        Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("agent-chat-ui/src/lib/token-usage.ts")
        .read_text(encoding="utf-8")
    )
    assert "export function windowCompactionDefaults" in ts_src
    assert re.search(r"DEFAULT_TRIGGER_TOKENS\s*=\s*200_000", ts_src)
    assert re.search(r"DEFAULT_TARGET_TOKENS\s*=\s*41_750", ts_src)
    trig_ratio = float(re.search(r"DEFAULT_TRIGGER_RATIO\s*=\s*([\d.]+)", ts_src).group(1))
    targ_ratio = float(re.search(r"DEFAULT_TARGET_RATIO\s*=\s*([\d.]+)", ts_src).group(1))
    cap = int(re.search(r"DEFAULT_TRIGGER_CAP_TOKENS\s*=\s*([\d_]+)", ts_src).group(1).replace("_", ""))
    cs = CompactionSettings()
    assert trig_ratio == cs.trigger_ratio
    assert targ_ratio == cs.target_ratio
    assert cap == cs.trigger_cap_tokens

    for cw in (16_000, 32_000, 64_000, 96_000, 128_000, 200_000, 256_000, 1_000_000):
        backend = _compaction.compute_compaction_budgets(cw)
        fe_trigger = max(1, min(cap, int(cw * trig_ratio)))
        fe_target = max(1, min(fe_trigger - 1, int(fe_trigger * targ_ratio)))
        assert backend["trigger_tokens"] == fe_trigger
        assert backend["target_tokens"] == fe_target


def _activate_main(state_dir: Path, model: str, context_window: int, protocol: str = "openai_compat") -> str:
    from tests.models.conftest import ANTHROPIC_RECORD, FAKE_KEY, OPENAI_RECORD, env_getter, record_dict

    write_secret(state_dir, "anthropic-main", FAKE_KEY)
    base = ANTHROPIC_RECORD if protocol == "anthropic" else OPENAI_RECORD
    raw = record_dict(base, model=model, protocol=protocol)
    raw["capabilities"]["context_window"] = context_window
    rec = ModelRecord.model_validate(raw)
    cfg = ModelsConfig.model_construct(version=1, models={"main": rec})
    factory.activate(cfg, state_dir=state_dir, env_getter=env_getter)
    return rec.model


@pytest.mark.asyncio
async def test_compact_node_follows_small_and_large_user_models(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "state"
    small_sel = "qwen-32k"
    large_sel = "claude-256k"

    summary_llm = _FakeSummaryModel()
    compact = _make_compact_node(
        summary_model=summary_llm, adapter=_dummy_adapter(tmp_path), rescue_hook=None
    )
    _compaction.clear_cooldowns()

    msgs: list[Any] = []
    for idx in range(14):
        msgs.append(HumanMessage(content=f"turn-{idx} " + ("数" * 900), id=f"h-{idx}"))
        call_id = f"tc-{idx}"
        msgs.append(
            AIMessage(
                content="",
                id=f"a-{idx}",
                tool_calls=[{"id": call_id, "name": "run_shell", "args": {"cmd": "echo ok"}}],
            )
        )
        msgs.append(
            ToolMessage(
                content=f"row-{idx}\n" + ("x" * 7_500),
                tool_call_id=call_id,
                name="run_shell",
                id=f"tm-{idx}",
            )
        )

    try:
        _activate_main(state_dir, large_sel, 256_000, protocol="anthropic")
        out_large = await compact({"messages": msgs, "context": {}}, {"configurable": {"thread_id": "t-large"}})
        limits_large = out_large["context"]["compaction_limits"]
        assert limits_large["model_id"] == large_sel
        assert limits_large["context_window"] == 256_000
        assert limits_large["trigger_tokens"] > 150_000
        assert "compaction" not in out_large["context"]
        assert len(out_large["llm_input_messages"]) == len(msgs)

        _activate_main(state_dir, small_sel, 32_000, protocol="openai_compat")
        rem_small = await compact({"messages": msgs, "context": {}}, {"configurable": {"thread_id": "t-small"}})
        assert rem_small["context"].get("pre_compact_memory_reminder") == "pending"
        out_small = await compact(
            {"messages": msgs, "context": rem_small["context"]},
            {"configurable": {"thread_id": "t-small"}},
        )
        limits_small = out_small["context"]["compaction_limits"]
        assert limits_small["model_id"] == small_sel
        assert limits_small["context_window"] == 32_000
        assert limits_small["trigger_tokens"] < 32_000
        assert "compaction" in out_small["context"]
        assert out_small["context"]["compaction"]["model_id"] == small_sel
        compacted_est = count_tokens_approximately(out_small["llm_input_messages"])
        assert compacted_est < limits_small["trigger_tokens"]
    finally:
        factory.activate(None, state_dir=state_dir, env_getter=lambda _n: None)


@pytest.mark.asyncio
async def test_mid_thread_model_switch_discards_stale_scale_and_recalibrates(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    state_dir = tmp_path / "state"
    model_a = "claude-200k"
    model_b = "qwen-64k"

    summary_llm = _FakeSummaryModel()
    compact = _make_compact_node(
        summary_model=summary_llm, adapter=_dummy_adapter(tmp_path), rescue_hook=None
    )

    msgs_turn1 = [
        HumanMessage(content="analyze sample A", id="u1"),
        AIMessage(
            content="done A",
            id="a1",
            response_metadata={"model_id": model_a},
            usage_metadata={"input_tokens": 44_000, "output_tokens": 120, "total_tokens": 44_120},
        ),
        HumanMessage(content="now switch to B", id="u2"),
    ]
    ctx_after_a = {
        "compaction": {
            "masked_until": "u1",
            "scale_after": "u1",
            "scale": 2.5,
            "model_id": model_a,
        },
        "compaction_limits": {
            "trigger_tokens": 135_000,
            "target_tokens": 75_000,
            "model_id": model_a,
            "context_window": 200_000,
        },
    }

    try:
        _activate_main(state_dir, model_b, 64_000, protocol="openai_compat")
        out_switch = await compact(
            {"messages": msgs_turn1, "context": ctx_after_a},
            {"configurable": {"thread_id": "t-switch"}},
        )
        lim_switch = out_switch["context"]["compaction_limits"]
        assert lim_switch["model_id"] == model_b
        assert lim_switch["context_window"] == 64_000
        expected_64k = _compaction.compute_compaction_budgets(64_000)
        assert lim_switch["trigger_tokens"] == expected_64k["trigger_tokens"]
        assert lim_switch["target_tokens"] == expected_64k["target_tokens"]

        msgs_turn2 = [
            *msgs_turn1,
            AIMessage(
                content="done B",
                id="a2",
                response_metadata={"model_id": model_b},
                usage_metadata={"input_tokens": 16_000, "output_tokens": 90, "total_tokens": 16_090},
            ),
            HumanMessage(content="follow-up on B", id="u3"),
        ]
        out_recal = await compact(
            {"messages": msgs_turn2, "context": out_switch["context"]},
            {"configurable": {"thread_id": "t-switch"}},
        )
        lim_recal = out_recal["context"]["compaction_limits"]
        assert lim_recal["model_id"] == model_b
        assert lim_recal["context_window"] == 64_000
        assert lim_recal["trigger_tokens"] == expected_64k["trigger_tokens"]
        assert lim_recal["target_tokens"] == expected_64k["target_tokens"]
    finally:
        factory.activate(None, state_dir=state_dir, env_getter=lambda _n: None)
