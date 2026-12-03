"""Tests for pre-compaction memory reminder timing, turn block injection, and reset."""
from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from tests.agent.test_compact_node import (
    _CFG,
    _big_history,
    _CountingSummaryModel,
    _force_tokens,
    _make_compact_with_model,
    _NoTreeAdapter,
)
from topdown_agent.agent import compaction, hooks, prompts, reason_steps, request_scope, request_state, turn_block


async def _gather_blocks_for_context(msgs: list, context: dict) -> list[str]:
    """Run reason_steps.assemble_injections with a minimal active Segment for thread 't'."""
    ctx = reason_steps.SegCtx(
        thread_id="t",
        approval_mode="auto",
        messages=msgs,
        window_hint=None,
        is_new_user_turn=True,
        clear_denied={},
        goal=None,
        ordinary=True,
        lang="zh",
        context_all=context,
        session_id="s-pre",
        pending_approval=None,
        plan=None,
    )
    hook_ctx = hooks.HookContext(
        thread_id="t",
        state={},
        messages=msgs,
        config=_CFG,
        adapter=_NoTreeAdapter(),
        ai_response=None,
        bg_model=None,
    )
    outcome = reason_steps.HookOutcome(
        blocked_command=None,
        gate_base=hooks.GateContext(event="UserPromptSubmit", thread_id="t"),
        hook_ctx=hook_ctx,
        ctx_all={},
        ctx_update={},
        injected_blocks=(),
    )
    seg = request_scope.Segment(
        "t", "s-pre", request_state.SegmentKind.OTHER, "continue", request_id="req-pre",
    )
    request_scope.segments.register(seg)
    try:
        return await reason_steps.assemble_injections(ctx, None, outcome, workspace_root=None)
    finally:
        request_scope.segments.remove(seg)


@pytest.mark.asyncio
async def test_pre_compact_memory_reminder_defers_once_emits_block_and_compacts_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Defer compaction once with pending reminder, compact next, and reset below trigger."""
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, compaction.compute_compaction_budgets(None)["trigger_tokens"] + 1)
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _big_history()

    out1 = await compact({"messages": msgs, "context": {}}, _CFG)
    assert out1["context"].get("pre_compact_memory_reminder") == "pending"
    assert "compaction" not in out1["context"]
    assert model.calls == 0

    blocks = await _gather_blocks_for_context(msgs, out1["context"])
    assert any("上下文即将压缩" in b and "memory" in b for b in blocks)

    prompt_msgs = prompts.build_prompt_messages({}, [HumanMessage(content="go", id="u1")], injected_blocks=blocks)
    rendered = turn_block.platform_context_text(prompt_msgs[-1])
    assert "上下文即将压缩" in rendered and "已清空" not in rendered

    next_msgs = prompts.build_prompt_messages(
        {}, [*prompt_msgs[1:], HumanMessage(content="next", id="u2")], injected_blocks=[],
    )
    next_rendered = turn_block.platform_context_text(next_msgs[-1])
    assert "上下文即将压缩" not in next_rendered and "已清空" not in next_rendered

    out2 = await compact({"messages": msgs, "context": out1["context"]}, _CFG)
    assert out2["context"].get("pre_compact_memory_reminder") == "done"
    assert model.calls == 1 or "masked_until" in out2["context"]["compaction"]

    _force_tokens(monkeypatch, 1_000)
    out3 = await compact({"messages": msgs[:2], "context": out2["context"]}, _CFG)
    assert "pre_compact_memory_reminder" not in out3["context"]


@pytest.mark.asyncio
async def test_reminder_flag_clears_immediately_when_compaction_drops_below_trigger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once compaction brings tokens <= trigger, clear flag immediately so the next spike reminds again."""
    monkeypatch.setenv("STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "162500")
    compaction.clear_cooldowns()
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _big_history(n=60, chars=12_000)

    out1 = await compact({"messages": msgs, "context": {}}, _CFG)
    assert out1["context"].get("pre_compact_memory_reminder") == "pending"
    assert model.calls == 0

    # Second call performs real masking/L2 compaction, dropping view tokens <= trigger.
    out2 = await compact({"messages": msgs, "context": out1["context"]}, _CFG)
    assert model.calls == 1
    assert "pre_compact_memory_reminder" not in out2["context"]

    # If the very next turn crosses trigger again directly, the reminder fires once before compacting.
    spike_msgs = [*msgs, *[HumanMessage(content="U" * 12_000, id=f"spike-{i}") for i in range(60)]]
    out3 = await compact({"messages": spike_msgs, "context": dict(out2["context"])}, _CFG)
    assert out3["context"].get("pre_compact_memory_reminder") == "pending"
    assert model.calls == 1
