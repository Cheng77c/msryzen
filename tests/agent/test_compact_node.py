"""Tests for L0 wiring in tools_node and the compact graph node."""
from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from topdown_agent.agent import compaction_config as cfg
from topdown_agent.agent import tool_result_storage as trs


def test_apply_l0_spills_oversized_results(tmp_path):
    # Unit-test the pure L0 application helper extracted from tools_node.
    from topdown_agent.agent.graph import _apply_l0_to_tool_messages

    big = "Z" * (cfg.TOOL_RESULT_SPILL_CHARS + 100)
    tool_messages = [
        ToolMessage(content=big, tool_call_id="c1", name="export_job_context"),
        ToolMessage(content="ok", tool_call_id="c2", name="read_file"),
    ]
    out = _apply_l0_to_tool_messages(tool_messages, workspace_root=str(tmp_path), thread_id="t")
    assert trs.is_handle(out[0].content)
    assert out[1].content == "ok"
    assert (tmp_path / ".msryzen/state/threads/t/tool-results" / "c1.txt").read_text() == big
    # tool_call_id / name preserved (no orphan tool-pair)
    assert out[0].tool_call_id == "c1"
    assert out[0].name == "export_job_context"


# ── Task 13: compact node ──────────────────────────────────────────────────
from langchain_core.messages.utils import count_tokens_approximately
from topdown_agent.agent import compaction


class _SummaryModel:
    async def ainvoke(self, msgs, config=None):
        return AIMessage(content="## 分析目标与意图\nfolded head")


def _make_compact(adapter, *, rescue=None):
    # The compact node is created by a factory in graph.py so it can be unit
    # tested without compiling the whole StateGraph.
    from topdown_agent.agent.graph import _make_compact_node
    return _make_compact_node(
        summary_model=_SummaryModel(), adapter=adapter, rescue_hook=rescue,
    )


class _CountingSummaryModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, msgs, config=None):
        self.calls += 1
        return AIMessage(content="## 分析目标与意图\nfolded head")


def _make_compact_with_model(model, *, rescue=None, tool_tokens=0):
    from topdown_agent.agent.graph import _make_compact_node
    return _make_compact_node(summary_model=model, adapter=_NoTreeAdapter(), rescue_hook=rescue,
                              tool_tokens=tool_tokens)


class _NoTreeAdapter:
    async def build_tree_context_cached(self, thread_id, selected_node_id=None):
        return ""


def _force_tokens(monkeypatch, n):
    """The node acts only on the measured prompt; pin it so a small fixture can
    stand in for a 100k-token thread (masking does not lower a constant)."""
    monkeypatch.setattr(compaction, "measure_prompt_tokens", lambda *a, **k: n)


_CFG = {"configurable": {"thread_id": "t"}}
_DEFAULT_BUDGETS = compaction.compute_compaction_budgets(None)
_DEFAULT_TRIGGER = _DEFAULT_BUDGETS["trigger_tokens"]
_DEFAULT_TARGET = _DEFAULT_BUDGETS["target_tokens"]
_DEFAULT_BYPASS = _DEFAULT_BUDGETS["bypass_tokens"]


def _pin_130k_window(monkeypatch: pytest.MonkeyPatch) -> int:
    """Configure a 162.5K default window (130K trigger) for compact fixture tests."""
    monkeypatch.setenv("STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "162500")
    monkeypatch.setenv("STUDIO_COMPACTION_TARGET_RATIO", "0.6538")
    return compaction.compute_compaction_budgets(None)["trigger_tokens"]


async def test_compact_below_trigger_keeps_pruned_view():
    compaction.clear_cooldowns()
    compact = _make_compact(_NoTreeAdapter())
    msgs = [HumanMessage(content="hi"), AIMessage(content="hello")]
    out = await compact({"messages": msgs}, {"configurable": {"thread_id": "t"}})
    # short conversation → no L2 → llm view == messages, no summary written
    assert out["llm_input_messages"] == msgs
    assert "running_summary" not in (out.get("context") or {})


def _big_history(n=50, chars=5000):
    """A conversation large enough that the 24k-token tail leaves a real head.
    Ids are assigned explicitly because LangGraph's add_messages assigns them
    in the real graph, but unit-constructed messages start with id=None.
    """
    return [
        HumanMessage(content="T" * chars, id=f"m{i}") for i in range(n)
    ]



async def test_compact_triggers_l2_and_calls_rescue_before_content_leaves_view(monkeypatch):
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    order = []
    rescued_ids = set()

    async def _rescue(dropped, thread_id):
        order.append("rescue")
        rescued_ids.update(m.id for m in dropped)

    class _Model:
        async def ainvoke(self, msgs, config=None):
            order.append("summary")
            return AIMessage(content="## 分析目标与意图\nfolded head")

    from topdown_agent.agent.graph import _make_compact_node
    compact = _make_compact_node(summary_model=_Model(), adapter=_NoTreeAdapter(),
                                 rescue_hook=_rescue)
    msgs = _big_history()
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)

    assert order[0] == "rescue" and "summary" in order
    rs = out["context"]["running_summary"]
    assert "folded head" in rs["summary"]
    assert len(rs["summarized_ids"]) > 0
    # everything the summary swallowed went through rescue first
    assert set(rs["summarized_ids"]) <= rescued_ids
    # the view is shorter, ends verbatim on the newest message, and starts from
    # user words the summary did not take
    assert len(out["llm_input_messages"]) < len(msgs)
    assert out["llm_input_messages"][-1] is msgs[-1]
    assert out["context"]["compaction"]["l2_at"] == len(msgs)



async def test_compact_l2_failure_keeps_masked_view_and_sets_cooldown(monkeypatch):
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)

    async def _boom(*a, **k):
        raise RuntimeError("llm down")
    monkeypatch.setattr(compaction, "l2_update", _boom)
    compact = _make_compact(_NoTreeAdapter())
    msgs = _big_history()
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)
    # no summary written; nothing dropped (masking cannot fail, so the masked
    # view is what the model gets — here all plain user text, i.e. every message);
    # cooldown armed; the checkpoint boundary from step ① is still recorded.
    assert "running_summary" not in out["context"]
    assert [m.id for m in out["llm_input_messages"]] == [m.id for m in msgs]
    assert out["llm_input_messages"][-1] is msgs[-1]
    assert "l2_at" not in out["context"]["compaction"]
    assert out["context"]["compaction"]["masked_until"]
    assert compaction.in_cooldown("t") is True


async def test_compact_idempotent_on_second_run(monkeypatch):
    compaction.clear_cooldowns()
    compact = _make_compact(_NoTreeAdapter())
    msgs = [HumanMessage(content="a"), AIMessage(content="b")]
    out1 = await compact({"messages": msgs}, {"configurable": {"thread_id": "t"}})
    out2 = await compact({"messages": msgs}, {"configurable": {"thread_id": "t"}})
    assert out1["llm_input_messages"] == out2["llm_input_messages"]


# ── Task 14: integration regressions ───────────────────────────────────────

def test_boundary_alignment_never_orphans_toolmsg(monkeypatch):
    # cut lands exactly between an AIMessage(tool_calls) and its ToolMessage:
    # split_tail + align_to_turn_boundary must pull the pair together.
    msgs = []
    for i in range(30):
        msgs.append(HumanMessage(content=f"u{i}"))
    # tail boundary engineered to fall on a tool-pair
    ai = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": "x"}, "id": "tc"}])
    tm = ToolMessage(content="r", tool_call_id="tc", name="read_file")
    msgs = msgs[:15] + [ai, tm] + msgs[15:]

    head, tail = compaction.split_tail(
        msgs, tail_tokens=1, min_messages=len(msgs) - 16,
        token_counter=count_tokens_approximately,
    )
    cut = compaction.align_to_turn_boundary(msgs, len(head))
    # if tail would start on the ToolMessage, alignment moved cut back onto its
    # parent AIMessage so the pair stays intact.
    if cut < len(msgs):
        assert not (isinstance(msgs[cut], ToolMessage))


async def test_compact_never_mutates_state_messages():
    compaction.clear_cooldowns()
    compact = _make_compact(_NoTreeAdapter())
    big = "Q" * 5000
    ai = AIMessage(content="", tool_calls=[
        {"name": "export_job_context", "args": {}, "id": "tc"}])
    tm = ToolMessage(content=big, tool_call_id="tc", name="export_job_context")
    msgs = [HumanMessage(content="hi"), ai, tm] + [
        HumanMessage(content=f"m{i}") for i in range(30)]
    snapshot = [m.content for m in msgs]
    await compact({"messages": msgs}, {"configurable": {"thread_id": "t"}})
    # authoritative history untouched (L1 produced copies, not in-place edits)
    assert [m.content for m in msgs] == snapshot



async def test_checkpoint_masking_alone_brings_a_long_thread_under_target(monkeypatch):
    """Real token counts, no monkeypatch: 30 x 20k-char tool results (~150k
    tokens) pass the trigger; masking the part before the tail is enough, so no
    summary model call is made."""
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    target = compaction.compute_compaction_budgets(None)["target_tokens"]
    big = "W" * 20_000
    msgs = []
    for i in range(30):
        msgs += [AIMessage(content="", id=f"a{i}", tool_calls=[
                     {"name": "export_job_context", "args": {}, "id": f"tc{i}"}]),
                 ToolMessage(content=big, tool_call_id=f"tc{i}", id=f"t{i}",
                             name="export_job_context")]
    msgs += [HumanMessage(content=f"recent {i}", id=f"r{i}") for i in range(20)]
    raw = count_tokens_approximately(msgs)
    assert raw > trigger

    model = _CountingSummaryModel()
    from topdown_agent.agent.graph import _make_compact_node
    compact = _make_compact_node(summary_model=model, adapter=_NoTreeAdapter(), rescue_hook=None)
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)

    view = out["llm_input_messages"]
    assert count_tokens_approximately(view) < target < raw
    assert model.calls == 0
    assert "running_summary" not in out["context"]
    assert out["context"]["compaction"]["masked_until"]
    assert len(view) == len(msgs)                      # masked, not dropped
    assert view[1].content.startswith("[已压缩 export_job_context")
    assert view[1].tool_call_id == "tc0"               # pair intact
    assert view[-1] is msgs[-1]                        # the tail stays verbatim



async def test_compact_summarized_ids_no_duplicates(monkeypatch):
    """A second L2 (after enough new messages) must not accumulate duplicate ids."""
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    model = _CountingSummaryModel()
    from topdown_agent.agent.graph import _make_compact_node
    compact = _make_compact_node(summary_model=model, adapter=_NoTreeAdapter(), rescue_hook=None)
    msgs = _big_history()
    cfg2 = {"configurable": {"thread_id": "t2"}}

    out1 = await _compact_after_reminder(compact, {"messages": msgs}, cfg2)
    rs1 = out1["context"]["running_summary"]
    assert len(rs1["summarized_ids"]) > 0

    # enough new messages to clear the thrash guard, so L2 really runs again
    more = msgs + [HumanMessage(content="N" * 5000, id=f"n{i}")
                   for i in range(cfg.L2_MIN_NEW_MESSAGES + 3)]
    out2 = await compact({"messages": more, "context": out1["context"]}, cfg2)
    assert model.calls == 2
    ids = out2["context"]["running_summary"]["summarized_ids"]
    assert len(ids) == len(set(ids)), "summarized_ids must have no duplicates"
    assert set(rs1["summarized_ids"]) < set(ids)


# ── m3a 规则 1：最近的用户原话永不被压缩掉 ─────────────────────────────────

class _RecordingSummaryModel:
    def __init__(self):
        self.prompts = []

    async def ainvoke(self, msgs, config=None):
        self.prompts.append("\n".join(str(m.content) for m in msgs))
        return AIMessage(content="## 分析目标与意图\nfolded head")



async def test_compact_keeps_user_words_verbatim_outside_tail(monkeypatch):
    """60 条消息、尾部保护只覆盖最后 5 条时，用户原话（预算内）仍逐字存在。"""
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    monkeypatch.setenv("STUDIO_COMPACTION_TAIL_MIN_MESSAGES", "5")
    monkeypatch.setenv("STUDIO_COMPACTION_TAIL_TOKENS", "10")

    # human 只在 0 / 10 / 20，其余是 AI 文本 —— 三条 human 全在保护窗之外。
    msgs = [
        (HumanMessage(content=f"用户原话 {i}：锁 1% FDR", id=f"m{i}")
         if i in (0, 10, 20) else AIMessage(content=f"助手回复 {i}", id=f"m{i}"))
        for i in range(60)
    ]
    model = _RecordingSummaryModel()
    from topdown_agent.agent.graph import _make_compact_node
    compact = _make_compact_node(
        summary_model=model, adapter=_NoTreeAdapter(), rescue_hook=None)
    out = await _compact_after_reminder(compact, {"messages": msgs}, {"configurable": {"thread_id": "keep"}})

    view = out["llm_input_messages"]
    assert len(view) == 8                     # 3 user messages + the last 5
    assert msgs[20] in view                   # same object, verbatim
    assert [m.content for m in view[:3]] == [
        msgs[0].content, msgs[10].content, msgs[20].content]
    rs = out["context"]["running_summary"]
    assert {"m0", "m10", "m20"}.isdisjoint(set(rs["summarized_ids"]))
    prompt = model.prompts[0]
    assert "用户最近原话" in prompt
    assert prompt.index("用户原话 20") < prompt.index("【本次新增")
    # the summarised span is what the user did NOT write
    assert "助手回复 1" in prompt.split("【本次新增")[1]


async def test_compact_user_budget_keeps_newest_and_notices_take_none(monkeypatch):
    """Over budget, the oldest user messages go into the summary; the newest is
    always kept; a goal notice is never counted as user words."""
    from topdown_agent.agent import goal
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    monkeypatch.setenv("STUDIO_COMPACTION_TAIL_MIN_MESSAGES", "5")
    monkeypatch.setenv("STUDIO_COMPACTION_TAIL_TOKENS", "10")
    one = count_tokens_approximately([HumanMessage(content="用户 " + "x" * 400)])
    monkeypatch.setenv("STUDIO_COMPACTION_USER_VERBATIM_TOKENS", str(one * 2 + 5))

    msgs = []
    for i in range(60):
        if i in (0, 10, 20):
            msgs.append(HumanMessage(content=f"用户 {i} " + "x" * 400, id=f"m{i}"))
        elif i == 25:
            msgs.append(HumanMessage(content="继续目标 " + "g" * 4000,
                                     id=f"{goal.NOTICE_ID_PREFIX}25"))
        else:
            msgs.append(AIMessage(content=f"助手回复 {i}", id=f"m{i}"))
    out = await _compact_after_reminder(_make_compact_with_model(_CountingSummaryModel()), {"messages": msgs}, _CFG)
    ids = set(out["context"]["running_summary"]["summarized_ids"])
    view_ids = [m.id for m in out["llm_input_messages"]]
    assert "m0" in ids                                   # oldest, over budget
    assert {"m10", "m20"}.isdisjoint(ids)                # the newest two fit
    assert f"{goal.NOTICE_ID_PREFIX}25" in ids           # a notice never takes a slot
    assert view_ids[:2] == ["m10", "m20"]



async def test_compact_overflow_retries_exhausted_enters_cooldown(monkeypatch):
    """摘要请求次次超窗 → 重试用尽后照常进冷却，本轮保留遮蔽后的视图。"""
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)

    class _AlwaysOverflow:
        calls = 0

        async def ainvoke(self, msgs, config=None):
            type(self).calls += 1
            raise RuntimeError("maximum context length is 65536 tokens")

    from topdown_agent.agent.graph import _make_compact_node
    compact = _make_compact_node(
        summary_model=_AlwaysOverflow(), adapter=_NoTreeAdapter(), rescue_hook=None)
    msgs = _big_history()
    out = await _compact_after_reminder(compact, {"messages": msgs}, {"configurable": {"thread_id": "ov"}})

    assert _AlwaysOverflow.calls == cfg.L2_OVERFLOW_MAX_RETRIES + 1
    assert "running_summary" not in out["context"]
    assert len(out["llm_input_messages"]) == len(msgs)
    assert compaction.in_cooldown("ov") is True


# ── m3a 规则 3：回合中途也能触发压缩 ───────────────────────────────────────


async def test_compact_forces_l2_once_inside_cooldown_when_far_over(monkeypatch):
    """During cooldown, prompt exceeding safe bypass threshold (< window) forces one L2 pass."""
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_BYPASS + 1)
    compaction.set_cooldown("hot")
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    hot = {"configurable": {"thread_id": "hot"}}
    msgs = _big_history()

    out1 = await _compact_after_reminder(compact, {"messages": msgs}, hot)
    assert "folded head" in out1["context"]["running_summary"]["summary"]
    assert len(out1["llm_input_messages"]) < len(msgs)
    # 冷却本身没被取消，额度已用尽 → 第二轮（已过防抖）不再强制
    assert compaction.in_cooldown("hot") is True
    more = msgs + [HumanMessage(content="N" * 5000, id=f"n{i}")
                   for i in range(cfg.L2_MIN_NEW_MESSAGES + 3)]
    out2 = await compact({"messages": more, "context": out1["context"]}, hot)
    assert model.calls == 1
    assert out2["context"]["running_summary"] == out1["context"]["running_summary"]
    assert out2["llm_input_messages"] == compaction.build_view(more, out2["context"], thread_id="t")



async def test_compact_respects_cooldown_when_only_slightly_over(monkeypatch):
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, (_DEFAULT_TRIGGER + _DEFAULT_BYPASS) // 2)
    compaction.set_cooldown("warm")
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _big_history()
    out = await compact({"messages": msgs}, {"configurable": {"thread_id": "warm"}})
    assert model.calls == 0
    assert "running_summary" not in out["context"]
    assert len(out["llm_input_messages"]) == len(msgs)


def test_apply_l0_spills_within_one_batch_over_turn_budget(tmp_path):
    """一次 tools 执行里多个调用：单条都没超落盘线，合计超预算就逐个落盘。"""
    from topdown_agent.agent.graph import _apply_l0_to_tool_messages

    each = cfg.TOOL_RESULT_SPILL_CHARS - 5_000        # 单条不触发落盘
    n = cfg.TOOL_RESULT_TURN_BUDGET_CHARS // each + 1  # 合计超预算
    assert each * n > cfg.TOOL_RESULT_TURN_BUDGET_CHARS
    tool_messages = [
        ToolMessage(content=chr(ord("A") + i) * each, tool_call_id=f"b{i}",
                    name="export_job_context")
        for i in range(n)
    ]
    out = _apply_l0_to_tool_messages(tool_messages, workspace_root=str(tmp_path), thread_id="t")
    spilled = [m for m in out if trs.is_handle(m.content)]
    assert spilled, "合计超预算时必须有结果被落盘"
    assert sum(len(m.content) for m in out) <= cfg.TOOL_RESULT_TURN_BUDGET_CHARS
    for m in spilled:
        assert (tmp_path / ".msryzen/state/threads/t/tool-results" / f"{m.tool_call_id}.txt").exists()
    # tool_call_id / name 一律保留，不制造孤儿 tool-pair
    assert [m.tool_call_id for m in out] == [f"b{i}" for i in range(n)]


# ── 已摘要部分不再计入：长线程不应每步重跑 L2 ──────────────────────────────

async def test_compact_does_not_resummarize_what_the_summary_covers():
    """A goal case with 741 messages re-ran L2 before every step (~110 s each)
    because the already-summarized head was still measured."""
    from topdown_agent.agent.graph import _make_compact_node
    compaction.clear_cooldowns()
    model = _CountingSummaryModel()
    compact = _make_compact_node(summary_model=model, adapter=_NoTreeAdapter(), rescue_hook=None)
    msgs = _big_history(n=120)                       # ~150k tokens in all
    covered = [m.id for m in msgs[:100]]
    state = {"messages": msgs, "context": {"running_summary": {
        "summary": "## 分析目标与意图\nearlier work", "summarized_ids": covered}}}
    out = await compact(state, {"configurable": {"thread_id": "t-live"}})
    assert model.calls == 0                          # the 20 live messages are under the trigger
    assert [m.id for m in out["llm_input_messages"]] == [m.id for m in msgs[100:]]
    assert out["context"]["running_summary"]["summarized_ids"] == covered


# ── v2: append-only prefix, thrash guard, archive, pairs ────────────────────

def _long_tool_thread():
    msgs = []
    for i in range(25):
        msgs += [AIMessage(content="", id=f"a{i}", tool_calls=[
                     {"name": "export_job_context", "args": {}, "id": f"tc{i}"}]),
                 ToolMessage(content="W" * 20_000, tool_call_id=f"tc{i}", id=f"t{i}",
                             name="export_job_context")]
    msgs += [HumanMessage(content=f"recent {i}", id=f"r{i}") for i in range(12)]
    for i in range(4):                       # maskable results that stay after the boundary
        msgs += [AIMessage(content="", id=f"sa{i}", tool_calls=[
                     {"name": "export_job_context", "args": {}, "id": f"stc{i}"}]),
                 ToolMessage(content="S" * 3000, tool_call_id=f"stc{i}", id=f"st{i}",
                             name="export_job_context")]
    msgs += [HumanMessage(content=f"last {i}", id=f"l{i}") for i in range(4)]
    return msgs


def _sig(msgs):
    return [(type(m).__name__, m.id, m.content, getattr(m, "tool_calls", None)) for m in msgs]


async def test_view_prefix_is_append_only_between_checkpoints(monkeypatch):
    """After a checkpoint, new messages only extend the view: the previous view is
    an unchanged prefix of the next one (that is what keeps the prompt cache warm)."""
    compaction.clear_cooldowns()
    _pin_130k_window(monkeypatch)
    compact = _make_compact(_NoTreeAdapter())
    msgs = _long_tool_thread()
    k = len(msgs) - 4
    out1 = await _compact_after_reminder(compact, {"messages": msgs[:k]}, _CFG)
    assert out1["context"]["compaction"]["masked_until"]        # a checkpoint happened
    assert any(m.content.startswith("[已压缩") for m in out1["llm_input_messages"])

    out2 = await compact({"messages": msgs[:k + 3], "context": out1["context"]}, _CFG)
    v1, v2 = out1["llm_input_messages"], out2["llm_input_messages"]
    assert out2["context"]["compaction"] == out1["context"]["compaction"]   # no new checkpoint
    assert len(v2) == len(v1) + 3
    assert _sig(v2[:len(v1)]) == _sig(v1)

    # and a restart (no llm_input_messages, only the state) rebuilds the same view
    out3 = await compact({"messages": msgs[:k + 3], "context": out2["context"]}, _CFG)
    assert _sig(out3["llm_input_messages"]) == _sig(v2)


async def test_thrash_guard_second_over_target_call_does_not_call_summary_again(monkeypatch):
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)   # stays over target forever
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _big_history()
    out1 = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)
    assert model.calls == 1
    more = msgs + [HumanMessage(content="N" * 5000, id=f"n{i}")
                   for i in range(cfg.L2_MIN_NEW_MESSAGES - 1)]
    out2 = await compact({"messages": more, "context": out1["context"]}, _CFG)
    assert model.calls == 1                                       # guard held
    assert out2["context"]["running_summary"] == out1["context"]["running_summary"]
    assert out2["context"]["compaction"]["l2_at"] == len(msgs)
    # one more message reaching L2_MIN_NEW_MESSAGES releases it
    more2 = more + [HumanMessage(content="N" * 5000, id="n-last")]
    await compact({"messages": more2, "context": out2["context"]}, _CFG)
    assert model.calls == 2


async def test_compact_never_orphans_a_tool_pair_in_the_view(monkeypatch):
    compaction.clear_cooldowns()
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    msgs = _long_tool_thread()
    out = await _compact_after_reminder(_make_compact_with_model(_CountingSummaryModel()), {"messages": msgs}, _CFG)
    view = out["llm_input_messages"]
    parents = {tc["id"] for m in view if isinstance(m, AIMessage) for tc in m.tool_calls}
    children = {m.tool_call_id for m in view if isinstance(m, ToolMessage)}
    assert children <= parents and parents <= children


def test_apply_l0_archives_a_result_over_600_chars_and_leaves_inline_unchanged(tmp_path):
    from topdown_agent.agent.graph import _apply_l0_to_tool_messages
    mid = "M" * (cfg.TOOL_RESULT_ARCHIVE_CHARS + 100)
    small = "s" * cfg.TOOL_RESULT_ARCHIVE_CHARS
    out = _apply_l0_to_tool_messages(
        [ToolMessage(content=mid, tool_call_id="c1", name="export_job_context"),
         ToolMessage(content=small, tool_call_id="c2", name="export_job_context")],
        workspace_root=str(tmp_path), thread_id="t")
    assert out[0].content == mid and out[1].content == small        # inline unchanged
    assert (tmp_path / ".msryzen/state/threads/t/tool-results" / "c1.txt").read_text() == mid
    assert not (tmp_path / ".msryzen/state/threads/t/tool-results" / "c2.txt").exists()    # at the limit: not archived
    # the stub a checkpoint later writes names exactly that file
    stub = compaction.mask_span([out[0]], all_messages=out, thread_id="t")[0].content
    assert ".msryzen/state/threads/t/tool-results/c1.txt" in stub


# ── DEC-189 (FIX-C4): thresholds are in what the model actually reads ───────
# Round-4 long tasks reached 150K real input while the 4-chars/token estimate
# of the same prompt was ~60K, so no checkpoint ever ran. The fixture below has
# that shape: Chinese/JSON tool results the estimate undercounts, and the last
# reply's usage says what the provider really counted.

_ZH = "鉴定结果：肽段谱图匹配 45 条，蛋白 41 个，错误率 1%；路径 /ws/out/psm.tsv。"


# Calibrated on the pre-slim prompt (stack/base _est_t(msgs[:-2], {}) == 71_720 at 150K real)
# so slimming SYSTEM_PROMPT keeps the same real/estimate scale rather than inflating it.
_REAL_OVER_EST = 150_000 / 71_720


# Sized so that masking alone brings this history under the target (DEC-364
# lines 45K/18K, 10K tail; it was 40 rounds of 80 repeats at 53K/23K/12K).
def _long_task_history(rounds=32, usage=None, size=125):
    msgs = [HumanMessage(content="目标：比较 5/10/20 ppm 容差下的鉴定数，交付对照表。", id="goal")]
    for i in range(rounds):
        calls = [{"name": "run_workflow", "args": {"workflow_id": f"wf{i}"}, "id": f"c{i}"}]
        if i == 1:
            calls = [{"name": "update_goal", "args": {"status": "active", "reason": "审计中"},
                      "id": f"c{i}"}]
        msgs += [AIMessage(content="", tool_calls=calls, id=f"a{i}"),
                 ToolMessage(content=_ZH * size, tool_call_id=f"c{i}", id=f"t{i}",
                             name=calls[0]["name"])]
    if usage is None:
        usage = round(_REAL_OVER_EST * _est_t(msgs, {}))
    msgs.append(AIMessage(content="", id="last", tool_calls=[
        {"name": "read_file", "args": {"path": "/ws/out/psm.tsv"}, "id": "clast"}],
        usage_metadata={"input_tokens": usage, "output_tokens": 300,
                        "total_tokens": usage + 300}))
    msgs.append(ToolMessage(content=_ZH * 10, tool_call_id="clast", id="tlast", name="read_file"))
    return msgs


def _estimate(msgs, ctx):
    return compaction.measure_prompt_tokens(
        {"messages": msgs, "context": ctx}, msgs,
        token_counter=count_tokens_approximately)


# FIX-C7: these sessions carry the production tool definitions, as real ones do;
# without them the whole prefix's real size is folded into the history ratio.
_PROD_TOOL_TOKENS = 12_967          # the 43 production tool schemas (g5fix4/c tooltok.py)


def _est_t(msgs, ctx):
    return _estimate(msgs, ctx) + _PROD_TOOL_TOKENS


def _usage_ratio(msgs):
    return compaction.usage_prompt_tokens(msgs[-2]) / _est_t(msgs[:-2], {})


async def test_checkpoint_fires_on_the_real_input_the_estimate_misses(monkeypatch):
    """Reproduces the real-input blind spot: estimate well under trigger, real input over it."""
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    msgs = _long_task_history()
    usage = compaction.usage_prompt_tokens(msgs[-2])
    assert _est_t(msgs, {}) < 100_000 < trigger < usage   # the old blind spot
    model = _CountingSummaryModel()
    c = _make_compact_with_model(model, tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(c, {"messages": msgs}, _CFG)
    assert out["context"]["compaction"]["masked_until"]          # a checkpoint ran
    view = out["llm_input_messages"]
    assert view[-1] is msgs[-1] and len(view) == len(msgs)        # masked, not dropped
    # real units after masking: the reply's ratio applied to the masked view
    ratio = _usage_ratio(msgs)
    assert ratio * _est_t(view, out["context"]) < trigger


async def test_without_usage_the_estimate_counts_tool_definitions(monkeypatch):
    """No usage anywhere: the plain estimate stands, tool schemas included."""
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    msgs = [m for m in _long_task_history() if m.id not in ("last", "tlast")]
    est = _estimate(msgs, {})
    assert est < trigger
    from topdown_agent.agent.graph import _make_compact_node
    quiet = _make_compact_node(summary_model=_CountingSummaryModel(),
                               adapter=_NoTreeAdapter(), tool_tokens=0)
    out = await quiet({"messages": msgs}, _CFG)
    assert "compaction" not in out["context"]
    loud = _make_compact_node(summary_model=_CountingSummaryModel(), adapter=_NoTreeAdapter(),
                              tool_tokens=trigger - est + 1)
    out = await _compact_after_reminder(loud, {"messages": msgs}, _CFG)
    assert out["context"]["compaction"]["masked_until"]

def test_usage_prompt_tokens_counts_cache_once():
    m = lambda u: AIMessage(content="", usage_metadata=u)
    # LangChain total already includes the cache parts
    assert compaction.usage_prompt_tokens(m({"input_tokens": 1000, "output_tokens": 1, "total_tokens": 1001,
        "input_token_details": {"cache_read": 600, "cache_creation": 100}})) == 1000
    # a provider reporting input net of cache gets them added back
    assert compaction.usage_prompt_tokens(m({"input_tokens": 200, "output_tokens": 1, "total_tokens": 201,
        "input_token_details": {"cache_read": 700, "cache_creation": 100}})) == 1000
    assert compaction.usage_prompt_tokens(AIMessage(content="x")) == 0
    assert compaction.usage_prompt_tokens(HumanMessage(content="x")) == 0
    raw_anthropic = AIMessage(
        content="",
        response_metadata={
            "usage": {
                "input_tokens": 5000,
                "output_tokens": 25,
                "cache_read_input_tokens": 3000,
                "cache_creation_input_tokens": 1000,
            }
        },
    )
    assert compaction.usage_prompt_tokens(raw_anthropic) == 9000

async def test_after_a_checkpoint_the_next_turns_do_not_checkpoint_again(monkeypatch):
    """Hysteresis: each later call reads the masked view (its usage says so) plus
    one more tool result; five turns on, the boundary has not moved."""
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    msgs = _long_task_history()
    ratio = _usage_ratio(msgs)
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model, tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)
    first = dict(out["context"]["compaction"])
    for t in range(5):
        ctx = out["context"]
        real = int(ratio * _est_t(out["llm_input_messages"], ctx))
        assert real < trigger
        msgs = msgs + [
            AIMessage(content="", id=f"n{t}", tool_calls=[
                {"name": "read_file", "args": {"path": f"/ws/{t}"}, "id": f"nc{t}"}],
                usage_metadata={"input_tokens": real, "output_tokens": 200,
                                "total_tokens": real + 200}),
            ToolMessage(content=_ZH * 20, tool_call_id=f"nc{t}", id=f"nt{t}", name="read_file")]
        out = await compact({"messages": msgs, "context": ctx}, _CFG)
        assert out["context"]["compaction"] == first        # no new checkpoint
    assert model.calls == 0


async def test_checkpoint_keeps_goal_and_ledger(monkeypatch):
    """What must survive a checkpoint: the user's goal verbatim, the update_goal
    call and its pair, and the artifact ledger of what was run."""
    compaction.clear_cooldowns()
    _pin_130k_window(monkeypatch)
    msgs = _long_task_history()
    state = {"messages": msgs, "context": {"user_hooks": {"h": 1}}}
    c = _make_compact_with_model(_CountingSummaryModel(), tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(c, state, _CFG)
    assert out["context"]["compaction"]["masked_until"]
    assert set(out) == {"llm_input_messages", "context"}
    assert out["context"]["user_hooks"] == {"h": 1}
    view = out["llm_input_messages"]
    assert view[0].content == msgs[0].content                         # goal verbatim
    ug = next(m for m in view if isinstance(m, AIMessage) and m.id == "a1")
    assert ug.tool_calls[0]["name"] == "update_goal"
    assert ug.tool_calls[0]["args"] == {"status": "active", "reason": "审计中"}
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "c1" for m in view)
    ledger = out["context"]["artifact_ledger"]
    assert "run_workflow: wf0" in ledger
    assert view[-1].content == msgs[-1].content                       # tail verbatim, numbers intact


async def _checkpointed(monkeypatch):
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    msgs = _long_task_history()
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model, tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(compact, {"messages": msgs}, _CFG)
    ratio = _usage_ratio(msgs)
    assert ratio * _est_t(out["llm_input_messages"], out["context"]) < trigger
    return msgs, model, compact, out, trigger


async def test_failed_call_after_checkpoint_does_not_checkpoint_again(monkeypatch):
    """Reviewer A: the call after the checkpoint errors (no usage), the run goes on."""
    msgs, model, compact, out, _ = await _checkpointed(monkeypatch)
    first = dict(out["context"]["compaction"])
    msgs2 = msgs + [AIMessage(content="请求过于频繁", id="err1",
                              response_metadata={"llm_error": "RateLimitError"}),
                    HumanMessage(content="继续", id="h2")]
    out2 = await compact({"messages": msgs2, "context": out["context"]}, _CFG)
    assert out2["context"]["compaction"] == first and model.calls == 0


async def test_new_user_turn_after_checkpoint_does_not_checkpoint_again(monkeypatch):
    """Reviewer B case A: compact re-entered on a new human message, no new usage."""
    msgs, model, compact, out, _ = await _checkpointed(monkeypatch)
    first = dict(out["context"]["compaction"])
    out2 = await compact({"messages": msgs + [HumanMessage(content="继续", id="h2")],
                          "context": out["context"]}, _CFG)
    assert out2["context"]["compaction"] == first and model.calls == 0


async def test_reply_without_usage_after_checkpoint_does_not_checkpoint_again(monkeypatch):
    """Reviewer B case B: the next reply carries no usage at all."""
    msgs, model, compact, out, _ = await _checkpointed(monkeypatch)
    first = dict(out["context"]["compaction"])
    msgs2 = msgs + [AIMessage(content="", id="nu", tool_calls=[
                        {"name": "read_file", "args": {"path": "/x"}, "id": "ncu"}]),
                    ToolMessage(content=_ZH * 5, tool_call_id="ncu", id="ntu", name="read_file")]
    out2 = await compact({"messages": msgs2, "context": out["context"]}, _CFG)
    assert out2["context"]["compaction"] == first and model.calls == 0


async def test_recorded_scale_stands_when_no_reply_ever_had_usage(monkeypatch):
    """A session with no usage anywhere still uses the scale a checkpoint recorded."""
    compaction.clear_cooldowns()
    trigger = _pin_130k_window(monkeypatch)
    msgs = [m for m in _long_task_history() if m.id not in ("last", "tlast")]
    est = _est_t(msgs, {})
    assert est < trigger
    scale = trigger / est + 0.5
    ctx = {"compaction": {"masked_until": None, "scale": scale, "scale_after": "nowhere"}}
    c = _make_compact_with_model(_CountingSummaryModel(), tool_tokens=_PROD_TOOL_TOKENS)
    out = await _compact_after_reminder(c, {"messages": msgs, "context": ctx}, _CFG)
    assert out["context"]["compaction"]["masked_until"]               # measured with the recorded scale


async def test_after_checkpoint_growth_without_usage_still_measured_in_real_units(monkeypatch):
    """The other half: with no usage since the checkpoint, the recorded scale
    (not the bare estimate) still sees real growth past the trigger."""
    msgs, model, compact, out, trigger = await _checkpointed(monkeypatch)
    first = dict(out["context"]["compaction"])
    ratio = _usage_ratio(msgs)
    grown = list(msgs)
    for t in range(80):
        grown += [AIMessage(content="", id=f"g{t}", tool_calls=[
                      {"name": "read_file", "args": {"path": f"/g/{t}"}, "id": f"gc{t}"}]),
                  ToolMessage(content=_ZH * 80, tool_call_id=f"gc{t}", id=f"gt{t}", name="read_file")]
        view = compaction.build_view(grown, out["context"], thread_id="t")
        if ratio * _est_t(view, out["context"]) > trigger * 1.05:
            break
    assert _estimate(view, out["context"]) < trigger   # bare estimate is blind
    out2 = await _compact_after_reminder(compact, {"messages": grown, "context": out["context"]}, _CFG)
    assert out2["context"]["compaction"]["masked_until"] != first["masked_until"]


async def test_no_usage_yet_keeps_the_absolute_lines():
    out = await _make_compact(_NoTreeAdapter())(
        {"messages": [HumanMessage(content="hi", id="h")]}, _CFG)
    assert out["context"]["compaction_limits"] == {
        "trigger_tokens": _DEFAULT_TRIGGER, "target_tokens": _DEFAULT_TARGET}


async def test_overflow_reads_do_not_create_recursive_handles(tmp_path, monkeypatch):
    from tests.agent import test_permission_gating as pg
    from topdown_agent.agent import tool_registry

    content = "HEAD\n" + "Z" * (cfg.TOOL_RESULT_SPILL_CHARS + 100)

    class _Read:
        def __init__(self, name):
            self.name = name

        async def ainvoke(self, args, config=None):
            return content

    for name in ("bash", "read_file"):
        monkeypatch.setitem(tool_registry.TOOL_POLICY, name,
                            tool_registry.ToolPolicy(risk="low", read_only=True))
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: [_Read("bash"), _Read("read_file")])
    # A nearly-exhausted turn must shrink these reads without recursive handles.
    monkeypatch.setattr("topdown_agent.agent.graph._turn_inlined_chars",
                        lambda messages: cfg.TOOL_RESULT_TURN_BUDGET_CHARS - 2000)
    path = ".msryzen/state/threads/overflow-read/tool-results/original.txt"
    calls = [
        {"name": "bash", "args": {"commands": f"cat {path}"}, "id": "bash-read"},
        {"name": "read_file", "args": {"file_path": path}, "id": "file-read"},
    ]
    graph = pg._build_graph(tmp_path, [AIMessage(content="", tool_calls=calls),
                                     AIMessage(content="done")])
    config = {"configurable": {"thread_id": "overflow-read"}}
    import asyncio
    await asyncio.wait_for(graph.ainvoke({"messages": [HumanMessage(content="read results")],
                        "approval_mode": "auto",
                        "pending_approval": None, "approved_call_ids": []}, config), timeout=10)
    state = await graph.aget_state(config)
    results = [m for m in state.values["messages"] if isinstance(m, ToolMessage)]
    assert len(results) == 2
    assert sum(len(r.content) for r in results) <= 2000
    for result in results:
        assert result.content.startswith("HEAD\n")
        assert len(result.content) <= cfg.TOOL_RESULT_SPILL_CHARS
        assert "已截断" in result.content and "按条件查询" in result.content
        assert not trs.is_handle(result.content)
        assert not list(tmp_path.rglob(f"{result.tool_call_id}.txt"))


async def test_compact_view_points_to_the_thread_archive_deterministically(tmp_path):
    from topdown_agent.agent.graph import _make_compact_node
    rel = ".msryzen/state/threads/t/tool-results/result.txt"
    archive = tmp_path / rel
    archive.parent.mkdir(parents=True)
    archive.write_text("original output")
    class Adapter(_NoTreeAdapter):
        _workspace_root = tmp_path
        async def _workspace_root_for(self, thread_id):
            return tmp_path
    messages = [AIMessage(content="", id="a", tool_calls=[
        {"name": "run_workflow", "args": {"action": "status"}, "id": "result"}]),
        ToolMessage(content="result\n" + "x" * 5000, id="t", name="run_workflow", tool_call_id="result")]
    compact = _make_compact_node(summary_model=None, adapter=Adapter())
    state = {"messages": messages, "context": {"compaction": {"masked_until": "t"}}}
    first = (await compact(state, _CFG))["llm_input_messages"][1]
    second = (await compact(state, _CFG))["llm_input_messages"][1]
    assert rel in first.content
    assert first.model_dump_json().encode() == second.model_dump_json().encode()


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("missing_path", [
    "jobs/wrong-thread/run.tsv",
    ".msryzen/runs/missing-run/run.tsv",
    "data/missing.mzML",
])
async def test_missing_path_error_names_verified_jobs_path(
        tmp_path, monkeypatch, as_json, missing_path):
    import json
    from tests.agent import test_permission_gating as pg
    from tests.helpers.state import state_env
    from topdown_agent.agent import graph as graph_mod
    from topdown_agent.agent import tool_registry
    state_env(monkeypatch, tmp_path)
    assert not hasattr(graph_mod, "_verified_jobs_dir_hint")
    runs_dir = tmp_path / "ws" / ".msryzen" / "runs"
    runs_dir.mkdir(parents=True)
    legacy_jobs = tmp_path / "ws" / "jobs" / "path-error"
    legacy_jobs.mkdir(parents=True)

    class Missing:
        name = "bash"

        async def ainvoke(self, args, config=None):
            message = f"No such file or directory: {missing_path}"
            return json.dumps({"ok": False, "message": message}) if as_json else message

    monkeypatch.setitem(tool_registry.TOOL_POLICY, "bash",
                        tool_registry.ToolPolicy(risk="low", read_only=True))
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: [Missing()])
    graph = pg._build_graph(tmp_path, [AIMessage(content="", tool_calls=[
        {"name": "bash", "args": {"commands": f"cat {missing_path}"}, "id": "missing"}]),
        AIMessage(content="done")])
    config = {"configurable": {"thread_id": "path-error"}}
    await graph.ainvoke({"messages": [HumanMessage(content="read results")],
                        "approval_mode": "auto",
                        "pending_approval": None, "approved_call_ids": []}, config)
    state = await graph.aget_state(config)
    result = next(m.content for m in state.values["messages"] if isinstance(m, ToolMessage))
    message = json.loads(result)["message"] if as_json else result
    assert str(tmp_path) not in message
    assert "copy exactly" not in message


async def test_clear_trigger_above_small_window_trigger_does_not_block_compaction(monkeypatch):
    """Configured clear_trigger above a smaller window's trigger must clamp to trigger."""
    compaction.clear_cooldowns()
    monkeypatch.setenv("STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS", "150000")
    monkeypatch.setenv("STUDIO_COMPACTION_DEFAULT_WINDOW_TOKENS", "128000")
    _force_tokens(monkeypatch, 110_000)  # > 102,400 trigger and < 150,000 configured clear_trigger
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _big_history()

    rem = await compact({"messages": msgs, "context": {}}, _CFG)
    assert rem["context"].get("pre_compact_memory_reminder") == "pending"
    out = await compact({"messages": msgs, "context": rem["context"]}, _CFG)
    assert model.calls == 1
    assert "running_summary" in out["context"]


async def test_clear_trigger_below_summary_trigger_masks_without_running_l2(monkeypatch):
    """Stage 1 clear_trigger below summary trigger masks tool results without calling L2."""
    compaction.clear_cooldowns()
    monkeypatch.setenv("STUDIO_COMPACTION_CLEAR_TRIGGER_TOKENS", "150000")
    _force_tokens(monkeypatch, 200_000)  # > 150,000 clear_trigger and <= 800,000 summary trigger
    model = _CountingSummaryModel()
    compact = _make_compact_with_model(model)
    msgs = _long_tool_thread()

    out = await _compact_after_reminder(compact, {"messages": msgs, "context": {}}, _CFG)
    assert out["context"]["compaction"]["masked_until"]
    assert model.calls == 0
    assert "running_summary" not in out["context"]


async def test_clear_at_least_skipping_mask_still_rescues_and_records_ledgers_before_l2_drop(monkeypatch):
    """When clear_at_least_tokens skips Stage 1 masking, Stage 2 still rescues and records ledgers before drop."""
    compaction.clear_cooldowns()
    monkeypatch.setenv("STUDIO_COMPACTION_CLEAR_AT_LEAST_TOKENS", "999999")
    _force_tokens(monkeypatch, _DEFAULT_TRIGGER + 1)
    order: list[str] = []
    rescued_ids: set[str] = set()

    async def _rescue(dropped, thread_id):
        order.append("rescue")
        rescued_ids.update(m.id for m in dropped if m.id)

    class _Model:
        async def ainvoke(self, msgs, config=None):
            order.append("summary")
            return AIMessage(content="## 分析目标与意图\nfolded head")

    from topdown_agent.agent.graph import _make_compact_node

    compact = _make_compact_node(summary_model=_Model(), adapter=_NoTreeAdapter(), rescue_hook=_rescue)
    msgs = [
        HumanMessage(content="goal", id="u0"),
        AIMessage(
            content="", id="a0",
            tool_calls=[{"name": "write_file", "args": {"file_path": "/ws/out.tsv", "text": "x"}, "id": "c0"}],
        ),
        ToolMessage(content="ok", tool_call_id="c0", name="write_file", id="t0"),
        AIMessage(
            content="", id="a1",
            tool_calls=[{"name": "read_file", "args": {"file_path": "/ws/in.tsv"}, "id": "c1"}],
        ),
        ToolMessage(content="a\tb\n", tool_call_id="c1", name="read_file", id="t1"),
        *_big_history(n=30, chars=5000),
    ]

    out = await _compact_after_reminder(compact, {"messages": msgs, "context": {}}, _CFG)
    assert order == ["rescue", "summary"]
    rs = out["context"]["running_summary"]
    assert set(rs["summarized_ids"]) <= rescued_ids
    assert "write_file: /ws/out.tsv" in out["context"]["artifact_ledger"]
    assert any(p == "/ws/in.tsv" for p, _ in out["context"]["read_ledger"]["files"])


async def _compact_after_reminder(fn, state, cfg=_CFG):
    out = await fn(state, cfg)
    if out["context"].get("pre_compact_memory_reminder") != "pending":
        return out
    return await fn({**state, "context": out["context"]}, cfg)
