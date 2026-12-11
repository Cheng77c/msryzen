"""Tests for the multi-level compaction ladder (L1/L2) and its config."""
from __future__ import annotations

import pytest

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from topdown_agent.agent import compaction
from topdown_agent.agent import compaction_config as cfg
from topdown_agent.config.settings import CompactionSettings


def test_config_constants_present_and_typed():
    cs = CompactionSettings()
    budgets = compaction.compute_compaction_budgets(None, settings=cs)
    assert cfg.TOOL_RESULT_SPILL_CHARS == 20_000
    assert cfg.TOOL_RESULT_PREVIEW_CHARS == 2_000
    assert cfg.TOOL_RESULT_TURN_BUDGET_CHARS == 200_000
    assert cfg.TOOL_RESULT_ARCHIVE_CHARS == cfg.MASK_RESULT_MIN_CHARS == 600
    assert cs.default_window_tokens == 1_000_000
    assert cs.trigger_ratio == 0.8
    assert cs.trigger_cap_tokens == 200_000
    assert cs.target_ratio == 0.20875
    assert cs.clear_trigger_tokens is None
    assert cs.clear_at_least_tokens == 0
    assert cs.tail_tokens == 10_000
    assert cs.tail_min_messages == 8
    assert cfg.MASK_ARGS_MIN_CHARS == 800
    assert cfg.MASK_ARGS_KEEP_CHARS == 300
    assert cs.user_verbatim_tokens == 20_000
    assert cfg.ARTIFACT_LEDGER_MAX == 150
    assert cfg.L2_MIN_NEW_MESSAGES == 12
    assert cs.max_summary_tokens == 8_000
    assert cs.bypass_ratio == 1.5
    assert cfg.L2_FAILURE_COOLDOWN_S == 600
    for removed in (
        "CHECKPOINT_TRIGGER_TOKENS",
        "CHECKPOINT_TARGET_TOKENS",
        "CHECKPOINT_TRIGGER_CONTENT_TOKENS",
        "CHECKPOINT_TARGET_CONTENT_TOKENS",
        "DECLARED_WINDOW_TARGET_CONTENT_MAX",
    ):
        assert not hasattr(cfg, removed)
    assert budgets["trigger_tokens"] == 200_000
    assert budgets["target_tokens"] == 41_750
    assert budgets["target_tokens"] < budgets["trigger_tokens"]
    assert cs.tail_tokens < budgets["target_tokens"]


# ── Task 7: split_tail + align_to_turn_boundary ──────────────────────────────

def _ai_calls(*ids):
    return AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": f"f{i}"}, "id": i}
        for i in ids
    ])


def test_split_tail_protects_min_messages():
    msgs = [HumanMessage(content=f"m{i}") for i in range(50)]
    head, tail = compaction.split_tail(
        msgs, tail_tokens=10, min_messages=20,
        token_counter=count_tokens_approximately,
    )
    # token budget is tiny but min_messages forces ≥20 protected
    assert len(tail) >= 20
    assert head + tail == msgs


def test_split_tail_protects_by_tokens():
    # 200 short messages, generous min but a token budget that protects more
    msgs = [HumanMessage(content="word " * 50) for _ in range(200)]
    head, tail = compaction.split_tail(
        msgs, tail_tokens=40_000, min_messages=5,
        token_counter=count_tokens_approximately,
    )
    assert len(tail) > 5  # token budget dominated
    assert head + tail == msgs


def test_align_to_turn_boundary_pulls_orphan_toolmsg_into_tail():
    msgs = [
        HumanMessage(content="hi"),       # 0
        _ai_calls("c1"),                  # 1  parent
        ToolMessage(content="r", tool_call_id="c1", name="read_file"),  # 2 child
        HumanMessage(content="next"),     # 3
    ]
    # naive cut at 2 would orphan the ToolMessage from its parent at 1
    cut = compaction.align_to_turn_boundary(msgs, 2)
    assert cut == 1  # moved earlier so the pair stays together in the tail


# ── Task 8: mask_span (checkpoint masking, design §3.2) ──────────────────────

def test_mask_span_stubs_large_tool_result_and_names_the_archive_file():
    big = "D" * 5000
    span = [
        HumanMessage(content="ask"),           # non-tool — never masked
        _ai_calls("c1"),
        ToolMessage(content=big, tool_call_id="c1", name="export_job_context"),
    ]
    out = compaction.mask_span(span, all_messages=span, thread_id="t")
    assert out[0].content == "ask"
    assert out[2].content.startswith("[已压缩 export_job_context，原 5000 字符]")
    assert ".msryzen/state/threads/t/tool-results/c1.txt" in out[2].content   # where L0 archived the original
    assert out[2].tool_call_id == "c1"                 # shell + id preserved
    assert out[2].name == "export_job_context"
    assert len(out[2].content) < 500


def test_mask_span_keeps_small_inline_and_handles():
    from topdown_agent.agent import tool_result_storage as trs2
    handle = ('<persisted-tool-result tool="t" id="c2" bytes="9">\n…\n'
              '</persisted-tool-result>')
    assert trs2.is_handle(handle)
    span = [
        ToolMessage(content="tiny", tool_call_id="c1", name="export_job_context"),
        ToolMessage(content=handle, tool_call_id="c2", name="export_job_context"),
        ToolMessage(content="e" * 5000, tool_call_id="c3", name="export_job_context"),
    ]
    out = compaction.mask_span(span, all_messages=span)
    assert out[0] is span[0]          # under MASK_RESULT_MIN_CHARS → kept
    assert out[1] is span[1]          # already a handle → kept
    assert out[2].content != span[2].content


def test_mask_span_dedups_repeated_reads_keeping_latest():
    ai1 = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": "same.txt"}, "id": "r1"}])
    ai2 = AIMessage(content="", tool_calls=[
        {"name": "read_file", "args": {"file_path": "same.txt"}, "id": "r2"}])
    body = "L" * 2000
    span = [
        ai1, ToolMessage(content=body, tool_call_id="r1", name="read_file"),
        ai2, ToolMessage(content=body, tool_call_id="r2", name="read_file"),
    ]
    out = compaction.mask_span(span, all_messages=span)
    # earlier read of the same target → dedup marker; the latest is masked for
    # size (it is large) but NOT with the dedup marker.
    assert out[1].content == "[内容同前次读取]"
    assert "内容同前次读取" not in out[3].content
    assert out[3].content.startswith("[已压缩 read_file")


def test_mask_span_find_tools_recovery_hint():
    # find_tools results are not archived by id, so the stub must tell the
    # model to ask the catalogue again, not point at a file that was never written.
    ai = AIMessage(content="", tool_calls=[
        {"name": "find_tools", "args": {"op": "describe", "tool": "msfragger-closed"},
         "id": "d1"}])
    span = [ai, ToolMessage(content="S" * 5000, tool_call_id="d1", name="find_tools")]
    out = compaction.mask_span(span, all_messages=span, thread_id="t")
    assert "find_tools(op='describe', tool='msfragger-closed')" in out[1].content
    assert ".msryzen/state/threads/t/tool-results/" not in out[1].content


def test_mask_span_other_tools_point_at_the_archived_file():
    ai = AIMessage(content="", tool_calls=[
        {"name": "edit_workflow", "args": {"ops": []}, "id": "g1"}])
    span = [ai, ToolMessage(content="P" * 5000, tool_call_id="g1", name="edit_workflow")]
    out = compaction.mask_span(span, all_messages=span, thread_id="t")
    assert ".msryzen/state/threads/t/tool-results/g1.txt" in out[1].content
    assert "find_tools" not in out[1].content


# ── Task 9: read_summary_state + measure_prompt_tokens ───────────────────────

class _FakeRunningSummary:
    """Stand-in for langmem's RunningSummary (legacy checkpoint shape)."""
    def __init__(self, summary):
        self.summary = summary


def test_read_summary_state_new_dict():
    state = {"context": {"running_summary": {
        "summary": "six-section md", "summarized_ids": ["a", "b"]}}}
    text, ids = compaction.read_summary_state(state)
    assert text == "six-section md"
    assert ids == {"a", "b"}


def test_read_summary_state_legacy_object():
    state = {"context": {"running_summary": _FakeRunningSummary("old text")}}
    text, ids = compaction.read_summary_state(state)
    assert text == "old text"
    assert ids == set()


def test_read_summary_state_absent():
    assert compaction.read_summary_state({}) == (None, set())


def test_read_summary_state_ignores_removed_conversation_summary():
    state = {"conversation_summary": "old pre-langmem text"}
    text, ids = compaction.read_summary_state(state)
    assert text is None
    assert ids == set()


def test_measure_prompt_tokens_includes_canvas_summary():
    msgs = [HumanMessage(content="hi")]
    small = compaction.measure_prompt_tokens(
        {}, msgs, canvas_summary=None, token_counter=count_tokens_approximately)
    big = compaction.measure_prompt_tokens(
        {}, msgs, canvas_summary="Y" * 100_000,
        token_counter=count_tokens_approximately)
    # Active workflow summary must contribute to the measured prompt size.
    assert big > small + 10_000


# ── Task 10: SIX_SECTION_TEMPLATE + build_l2_summary_messages ────────────────

def test_summary_template_has_all_seven_headers():
    t = compaction.SUMMARY_TEMPLATE
    headers = ["分析目标与意图", "约束与偏好", "进展与发现", "关键决策",
               "待办与下一步", "关键上下文/坑", "工件与关键数值"]
    for header in headers:
        assert header in t
    assert t.count("## ") == 7
    # the prompt tells the model the same count it is given
    sys_msg = compaction.build_l2_summary_messages(
        prev_summary=None, dropped_messages=[HumanMessage(content="x")],
        max_summary_tokens=8000)[0]
    assert "七段" in sys_msg.content and "工件与关键数值" in sys_msg.content


def test_build_l2_summary_messages_embeds_prev_and_dropped():
    dropped = [
        HumanMessage(content="user asked about FDR"),
        AIMessage(content="I ran toppic with e_value 0.01"),
    ]
    msgs = compaction.build_l2_summary_messages(
        prev_summary="## 分析目标与意图\nlock 1% FDR",
        dropped_messages=dropped,
        max_summary_tokens=8000,
    )
    assert isinstance(msgs[0], SystemMessage)
    joined = "\n".join(str(m.content) for m in msgs)
    assert "lock 1% FDR" in joined          # prev summary fed in
    assert "user asked about FDR" in joined  # dropped content fed in
    assert "8000" in joined or "max" in joined.lower()  # budget instruction


# ── Task 11: l2_update + cooldown ────────────────────────────────────────────

class _OkModel:
    async def ainvoke(self, msgs, config=None):
        return AIMessage(content="## 分析目标与意图\nupdated summary")


class _BoomModel:
    async def ainvoke(self, msgs, config=None):
        raise RuntimeError("llm down")


async def test_l2_update_returns_new_summary_text():
    text = await compaction.l2_update(
        _OkModel(), prev_summary="old",
        dropped_messages=[HumanMessage(content="x")],
        max_summary_tokens=8000, config={},
    )
    assert "updated summary" in text


async def test_l2_update_raises_on_llm_failure():
    with pytest.raises(RuntimeError):
        await compaction.l2_update(
            _BoomModel(), prev_summary="old",
            dropped_messages=[HumanMessage(content="x")],
            max_summary_tokens=8000, config={},
        )


def test_cooldown_roundtrip():
    compaction.clear_cooldowns()
    assert compaction.in_cooldown("t1") is False
    compaction.set_cooldown("t1")
    assert compaction.in_cooldown("t1") is True
    # a different thread is unaffected
    assert compaction.in_cooldown("t2") is False


# ── m3a 规则 1：保留最近的用户原话 ───────────────────────────────────────────

def _counter(msgs):
    return count_tokens_approximately(msgs)


def test_user_messages_within_budget_keeps_newest_first_until_spent():
    msgs = []
    for i in range(30):
        msgs.append(HumanMessage(content=f"u{i} " + "w" * 400) if i % 10 == 0
                    else AIMessage(content=f"a{i}"))
    cost = _counter([msgs[0]])
    assert compaction.user_messages_within_budget(
        msgs, budget_tokens=10**6, token_counter=_counter) == {0, 10, 20}
    # room for two: the NEWEST two are kept, the oldest is the one that goes
    assert compaction.user_messages_within_budget(
        msgs, budget_tokens=cost * 2 + 1, token_counter=_counter) == {10, 20}


def test_user_messages_within_budget_always_keeps_the_newest_even_if_over_budget():
    msgs = [HumanMessage(content="old " * 50), AIMessage(content="a"),
            HumanMessage(content="new " * 5000)]
    assert compaction.user_messages_within_budget(
        msgs, budget_tokens=1, token_counter=_counter) == {2}
    assert compaction.user_messages_within_budget(
        [AIMessage(content="a")], budget_tokens=1, token_counter=_counter) == set()


def test_automatic_run_end_notices_do_not_take_the_users_budget():
    """D152: runs ending leave hidden HumanMessages the user never wrote; they
    neither count as user words nor eat the budget the user's own request needs."""
    from topdown_agent.agent import goal, run_wake

    msgs = [HumanMessage(content="把 st 1.raw 转成 mzML，告诉我位置和大小", id="u1"),
            AIMessage(content="已提交", id="a0")]
    for i in range(3):
        msgs += [HumanMessage(content="[Automatic notice] " + "N" * 20_000,
                              id=run_wake.notice_id(f"g{i}")),
                 AIMessage(content=f"结果 {i}", id=f"a{i + 1}")]
    msgs.append(HumanMessage(content="goal continue " + "G" * 20_000,
                             id=f"{goal.NOTICE_ID_PREFIX}abc"))
    assert compaction.is_notice(msgs[2]) and compaction.is_notice(msgs[-1])
    assert not compaction.is_user_message(msgs[2]) and compaction.is_user_message(msgs[0])
    assert compaction.user_messages_within_budget(
        msgs, budget_tokens=200, token_counter=_counter) == {0}


def test_skill_mentions_come_from_user_message_not_a_notice() -> None:
    """Skill mentions come from what the user wrote, never an automatic notice."""
    from topdown_agent.agent import heal, prompts, run_wake

    user_msg = HumanMessage(content="用 /tool:topfd 去卷积", id="u1")
    notice_msg = HumanMessage(
        content='[Automatic notice] 用 /tool:topfd {"tool": "msconvert"}',
        id=run_wake.notice_id("g1"),
    )
    assert heal._explicit_skill_updates([user_msg, AIMessage(content="已提交"), notice_msg]) == []
    invoked = prompts.explicit_skill_messages(user_msg)
    assert [m.additional_kwargs["skill_invocation"] for m in invoked] == ["tool:topfd"]


def test_explicit_skill_text_joins_text_blocks() -> None:
    from topdown_agent.agent import prompts

    message = HumanMessage(content=[
        {"type": "text", "text": "Use /tool:topfd"},
        {"type": "image_url", "image_url": {"url": "https://example.invalid/spectrum.png"}},
        "on the attached file.",
    ])

    assert prompts._human_text(message) == "Use /tool:topfd on the attached file."
    invoked = prompts.explicit_skill_messages(message)
    assert [m.additional_kwargs["skill_invocation"] for m in invoked] == ["tool:topfd"]


def test_bare_topfd_mention_does_not_invoke_tool_topfd() -> None:
    from topdown_agent.agent import prompts

    assert prompts.explicit_skill_messages(HumanMessage(content="用 /topfd 去卷积", id="u-bare")) == []


def test_mask_span_never_touches_user_or_ai_text():
    # only tool results and tool-call args are masked — the user's words (however
    # long) and the model's own prose stay verbatim.
    long_user = "U" * (cfg.MASK_RESULT_MIN_CHARS * 3)
    span = [HumanMessage(content=long_user, id="h1"),
            AIMessage(content="A" * (cfg.MASK_RESULT_MIN_CHARS * 3), id="a1")]
    out = compaction.mask_span(span, all_messages=span)
    assert out[0] is span[0] and out[1] is span[1]


def test_build_l2_summary_messages_appends_verbatim_user_words():
    msgs = compaction.build_l2_summary_messages(
        prev_summary="老摘要",
        dropped_messages=[AIMessage(content="要被压掉的")],
        max_summary_tokens=8000,
        verbatim_user_messages=[HumanMessage(content="锁 1% FDR 再跑一遍")],
    )
    joined = "\n".join(str(m.content) for m in msgs)
    assert "用户最近原话" in joined
    assert "锁 1% FDR 再跑一遍" in joined
    assert "不要摘进摘要" in joined
    # 不传时提示词与改动前逐字一致（不给普通路径加 token）
    plain = compaction.build_l2_summary_messages(
        prev_summary="老摘要",
        dropped_messages=[AIMessage(content="要被压掉的")],
        max_summary_tokens=8000,
    )
    assert "用户最近原话" not in "\n".join(str(m.content) for m in plain)


# ── m3a 规则 2：压缩请求自身超窗时从最旧的删起重试 ─────────────────────────

class _Overflow(Exception):
    """Unused placeholder for signature parity."""


def test_is_context_overflow_error_classifies():
    from langchain_core.exceptions import ContextOverflowError

    from topdown_agent.models.errors import ModelCallError

    assert compaction.is_context_overflow_error(ModelCallError("context_overflow")) is True
    assert compaction.is_context_overflow_error(ContextOverflowError("boom")) is True
    assert compaction.is_context_overflow_error(ModelCallError("rate_limit", status_code=429)) is False
    assert compaction.is_context_overflow_error(RuntimeError("llm down")) is False


class _OverflowThenOkModel:
    """Raises context overflow for the first ``fail_times`` calls, then succeeds."""

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.prompts: list[str] = []

    async def ainvoke(self, msgs, config=None):
        from topdown_agent.models.errors import ModelCallError

        self.prompts.append("\n".join(str(m.content) for m in msgs))
        if len(self.prompts) <= self.fail_times:
            raise ModelCallError("context_overflow", status_code=400)
        return AIMessage(content="## 分析目标与意图\nupdated summary")


async def test_l2_update_retries_dropping_oldest_on_overflow():
    dropped = [HumanMessage(content=f"片段{i}") for i in range(8)]
    model = _OverflowThenOkModel(fail_times=2)
    text = await compaction.l2_update(
        model, prev_summary="老摘要", dropped_messages=dropped,
        max_summary_tokens=8000, config={},
    )
    assert "updated summary" in text
    assert len(model.prompts) == 3           # 两次超窗 + 一次成功
    first, last = model.prompts[0], model.prompts[-1]
    assert "片段0" in first and "片段7" in first
    # 最新的片段留到最后，丢掉的是最旧的
    assert "片段7" in last and "片段6" in last
    assert "片段0" not in last and "片段3" not in last
    # 丢掉的条数如实写进提示词，摘要不至于谎称覆盖了它们
    assert "更早的 6 条" in last


async def test_l2_update_raises_after_max_overflow_retries():
    from topdown_agent.models.errors import ModelCallError

    model = _OverflowThenOkModel(fail_times=99)
    with pytest.raises(ModelCallError):
        await compaction.l2_update(
            model, prev_summary=None,
            dropped_messages=[HumanMessage(content=f"片段{i}") for i in range(8)],
            max_summary_tokens=8000, config={},
        )
    assert len(model.prompts) == cfg.L2_OVERFLOW_MAX_RETRIES + 1


async def test_l2_update_does_not_retry_non_overflow_failures():
    class _Boom:
        calls = 0

        async def ainvoke(self, msgs, config=None):
            type(self).calls += 1
            raise RuntimeError("llm down")

    m = _Boom()
    with pytest.raises(RuntimeError):
        await compaction.l2_update(
            m, prev_summary=None,
            dropped_messages=[HumanMessage(content="x"), HumanMessage(content="y")],
            max_summary_tokens=8000, config={},
        )
    assert _Boom.calls == 1


# ── m3a 规则 3：冷却期内的强制压缩额度 ─────────────────────────────────────

def test_try_bypass_cooldown_is_capped_and_survives_new_failures():
    compaction.clear_cooldowns()
    compaction.set_cooldown("t1")
    for _ in range(cfg.L2_COOLDOWN_BYPASS_MAX):
        assert compaction.try_bypass_cooldown("t1") is True
    assert compaction.try_bypass_cooldown("t1") is False
    # 再失败一次不该把额度发回去，否则冷却形同虚设
    compaction.set_cooldown("t1")
    assert compaction.try_bypass_cooldown("t1") is False
    # 别的线程不受影响
    assert compaction.try_bypass_cooldown("t2") is True


def test_cooldown_expiry_restores_bypass_budget(monkeypatch):
    compaction.clear_cooldowns()
    compaction.set_cooldown("t1")
    assert compaction.try_bypass_cooldown("t1") is True
    assert compaction.try_bypass_cooldown("t1") is False
    # 冷却自然到期
    real_monotonic = compaction.time.monotonic
    monkeypatch.setattr(
        compaction.time, "monotonic",
        lambda: real_monotonic() + cfg.L2_FAILURE_COOLDOWN_S + 1)
    assert compaction.in_cooldown("t1") is False
    assert compaction.try_bypass_cooldown("t1") is True


def test_graph_overflow_check_delegates_to_this_module(monkeypatch):
    """M2 §6：`graph._is_context_overflow_error` 只剩一行委托，措辞清单不再有两份。"""
    from topdown_agent.agent import graph as _graph

    seen: list = []

    def _fake(exc):
        seen.append(exc)
        return True

    monkeypatch.setattr("topdown_agent.agent.compaction.is_context_overflow_error", _fake)
    boom = RuntimeError("anything at all")
    assert _graph._is_context_overflow_error(boom) is True
    assert seen == [boom]


# ── v2: mask_span properties ─────────────────────────────────────────────────

def _call(name, args, cid):
    return AIMessage(content="", id=f"ai-{cid}",
                     tool_calls=[{"name": name, "args": args, "id": cid}])


def _mixed_span():
    return [
        HumanMessage(content="做一下", id="h0"),
        _call("write_file", {"file_path": "/w/a.py", "content": "x" * 2000}, "w1"),
        ToolMessage(content="ok", tool_call_id="w1", name="write_file", id="t-w1"),
        _call("export_job_context", {}, "e1"),
        ToolMessage(content="E" * 3000, tool_call_id="e1", name="export_job_context", id="t-e1"),
        _call("update_plan", {"plan": "p1"}, "p1"),
        ToolMessage(content="plan v1 " * 100, tool_call_id="p1", name="update_plan", id="t-p1"),
        _call("update_plan", {"plan": "p2"}, "p2"),
        ToolMessage(content="plan v2 " * 20, tool_call_id="p2", name="update_plan", id="t-p2"),
    ]


def _dump(msgs):
    return [(type(m).__name__, m.id, m.content, getattr(m, "tool_calls", None),
             getattr(m, "tool_call_id", None)) for m in msgs]


def test_mask_span_is_deterministic():
    span = _mixed_span()
    first = compaction.mask_span(span, all_messages=span, thread_id="t")
    second = compaction.mask_span(span, all_messages=span, thread_id="t")
    assert _dump(first) == _dump(second)
    # a pure function: the input was not edited in place
    assert span[1].tool_calls[0]["args"]["content"] == "x" * 2000
    assert span[4].content == "E" * 3000
    # the same message masks the same way whatever follows it in the state
    longer = span + [HumanMessage(content="more", id="h9")]
    assert _dump(compaction.mask_span(span, all_messages=longer, thread_id="t")) == _dump(first)
    assert _dump(compaction.mask_span(span[:5], all_messages=longer, thread_id="t")) == _dump(first[:5])


def test_mask_span_keeps_only_the_latest_plan_verbatim():
    span = _mixed_span()
    out = compaction.mask_span(span, all_messages=span)
    assert out[6].content.startswith("[已压缩] 旧版计划")
    assert out[8].content == span[8].content            # latest: not superseded, kept as is
    assert "旧版计划" not in out[8].content


def test_mask_span_always_stubs_load_skill():
    span = [_call("load_skill", {"name": "msfragger"}, "s1"),
            ToolMessage(content="small skill", tool_call_id="s1", name="load_skill", id="t-s1"),
            _call("load_skill", {"name": "topfd"}, "s2"),
            ToolMessage(content="K" * 6000, tool_call_id="s2", name="load_skill", id="t-s2")]
    out = compaction.mask_span(span, all_messages=span)
    for i, skill in ((1, "msfragger"), (3, "topfd")):
        assert out[i].content.startswith("[已压缩] 曾在此加载技能")
        assert skill in out[i].content
        assert "摘要已保留要点则无需重载" in out[i].content
    assert "K" * 100 not in out[3].content


def test_mask_span_drops_notices_from_the_span_but_they_stay_in_the_verbatim_tail():
    from topdown_agent.agent import goal, run_wake
    wake = HumanMessage(content="[Automatic notice] run done", id=run_wake.notice_id("j1"))
    goal_n = HumanMessage(content="继续目标 " + "G" * 500, id=f"{goal.NOTICE_ID_PREFIX}1")
    user = HumanMessage(content="用户原话", id="u1")
    msgs = [user, AIMessage(content="a", id="a1"), wake, goal_n,
            AIMessage(content="b", id="a2"), goal_n.model_copy(update={"id": f"{goal.NOTICE_ID_PREFIX}2"})]
    out = compaction.mask_span(msgs[:5], all_messages=msgs)
    assert [m.id for m in out] == ["u1", "a1", "a2"]
    # via build_view: masked up to a2, the later notice is in the verbatim tail
    ctx = {"compaction": {"masked_until": "a2"}}
    view = compaction.build_view(msgs, ctx)
    assert [m.id for m in view] == ["u1", "a1", "a2", f"{goal.NOTICE_ID_PREFIX}2"]


def test_mask_span_masks_long_string_args_and_records_where_the_content_lives():
    body = "def f():\n    pass\n" * 200
    span = [_call("write_file", {"file_path": "/w/out/a.py", "content": body}, "w1"),
            _call("run_python", {"code": body, "note": "short"}, "b1")]
    out = compaction.mask_span(span, all_messages=span)
    a = out[0].tool_calls[0]
    assert a["id"] == "w1" and a["name"] == "write_file"
    assert a["args"]["file_path"] == "/w/out/a.py"               # path never masked
    masked = a["args"]["content"]
    assert masked.startswith(body[:cfg.MASK_ARGS_KEEP_CHARS])
    assert "[参数已压缩" in masked and f"原 {len(body)} 字符" in masked
    assert "内容在 /w/out/a.py" in masked
    assert len(masked) < cfg.MASK_ARGS_KEEP_CHARS + 100
    b = out[1].tool_calls[0]
    assert b["id"] == "b1" and b["args"]["note"] == "short"       # short args untouched
    assert "[参数已压缩" in b["args"]["code"] and "内容在" not in b["args"]["code"]


def test_mask_span_never_masks_path_args_even_when_long():
    long_path = "/w/" + "d/" * 600 + "x.txt"
    span = [_call("read_file", {"file_path": long_path, "path": long_path}, "r1")]
    out = compaction.mask_span(span, all_messages=span)
    assert out[0] is span[0]
    assert out[0].tool_calls[0]["args"]["file_path"] == long_path


def test_mask_span_error_result_keeps_its_opening_text_not_just_a_line():
    opening = "\n".join(f"line{i}: KeyError('missing_{i}')" for i in range(20))
    assert cfg.MASK_RESULT_MIN_CHARS < len(opening) + 2400
    err = ToolMessage(content=opening + "\n" + "z" * 3000, tool_call_id="x1",
                      name="run_python", status="error")
    span = [_call("run_python", {"code": "1/0"}, "x1"), err]
    out = compaction.mask_span(span, all_messages=span)[1]
    assert out.status == "error"
    assert "失败" in out.content and "原 " in out.content
    assert out.content.count("\n") > 5                       # several lines, not a one-liner
    assert "line0: KeyError('missing_0')" in out.content
    assert "line10: KeyError('missing_10')" in out.content
    assert "z" * 100 not in out.content


# ── v2: ledger ───────────────────────────────────────────────────────────────

def test_extract_artifacts_reads_writes_reports_and_workflows_from_tool_calls():
    span = [
        HumanMessage(content="hi"),
        _call("write_file", {"file_path": "/w/a.csv", "content": "1"}, "1"),
        _call("edit_file", {"file_path": "/w/b.py"}, "2"),
        _call("create_artifact", {"title": "FDR 报告"}, "3"),
        _call("run_workflow", {"workflow_id": "wf-9"}, "4"),
        _call("read_file", {"file_path": "/w/ignored.txt"}, "5"),
        _call("write_file", {}, "6"),                                # nothing to record
        ToolMessage(content="/w/nope", tool_call_id="1", name="write_file"),
    ]
    assert compaction.extract_artifacts(span) == [
        "write_file: /w/a.csv", "edit_file: /w/b.py",
        "create_artifact: FDR 报告", "run_workflow: wf-9"]


def test_merge_ledger_dedupes_newest_last_and_caps():
    assert compaction.merge_ledger(["a", "b", "c"], ["b", "d", "d"]) == ["a", "c", "b", "d"]
    old = [f"e{i}" for i in range(cfg.ARTIFACT_LEDGER_MAX)]
    merged = compaction.merge_ledger(old, ["n1", "n2"])
    assert len(merged) == cfg.ARTIFACT_LEDGER_MAX
    assert merged[-2:] == ["n1", "n2"] and merged[0] == "e2"     # oldest fell off


# ── v2: build_view ───────────────────────────────────────────────────────────

def test_build_view_removes_summarized_masks_to_boundary_and_keeps_rest_verbatim():
    msgs = [HumanMessage(content="u0", id="u0"),                 # summarized away
            HumanMessage(content="u1", id="u1"),
            _call("export_job_context", {}, "c1"),
            ToolMessage(content="B" * 3000, tool_call_id="c1", name="export_job_context", id="t1"),
            _call("export_job_context", {}, "c2"),
            ToolMessage(content="C" * 3000, tool_call_id="c2", name="export_job_context", id="t2")]
    ctx = {"running_summary": {"summary": "s", "summarized_ids": ["u0"]},
           "compaction": {"masked_until": "t1"}}
    view = compaction.build_view(msgs, ctx)
    assert [m.id for m in view] == ["u1", "ai-c1", "t1", "ai-c2", "t2"]
    assert view[2].content.startswith("[已压缩")                 # inside the boundary: masked
    assert view[4] is msgs[5]                                    # after it: the original object
    # no state: everything verbatim; unknown boundary id: fall back to verbatim, never crash
    assert compaction.build_view(msgs, None) == msgs
    assert compaction.build_view(msgs, {"compaction": {"masked_until": "gone"}}) == msgs



def test_mask_span_resolves_arguments_inside_the_span_only():
    """A tool-call id reused by a later message must not change a frozen span (cx)."""
    from langchain_core.messages import AIMessage, ToolMessage
    body = "x" * 2000
    span = [AIMessage(content="", id="a1", tool_calls=[
                {"name": "read_file", "args": {"file_path": "/w/x"}, "id": "c1"}]),
            ToolMessage(content=body, tool_call_id="c1", name="read_file", id="t1"),
            AIMessage(content="", id="a2", tool_calls=[
                {"name": "read_file", "args": {"file_path": "/w/y"}, "id": "c2"}]),
            ToolMessage(content=body, tool_call_id="c2", name="read_file", id="t2")]
    later = [AIMessage(content="", id="a3", tool_calls=[
                {"name": "read_file", "args": {"file_path": "/w/x"}, "id": "c2"}])]
    before = compaction.mask_span(span, all_messages=span)
    after = compaction.mask_span(span, all_messages=span + later)
    assert [m.content for m in before] == [m.content for m in after]


def test_the_current_turns_notice_survives_masking_until_a_newer_one():
    """An audit or wrap-up instruction must not vanish mid-turn (cx)."""
    from langchain_core.messages import AIMessage, HumanMessage
    from topdown_agent.agent import goal
    audit = HumanMessage(content="[Automatic completion audit] ...",
                         id=f"{goal.NOTICE_ID_PREFIX}1")
    span = [audit, AIMessage(content="working", id="a1")]
    kept = compaction.mask_span(span, all_messages=span)
    assert kept[0] is audit
    newer = HumanMessage(content="[Automatic continuation] ...", id=f"{goal.NOTICE_ID_PREFIX}2")
    dropped = compaction.mask_span(span, all_messages=span + [newer])
    assert all(m.id != audit.id for m in dropped)


def test_frontend_meter_defaults_match_backend_thresholds():
    """The chat meter's fallback line matches the backend default single-formula thresholds."""
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[2]
           / "agent-chat-ui/src/lib/token-usage.ts").read_text(encoding="utf-8")
    num = lambda name: int(re.search(rf"{name}\s*=\s*([\d_]+)", src).group(1).replace("_", ""))
    budgets = compaction.compute_compaction_budgets(None)
    assert num("DEFAULT_TRIGGER_TOKENS") == budgets["trigger_tokens"]
    assert num("DEFAULT_TARGET_TOKENS") == budgets["target_tokens"]


def test_skill_stub_and_summary_preserve_skill_key_points():
    span = [AIMessage(content="", tool_calls=[
        {"name": "load_skill", "args": {"name": "result-analysis"}, "id": "skill"}]),
        ToolMessage(content="skill details", tool_call_id="skill", name="load_skill")]
    stub = compaction.mask_span(span, all_messages=span)[1].content
    assert "摘要" in stub and "无需重载" in stub
    summary = compaction.build_l2_summary_messages(
        prev_summary=None, dropped_messages=span, max_summary_tokens=1000)[0].content
    assert "技能" in summary and "要点" in summary


def test_build_view_strips_thinking_blocks_after_history_edits_only() -> None:
    from topdown_agent.agent.turn_block import build_platform_context_message, is_platform_context

    thk = [
        {"type": "thinking", "thinking": "internal", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": "enc"},
        {"type": "text", "text": "kept text"},
    ]
    ctx_msg = build_platform_context_message([("workspace", "## Workspace\n/ws")]).model_copy(update={"id": "ctx-1"})
    msgs = [
        HumanMessage(content="u0", id="u0"),
        ctx_msg,
        AIMessage(content=list(thk), id="a1", tool_calls=[{"name": "export_job_context", "args": {}, "id": "c1"}]),
        ToolMessage(content="B" * 3000, tool_call_id="c1", name="export_job_context", id="t1"),
        AIMessage(content=list(thk), id="a2"),
    ]
    assert compaction.is_user_message(ctx_msg) is False

    # No edits -> thinking preserved verbatim
    verbatim = compaction.build_view(msgs, None)
    assert any(isinstance(b, dict) and b.get("type") == "thinking" for b in verbatim[2].content)
    assert any(isinstance(b, dict) and b.get("type") == "thinking" for b in verbatim[4].content)

    # L1 masking without watermark -> masked head stripped; post-boundary AI preserved verbatim
    masked = compaction.build_view(msgs, {"compaction": {"masked_until": "t1"}})
    assert is_platform_context(masked[1]) and masked[1].content == "[已压缩 平台上下文]"
    assert masked[2].content == [{"type": "text", "text": "kept text"}]
    assert masked[4] is msgs[4]

    # With compaction watermark scale_after=a2, post-compaction AI round preserves thinking
    a3 = AIMessage(content=list(thk), id="a3", tool_calls=[{"name": "read_file", "args": {}, "id": "c3"}])
    t3 = ToolMessage(content="done", tool_call_id="c3", name="read_file", id="t3")
    with_post_round = compaction.build_view(
        [*msgs, a3, t3], {"compaction": {"masked_until": "t1", "scale_after": "a2"}},
    )
    assert with_post_round[2].content == [{"type": "text", "text": "kept text"}]
    assert with_post_round[4].content == [{"type": "text", "text": "kept text"}]
    assert with_post_round[5] is a3
    assert any(isinstance(b, dict) and b.get("type") == "thinking" for b in with_post_round[5].content)

    # L2 summary removes u0 -> watermarked pre-compaction AI stripped, post-watermark AI kept
    summarized = compaction.build_view(
        [*msgs, a3],
        {"running_summary": {"summary": "s", "summarized_ids": ["u0"]}, "compaction": {"scale_after": "a2"}},
    )
    assert summarized[1].content == [{"type": "text", "text": "kept text"}]
    assert summarized[3].content == [{"type": "text", "text": "kept text"}]
    assert summarized[4] is a3

