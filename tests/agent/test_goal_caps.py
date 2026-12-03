"""PF-54: the reason node under a goal's turn call limit and token budget.

The graph runs with a scripted model; ``reason_steps.select_model`` is replaced by a
recorder, so the tests see which model a call was made with and what it was shown."""
from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver  # noqa: F401  (used by the builder)

from tests.agent.test_permission_gating import _build_graph
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import reason_steps
from topdown_agent.repos import goals as goals_repo

pytestmark = pytest.mark.asyncio


def _look(i: int, tokens: int = 0) -> AIMessage:
    return AIMessage(
        content="", id=f"look{i}",
        tool_calls=[{"name": "find_tools", "args": {"op": "search", "query": f"topfd-{i}"},
                     "id": f"tc-{i}", "type": "tool_call"}],
        usage_metadata={"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens} if tokens else None)


class _Spy:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def install(self, monkeypatch, closing_reply: AIMessage | None = None,
                reply_with_tool_call: bool = False) -> None:
        spy = self
        original = reason_steps.select_model

        async def select(ctx, brake, config, bindings):
            selection = await original(ctx, brake, config, bindings)
            if not selection.closing:
                return selection

            class _Closing:
                async def ainvoke(self, msgs, cfg=None):
                    spy.calls.append({"bind": False, "text": _joined(msgs)})
                    if reply_with_tool_call:
                        return _look(99)
                    return closing_reply or AIMessage(content="closing report", usage_metadata={
                        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})

            return replace(selection, model=_Closing())

        monkeypatch.setattr(reason_steps, "select_model", select)


def _joined(msgs) -> str:
    return "\n".join(str(getattr(m, "content", m)) for m in msgs)


@pytest.fixture(autouse=True)
def _goals(tmp_path, monkeypatch):
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.runtime import state_db

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(test_request_scope, "database_for", lambda _cp: state_db.get_job_store().database)


def _goal(thread: str, **budget) -> dict:
    """A goal whose budget is set in the file, so the same test also runs
    (and fails by behaviour, not by signature) on code without the fields."""
    from topdown_agent.agent import goal_ledger

    goal_mode.create(thread, "g")
    goal_ledger._freeze_sync(thread, [{
        "excerpt": "g", "source": "objective", "check_kind": "judgment", "acceptance": "done",
    }])
    return goal_mode.update(thread, lambda g: g["budget"].update(budget))


async def _run(tmp_path: Path, responses: list, thread: str, seen: list | None = None):
    compiled = _build_graph(tmp_path, responses, seen=seen)
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": 800}
    result = await compiled.ainvoke(
        {"messages": [HumanMessage(content="go")], "approval_mode": "interactive",
         "pending_approval": None}, cfg)
    return result["messages"]


async def test_turn_call_limit_warns_then_closes_without_tools(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-cap", max_turn_calls=5)         # soft line at 4 calls
    seen: list = []
    msgs = await _run(tmp_path, [_look(i) for i in range(20)], "t-cap", seen)
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 6 and not ai[-1].tool_calls and ai[-1].content == "closing report"
    assert ai[-1].response_metadata["goal_cap"] == "turn_calls"
    assert all("goal_cap" not in m.response_metadata for m in ai[:-1])
    # calls 1-4 saw no warning; the 5th (4 calls made) saw the soft one; the closing call the report
    bound_texts = [_joined(m) for m in seen]
    assert len(bound_texts) == 5
    assert not any("Turn call limit" in t for t in bound_texts[:4])
    assert "Turn call limit" in bound_texts[4]
    assert len(spy.calls) == 1 and "Closing report" in spy.calls[0]["text"]
    assert "remains active" not in spy.calls[0]["text"] and "stays active" in spy.calls[0]["text"]
    assert goal_mode.load("t-cap")["status"] == "active"      # the turn ended, the goal did not


async def test_a_provider_that_still_returns_calls_in_the_closing_reply_cannot_continue_the_turn(
        tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch, reply_with_tool_call=True)
    await asyncio.to_thread(_goal, "t-cap2", max_turn_calls=2)
    msgs = await _run(tmp_path, [_look(i) for i in range(20)], "t-cap2")
    last = [m for m in msgs if isinstance(m, AIMessage)][-1]
    assert not last.tool_calls and last.response_metadata["goal_cap"] == "turn_calls"
    assert len(spy.calls) == 1


async def test_token_budget_closes_the_turn_with_the_token_cause(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-tok", max_tokens=1000)
    msgs = await _run(tmp_path, [_look(i, tokens=400) for i in range(20)], "t-tok")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 4        # 3 calls of 400 tokens (the 3rd still saw 800 < 1000); the 4th closes
    assert ai[-1].response_metadata["goal_cap"] == "tokens"
    assert "token budget is used up" in spy.calls[0]["text"]
    assert "user decides" in spy.calls[0]["text"]


async def test_g12_token_soft_warning_keeps_tools_and_goal_active(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-g12-soft", max_tokens=1000)
    await asyncio.to_thread(goal_mode.update, "t-g12-soft", lambda g: g.update(tokens=800))
    seen = []
    msgs = await _run(tmp_path, [_look(1), AIMessage(content="done")], "t-g12-soft", seen)
    assert "Token budget warning" in _joined(seen[0])
    assert not spy.calls
    assert len(seen) == 2 and msgs[-1].content == "done"
    assert goal_mode.load("t-g12-soft")["status"] == "active"
    assert not any(m.response_metadata.get("goal_cap") for m in msgs if isinstance(m, AIMessage))


async def test_g12_token_soft_warning_does_not_override_a_repeat_brake(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-g12-repeat", max_tokens=1000)
    await asyncio.to_thread(goal_mode.update, "t-g12-repeat", lambda g: g.update(tokens=800))
    # Exercise guard priority even if a soft warning accompanies a pending claim.
    monkeypatch.setattr(goal_mode, "guard", lambda goal, msgs, **_kw: ("soft", "tokens_soft", 2))
    msgs = await _run_turn(tmp_path, [_claim(1), _claim(2), _look(3)], "t-g12-repeat")
    _ends_with_a_written_reply(msgs, spy, "GOAL_CLAIM_PENDING", model_calls=3)


async def test_the_booked_tokens_of_earlier_turns_count_in_the_turn(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-tok2", max_tokens=1000)
    await asyncio.to_thread(goal_mode.update, "t-tok2", lambda g: g.update(tokens=900))
    msgs = await _run(tmp_path, [_look(i, tokens=60) for i in range(20)], "t-tok2")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 3 and ai[-1].response_metadata["goal_cap"] == "tokens"   # 900+60+60 >= 1000


@pytest.mark.parametrize("make_goal", [
    lambda t: None,                                                   # no goal
    lambda t: (_goal(t, max_turn_calls=2), goal_mode.set_status(t, "paused", "p")),
    lambda t: (_goal(t, max_turn_calls=2), goal_mode.set_status(t, "complete", "d")),
])
async def test_without_an_active_goal_nothing_is_counted_or_limited(
        tmp_path, monkeypatch, make_goal, completed_ordinary_review):
    spy = _Spy(); spy.install(monkeypatch)
    completed_ordinary_review()
    await asyncio.to_thread(make_goal, "t-none")
    seen: list = []
    # Distinct queries: seven identical calls are a repeated observation the ordinary
    # completion check now stops on (g6fixQ1), which this test is not about.
    looks = [_look(i) for i in range(7)]
    for i, m in enumerate(looks):
        m.tool_calls[0]["args"]["query"] = f"topfd-{i}"
    msgs = await _run(tmp_path, [*looks, AIMessage(content="done")], "t-none", seen)
    assert spy.calls == [] and len(seen) == 8
    assert not any("Turn call limit" in _joined(m) or "Closing report" in _joined(m) for m in seen)
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"


async def test_a_users_own_message_starts_a_new_count(tmp_path, monkeypatch):
    """Calls of an earlier turn do not count against the new human message's turn."""
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-two", max_turn_calls=3)
    compiled = _build_graph(tmp_path, [_look(0), _look(1), AIMessage(content="first done"),
                                       _look(2), AIMessage(content="second done")])
    cfg = {"configurable": {"thread_id": "t-two"}, "recursion_limit": 800}
    base = {"approval_mode": "interactive", "pending_approval": None}
    await compiled.ainvoke({"messages": [HumanMessage(content="one")], **base}, cfg)
    result = await compiled.ainvoke({"messages": [HumanMessage(content="two")], **base}, cfg)
    assert spy.calls == []
    assert [m for m in result["messages"] if isinstance(m, AIMessage)][-1].content == "second done"


async def test_the_closing_reply_keeps_no_raw_tool_calls_even_when_parsing_found_none(tmp_path, monkeypatch):
    """A provider whose only calls failed to parse leaves the raw copy in
    additional_kwargs; strip_raw_tool_calls keeps it then. A stored raw call with no
    result would be sent again with the next request."""
    raw = [{"id": "x", "type": "function", "function": {"name": "find_tools", "arguments": "{bad"}}]
    reply = AIMessage(content="closing report", additional_kwargs={"tool_calls": raw},
                      invalid_tool_calls=[{"name": "find_tools", "args": "{bad", "id": "x", "error": "bad json"}])
    spy = _Spy(); spy.install(monkeypatch, closing_reply=reply)
    await asyncio.to_thread(_goal, "t-raw", max_turn_calls=2)
    msgs = await _run(tmp_path, [_look(i) for i in range(20)], "t-raw")
    last = [m for m in msgs if isinstance(m, AIMessage)][-1]
    assert last.response_metadata["goal_cap"] == "turn_calls"
    assert not last.tool_calls and not last.invalid_tool_calls
    assert "tool_calls" not in last.additional_kwargs and "function_call" not in last.additional_kwargs


async def test_a_stop_hook_cannot_reopen_a_closing_report(tmp_path, monkeypatch):
    from topdown_agent.agent import hooks
    stops: list = []
    real = hooks.dispatch_gate

    async def gate(event, ctx):
        if event == hooks.STOP:
            stops.append(1)
            return SimpleNamespace(block=True, reason="one more", additional_context=None, system_message=None)
        return await real(event, ctx)

    monkeypatch.setattr(hooks, "dispatch_gate", gate)
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-stop", max_turn_calls=2)
    msgs = await _run(tmp_path, [_look(i) for i in range(20)], "t-stop")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(spy.calls) == 1 and stops == []                      # one closing call, Stop not consulted
    assert len(ai) == 3 and ai[-1].response_metadata["goal_cap"] == "turn_calls"   # 2 working + 1 closing


async def test_the_hard_line_is_the_limit_plus_one_closing_call(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-51", max_turn_calls=50)
    msgs = await _run(tmp_path, [_look(i) for i in range(100)], "t-51")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 51 and ai[-1].response_metadata["goal_cap"] == "turn_calls"
    assert sum(1 for m in ai if m.tool_calls) == 50


async def test_every_call_is_booked_at_the_call_once_with_a_generated_id_when_the_provider_gave_none(
        tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-book", max_turn_calls=3)
    msgs = await _run(tmp_path, [_look(i, tokens=100) for i in range(20)], "t-book")
    g = goal_mode.load("t-book")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 4 and g["tokens"] == 300 + 15          # 3 working calls + the closing call (15)
    assert len(g.get("accounted_run_ids") or []) == 1


async def test_calls_made_while_the_goal_is_paused_are_not_booked(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-pz", max_turn_calls=50)
    await asyncio.to_thread(goal_mode.set_status, "t-pz", "paused", "p")
    await _run(tmp_path, [_look(0, tokens=100), AIMessage(content="done", usage_metadata={
        "input_tokens": 50, "output_tokens": 5, "total_tokens": 55})], "t-pz")
    g = goal_mode.load("t-pz")
    assert g["tokens"] == 0 and g.get("tokens_while_paused") == 155


async def test_a_pause_during_the_call_does_not_take_it_back(tmp_path, monkeypatch):
    """The segment started while the goal was active: closing books usage to tokens (D-541 rb-1)."""
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-mid", max_turn_calls=50)
    select = reason_steps.select_model

    async def pausing(ctx, brake, config, bindings):
        selection = await select(ctx, brake, config, bindings)

        class _Wrap:
            async def ainvoke(self, msgs, cfg=None):
                await asyncio.to_thread(goal_mode.set_status, "t-mid", "paused", "paused during the call")
                return await selection.model.ainvoke(msgs, cfg)

        return replace(selection, model=_Wrap())

    monkeypatch.setattr(reason_steps, "select_model", pausing)
    await _run(tmp_path, [AIMessage(content="done", usage_metadata={
        "input_tokens": 70, "output_tokens": 0, "total_tokens": 70})], "t-mid")
    g = goal_mode.load("t-mid")
    assert g["tokens"] == 70 and g["tokens_while_paused"] == 0


async def test_a_goal_that_appears_during_the_call_does_not_get_it(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    select = reason_steps.select_model

    async def creating(ctx, brake, config, bindings):
        selection = await select(ctx, brake, config, bindings)

        class _Wrap:
            async def ainvoke(self, msgs, cfg=None):
                await asyncio.to_thread(goal_mode.create, "t-late", "late")
                return await selection.model.ainvoke(msgs, cfg)

        return replace(selection, model=_Wrap())

    monkeypatch.setattr(reason_steps, "select_model", creating)
    await _run(tmp_path, [AIMessage(content="done", usage_metadata={
        "input_tokens": 70, "output_tokens": 0, "total_tokens": 70})], "t-late")
    assert goal_mode.load("t-late")["tokens"] == 70


async def test_a_write_failure_in_the_graph_is_carried_to_the_next_call(tmp_path, monkeypatch):
    from topdown_agent.agent import goal_controller

    spy = _Spy(); spy.install(monkeypatch)
    assert not hasattr(goal_mode, "_pending")
    await asyncio.to_thread(_goal, "t-wf", max_turn_calls=50)
    real = goals_repo.save
    state = {"n": 0}

    async def flaky(*args, **kwargs):
        state["n"] += 1
        if state["n"] == 1:
            raise OSError("disk full")
        return await real(*args, **kwargs)

    monkeypatch.setattr(goals_repo, "save", flaky)
    with pytest.raises(OSError, match="disk full"):
        await _run(tmp_path, [_look(0, tokens=100), _look(1, tokens=200),
                              AIMessage(content="done")], "t-wf")
    assert goal_mode.load("t-wf")["tokens"] == 0  # rolled back atomically
    msgs = await _run(tmp_path, [_look(0, tokens=100), _look(1, tokens=200),
                                 AIMessage(content="done")], "t-wf")
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"
    assert goal_mode.load("t-wf")["tokens"] == 300 and hasattr(goal_controller, "account")


async def test_turn_call_limit_closes_and_marks_cut_while_round_limit_is_ignored(tmp_path, monkeypatch):
    """Active goal threads do not use ``round_brake``; cut is attached to ``CAP_TURN_CALLS``."""
    spy = _Spy(); spy.install(monkeypatch)
    monkeypatch.setattr(goal_mode, "TURN_ROUND_LIMIT", 6)
    await asyncio.to_thread(_goal, "t-rounds", max_turn_calls=500)
    msgs = await _run(tmp_path, [_look(i) for i in range(10)] + [AIMessage(content="done")], "t-rounds")
    assert [m for m in msgs if isinstance(m, AIMessage)][-1].content == "done"
    assert not spy.calls

    await asyncio.to_thread(goal_mode.delete, "t-rounds")
    await asyncio.to_thread(_goal, "t-rounds", max_turn_calls=6)
    msgs = await _run(tmp_path, [_look(i) for i in range(30)], "t-rounds")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert len(ai) == 7 and sum(1 for m in ai if m.tool_calls) == 6
    assert not ai[-1].tool_calls and ai[-1].content == "closing report"
    assert ai[-1].response_metadata["goal_cap"] == "turn_calls"
    assert len(spy.calls) == 1 and "model calls" in spy.calls[0]["text"]
    assert goal_mode.load("t-rounds")["status"] == "active"
    assert "cut_at" not in goal_mode.load("t-rounds")


async def test_paused_goal_thread_is_not_closed_by_round_limit(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    monkeypatch.setattr(goal_mode, "TURN_ROUND_LIMIT", 3)
    await asyncio.to_thread(_goal, "t-any")
    await asyncio.to_thread(goal_mode.set_status, "t-any", "paused", "p")
    msgs = await _run(tmp_path, [*[_look(i) for i in range(10)], AIMessage(content="done")], "t-any")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    g = goal_mode.load("t-any")
    assert len(ai) == 11 and ai[-1].content == "done"
    assert not any(m.response_metadata.get("completion_review") for m in ai)
    assert "goal_cap" not in ai[-1].response_metadata and spy.calls == []
    assert g is not None and g["tokens"] == 0 and "cut_at" not in g


async def test_ordinary_thread_without_goal_is_not_closed_by_round_limit(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    monkeypatch.setattr(goal_mode, "TURN_ROUND_LIMIT", 3)
    looks = [AIMessage(
        content="", id=f"look{i}",
        tool_calls=[{"name": "find_tools", "args": {"op": "search", "query": f"topfd-{i}"},
                     "id": f"tc-{i}", "type": "tool_call"}],
    ) for i in range(6)]
    msgs = await _run(tmp_path, [*looks, AIMessage(content="done")], "t-none-rounds")
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    assert spy.calls == [] and len(ai) == 7
    assert ai[-1].content == "done" and "goal_cap" not in ai[-1].response_metadata


async def test_a_pause_while_the_model_is_being_chosen_is_not_booked(tmp_path, monkeypatch):
    """Under segment-level accounting (D-541 rb-1), pausing after segment start still books tokens."""
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-sel", max_turn_calls=50)
    select = reason_steps.select_model

    async def pausing(ctx, brake, config, bindings):
        await asyncio.to_thread(goal_mode.set_status, "t-sel", "paused", "paused while choosing")
        return await select(ctx, brake, config, bindings)

    monkeypatch.setattr(reason_steps, "select_model", pausing)
    await _run(tmp_path, [AIMessage(content="done", usage_metadata={
        "input_tokens": 70, "output_tokens": 0, "total_tokens": 70})], "t-sel")
    g = goal_mode.load("t-sel")
    assert g["tokens"] == 70 and g["tokens_while_paused"] == 0


async def test_a_resume_while_the_model_is_being_chosen_is_booked(tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-sel2", max_turn_calls=50)
    await asyncio.to_thread(goal_mode.set_status, "t-sel2", "paused", "p")
    select = reason_steps.select_model

    async def resuming(ctx, brake, config, bindings):
        await asyncio.to_thread(goal_mode.set_status, "t-sel2", "active")
        return await select(ctx, brake, config, bindings)

    monkeypatch.setattr(reason_steps, "select_model", resuming)
    await _run(tmp_path, [AIMessage(content="done", usage_metadata={
        "input_tokens": 70, "output_tokens": 0, "total_tokens": 70})], "t-sel2")
    assert goal_mode.load("t-sel2")["tokens"] == 70


async def test_the_closing_text_does_not_promise_a_continuation_with_paused_goal():
    await asyncio.to_thread(goal_mode.create, "t-txt", "g")
    await asyncio.to_thread(goal_mode.set_status, "t-txt", "paused", "p")
    paused = await asyncio.to_thread(goal_mode.load, "t-txt") or {}
    for g in ({}, paused):
        text = goal_mode.cap_block("hard", goal_mode.CAP_TURN_CALLS, 3, g)
        assert "Closing report" in text
        assert "stays active" not in text and "next turn continues" not in text
        assert "user decides" in text


# ── FIX-GC8: a repeated completion gets one tool-less written reply ──────────
# The turn ends with a text answer (REVIEW-A/B P2-1, P2-2), never with a bare tool card.


def _claim(i: int, **extra) -> AIMessage:
    args = {
        "action": "claim",
        "requirements": [{
            "id": "R1", "outcome": "met",
            "evidence": [
                {"kind": "file", "path": "out.tsv"},
                {"kind": "judgment", "text": f"evidence {i}", "refs": ["R1#0"]},
            ],
        }],
        "note": f"evidence {i}",
        **extra,
    }
    return AIMessage(content="", id=f"claim{i}", tool_calls=[{
        "name": "update_goal", "id": f"tc-claim-{i}", "type": "tool_call", "args": args}])


async def _run_turn(tmp_path: Path, responses: list, thread: str, turn: str = ""):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "out.tsv").write_text("col\n1\n", encoding="utf-8")
    compiled = _build_graph(tmp_path, responses)
    configurable = {"thread_id": thread}
    msg = HumanMessage(content="go", id=turn or "user-turn-1")
    result = await compiled.ainvoke(
        {"messages": [msg], "approval_mode": "interactive", "pending_approval": None},
        {"configurable": configurable, "recursion_limit": 800})
    return result["messages"]


def _ends_with_a_written_reply(msgs, spy, code: str, model_calls: int) -> None:
    ai = [m for m in msgs if isinstance(m, AIMessage)]
    names = [m.tool_calls[0]["name"] for m in ai if m.tool_calls]
    assert len(ai) == model_calls, names                  # no call after the closing reply
    last = msgs[-1]
    assert isinstance(last, AIMessage) and not last.tool_calls and last.content, msgs[-2:]
    assert last.response_metadata.get("goal_cap") == goal_mode.CAP_GOAL_REPEAT
    assert len(spy.calls) == 1 and "Do not call update_goal" in spy.calls[0]["text"]
    assert any(isinstance(m.content, str) and code in m.content
               for m in msgs if not isinstance(m, AIMessage))


@pytest.mark.parametrize("turn", ["", "do-not-render-goal-t1"])     # user turn, automatic turn
async def test_td_r2_a_second_claim_gets_a_closing_reply_not_another_round(
        tmp_path, monkeypatch, turn):
    spy = _Spy(); spy.install(monkeypatch)
    thread = f"t-gc8-pending-{bool(turn)}"
    await asyncio.to_thread(_goal, thread, max_turn_calls=60)
    script = [_claim(1), _look(2), _claim(3), _claim(4), _look(5), AIMessage(content="done")]
    msgs = await _run_turn(tmp_path, script, thread, turn)
    _ends_with_a_written_reply(msgs, spy, "GOAL_CLAIM_PENDING", model_calls=4)
    goal = goal_mode.load(thread)
    assert goal["status"] == "active" and goal["completion_claim"]["note"] == "evidence 1"


async def test_a_closed_goal_claimed_again_in_the_users_turn_gets_a_written_reply(
        tmp_path, monkeypatch):
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-gc8-closed", max_turn_calls=60)
    await asyncio.to_thread(goal_mode.set_status, "t-gc8-closed", "complete", "verified")
    msgs = await _run_turn(tmp_path, [_claim(1), _look(2), AIMessage(content="x")], "t-gc8-closed")
    _ends_with_a_written_reply(msgs, spy, "GOAL_ALREADY_COMPLETE", model_calls=2)
    assert goal_mode.load("t-gc8-closed")["reason"] == "verified"


@pytest.mark.parametrize("parallel", [False, True])
async def test_parallel_and_serial_claims_while_closed_give_written_reply(
        tmp_path, monkeypatch, parallel):
    spy = _Spy(); spy.install(monkeypatch)
    thread = f"t-gc8-closed-{parallel}"
    await asyncio.to_thread(_goal, thread, max_turn_calls=60)
    await asyncio.to_thread(goal_mode.set_status, thread, "complete", "verified")
    if parallel:
        both = AIMessage(content="", id="both", tool_calls=[
            {"name": "update_goal", "id": f"tc-p{i}", "type": "tool_call",
             "args": {"action": "claim", "requirements": [{
                 "id": "R1", "outcome": "met",
                 "evidence": [
                     {"kind": "file", "path": "out.tsv"},
                     {"kind": "judgment", "text": "done", "refs": ["R1#0"]},
                 ],
             }]}}
            for i in (1, 2)])
        script, calls = [both, _look(9), AIMessage(content="x")], 2
    else:
        script = [_claim(1), _claim(2), _look(9), AIMessage(content="x")]
        calls = 2
    msgs = await _run_turn(tmp_path, script, thread)
    assert goal_mode.load(thread)["status"] == "complete"
    _ends_with_a_written_reply(msgs, spy, "GOAL_ALREADY_COMPLETE", model_calls=calls)


async def test_a_repeat_when_the_token_budget_is_used_up_closes_as_the_token_stop(
        tmp_path, monkeypatch):
    # REVIEW-B2 P2-1: the token stop wins, so the worker sends no second report
    spy = _Spy(); spy.install(monkeypatch)
    await asyncio.to_thread(_goal, "t-gc8-tok", max_tokens=1000)
    await asyncio.to_thread(goal_mode.update, "t-gc8-tok", lambda g: g.update(tokens=900))
    script = [_claim(1), AIMessage(content="", id="claim2", tool_calls=[{
        "name": "update_goal", "id": "tc-claim-2", "type": "tool_call",
        "args": {"action": "claim", "requirements": [{
            "id": "R1", "outcome": "met",
            "evidence": [
                {"kind": "file", "path": "out.tsv"},
                {"kind": "judgment", "text": "again", "refs": ["R1#0"]},
            ],
        }]}}],
        usage_metadata={"input_tokens": 200, "output_tokens": 0, "total_tokens": 200}),
        _look(3), AIMessage(content="x")]
    msgs = await _run_turn(tmp_path, script, "t-gc8-tok")
    last = msgs[-1]
    assert isinstance(last, AIMessage) and not last.tool_calls
    assert last.response_metadata.get("goal_cap") == goal_mode.CAP_TOKENS
    assert len(spy.calls) == 1 and "token budget is used up" in spy.calls[0]["text"]
    closed = goal_mode.load("t-gc8-tok")
    assert closed["status"] == "budget_paused" and closed["limit"] == "tokens"


async def test_g13_notification_model_already_receives_active_goal_budget(tmp_path):
    """Verify the G12 inference against the actual model input, before any fix."""
    from topdown_agent.agent import goal_store, run_wake
    from topdown_agent.repos import goals as goals_repo

    thread = "t-g13-notice-budget"
    await asyncio.to_thread(_goal, thread, max_tokens=1000)
    await asyncio.to_thread(goal_mode.update, thread, lambda g: g.update(tokens=800))

    async def _ins(db):
        g = goal_mode.load(thread)
        async with db.write() as tx:
            await goals_repo.insert_claim(tx, {
                "claim_id": "claim", "goal_id": g["goal_id"], "segment_run_id": "",
                "ledger_version": 0, "evidence_json": "[]", "signatures_json": "{}", "note": "ready",
            }, expect_rev=int(g["rev"]))

    await asyncio.to_thread(goal_store._run_write, _ins)
    seen = []
    compiled = _build_graph(tmp_path, [AIMessage(content="reported")], seen=seen)
    await compiled.ainvoke(
        {"messages": [HumanMessage(content=run_wake.notice_text("{}"),
                                   id=run_wake.notice_id("finished"))],
         "approval_mode": "interactive", "pending_approval": None},
        {"configurable": {"thread_id": thread}})
    assert "tokens used: 800 of 1,000" in _joined(seen[0])


async def test_g13_notification_after_claim_keeps_soft_warning(tmp_path, monkeypatch):
    from topdown_agent.agent import run_wake

    spy = _Spy(); spy.install(monkeypatch)
    thread = "t-g13-notice-warning"
    await asyncio.to_thread(_goal, thread, max_tokens=1000)
    await asyncio.to_thread(
        goal_mode.update, thread,
        lambda g: g.update(tokens=800, completion_claim={"id": "claim", "status": "complete"}),
    )
    seen = []
    compiled = _build_graph(tmp_path, [_look(0), AIMessage(content="reported")], seen=seen)
    result = await compiled.ainvoke(
        {"messages": [HumanMessage(content=run_wake.notice_text("{}"),
                                   id=run_wake.notice_id("finished"))],
         "approval_mode": "interactive", "pending_approval": None},
        {"configurable": {"thread_id": thread}})
    assert all("Token budget warning" in _joined(msgs) for msgs in seen)
    assert not spy.calls  # guidance only; tools remain available for new evidence
    assert len(seen) == 2 and result["messages"][-1].content == "reported"


async def test_goal_closing_system_event_binds_no_tools_and_strips_tool_calls(tmp_path, monkeypatch):
    """L7 §5.2 & §10 Acceptance 2: goal_closing segment runs without tools and strips tool calls."""
    from tests.helpers import request_scope as test_request_scope
    from topdown_agent.agent import request_state
    from topdown_agent.db.bootstrap import ensure_open
    from topdown_agent.repos import agent_requests, agent_segments

    thread = "t-closing-toolless"
    await asyncio.to_thread(_goal, thread, max_turns=1)
    await asyncio.to_thread(
        goal_mode.update, thread,
        lambda g: g.update({
            "status": "budget_paused",
            "limit": "turns",
            "turns": 1,
        }),
    )

    bind_flags: list[bool] = []
    select = reason_steps.select_model

    async def spy_select(ctx, brake, config, bindings):
        selection = await select(ctx, brake, config, bindings)
        bind_flags.append(not selection.closing)

        class _ForceToolReply:
            async def ainvoke(self, _msgs, _cfg=None):
                return AIMessage(
                    content="Summary of progress.",
                    tool_calls=[{
                        "name": "find_tools", "args": {"op": "search"},
                        "id": "tc-bad", "type": "tool_call",
                    }],
                )

        return replace(selection, model=_ForceToolReply())

    monkeypatch.setattr(reason_steps, "select_model", spy_select)
    compiled = _build_graph(tmp_path, [])
    assert test_request_scope.database_for is not None
    db = test_request_scope.database_for(compiled.checkpointer)
    await ensure_open(db)
    async with db.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-close",
            "thread_id": thread,
            "opened_by": "goal",
            "state": "waiting_user",
            "last_exit": "limit",
            "last_exit_code": "GOAL_TURN_CALLS",
        })

    msg = HumanMessage(
        id=f"{goal_mode.NOTICE_ID_PREFIX}close",
        content=goal_mode.wrapup_prompt(goal_mode.load(thread)),
        additional_kwargs={"system_event": {"v": 1, "kind": "goal_closing", "mode": "report"}},
    )
    out = await compiled.ainvoke(
        {"messages": [msg], "approval_mode": "interactive", "pending_approval": None},
        {"configurable": {"thread_id": thread}, "recursion_limit": 50},
    )
    assert bind_flags == [False]
    last = out["messages"][-1]
    assert isinstance(last, AIMessage) and not last.tool_calls
    async with db.read() as conn:
        req = await agent_requests.get(conn, "req-close")
        segs = await agent_segments.for_request(conn, "req-close")
    assert req is not None and req["state"] == request_state.RequestState.DONE
    assert segs[-1]["segment_kind"] == request_state.SegmentKind.GOAL_CLOSING
    assert segs[-1]["exit"] == request_state.SegmentExit.REPLY_DONE

    # Wrapup prompt must forbid estimating remaining needed budget for budget_paused.
    prompt = goal_mode.wrapup_prompt(goal_mode.load(thread))
    assert "Do not estimate" in prompt and "used its budget" in prompt
    assert not hasattr(goal_mode, "raise_token_budget")
    assert not hasattr(goal_mode, "round_brake")
