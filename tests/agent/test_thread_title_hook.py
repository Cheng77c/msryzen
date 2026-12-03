"""The conversation-name hook (design tab-session-naming-a §4.1): conditions, attempts, the user's
name wins, failures degrade, and the message list is never touched."""
from __future__ import annotations

import asyncio
import copy

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from tests._thread_title_fake import install
from topdown_agent.agent import hooks
from topdown_agent.agent.hooks import thread_title as hook
from topdown_agent.runtime import thread_title as tt

LONG = "Please compare the DIA library search results of the mouse brain samples across ages."


class FakeModel:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.inputs: list[str] = []

    async def ainvoke(self, messages):
        self.inputs.append(messages[0].content)
        a = self.answers.pop(0) if self.answers else "Mouse brain DIA library search"
        if isinstance(a, Exception):
            raise a
        return AIMessage(content=a)


def _ctx(model, *messages, final=True, tid="t1"):
    msgs = list(messages) or [HumanMessage(content=LONG)]
    return hooks.HookContext(thread_id=tid, state={"messages": msgs}, messages=msgs, config={},
                             adapter=None, ai_response=AIMessage(content="Sure, starting."),
                             bg_model=model, is_turn_final=final)


@pytest.fixture(autouse=True)
def fresh():
    hook.reset_for_tests()
    yield
    hook.reset_for_tests()


@pytest.mark.asyncio
async def test_names_the_conversation_once_conditions_hold(monkeypatch):
    client = install(monkeypatch)
    model = FakeModel("Mouse brain DIA library search")
    await hook.thread_title_observe(_ctx(model))
    meta = client.threads.store["t1"]
    assert (meta["title"], meta["title_by"], meta["title_tries"]) == ("Mouse brain DIA library search", "model", 1)
    assert meta["title_at"]
    assert len(model.inputs) == 1
    assert "same language" in model.inputs[0] and LONG in model.inputs[0]
    await hook.thread_title_observe(_ctx(model))            # named: no second call
    assert len(model.inputs) == 1


@pytest.mark.asyncio
async def test_input_is_cut_and_carries_the_first_reply_only(monkeypatch):
    install(monkeypatch)
    model = FakeModel()
    big = "A" * 2500
    msgs = [HumanMessage(content=big), AIMessage(content="R" * 400), HumanMessage(content="later question here"),
            AIMessage(content="LATER REPLY")]
    await hook.thread_title_observe(_ctx(model, *msgs))
    sent = model.inputs[0]
    assert "A" * 2000 in sent and "A" * 2001 not in sent
    assert "R" * 300 in sent and "R" * 301 not in sent
    assert "later question" not in sent and "LATER REPLY" not in sent


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["hi", "你好", "a b c d", "hello hello", "你好你好你好你好", "........!!", "thanks thanks"])
async def test_greetings_and_short_messages_wait(monkeypatch, text):
    client = install(monkeypatch)
    model = FakeModel()
    await hook.thread_title_observe(_ctx(model, HumanMessage(content=text)))
    assert model.inputs == [] and client.threads.store["t1"] == {}


@pytest.mark.asyncio
async def test_hidden_upload_prefix_and_notices_are_not_the_first_message(monkeypatch):
    install(monkeypatch)
    model = FakeModel()
    hidden = HumanMessage(content="I've uploaded a file to the server.\nFilename: a.mzML")
    notice = HumanMessage(content="Run finished notice that is long enough", id="run-wake-notice-1")
    from topdown_agent.agent import run_wake
    notice.id = run_wake.NOTICE_ID_PREFIX + "x"
    await hook.thread_title_observe(_ctx(model, hidden, notice, HumanMessage(content=LONG)))
    assert LONG in model.inputs[0] and "Filename" not in model.inputs[0] and "Run finished" not in model.inputs[0]


@pytest.mark.asyncio
async def test_at_most_two_automatic_attempts(monkeypatch):
    client = install(monkeypatch)
    echo = LONG                                       # the message's own first line: not a title
    model = FakeModel(echo, "", echo)
    for _ in range(3):
        await hook.thread_title_observe(_ctx(model))
    assert len(model.inputs) == 2
    meta = client.threads.store["t1"]
    assert (meta["title"], meta["title_by"], meta["title_tries"]) == (LONG[:60], "fallback", 2)
    hook.reset_for_tests()                            # a restarted process still knows from the metadata
    await hook.thread_title_observe(_ctx(model))
    assert len(model.inputs) == 2


@pytest.mark.asyncio
async def test_a_users_name_is_never_overwritten(monkeypatch):
    client = install(monkeypatch, {"t1": {"title": "Mine", "title_by": "user"}})
    model = FakeModel()
    await hook.thread_title_observe(_ctx(model))
    assert model.inputs == [] and client.threads.store["t1"]["title"] == "Mine"


@pytest.mark.asyncio
async def test_a_rename_during_generation_wins(monkeypatch):
    client = install(monkeypatch)
    model = FakeModel("Generated name")
    real = model.ainvoke

    async def slow(messages):
        out = await real(messages)
        client.threads.store["t1"].update(title="Typed by user", title_by="user")   # user renames mid-call
        return out
    model.ainvoke = slow
    await hook.thread_title_observe(_ctx(model))
    assert client.threads.store["t1"]["title"] == "Typed by user"
    assert client.threads.updates == []


@pytest.mark.asyncio
async def test_model_failure_degrades_silently_and_counts_the_attempt(monkeypatch):
    client = install(monkeypatch)
    model = FakeModel(RuntimeError("503"))
    await hook.thread_title_observe(_ctx(model))
    meta = client.threads.store["t1"]
    assert (meta["title"], meta["title_by"], meta["title_tries"]) == (LONG[:60], "fallback", 1)


@pytest.mark.asyncio
async def test_write_failure_never_raises(monkeypatch):
    client = install(monkeypatch)
    client.threads.fail_update = RuntimeError("server refused")
    await hook.thread_title_observe(_ctx(FakeModel("A name")))        # must not raise


@pytest.mark.asyncio
async def test_other_turn_kinds_and_missing_pieces_do_nothing(monkeypatch):
    client = install(monkeypatch)
    model = FakeModel()
    await hook.thread_title_observe(_ctx(model, final=False))
    await hook.thread_title_observe(_ctx(model, tid=""))
    assert model.inputs == [] and client.threads.store["t1"] == {}
    await hook.thread_title_observe(_ctx(None))
    assert (client.threads.store["t1"]["title"], client.threads.store["t1"]["title_by"]) == (LONG[:60], "fallback")


@pytest.mark.asyncio
async def test_without_a_thread_store_it_makes_no_model_call(monkeypatch):
    install(monkeypatch, {})                          # the thread is unknown to the server
    model = FakeModel()
    await hook.thread_title_observe(_ctx(model))
    assert model.inputs == []


@pytest.mark.asyncio
async def test_concurrent_turn_ends_call_the_model_once(monkeypatch):
    install(monkeypatch)
    model = FakeModel("One name")
    await asyncio.gather(*(hook.thread_title_observe(_ctx(model)) for _ in range(3)))
    assert len(model.inputs) == 1


@pytest.mark.asyncio
async def test_the_hook_leaves_the_conversation_untouched(monkeypatch):
    """What the agent sees does not change: no message added, edited or reordered, no state write."""
    install(monkeypatch)
    msgs = [HumanMessage(content=LONG, id="h1"), AIMessage(content="Sure.", id="a1")]
    ctx = _ctx(FakeModel("Some name"), *msgs)
    before_msgs = copy.deepcopy(ctx.messages)
    before_state = copy.deepcopy(ctx.state)
    before_ai = ctx.ai_response.model_copy(deep=True)
    await hook.thread_title_observe(ctx)
    assert ctx.messages == before_msgs and ctx.state == before_state and ctx.ai_response == before_ai
    assert [m.id for m in ctx.messages] == ["h1", "a1"]


@pytest.mark.asyncio
async def test_forget_lets_a_cleared_name_be_made_again(monkeypatch):
    client = install(monkeypatch)
    model = FakeModel("First", "Second")
    await hook.thread_title_observe(_ctx(model))
    client.threads.store["t1"].update(title="", title_by="", title_tries=0)        # user withdrew a rename
    hook.forget("t1")
    await hook.thread_title_observe(_ctx(model))
    assert client.threads.store["t1"]["title"] == "Second"


def test_registered_like_the_other_turn_end_observers():
    hooks.reset_hooks_for_tests()
    try:
        hooks.setup_builtin_hooks()
        assert "thread_title_observe" in [getattr(o, "__name__", "") for o in hooks._observers]
    finally:
        hooks.reset_hooks_for_tests()


@pytest.mark.parametrize("raw,first,expected", [
    ('"Mouse brain DIA"', "", "Mouse brain DIA"),
    ("“六针人源 DIA 谱库迁移评估”", "", "六针人源 DIA 谱库迁移评估"),
    ("「迁移评估」。", "", "迁移评估"),
    ("Line one\nline two  \n", "", "Line one line two"),
    ("  ", "", None), ("", "", None), (None, "", None), ('""', "", None),
    ("Same as first", "Same as first", None),
    ("x" * 41, "", "x" * 39 + "…"),
    ("字" * 25, "", "字" * 19 + "…"),                       # CJK counts 2: 19*2 + 1 <= 40
    ("字" * 20, "", "字" * 20),                              # exactly 40
])
def test_output_validation(raw, first, expected):
    assert tt.clean_generated(raw, first) == expected


def test_the_instruction_is_english_and_follows_the_users_language():
    assert TITLE_ASCII(tt.TITLE_INSTRUCTION.split("Examples:")[0])
    assert "same language" in tt.TITLE_INSTRUCTION and "file names or paths" in tt.TITLE_INSTRUCTION


def TITLE_ASCII(s: str) -> bool:
    return s.isascii()
