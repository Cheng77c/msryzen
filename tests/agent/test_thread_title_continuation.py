"""Conversation titles across continuation, failure, and concurrent renaming."""
from __future__ import annotations

import asyncio

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests._thread_title_fake import install
from tests.agent.test_continuation_review_a2 import ScriptedModel, decision, setup_graph, state
from tests.agent.test_thread_title_hook import FakeModel, _ctx
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import hooks
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.hooks import thread_title as title_hook
from topdown_agent.runtime import thread_title as tt

_DISPATCH = hooks.dispatch_turn_end
REQUEST = "Compare the samples and summarize the analysis in a short report."
CFG = {"configurable": {"thread_id": "t1", "ui_lang": "en"}, "recursion_limit": 100}


@pytest.fixture(autouse=True)
def clear_title_hook():
    title_hook.reset_for_tests()
    yield
    hooks.reset_hooks_for_tests()
    title_hook.reset_for_tests()


def prepare_hooks(monkeypatch):
    hooks.reset_hooks_for_tests()
    monkeypatch.setattr(hooks, "dispatch_turn_end", _DISPATCH)


async def drain():
    for _ in range(5):
        tasks = list(hooks._bg_tasks)
        if not tasks:
            return
        await asyncio.gather(*tasks)


async def test_missing_auxiliary_uses_fallback_without_calling_main_model(setup_graph, monkeypatch):
    prepare_hooks(monkeypatch)
    client = install(monkeypatch)
    model = ScriptedModel([AIMessage(content="Ready.")],
                          decision("complete", remaining=[], next_step="", deliverables=[]))
    graph = compile_test_graph(
        build_agent_graph(model, [], setup_graph.adapter),
        checkpointer=MemorySaver(),
    )
    hooks._observers[:] = [title_hook.thread_title_observe]
    await graph.ainvoke(state(messages=[HumanMessage(content=REQUEST, id="request")]), CFG)
    await drain()
    meta = client.threads.store["t1"]
    assert (meta.get("title"), meta.get("title_by")) == (REQUEST[:60], "fallback")
    assert len(model.calls) == 1


async def test_unavailable_model_persists_fallback_once_then_can_replace_it(monkeypatch):
    client = install(monkeypatch)
    await title_hook.thread_title_observe(_ctx(None, HumanMessage(content=REQUEST)))
    meta = client.threads.store["t1"]
    assert (meta.get("title"), meta.get("title_by")) == (REQUEST[:60], "fallback")
    assert meta.get("title_tries", 0) == 0
    first_update_count = len(client.threads.updates)
    await title_hook.thread_title_observe(_ctx(None, HumanMessage(content=REQUEST)))
    assert len(client.threads.updates) == first_update_count
    auxiliary = FakeModel("Sample comparison")
    await title_hook.thread_title_observe(_ctx(auxiliary, HumanMessage(content=REQUEST)))
    assert (meta.get("title"), meta.get("title_by"), meta.get("title_tries")) == ("Sample comparison", "model", 1)
    await title_hook.thread_title_observe(_ctx(auxiliary, HumanMessage(content=REQUEST)))
    assert len(auxiliary.inputs) == 1


async def test_two_model_failures_keep_fallback_and_stop_automatic_attempts(monkeypatch):
    client = install(monkeypatch)
    auxiliary = FakeModel(RuntimeError("unavailable"), "")
    await title_hook.thread_title_observe(_ctx(auxiliary, HumanMessage(content=REQUEST)))
    meta = client.threads.store["t1"]
    assert (meta.get("title"), meta.get("title_by"), meta.get("title_tries")) == (REQUEST[:60], "fallback", 1)
    await title_hook.thread_title_observe(_ctx(auxiliary, HumanMessage(content=REQUEST)))
    assert (meta.get("title"), meta.get("title_by"), meta.get("title_tries")) == (REQUEST[:60], "fallback", 2)
    title_hook.reset_for_tests()
    await title_hook.thread_title_observe(_ctx(auxiliary, HumanMessage(content=REQUEST)))
    assert len(auxiliary.inputs) == 2


async def test_fallback_uses_visible_first_line_and_existing_utf16_cut(monkeypatch):
    client = install(monkeypatch)
    hidden = HumanMessage(content="I've uploaded a file to the server.\nFilename: a.raw")
    text = "  " + "😀" * 31 + " report\nSecond line"
    await title_hook.thread_title_observe(_ctx(None, hidden, HumanMessage(content=text)))
    meta = client.threads.store["t1"]
    assert (meta.get("title"), meta.get("title_by")) == ("😀" * 30, "fallback")


async def test_user_rename_wins_when_automatic_write_is_already_in_flight(monkeypatch):
    client = install(monkeypatch)
    original_update = client.threads.update
    arrived, release = asyncio.Event(), asyncio.Event()

    async def delayed_update(thread_id, *, metadata, **kwargs):
        if metadata.get("title_by") == "model":
            arrived.set()
            await release.wait()
        return await original_update(thread_id, metadata=metadata, **kwargs)

    monkeypatch.setattr(client.threads, "update", delayed_update)
    automatic = asyncio.create_task(title_hook.thread_title_observe(_ctx(FakeModel("Generated title"))))
    await asyncio.wait_for(arrived.wait(), 2)
    rename = asyncio.create_task(tt.write("t1", title="My title", title_by="user"))
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(automatic, rename)
    assert (client.threads.store["t1"]["title"], client.threads.store["t1"]["title_by"]) == ("My title", "user")


