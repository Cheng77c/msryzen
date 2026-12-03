from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import ScriptedModel, decision, setup_graph
from tests.agent.test_run_wake import _Client, _isolated, _until
from tests.helpers.request_scope import compile_test_graph
from topdown_agent.agent import hooks, run_wake
from topdown_agent.agent.graph import build_agent_graph


_dispatch = hooks.dispatch_turn_end
_REQUEST = "Compare the mouse brain samples and summarize the analysis results."


class TitleModel:
    def __init__(self):
        self.inputs = []

    async def ainvoke(self, messages):
        self.inputs.append(messages[0].content)
        return AIMessage(content="Mouse brain sample comparison")


async def test_initial_sample_confirmation_wake_runs_title_hook_once(
    setup_graph, _isolated, monkeypatch
):
    hooks.reset_hooks_for_tests()
    monkeypatch.setattr(hooks, "dispatch_turn_end", _dispatch)
    hooks.setup_builtin_hooks()
    names = [getattr(observer, "__name__", "") for observer in hooks._observers]
    assert names == ["analyze_annotate", "thread_title_observe"]

    from tests._thread_title_fake import install
    from topdown_agent.agent.hooks import thread_title

    thread_title.reset_for_tests()
    client = install(monkeypatch)
    observations = []

    async def observe(ctx):
        observations.append(ctx.is_turn_final)
        await thread_title.thread_title_observe(ctx)

    hooks._observers[:] = [observe]
    wake_client = _Client()
    title_model = TitleModel()
    model = ScriptedModel([AIMessage(content="The confirmed samples are ready.")] * 2,
                          decision("complete", remaining=[], next_step="", deliverables=[]))
    graph = compile_test_graph(
        build_agent_graph(model, [], setup_graph.adapter, annotate_model=title_model),
        checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "t1", "ui_lang": "en"}, "recursion_limit": 100}
    try:
        for version in (2, 3):
            assert await run_wake.arm_samples_confirmed(
                thread_id="t1", manifest_id="sm-abc", version=version,
                n_samples=3, config=None, client=wake_client)
            await _until(lambda: len(wake_client.state_updates) == version - 1)
            assert wake_client.created == []
            raw = wake_client.state_updates[-1]["messages"][0]
            assert run_wake.is_notice(raw)
            notice = HumanMessage(content=raw["content"], id=raw["id"])
            payload = {"messages": [notice]}
            if version == 2:
                payload = {"messages": [HumanMessage(content=_REQUEST, id="request"),
                                        AIMessage(content="Waiting for confirmation."), notice],
                           "approval_mode": "auto"}
            await graph.ainvoke(payload, config)
            if hooks._bg_tasks:
                await asyncio.gather(*list(hooks._bg_tasks))

        assert observations == [True, True]
        assert len(title_model.inputs) == 1
        assert _REQUEST in title_model.inputs[0]
        assert "Automatic notice" not in title_model.inputs[0]
        assert client.threads.store["t1"]["title"] == "Mouse brain sample comparison"
        assert client.threads.store["t1"]["title_tries"] == 1
    finally:
        hooks.reset_hooks_for_tests()
        thread_title.reset_for_tests()
