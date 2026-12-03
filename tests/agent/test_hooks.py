"""Unit tests for the turn-level hooks seam (agent/hooks)."""
from __future__ import annotations

import asyncio
import contextvars

from topdown_agent.agent import hooks

# Probe var: an isolated Context must NOT see a value set in the parent.
_probe: contextvars.ContextVar[str] = contextvars.ContextVar("probe", default="default")


def _ctx(messages=None, ai_response=None, is_turn_final=True):
    return hooks.HookContext(
        thread_id="t1",
        state={},
        messages=messages or [],
        config={},
        adapter=None,
        ai_response=ai_response,
        bg_model=None,
        is_turn_final=is_turn_final,
    )


async def test_gather_injections_collects_nonempty_in_order():
    hooks.reset_hooks_for_tests()

    async def a(ctx):
        return "A"

    async def b(ctx):
        return None

    async def c(ctx):
        return "C"

    for fn in (a, b, c):
        hooks.register_injector(fn)
    assert await hooks.gather_injections(_ctx()) == ["A", "C"]


async def test_failing_injector_is_skipped():
    hooks.reset_hooks_for_tests()

    async def good(ctx):
        return "G"

    async def bad(ctx):
        raise ValueError("nope")

    hooks.register_injector(bad)
    hooks.register_injector(good)
    assert await hooks.gather_injections(_ctx()) == ["G"]


async def test_failing_observer_does_not_block_others():
    hooks.reset_hooks_for_tests()
    ran: list[bool] = []
    done = asyncio.Event()

    async def boom(ctx):
        raise RuntimeError("x")

    async def ok(ctx):
        ran.append(True)
        done.set()

    hooks.register_observer(boom)
    hooks.register_observer(ok)
    hooks.dispatch_turn_end(_ctx())
    await asyncio.wait_for(done.wait(), timeout=2.0)
    assert ran == [True]


async def test_observer_runs_in_isolated_contextvars():
    hooks.reset_hooks_for_tests()
    seen: dict[str, str] = {}
    done = asyncio.Event()

    async def obs(ctx):
        seen["val"] = _probe.get()
        done.set()

    hooks.register_observer(obs)
    _probe.set("parent")  # set in this (parent) context
    hooks.dispatch_turn_end(_ctx())
    await asyncio.wait_for(done.wait(), timeout=2.0)
    assert seen.get("val") == "default"  # isolated → did NOT inherit "parent"


from topdown_agent.agent.hooks import annotate as hk_annotate


class _FakeBgModel:
    def __init__(self, note: str):
        self._note = note
        self.called = False

    async def ainvoke(self, messages, *args, **kwargs):
        from langchain_core.messages import AIMessage
        self.called = True
        return AIMessage(content=self._note)


class _FakeAdapter:
    def __init__(self):
        self.updates: list[tuple] = []

    async def update_agent_note(self, node_id, note):
        self.updates.append((node_id, note))


def _ctx_annotate(content: str, ai_text: str, adapter, bg_model):
    from langchain_core.messages import AIMessage, HumanMessage
    return hooks.HookContext(
        thread_id="t1",
        state={},
        messages=[HumanMessage(content=content)],
        config={},
        adapter=adapter,
        ai_response=AIMessage(content=ai_text),
        bg_model=bg_model,
    )


async def test_analyze_annotate_persists_note_on_analyze_trigger():
    node_id = "12345678-1234-1234-1234-123456789abc"
    adapter = _FakeAdapter()
    bg = _FakeBgModel("精简注释")
    ctx = _ctx_annotate(
        f"Please analyze the results (node ID: {node_id})",
        "这里是对结果的长篇分析……",
        adapter, bg,
    )
    await hk_annotate.analyze_annotate(ctx)
    assert adapter.updates == [(node_id, "精简注释")]


async def test_analyze_annotate_noop_without_trigger():
    adapter = _FakeAdapter()
    bg = _FakeBgModel("精简注释")
    ctx = _ctx_annotate("普通问题，没有 Analyze 模板", "随便回点什么", adapter, bg)
    await hk_annotate.analyze_annotate(ctx)
    assert adapter.updates == []
    assert bg.called is False


from topdown_agent.agent.prompts import build_prompt_messages
from topdown_agent.agent.turn_block import platform_context_text


def test_injected_blocks_land_in_volatile_tail():
    msgs = build_prompt_messages(
        {}, [], injected_blocks=["## 自定义块\n\n内容X"],
    )
    tail = platform_context_text(msgs[-1])  # the concatenated volatile platform_context message
    assert "## 自定义块" in tail
    assert "内容X" in tail


def test_no_injected_blocks_is_harmless():
    msgs = build_prompt_messages({}, [], injected_blocks=None)
    assert all("自定义块" not in platform_context_text(m) for m in msgs)


async def test_analyze_annotate_noop_on_tool_calls_turn():
    from langchain_core.messages import AIMessage, HumanMessage
    node_id = "12345678-1234-1234-1234-123456789abc"
    adapter = _FakeAdapter()
    bg = _FakeBgModel("精简注释")
    ctx = hooks.HookContext(
        thread_id="t1",
        state={},
        messages=[HumanMessage(content=f"Please analyze the results (node ID: {node_id})")],
        config={},
        adapter=adapter,
        ai_response=AIMessage(
            content="先查一下参数",
            tool_calls=[{"name": "get_node_params", "args": {}, "id": "call_1"}],
        ),
        bg_model=bg,
    )
    await hk_annotate.analyze_annotate(ctx)
    assert adapter.updates == []   # tool-calls turn → no annotation
    assert bg.called is False
