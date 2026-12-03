"""P2-S13: the agent's note of tools that cannot run lives in the per-turn tail, never the static prompt."""
from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from topdown_agent.agent.prompts import SYSTEM_PROMPT, build_prompt_messages
from topdown_agent.agent.turn_block import is_platform_context, platform_context_text
from topdown_agent.service import registry, tool_status, tool_supply
from topdown_agent.service.models import ToolBinaryConfig, ToolServiceConfig
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS


class _EmptyMachine:
    def uninstall_entries(self): return ()
    def app_paths(self): return ()
    def path_dirs(self): return []
    def common_dirs(self): return []


@pytest.fixture(autouse=True)
def _scanned(tmp_path, monkeypatch):
    """A finished scan that found nothing: only then is a tool the package left out "missing"."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    tool_supply._reset_for_tests()
    tool_status.invalidate()
    tool_supply.detect(source=_EmptyMachine())
    yield
    tool_supply._reset_for_tests()


def _cut_service() -> ToolService:
    return ToolService(ToolServiceConfig(
        binaries={"topfd": ToolBinaryConfig(binary="/bin/true", launcher="")},
        bundled_tools=frozenset({"topfd"})))


def test_the_block_goes_in_the_tail_and_the_static_prompt_is_untouched() -> None:
    block = tool_status.build_unavailable_block(registry.view(None), _cut_service())
    assert block
    built = build_prompt_messages({}, [HumanMessage(content="hi")], unavailable_tools=block)
    assert built[0].content[0]["text"] == SYSTEM_PROMPT
    assert "本机不可用的工具" not in SYSTEM_PROMPT
    assert "## 本机不可用的工具" in platform_context_text(built[-1])


def test_no_block_when_everything_can_run() -> None:
    built = build_prompt_messages({}, [HumanMessage(content="hi")], unavailable_tools="")
    assert all("本机不可用的工具" not in platform_context_text(m) for m in built)


def test_the_block_is_bounded_however_many_tools_are_cut() -> None:
    block = tool_status.build_unavailable_block(registry.view(None), _cut_service())
    assert len(TOOL_SPECS) - 1 > tool_status.UNAVAILABLE_MAX_ITEMS     # more cut than may be listed
    assert block, "nothing listed: the bound below would hold for any text"
    assert 0 < block.count("\n- ") <= tool_status.UNAVAILABLE_MAX_ITEMS
    assert len(block) <= tool_status.UNAVAILABLE_BLOCK_CHARS
    assert all(len(ln) <= tool_status.UNAVAILABLE_ITEM_CHARS + 40
               for ln in block.splitlines() if ln.startswith("- "))


async def test_the_reason_node_hands_the_model_the_block_each_turn(tmp_path, monkeypatch) -> None:
    """Wiring: what the graph builds is what the model is shown, in the tail, every turn."""
    from langchain_core.messages import AIMessage

    from tests.agent.test_permission_gating import _build_graph
    monkeypatch.setattr(tool_status, "build_unavailable_block",
                        lambda view, service: "## 本机不可用的工具\n- fake-tool（missing）：测试")
    seen: list = []
    compiled = _build_graph(tmp_path, [AIMessage(content="好")], seen=seen)
    cfg = {"configurable": {"thread_id": "t-unavail"}}
    await compiled.ainvoke({"messages": [HumanMessage(content="用 fake-tool 跑一下")],
                            "approval_mode": "auto",
                            "pending_approval": None}, cfg)
    sent = seen[0]
    assert sent[0].content[0]["text"] == SYSTEM_PROMPT
    assert any(is_platform_context(m) and "- fake-tool（missing）" in platform_context_text(m)
               for m in sent[1:])


async def test_a_failing_block_never_breaks_the_turn(tmp_path, monkeypatch) -> None:
    from langchain_core.messages import AIMessage

    from tests.agent.test_permission_gating import _build_graph

    def boom(view, service):
        raise RuntimeError("registry unreadable")
    monkeypatch.setattr(tool_status, "build_unavailable_block", boom)
    seen: list = []
    compiled = _build_graph(tmp_path, [AIMessage(content="好")], seen=seen)
    await compiled.ainvoke({"messages": [HumanMessage(content="hi")], "approval_mode": "auto",
                            "pending_approval": None},
                           {"configurable": {"thread_id": "t-unavail-2"}})
    assert seen and all("本机不可用的工具" not in str(m.content) for m in seen[0])
