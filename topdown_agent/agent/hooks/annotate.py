"""Analyze-annotation hook: when the user clicks the frontend "Analyze" button
and the agent replies text-only, silently distill a short node note via the
cheap bg model. The Analyze trigger gate lives here — the core loop is agnostic.

The trigger template is emitted by agent-chat-ui/src/providers/Stream.tsx
(`analyzeJob`); keep the regex in sync with it."""
from __future__ import annotations

import logging
import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from topdown_agent.agent.turn_block import is_platform_context

from . import HookContext

_log = logging.getLogger(__name__)

_ANALYZE_TRIGGER_RE = re.compile(
    r"Please analyze the results \(node ID: ([0-9a-fA-F-]{36})\)",
)

_BG_ANNOTATE_PROMPT = (
    "以下是对蛋白质组学流水线节点结果的分析回复。请提炼为一条简洁的中文"
    "节点注释（≤200 字），覆盖：关键指标、警告解读、参数调整建议。"
    "输出纯文本，不要 markdown 标题、不要列表项符号。\n\n"
    "分析回复：\n{analysis}"
)


def _extract_analyze_node_id(messages: list[BaseMessage]) -> str | None:
    """Return node_id if the latest human turn matches the analyze trigger."""
    for msg in reversed(messages):
        if (
            isinstance(msg, HumanMessage)
            and not is_platform_context(msg)
            and "skill_invocation" not in (msg.additional_kwargs or {})
        ):
            content = msg.content if isinstance(msg.content, str) else ""
            match = _ANALYZE_TRIGGER_RE.search(content)
            return match.group(1) if match else None
    return None


def _ai_text(ai_response: AIMessage) -> str:
    """Best-effort plain-text extraction from an AIMessage for downstream LLMs."""
    content = ai_response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return ""


async def analyze_annotate(ctx: HookContext) -> None:
    """on_turn_end: no-op unless this turn answers an Analyze trigger text-only."""
    node_id = _extract_analyze_node_id(ctx.messages)
    if (
        not ctx.is_turn_final
        or not node_id
        or ctx.ai_response is None
        or ctx.ai_response.tool_calls
        or ctx.bg_model is None
    ):
        # Match the original: only annotate on terminal text-only turns.
        return
    ai_content = _ai_text(ctx.ai_response)
    if not ai_content.strip():
        return
    # Cap input size to avoid wasting tokens on huge analyses.
    if len(ai_content) > 6000:
        ai_content = ai_content[:4000] + "\n…\n" + ai_content[-1500:]
    try:
        resp = await ctx.bg_model.ainvoke(
            [HumanMessage(content=_BG_ANNOTATE_PROMPT.format(analysis=ai_content))],
        )
        note = _ai_text(resp).strip()
        if not note:
            return
        await ctx.adapter.update_agent_note(node_id, note)
    except Exception as exc:  # noqa: BLE001 — best-effort side channel
        _log.warning("background annotate failed for node %s: %s", node_id, exc)
