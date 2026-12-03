"""Tests ensuring SYSTEM_PROMPT documents the UI upload entry within prompt caps."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from topdown_agent.agent import prompts
from topdown_agent.agent.turn_block import platform_context_text


def test_system_prompt_points_to_ui_upload_controls() -> None:
    prompt = prompts.SYSTEM_PROMPT
    assert "上传文件" in prompt
    assert "Upload files" in prompt
    assert "添加文件" in prompt
    assert "Add files" in prompt


def test_system_prompt_upload_addition_keeps_budget_and_identity() -> None:
    prompt = prompts.SYSTEM_PROMPT
    assert "1. Identity: MSRyzen 蛋白质组学分析助手" in prompt



def test_build_prompt_messages_preserves_upload_guidance_for_zh_and_en() -> None:
    for lang, q in (("zh", "如何上传我自己的数据？"), ("en", "How do I upload my own data?")):
        built = prompts.build_prompt_messages({}, [HumanMessage(content=q)], ui_lang=lang)
        assert isinstance(built[0], SystemMessage)
        assert built[0].content[0]["text"] == prompts.SYSTEM_PROMPT
        assert "上传文件" in built[0].content[0]["text"] and "Upload files" in built[0].content[0]["text"]
        tail = platform_context_text(built[-1])
        assert isinstance(tail, str) and "## Reply language" in tail


def test_upload_guidance_is_generic_and_preserves_unaffected_sections() -> None:
    upload_line = next(
        line for line in prompts.SYSTEM_PROMPT.splitlines() if "上传文件" in line
    )
    for forbidden in (".mzML", ".raw", ".fasta", "pxd", "PXD", "erwinia", "sage", "toppic"):
        assert forbidden.lower() not in upload_line.lower(), forbidden
    assert prompts._TOOL_OVERVIEW in prompts.SYSTEM_PROMPT
    assert not hasattr(prompts, "ARTIFACT_DELIVERY_PROMPT")
    assert not hasattr(prompts, "RESULT_ANALYSIS_PROMPT")
    assert not hasattr(prompts, "MEMORY_RULES_PROMPT")

