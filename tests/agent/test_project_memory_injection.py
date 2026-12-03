"""Tests for workspace memory index injection switched to runtime.memory.store."""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import HumanMessage, SystemMessage

from topdown_agent.agent import prompts as P
from topdown_agent.agent import reason_steps
from topdown_agent.agent.turn_block import is_platform_context, platform_context_text
from topdown_agent.runtime.memory import store


def test_project_memory_index_injected_after_history() -> None:
    block = "## 项目记忆索引（当前 workspace）\n\n- fdr-choice.md: Unified 1% FDR (2026-11-25)"
    msgs = P.build_prompt_messages(
        {}, [HumanMessage(content="hi")], project_memory_index=block,
    )
    assert "fdr-choice.md" not in platform_context_text(msgs[0])
    first_human = next(i for i, m in enumerate(msgs) if isinstance(m, HumanMessage) and not is_platform_context(m))
    idx = next(
        i for i, m in enumerate(msgs)
        if is_platform_context(m) and "fdr-choice.md" in platform_context_text(m)
    )
    assert idx > first_human


def test_no_project_memory_block_when_absent() -> None:
    msgs = P.build_prompt_messages({}, [HumanMessage(content="hi")])
    assert not any("## 项目记忆索引" in platform_context_text(m) for m in msgs)


def test_read_project_memory_index_reads_store_and_references_memory_tool(tmp_path: Path) -> None:
    """_read_project_memory_index reads store.read_index and directs the model to memory(op='view')."""
    store.create(
        "workspace",
        "toppic-mode.md",
        "Enable -s 1 for shifted mode",
        "Always enable -s 1 on this project.",
        workspace_root=tmp_path,
    )
    block = asyncio.run(reason_steps._read_project_memory_index(str(tmp_path)))
    assert block is not None
    assert "toppic-mode.md" in block
    assert "memory(" in block
    assert "read_file" not in block
    assert store.STALE_NOTICE in block


def test_read_index_raises_does_not_crash_prompt_build() -> None:
    """store.read_index raising OSError must be silently swallowed; prompt still builds."""
    with patch.object(store, "read_index", side_effect=OSError("simulated")):
        idx_block = asyncio.run(reason_steps._read_project_memory_index("/fake/workspace"))
    assert idx_block is None
    msgs = P.build_prompt_messages(
        {}, [HumanMessage(content="hi")], project_memory_index=idx_block,
    )
    assert not any("## 项目记忆索引" in platform_context_text(m) for m in msgs)
    assert any(isinstance(m, SystemMessage) for m in msgs)
