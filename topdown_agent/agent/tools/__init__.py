"""LLM-visible tools for the TopDown agent.

All tools are built by domain-specific builder functions and assembled here.

Orchestration is three meta tools plus bash (design §13.1): ``find_tools``
finds them, ``edit_workflow`` builds and changes a workflow, ``run_workflow``
runs and stops one. Looking at a run is reading its records with ``bash``.
"""
from __future__ import annotations

import asyncio  # noqa: F401 — kept for test mock compatibility
import logging

from langchain_core.tools import BaseTool

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import _schema_validation
from topdown_agent.platform_layer import IS_WINDOWS
from topdown_agent.service.sandbox import is_desktop

# ── Re-export shared utilities (keep backward-compat for any direct imports) ──
from topdown_agent.agent.tools._shared import *  # noqa: F403  reason: re-export shared tool helpers
from topdown_agent.agent.tools._availability import unavailable_shell_tools

# ── Domain builders ────────────────────────────────────────────────────────────
from topdown_agent.agent.tools.file_ops import (  # noqa: F401
    build_file_tools,
    ReadFileSchema,
    WriteFileSchema,
    ListDirectorySchema,
    FileSearchSchema,
    CopyFileSchema,
    MoveFileSchema,
    FileDeleteSchema,
)
from topdown_agent.agent.tools.library import build_library_tools
from topdown_agent.agent.tools.artifact_ops import build_artifact_tools
from topdown_agent.agent.tools.bash_ops import build_bash_tools
from topdown_agent.agent.tools.python_kernel import build_python_kernel_tools
from topdown_agent.agent.tools.terminal import build_terminal_tools
from topdown_agent.agent.tools.sweep import build_sweep_tools
from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.agent.tools.memory import build_memory_tools
from topdown_agent.agent.tools.run_history import build_run_history_tools
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.agent.tools.edit_workflow import build_edit_workflow_tools
from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
from topdown_agent.agent.tools.meta import build_meta_tools
from topdown_agent.agent.tools.web import build_web_tools
from topdown_agent.agent.tools.vision import build_vision_tools
from topdown_agent.agent.tools.visualize import build_visualize_tools
from topdown_agent.agent.tools.ui_blocks import build_ui_block_tools
from topdown_agent.agent.tools.toolpack import build_toolpack_tools
from topdown_agent.agent.tools.plan import build_plan_tools
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.agent.tools.task import build_task_tools
from topdown_agent.agent.tools.mcp_tool import build_mcp_tools

__all__ = ["build_agent_tools"]

_log = logging.getLogger(__name__)


def build_agent_tools(adapter: AgentAdapter) -> list[BaseTool]:
    """Build all LLM-visible tools wired to *adapter*.

    Returns all tools in a stable order; the graph binds them to the LLM and
    uses them in the tools executor.
    """
    tools: list[BaseTool] = []
    tools += build_meta_tools(adapter)
    tools += build_file_tools(adapter)
    tools += build_library_tools(adapter)
    tools += build_artifact_tools(adapter)
    # Decided here, before `task` slices this list, so a tool that cannot run is
    # missing from the main agent and from every sub-agent alike.
    unavailable = unavailable_shell_tools()
    for name, why in unavailable.items():
        _log.warning("tool %s is not offered: %s", name, why)
    if "bash" not in unavailable:
        tools += build_bash_tools(adapter)
    if "python_kernel" not in unavailable:
        tools += build_python_kernel_tools(adapter)
    if not IS_WINDOWS and not is_desktop():
        # A PTY session has no Windows counterpart here, so the tool is not
        # offered rather than offered and refused. Nor on the Linux desktop
        # profile (terminal.DESKTOP_REFUSAL says why).
        tools += build_terminal_tools(adapter)
    tools += build_sweep_tools(adapter)
    tools += build_knowledge_tools(adapter)
    tools += build_memory_tools(adapter)
    tools += build_run_history_tools(adapter)
    tools += build_find_tools(adapter)
    tools += build_edit_workflow_tools(adapter)
    tools += build_run_workflow_tools(adapter)
    tools += build_web_tools(adapter)
    tools += build_vision_tools(adapter)
    tools += build_visualize_tools(adapter)
    tools += build_ui_block_tools(adapter)
    tools += build_toolpack_tools(adapter)
    tools += build_plan_tools(adapter)
    tools += build_goal_tools(adapter)
    tools += build_mcp_tools(adapter)
    tools = [t for t in tools if t.name not in unavailable]
    # Last, and it takes the list: the sub-agent's tool table is the read-only
    # slice of everything above, so there is one tool table in the process and
    # `task` provably cannot reach itself (M2 §4.2).
    tools += build_task_tools(adapter, tools)
    try:
        _schema_validation.check_strict_budget(tools)
    except ValueError as exc:
        _log.error("Strict tool budget check failed: %s", exc)
    return tools
