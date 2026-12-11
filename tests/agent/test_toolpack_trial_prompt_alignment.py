"""Red/green tests for aligning SKILL.md, toolpack_status_block, and forwarded review next_step with trial gate."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import AIMessage

from topdown_agent.agent import continuation
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.toolpack import build_toolpack_tools
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import Workspace

_ROOT = Path(__file__).resolve().parents[2]
_TRAJECTORIES = _ROOT / "tests" / "data" / "toolpack_trial_gate" / "runcases_trajectories.json"
_SKILL_DIR = _ROOT / "topdown_agent" / "skills" / "tool-integration"
_SKILL_MD = _SKILL_DIR / "SKILL.md"
_SUBAGENT_MD = _SKILL_DIR / "SUBAGENT.md"


def _load_trajectories() -> dict:
    return json.loads(_TRAJECTORIES.read_text(encoding="utf-8"))


def test_skill_and_prompts_remove_register_before_trial_clauses_within_size_caps() -> None:
    parent = _SKILL_MD.read_text(encoding="utf-8")
    sub = _SUBAGENT_MD.read_text(encoding="utf-8")
    for text in (parent, sub):
        assert "无示例的纯静态工具亦可注册" not in text
        assert "代码上无示例的工具可独立静态注册" not in text
    assert "action='check'" in sub and "trial-<n>.json" in sub
    assert "严禁未过 `check` 与核对就注册" in sub
    assert "立即调用 `register_toolpack`" in parent
    assert "不要攒到最后" in parent


def test_toolpack_status_block_orders_trial_before_register_on_valid_draft(tmp_path: Path) -> None:
    src = _ROOT / "tests" / "data" / "toolpack_trial_gate" / "trial-steps-engine" / "1.0"
    shutil.copytree(src, tmp_path / ".msryzen" / "toolpacks" / "trial-steps-engine" / "1.0")

    for lang in ("en", "zh"):
        block = continuation.toolpack_status_block([], str(tmp_path), lang=lang)
        assert "trial-steps-engine" in block
        assert 0 < len(block) <= 600
        assert "or register via register_toolpack" not in block
        assert "或 register_toolpack 注册" not in block
        assert "run_workflow" in block and "register_toolpack" in block
        assert block.index("run_workflow") < block.index("register_toolpack")
        assert "你" not in block
        assert not re.search(r"\byou\b", block, re.I)


