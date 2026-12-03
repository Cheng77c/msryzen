"""The knowledge tools run against the fixture's state directory."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from topdown_agent.agent.tools.knowledge import build_knowledge_tools
from topdown_agent.runtime import skills

CFG = {"configurable": {"thread_id": "t-1"}}


def _skill(base: Path, name: str, description: str) -> None:
    (base / name).mkdir(parents=True)
    (base / name / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name} 知识卡\n",
        encoding="utf-8")


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("STUDIO_STATE_DIR", raising=False)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    seed = tmp_path / "seed"
    _skill(seed, "toppic", "TopPIC 指标解读。")
    monkeypatch.setattr(skills, "_DEFAULT_DIR", seed)
    memory = tmp_path / "memory"
    monkeypatch.setenv("STUDIO_MEMORY_DIR", str(memory))
    ws = tmp_path / "ws"
    ws.mkdir()
    adapter = Mock()
    adapter.get_workspace_for_thread = AsyncMock(return_value=SimpleNamespace(root=ws))
    tools = {t.name: t for t in build_knowledge_tools(adapter)}
    skills.reset_cache_for_tests()
    yield SimpleNamespace(seed=seed, ws=ws, memory=memory, tools=tools)
    skills.reset_cache_for_tests()


def test_skill_record_uses_the_fixture_state_directory(env, tmp_path):
    from topdown_agent.runtime.state_db import state_dir
    assert state_dir() == tmp_path
