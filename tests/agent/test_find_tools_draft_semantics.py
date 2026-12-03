"""Fix 4 red/green tests: workspace draft hot-reload & closed-loop discipline."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.tools.find_tools import build_find_tools
from topdown_agent.runtime.skills import parse_manifest
from topdown_agent.workspace import Workspace

CFG = {"configurable": {"thread_id": "t-draft"}}

DRAFT_PACK = {
    "schema_version": 1,
    "name": "draft-cli",
    "version": "1.0",
    "summary": "Neutral draft CLI tool",
    "default_binary": "/bin/true",
    "supported_input_extensions": [".dat"],
    "expected_output_patterns": ["*.tsv"],
    "params": [
        {"name": "threads", "type": "int", "default": 1, "primary": True, "description": "Threads"},
    ],
    "command": {
        "inputs": [{"role": "source", "extensions": [".dat"]}],
        "output": {"flag": "-o", "name": "{stem}.tsv"},
    },
}


def _adapter(tmp_path: Path, with_draft: bool = True) -> SimpleNamespace:
    ws_root = tmp_path / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    if with_draft:
        d = ws_root / ".msryzen" / "toolpacks" / "draft-cli"
        d.mkdir(parents=True)
        write_tool_yaml(d, yaml.safe_dump(DRAFT_PACK, sort_keys=False))
    ws = Workspace(workspace_root=str(ws_root))
    return SimpleNamespace(
        _workspace_root=ws_root,
        _svc=SimpleNamespace(
            locate=lambda spec: (spec.default_binary, spec.launcher)
            if spec.origin == "workspace" else ("/bin/true", None),
        ),
        get_workspace_for_thread=AsyncMock(return_value=ws),
        list_workflow_templates=lambda **kw: [],
    )


async def _call(adapter: SimpleNamespace, **kwargs) -> dict:
    tool = build_find_tools(adapter)[0]
    return json.loads(await tool.ainvoke(kwargs, CFG))


@pytest.mark.asyncio
async def test_workspace_draft_search_and_describe_expose_hot_reload_and_loop_notes(
    tmp_path: Path,
) -> None:
    adapter = _adapter(tmp_path, with_draft=True)

    searched = await _call(adapter, op="search", query="draft-cli")
    assert searched["ok"] is True
    hits = [t for t in searched["data"]["tools"] if t["name"] == "draft-cli"]
    assert len(hits) == 1
    entry = hits[0]
    assert entry.get("origin") == "workspace"
    en_note = entry.get("draft_note", "")
    assert "immediately" in en_note.lower()
    assert "run_workflow" in en_note
    assert "record" in en_note.lower()
    assert "register_toolpack" in en_note
    zh_msg = searched.get("message", "")
    assert "即时" in zh_msg or "即刻" in zh_msg
    assert "缓存" in zh_msg
    assert "试跑" in zh_msg and "记录数" in zh_msg

    described = await _call(adapter, op="describe", tool="draft-cli")
    assert described["ok"] is True
    detail = described["data"]
    assert detail.get("origin") == "workspace"
    assert detail.get("draft_note") == en_note
    assert "缓存" in described.get("message", "")
    assert "记录数" in described.get("message", "")


@pytest.mark.asyncio
async def test_non_workspace_tools_keep_baseline_shape_without_draft_note(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path, with_draft=False)

    searched = await _call(adapter, op="search", query="sage")
    top = next(t for t in searched["data"]["tools"] if t["name"] == "sage")
    assert "draft_note" not in top
    assert "origin" not in top
    assert "草稿" not in searched.get("message", "")

    described = await _call(adapter, op="describe", tool="sage")
    assert "draft_note" not in described["data"]
    assert not described.get("message")


def test_skill_card_documents_draft_hot_reload_and_closed_loop_discipline() -> None:
    skill_dir = Path(__file__).resolve().parents[2] / "topdown_agent" / "skills" / "tool-integration"
    parent_body = parse_manifest(skill_dir).body
    sub_body = (skill_dir / "SUBAGENT.md").read_text(encoding="utf-8")
    combined = parent_body + "\n" + sub_body
    assert "即时" in sub_body and "缓存" in sub_body
    assert "replace=True" in parent_body and "reopen" in parent_body
    assert "另起一个名字" not in combined and "不另起名" in parent_body
    assert "数据行" in sub_body and "0 行" in sub_body
    assert "不算集成完成" in sub_body
    assert "不要攒到最后或子步骤间汇报" in parent_body
    assert "required: true" in sub_body and "required: false" in sub_body
