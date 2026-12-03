"""Tests for generic blank-string normalization in ToolArgsSchema and visualize._prepare."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from topdown_agent.agent.tools import visualize as viz
from topdown_agent.agent.tools.edit_workflow import EditWorkflowSchema
from topdown_agent.agent.tools.file_ops import EditFileSchema
from topdown_agent.agent.tools.memory import MemorySchema
from topdown_agent.agent.tools.run_history import RunHistorySchema
from topdown_agent.agent.tools.terminal import TerminalSchema
from topdown_agent.agent.tools.visualize import VisualizeSchema
from topdown_agent.service import viewer_stage
from topdown_agent.workspace import layout


@pytest.mark.parametrize(
    ("schema_cls", "base_args", "field_name", "blank_value"),
    [
        (VisualizeSchema, {"action": "prepare", "node_id": "n1"}, "recipe_id", ""),
        (VisualizeSchema, {"action": "prepare", "node_id": "n1"}, "recipe_id", "   \t\n"),
        (VisualizeSchema, {"action": "prepare", "node_id": "n1"}, "path", ""),
        (VisualizeSchema, {"action": "prepare", "node_id": "n1"}, "import_type", "  "),
        (VisualizeSchema, {"action": "status", "slug": "s1"}, "case_id", ""),
        (EditWorkflowSchema, {"ops": [{"op": "add_step", "tool": "topfd"}]}, "tab_id", ""),
        (EditWorkflowSchema, {"ops": [{"op": "add_step", "tool": "topfd"}]}, "title", "   "),
        (RunHistorySchema, {"tool": "toppic"}, "since", ""),
        (RunHistorySchema, {"tool": "toppic"}, "input_name", " \t "),
        (MemorySchema, {"op": "view", "scope": "user"}, "name", ""),
        (MemorySchema, {"op": "view", "scope": "user"}, "name", "  "),
    ],
)
def test_optional_string_fields_normalize_blank_to_none(
    schema_cls: type,
    base_args: dict[str, Any],
    field_name: str,
    blank_value: str,
) -> None:
    parsed = schema_cls.model_validate({**base_args, field_name: blank_value})
    assert getattr(parsed, field_name) is None


@pytest.mark.parametrize(
    ("schema_cls", "base_args", "field_name", "blank_value"),
    [
        (MemorySchema, {"op": "str_replace", "scope": "user", "name": "a.md", "old": "x"}, "new", ""),
        (MemorySchema, {"op": "str_replace", "scope": "user", "name": "a.md", "old": "x"}, "new", " "),
        (MemorySchema, {"op": "str_replace", "scope": "user", "name": "a.md", "new": "y"}, "old", "  "),
        (TerminalSchema, {"action": "write", "session_id": "t-1"}, "text", ""),
        (TerminalSchema, {"action": "write", "session_id": "t-1"}, "text", "\n"),
        (TerminalSchema, {"action": "write", "session_id": "t-1"}, "text", "   "),
    ],
)
def test_excluded_optional_string_fields_preserve_blank_values(
    schema_cls: type,
    base_args: dict[str, Any],
    field_name: str,
    blank_value: str,
) -> None:
    parsed = schema_cls.model_validate({**base_args, field_name: blank_value})
    assert getattr(parsed, field_name) == blank_value


def test_required_fields_keep_existing_blank_behavior_and_json_schema_stays_clean() -> None:
    with pytest.raises(ValidationError):
        VisualizeSchema.model_validate({"action": "  "})
    edit = EditFileSchema.model_validate({"file_path": "a.txt", "old_string": "x", "new_string": ""})
    assert edit.new_string == ""

    for schema_cls, field_name in ((MemorySchema, "new"), (MemorySchema, "old"), (TerminalSchema, "text")):
        props = convert_to_openai_tool(schema_cls)["function"]["parameters"]["properties"]
        assert props[field_name]["type"] == "string"
        assert "PreserveBlankString" not in json.dumps(props[field_name])


def _node(**kw: Any) -> SimpleNamespace:
    return SimpleNamespace(
        **{
            "node_id": "01a0-abc",
            "root_id": "root1",
            "tool": "toppic",
            "status": "COMPLETED",
            "output_dir": f"/ws/{layout.PRODUCT_RUNS_DIR}/20260915T1000-x-abc/td__99/toppic",
            "job_group_id": "99",
            "parent_node_id": "p",
            **kw,
        }
    )


@pytest_asyncio.fixture
async def viz_fixture(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, file_workspace: Any):
    async def passthrough(_store: Any, _node_obj: Any, base: Any, _scope: Any):
        return base, None

    monkeypatch.setattr(viewer_stage, "plan_import", passthrough)
    adapter = MagicMock()
    adapter.workspace_root = str(tmp_path)
    await file_workspace(adapter, "t1", workspace=tmp_path)
    adapter._jm._store.get_root_thread = AsyncMock(return_value="t1")
    adapter._jm._store.list_nodes_by_job_group = AsyncMock(return_value=[])
    nodes: dict[str, Any] = {"01a0-abc": _node()}

    async def query_job(node_id: str) -> Any:
        return nodes.get(node_id)

    adapter.query_job = query_job
    (tool,) = viz.build_visualize_tools(adapter)

    calls: list[tuple[Any, ...]] = []

    def prepare(*, candidates: Any, slug: str, name: str, **_kw: Any) -> dict[str, Any]:
        calls.append(("prepare", tuple(candidates), slug, name))
        return {
            "slug": slug,
            "url": f"https://viewer.example.org/datasets/{slug}",
            "name": name,
            "analysis_mode": "TOP_DOWN",
            "views": [{"id": "td.prsms", "title": "PrSMs", "url": f"https://viewer.example.org/datasets/{slug}/prsm"}],
        }

    monkeypatch.setattr(viz.vc, "prepare", prepare)
    monkeypatch.setattr(
        viz.vc,
        "thread_datasets",
        lambda tid, **_kw: [{"slug": "known"}] if tid == "t1" else [],
    )
    def _get_dataset(slug: str) -> dict[str, Any] | None:
        if slug != "known":
            return None
        return {"slug": slug, "name": "n", "analysis_mode": "TOP_DOWN", "cutoffs": []}

    monkeypatch.setattr(viz.vc, "get_dataset", _get_dataset)
    monkeypatch.setattr(viz.vc, "capability_report", lambda _slug: {"views": []})
    monkeypatch.setenv("VIEWER_TD_PUBLIC_BASE_URL", "https://viewer.example.org:443")
    return tool, nodes, calls


@pytest.mark.parametrize(
    ("extra_args", "expected_ignored"),
    [
        (
            {
                "path": "",
                "import_type": "TD_TOPPIC_HTML",
                "recipe_id": "",
                "format_name": "",
                "data_type": "",
                "format_details": "",
                "name": "",
                "slug": "",
                "case_id": "",
                "message": "",
                "view": "",
                "entity_id": "",
                "scan": "",
            },
            "TD_TOPPIC_HTML",
        ),
        ({"import_type": "MZML_ONLY", "recipe_id": "   "}, "MZML_ONLY"),
        ({"import_type": "", "recipe_id": ""}, None),
    ],
)
async def test_visualize_prepare_with_node_id_accepts_gpt_style_args_and_ignores_import_type(
    viz_fixture: Any,
    extra_args: dict[str, Any],
    expected_ignored: str | None,
) -> None:
    tool, _nodes, calls = viz_fixture
    env = json.loads(
        await tool.ainvoke(
            {"action": "prepare", "node_id": "01a0-abc", **extra_args},
            {"configurable": {"thread_id": "t1"}},
        )
    )
    assert env["ok"] is True, env
    assert env["data"]["viewable"] is True
    assert env["data"].get("ignored_import_type") == expected_ignored
    (_, candidates, slug, _), = calls
    assert slug == "node-01a0-abc"
    assert all(kind != "MZML_ONLY" for _, kind in candidates)


async def test_visualize_prepare_non_viewable_node_with_import_type_stays_non_viewable(
    viz_fixture: Any,
) -> None:
    tool, nodes, calls = viz_fixture
    nodes["01a0-abc"] = _node(tool="topfd")
    env = json.loads(
        await tool.ainvoke(
            {"action": "prepare", "node_id": "01a0-abc", "import_type": "TD_TOPPIC_HTML", "recipe_id": ""},
            {"configurable": {"thread_id": "t1"}},
        )
    )
    assert env["ok"] is True and env["data"]["viewable"] is False
    assert env["data"]["ignored_import_type"] == "TD_TOPPIC_HTML"
    assert calls == []


@pytest.mark.parametrize(
    "args",
    [
        {"action": "prepare", "node_id": "01a0-abc", "path": "run1"},
        {"action": "prepare", "node_id": "01a0-abc", "recipe_id": "rcp-1", "import_type": "TD_TOPPIC_HTML"},
        {"action": "prepare", "path": "run1", "recipe_id": "rcp-1", "import_type": "TD_TOPPIC_HTML"},
        {"action": "prepare", "path": "run1", "recipe_id": "", "import_type": ""},
    ],
)
async def test_visualize_prepare_still_rejects_conflicting_or_missing_args(
    viz_fixture: Any,
    args: dict[str, Any],
) -> None:
    tool, _nodes, calls = viz_fixture
    env = json.loads(await tool.ainvoke(args, {"configurable": {"thread_id": "t1"}}))
    assert env["ok"] is False and env["error_code"] == "INVALID_ARGUMENT"
    assert calls == []


async def test_visualize_status_with_slug_and_empty_case_id_routes_to_slug(viz_fixture: Any) -> None:
    tool, _nodes, _calls = viz_fixture
    env = json.loads(
        await tool.ainvoke(
            {"action": "status", "slug": "known", "case_id": ""},
            {"configurable": {"thread_id": "t1"}},
        )
    )
    assert env["ok"] is True, env
    assert env["data"]["imported"] is True
