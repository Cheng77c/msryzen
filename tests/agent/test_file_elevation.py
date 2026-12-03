"""elevated_paths 提权后绕过 workspace 边界硬拒。

Task 3.4: 文件工具消费 state["elevated_paths"]，使已被用户提权批准的
workspace 外路径能真正写入/读取（绕过 Workspace 边界硬拒），而未提权时仍拒绝。
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools


def _get(tools, name: str):
    for t in tools:
        if t.name == name:
            return t
    raise AssertionError(f"tool {name!r} not found")


def _make_adapter(workspace_root: Path) -> AgentAdapter:
    workspace_root.mkdir(parents=True, exist_ok=True)
    return AgentAdapter(
        job_manager=Mock(),
        tool_service=Mock(),
        workspace_root=workspace_root,
        resolver=None,
    )


@pytest.mark.asyncio
async def test_write_outside_workspace_blocked_without_elevation(tmp_path: Path, file_workspace):
    ws = tmp_path / "ws"
    adapter = _make_adapter(ws)
    config = await file_workspace(adapter)
    write = _get(build_file_tools(adapter), "write_file").with_config(config)

    outside = tmp_path / "external" / "out.txt"
    denied = json.loads(await write.ainvoke({"file_path": str(outside), "text": "hello"}))
    assert denied["error_code"] == "PATH_OUT_OF_SCOPE", denied
    assert "outside workspace" in denied["message"].lower()
    assert not outside.exists()


@pytest.mark.asyncio
async def test_write_outside_workspace_allowed_with_elevation(tmp_path: Path, file_workspace):
    ws = tmp_path / "ws"
    adapter = _make_adapter(ws)
    config = await file_workspace(adapter)
    write = _get(build_file_tools(adapter), "write_file").with_config(config)

    outside_dir = tmp_path / "external"
    outside = outside_dir / "out.txt"
    out = await write.ainvoke(
        {"file_path": str(outside), "text": "hello",
         "elevated_paths": [str(outside_dir)]},
    )
    assert "File written successfully" in out
    assert outside.read_text() == "hello"


@pytest.mark.asyncio
async def test_read_outside_workspace_needs_no_elevation(tmp_path: Path, file_workspace):
    """设计稿 §5.1（用户已批）：读 workspace 外自动放行。

    这条以前是硬拒。权限层会为越界读提供提权入口，工具层却另外再拒一次——
    用户批准之后读还是失败（m8-a §7.4「权限说可以、工具说不行」）。现在只读
    操作不再以 workspace 为边界；写 / 移动 / 删除照旧由 _checked_write 拦。
    """
    ws = tmp_path / "ws"
    adapter = _make_adapter(ws)
    config = await file_workspace(adapter)
    read = _get(build_file_tools(adapter), "read_file").with_config(config)

    outside_dir = tmp_path / "external"
    outside_dir.mkdir()
    outside = outside_dir / "ref.txt"
    outside.write_text("payload")

    assert "payload" in await read.ainvoke({"file_path": str(outside)})
    # 提权仍然照收，调用方不用改
    out = await read.ainvoke(
        {"file_path": str(outside), "elevated_paths": [str(outside_dir)]},
    )
    assert "payload" in out


@pytest.mark.asyncio
async def test_a_missing_path_is_still_an_error(tmp_path: Path, file_workspace):
    """放开边界不等于放开不存在的路径——错误信息还得指出解析到了哪里。"""
    adapter = _make_adapter(tmp_path / "ws")
    config = await file_workspace(adapter)
    read = _get(build_file_tools(adapter), "read_file").with_config(config)
    out = json.loads(await read.ainvoke({"file_path": str(tmp_path / "nope" / "x.txt")}))
    assert out["error_code"] == "FILE_NOT_FOUND" and "nope" in out["message"], out


@pytest.mark.asyncio
async def test_listing_and_searching_outside_the_workspace_are_allowed(tmp_path: Path, file_workspace):
    """read_file 不是唯一的只读工具：list_directory / file_search 走同一条路。"""
    adapter = _make_adapter(tmp_path / "ws")
    config = await file_workspace(adapter)
    tools = build_file_tools(adapter)
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "ref.txt").write_text("payload")

    listing = await _get(tools, "list_directory").with_config(config).ainvoke({"dir_path": str(outside)})
    assert "ref.txt" in listing
    found = await _get(tools, "file_search").with_config(config).ainvoke(
        {"pattern": "*.txt", "dir_path": str(outside)})
    assert "ref.txt" in found


@pytest.mark.asyncio
async def test_writing_outside_the_workspace_is_still_refused(tmp_path: Path, file_workspace):
    """只读放开，写没有。删同理——它走 _checked_write。"""
    adapter = _make_adapter(tmp_path / "ws")
    config = await file_workspace(adapter)
    tools = build_file_tools(adapter)
    outside = tmp_path / "external"
    outside.mkdir()
    victim = outside / "ref.txt"
    victim.write_text("payload")

    denied = json.loads(await _get(tools, "file_delete").with_config(config).ainvoke({"file_path": str(victim)}))
    assert denied["error_code"] == "PATH_OUT_OF_SCOPE" and "outside workspace" in denied["message"].lower()
    assert victim.exists()

    denied = json.loads(await _get(tools, "edit_file").with_config(config).ainvoke(
        {"file_path": str(victim), "old_string": "payload", "new_string": "x"}))
    assert denied["error_code"] == "PATH_OUT_OF_SCOPE" and "outside workspace" in denied["message"].lower()
    assert victim.read_text() == "payload"


@pytest.mark.asyncio
async def test_copying_in_from_outside_is_allowed_but_not_out(tmp_path: Path, file_workspace):
    """读源 / 写目标是两条不同的判断，copy_file 同时用到两条。"""
    ws = tmp_path / "ws"
    adapter = _make_adapter(ws)
    config = await file_workspace(adapter)
    copy = _get(build_file_tools(adapter), "copy_file").with_config(config)
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "ref.txt").write_text("payload")

    out = await copy.ainvoke({"source_path": str(outside / "ref.txt"),
                              "destination_path": "ref.txt"})
    assert out.startswith("Copied"), out
    assert (ws / "ref.txt").read_text() == "payload"

    (ws / "mine.txt").write_text("mine")
    denied = json.loads(await copy.ainvoke({"source_path": "mine.txt",
                                            "destination_path": str(outside / "mine.txt")}))
    assert denied["error_code"] == "PATH_OUT_OF_SCOPE" and "outside workspace" in denied["message"].lower()
    assert not (outside / "mine.txt").exists()


@pytest.mark.asyncio
async def test_elevated_paths_hidden_from_llm_schema(tmp_path: Path):
    """elevated_paths 必须用 SkipJsonSchema 隐藏，不出现在给 LLM 的工具 schema 里。"""
    adapter = _make_adapter(tmp_path / "ws")
    read = _get(build_file_tools(adapter), "read_file")
    # SkipJsonSchema keeps it out of the LLM-facing JSON schema, even though it
    # is a declared pydantic field (needed for InjectedState pass-through).
    props = read.args_schema.model_json_schema().get("properties", {})
    assert "elevated_paths" not in props
