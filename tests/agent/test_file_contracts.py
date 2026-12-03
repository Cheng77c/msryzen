from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools.file_ops import build_file_tools


@pytest.fixture
async def tools(tmp_path, file_workspace):
    adapter = AgentAdapter(Mock(), Mock(), tmp_path)
    config = await file_workspace(adapter)
    return {tool.name: tool.with_config(config) for tool in build_file_tools(adapter)}


@pytest.mark.parametrize("name,args", [
    ("list_directory", {"path": "elsewhere"}),
    ("file_search", {"path": "elsewhere", "pattern": "*"}),
    ("read_file", {"file_path": "input.txt", "unknown": True}),
    ("write_file", {"file_path": "output.txt", "text": "value", "unknown": True}),
    ("edit_file", {"file_path": "input.txt", "old_string": "a", "new_string": "b", "unknown": True}),
    ("copy_file", {"source_path": "input.txt", "destination_path": "output.txt", "unknown": True}),
    ("move_file", {"source_path": "input.txt", "destination_path": "output.txt", "unknown": True}),
    ("file_delete", {"file_path": "input.txt", "unknown": True}),
])
async def test_unknown_arguments_never_run_a_file_operation(tools, tmp_path, name, args):
    (tmp_path / "input.txt").write_text("a")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        await tools[name].ainvoke(args)
    assert (tmp_path / "input.txt").read_text() == "a"
    assert not (tmp_path / "output.txt").exists()


@pytest.mark.parametrize("body,kind", [(b"PAR1\x00\xff\x01", "Parquet"), (b"\x89PNG\r\n\x1a\n", "PNG"),
                                      (b"\x00\xff\x00\x01", "binary")])
async def test_binary_read_returns_a_format_hint(tools, tmp_path, body, kind):
    (tmp_path / "input.bin").write_bytes(body)
    result = await tools["read_file"].ainvoke({"file_path": "input.bin"})
    assert kind.lower() in result.lower() and "text" in result.lower()
    assert "\ufffd" not in result and "\x00" not in result
