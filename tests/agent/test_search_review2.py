"""Search applies the same name exclusions throughout link resolution."""
from types import SimpleNamespace

import pytest

from topdown_agent.agent.tools.file_ops import build_file_tools


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("root", ["shortcut", "sub/shortcut"])
async def test_intermediate_private_link_is_pruned(tmp_path, absolute, root):
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    (ordinary / "synthetic-private-note.txt").write_text("neutral fixture")
    (tmp_path / ".ssh").symlink_to(ordinary if absolute else "ordinary", target_is_directory=True)
    shortcut = tmp_path / root
    shortcut.parent.mkdir(exist_ok=True)
    shortcut.symlink_to(tmp_path / ".ssh" if absolute else ("../.ssh" if "/" in root else ".ssh"),
                        target_is_directory=True)
    tool = next(t for t in build_file_tools(SimpleNamespace(_workspace_root=tmp_path)) if t.name == "file_search")
    direct = await tool.ainvoke({"dir_path": ".ssh", "pattern": "*"})
    result = await tool.ainvoke({"dir_path": root, "pattern": "*"})
    assert "synthetic-private-note.txt" not in direct
    assert "synthetic-private-note.txt" not in result, result
    assert "stop_reason=complete" not in result, result
