from unittest.mock import Mock

from tests.helpers.state import make_thread_store, seed_thread
from topdown_agent.agent import goal
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import bash_ops, file_ops
from topdown_agent.workspace import WorkspaceResolver


async def test_successful_file_shell_and_transfer_writes_are_logged(tmp_path, monkeypatch):
    thread = "ledger-session"
    store = await make_thread_store(tmp_path / "database")
    try:
        root = await seed_thread(store, thread)
        adapter = AgentAdapter(Mock(), Mock(), root, resolver=WorkspaceResolver(store))
        config = {"configurable": {"thread_id": thread}}
        tools = {tool.name: tool for tool in file_ops.build_file_tools(adapter) + bash_ops.build_bash_tools(adapter)}

        async def write_shell_fixture(command, *, workspace, timeout_s, thread_id=None):
            assert thread_id == thread
            (root / "shell.txt").write_text("shell")
            return "[Command succeeded with exit code 0]"

        monkeypatch.setattr(goal, "is_demo", lambda _thread: False)
        monkeypatch.setattr(bash_ops, "run_sandboxed", write_shell_fixture)
        write = await tools["write_file"].ainvoke({"file_path": "file.txt", "text": "file"}, config)
        assert write.startswith("File written")
        assert await tools["bash"].ainvoke({"commands": "echo shell > shell.txt"}, config)
        copy = await tools["copy_file"].ainvoke(
            {"source_path": "file.txt", "destination_path": "copy.txt"}, config,
        )
        assert copy.startswith("Copied")
        move = await tools["move_file"].ainvoke(
            {"source_path": "copy.txt", "destination_path": "move.txt"}, config,
        )
        assert move.startswith("Moved")
        from topdown_agent.workspace.ledger import read_written

        rows = read_written(root, thread)
        assert [(row.rel, row.by) for row in rows] == [
            ("file.txt", "write_file"), ("shell.txt", "bash"), ("copy.txt", "copy_file"), ("move.txt", "move_file"),
        ]
        assert all(row.at.endswith("Z") for row in rows)
        assert read_written(root, "other-thread") == []
    finally:
        await store.close()
