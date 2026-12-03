from __future__ import annotations

import pytest

from tests.runtime._session_seed import queue, write
from tests.runtime.test_session_delete_paths import store
from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel


@pytest.mark.parametrize("already_refused", [False, True])
async def test_demo_workspace_is_retained_when_an_owned_path_is_refused(tmp_path, store, already_refused):
    root = tmp_path / ".studio-demo-workspaces"
    workspace = root / "thread-id"
    write(workspace / "result.txt", b"retain")
    await queue(store, "thread-id", tmp_path, tmp_path / "other", "product_runs",
                last_error="REFUSED: previous attempt" if already_refused else None)
    await queue(store, "thread-id", tmp_path, workspace, "demo_workspace")
    services = sdel.Services(store, sleep=lambda seconds: None)
    await sdel.remove_queued_paths(services, "thread-id")
    await sdel.remove_queued_paths(services, "thread-id")
    assert (workspace / "result.txt").read_bytes() == b"retain"
    rows = await sd.queue_rows(store, "thread-id")
    assert any(row["root_kind"] == "demo_workspace" for row in rows)
