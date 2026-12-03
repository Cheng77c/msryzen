"""PF-10: a file in a sibling directory that shares the workspace's string prefix is never served.

Snapshots are stored relative to the workspace root, so such a file cannot even be recorded."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.api.test_artifacts_endpoint import _register
from topdown_agent.api import artifacts as artifacts_api
from topdown_agent.api.deps import get_thread_store


def test_artifact_in_a_sibling_prefix_directory_is_not_served(api_client, tmp_path) -> None:
    async def register_workspace() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace("thread-1", str(tmp_path))

    api_client.portal.call(register_workspace)
    root = api_client.portal.call(artifacts_api._workspace_root, "thread-1")
    sibling = Path(str(root) + "2")
    sibling.mkdir()
    path = sibling / "report.txt"
    path.write_text("not yours")
    with pytest.raises(ValueError, match="not inside the workspace"):
        api_client.portal.call(_register, path)
