"""The status poll carries the registry revision, so the canvas notices a new pack."""
from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from topdown_agent.api.deps import get_thread_store
from tests.api.test_tools_endpoint import PACK
from tests.service._toolyaml import write_tool_yaml

STATUS = {"thread_id": "t-rev", "tab_id": "tab-rev", "panel": "bottom-up"}


def _thread_with_workspace(api_client: TestClient, ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)

    async def _seed() -> None:
        store = get_thread_store()
        await store.initialize()
        await store.set_workspace("t-rev", str(ws))

    api_client.portal.call(_seed)


def _add_pack(ws: Path) -> None:
    d = ws / ".msryzen" / "toolpacks" / "ws-demo"
    d.mkdir(parents=True)
    write_tool_yaml(d, yaml.safe_dump(PACK, sort_keys=False))
    from topdown_agent.service import tool_status
    tool_status.invalidate()  # explicit candidate-write notification (agent path covered separately)


def test_status_carries_the_same_rev_as_the_tool_list(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    _thread_with_workspace(api_client, ws)
    _add_pack(ws)
    body = api_client.get("/dag-tab-status", params=STATUS).json()
    tools_rev = api_client.get("/api/tools", params={"thread_id": "t-rev"}).json()["rev"]
    assert body["steps"] == {}
    assert len(body["rev"]) == 16
    assert body["rev"] == tools_rev


def test_rev_changes_when_a_pack_lands_in_the_workspace(
    api_client: TestClient, tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    _thread_with_workspace(api_client, ws)
    before = api_client.get("/dag-tab-status", params=STATUS).json()["rev"]
    _add_pack(ws)
    after = api_client.get("/dag-tab-status", params=STATUS).json()["rev"]
    assert before != after
    assert after == api_client.get("/api/tools", params={"thread_id": "t-rev"}).json()["rev"]
