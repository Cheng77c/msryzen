"""The completion review sees tools registered in a demo session's own registry.

A demo session registers into ``<workspace>/.msryzen/state/registry``; the review facts used to be built
only from this turn's registration receipts, so a tool registered in an earlier turn was invisible.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.tools.test_register_toolpack import _draft, _studio  # noqa: F401
from tests.helpers.state import make_thread_store
from topdown_agent.agent import continuation
from topdown_agent.service import pack_verification, tool_settings, user_packs


@pytest.fixture
async def sessions(tmp_path, _studio):  # noqa: F811
    _studio.mkdir(parents=True, exist_ok=True)
    store = await make_thread_store(_studio)
    out = {}
    for name, demo in (("demo-a", True), ("demo-b", True), ("plain", False)):
        ws = tmp_path / name
        ws.mkdir()
        await store.set_workspace(f"t-{name}", str(ws))
        if demo:
            await store.mark_demo(f"t-{name}", str(ws))
        out[name] = ws
    yield out
    await store.close()


def _register_in_session(ws: Path, name: str = "demo-pack") -> None:
    root = ws.resolve() / tool_settings.REGISTRY_DIRNAME
    draft = _draft(ws, name)
    user_packs.install(str(draft), name, root=root)
    pack_verification.record(name, state="passed", digest="d", install_path=str(root), root=root)


def _receipt(name: str = "demo-pack") -> list:
    payload = {"ok": True, "kind": "toolpack_registered",
               "data": {"tool": {"name": name, "version": "0.3"}, "smoke": {"ran": True, "ok": True},
                        "draft_removed": True}}
    return [AIMessage(id="ai-r", content="", tool_calls=[{"name": "register_toolpack", "args": {}, "id": "r"}]),
            ToolMessage(id="tm-r", name="register_toolpack", tool_call_id="r", content=json.dumps(payload))]


async def _packs(msgs, ws):
    return (await continuation.toolpack_review_facts(msgs, None, str(ws)))["registered_toolpacks"]


@pytest.mark.asyncio
async def test_discovery_surfaces_see_the_session_registry(sessions):
    """Same-class places: find_tools / discover / tool-in-workspace check read registry.draft_view."""
    from topdown_agent.agent.tools import find_tools
    from topdown_agent.service import registry
    ws = sessions["demo-a"]
    _register_in_session(ws)
    assert "demo-pack" in find_tools._registry_view_for_find(ws).tools
    assert "demo-pack" in registry.draft_view(ws).tools
    assert "demo-pack" not in registry.draft_view(sessions["demo-b"]).tools
