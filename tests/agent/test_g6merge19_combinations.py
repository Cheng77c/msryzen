from __future__ import annotations

import json
import os
import shutil
from unittest.mock import AsyncMock, Mock

import pytest
import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.agent.test_continuation_review_a2 import CFG, call, decision, setup_graph, state
from tests.agent.tools.test_register_toolpack import PACK
from tests.helpers.state import make_thread_store, state_env
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent import goal
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack
from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.service import registry, sandbox, tool_settings, user_packs
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import Workspace


async def _demo(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    workspace = tmp_path / "copy"
    workspace.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    store = await make_thread_store(studio)
    assert hasattr(store, "mark_demo"), "demo sessions need their own registry"
    await store.initialize()
    await store.set_workspace("demo-session", str(workspace))
    await store.mark_demo("demo-session", str(workspace))
    monkeypatch.setattr(user_packs, "startup_probe", lambda *args: {
        "ran": True, "ok": False, "output": "synthetic", "command": ["synthetic"], "exit_code": 1,
    })
    return studio, workspace, store


async def _register(workspace):
    draft = workspace / ".msryzen" / "toolpacks" / "demo-pack"
    draft.mkdir(parents=True)
    write_tool_yaml(draft, yaml.safe_dump(PACK, sort_keys=False))

    class Adapter:
        _svc = None
        _workspace_root = workspace

        async def get_workspace_for_thread(self, requested):
            assert requested == "demo-session"
            return Workspace(workspace_root=str(workspace))

    result = await toolpack._register(Adapter(), {"configurable": {"thread_id": "demo-session"}},
                                      ".msryzen/toolpacks/demo-pack")
    assert result["ok"], result
    return result


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_demo_registry_remains_readable_and_readonly_in_sandbox(tmp_path, monkeypatch):
    _, workspace, store = await _demo(tmp_path, monkeypatch)
    try:
        local_root = workspace / ".msryzen/state/registry"
        local_root.mkdir(parents=True)
        monkeypatch.setenv("STUDIO_SANDBOX_READONLY_EXTRA", json.dumps([str(local_root)]))
        await _register(workspace)
        manifest = local_root / "toolpacks" / "demo-pack" / "tool.yaml"
        original = manifest.read_bytes()
        resolved = ToolService()._resolve_tool("demo-pack", workspace=workspace)
        assert resolved.spec.name == "demo-pack"
        assert tool_settings.session_registry_root(workspace) == local_root
        assert (str(local_root), str(local_root)) in sandbox._readonly_extra_mounts([str(workspace)])
        output = await run_sandboxed(
            "cat .msryzen/state/registry/toolpacks/demo-pack/tool.yaml >/tmp/pack-copy; "
            "if printf changed > .msryzen/state/registry/toolpacks/demo-pack/tool.yaml; "
            "then echo CHANGED; else echo READONLY; fi; "
            "test -s /tmp/pack-copy && echo READABLE", workspace=str(workspace), timeout_s=30)
        assert "READONLY" in output and "READABLE" in output and "CHANGED" not in output, output
        assert manifest.read_bytes() == original
    finally:
        await store.close()
