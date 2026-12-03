from pathlib import Path

import pytest
import pytest_asyncio
import yaml

from tests.agent.tools.test_register_toolpack import PACK
from tests.helpers.state import make_thread_store, state_env
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent import approval, goal, permissions
from topdown_agent.agent.tools import toolpack
from topdown_agent.service import registry, tool_catalog, tool_settings, trust, user_packs
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import Workspace


@pytest_asyncio.fixture
async def sessions(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    store = await make_thread_store(studio)
    workspaces = {}
    for thread_id in ("demo-one", "demo-two", "ordinary"):
        workspace = tmp_path / thread_id
        workspace.mkdir()
        workspaces[thread_id] = workspace
        await store.set_workspace(thread_id, str(workspace))
        if thread_id != "ordinary":
            await store.mark_demo(thread_id, str(workspace))
    monkeypatch.setattr(user_packs, "startup_probe", lambda *args: {
        "ran": True, "ok": False, "output": "synthetic", "command": ["synthetic"], "exit_code": 1,
    })
    yield studio, workspaces
    await store.close()


def draft(workspace: Path, name: str, label: str) -> None:
    path = workspace / ".msryzen" / "toolpacks" / name
    path.mkdir(parents=True)
    write_tool_yaml(path, yaml.safe_dump({**PACK, "name": name, "label": label}, sort_keys=False))


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()} if root.exists() else {}


async def register(workspaces, thread_id, name):
    class Adapter:
        _svc = None
        _workspace_root = workspaces[thread_id]

        async def get_workspace_for_thread(self, requested):
            return Workspace(workspace_root=str(workspaces[requested]))

    return await toolpack._register(Adapter(), {"configurable": {"thread_id": thread_id}},
                                    f".msryzen/toolpacks/{name}")


@pytest.mark.asyncio
async def test_demo_registrations_are_isolated_and_keep_global_registry_unchanged(sessions):
    studio, workspaces = sessions
    global_root = tool_settings.registry_root()
    global_root.mkdir(parents=True)
    (global_root / "sentinel.txt").write_text("unchanged", encoding="utf-8")
    before = snapshot(global_root)
    draft(workspaces["demo-one"], "same-pack", "First pack")
    first = await register(workspaces, "demo-one", "same-pack")
    assert first["ok"], first
    assert snapshot(global_root) == before
    assert "same-pack" not in registry.view(workspaces["demo-two"]).tools
    assert "same-pack" not in registry.view(workspaces["ordinary"]).tools

    draft(workspaces["demo-two"], "same-pack", "Second pack")
    second = await register(workspaces, "demo-two", "same-pack")
    assert second["ok"], second
    assert snapshot(global_root) == before
    for thread_id, label in (("demo-one", "First pack"), ("demo-two", "Second pack")):
        spec = registry.view(workspaces[thread_id]).tools["same-pack"]
        assert spec.label == label
        detail = tool_catalog.detail(spec, registry.default_locator)
        assert detail["verification"]["state"] == "failed"
        assert Path(detail["verification"]["basis"]["install_path"]).is_relative_to(workspaces[thread_id])
    assert "same-pack" not in registry.view(None).tools


@pytest.mark.asyncio
async def test_ordinary_registration_still_updates_the_global_registry(sessions):
    _, workspaces = sessions
    draft(workspaces["ordinary"], "ordinary-pack", "Ordinary pack")
    result = await register(workspaces, "ordinary", "ordinary-pack")
    assert result["ok"], result
    assert (tool_settings.user_packs_dir() / "ordinary-pack").is_dir()
    assert registry.view(None).tools["ordinary-pack"].label == "Ordinary pack"
    assert registry.view(workspaces["demo-one"]).tools["ordinary-pack"].label == "Ordinary pack"


@pytest.mark.asyncio
async def test_demo_registration_takes_precedence_over_same_named_global_pack(sessions):
    _, workspaces = sessions
    draft(workspaces["ordinary"], "shared-pack", "Global pack")
    user_packs.install(str(workspaces["ordinary"] / ".msryzen" / "toolpacks" / "shared-pack"), "shared-pack")
    draft(workspaces["demo-one"], "shared-pack", "Local pack")
    result = await register(workspaces, "demo-one", "shared-pack")
    assert result["ok"], result

    local = registry.view(workspaces["demo-one"]).tools["shared-pack"]
    assert local.label == "Local pack"
    resolved = ToolService()._resolve_tool("shared-pack", workspace=workspaces["demo-one"])
    assert resolved.spec.label == "Local pack"
    assert trust.pack_dir_for(resolved.spec, workspaces["demo-one"]).is_relative_to(workspaces["demo-one"])
    assert registry.view(workspaces["demo-two"]).tools["shared-pack"].label == "Global pack"
    assert registry.view(None).tools["shared-pack"].label == "Global pack"


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect", ["registry", "toolpacks"])
async def test_demo_registration_does_not_follow_registry_links(sessions, redirect):
    _, workspaces = sessions
    global_root = tool_settings.registry_root()
    global_root.mkdir(parents=True)
    local_root = workspaces["demo-one"] / ".msryzen/state/registry"
    local_root.parent.mkdir(parents=True)
    if redirect == "registry":
        local_root.symlink_to(global_root, target_is_directory=True)
    else:
        local_root.mkdir(parents=True)
        (local_root / "toolpacks").symlink_to(global_root, target_is_directory=True)
    before = snapshot(global_root)
    draft(workspaces["demo-one"], "local-pack", "Local pack")

    result = await register(workspaces, "demo-one", "local-pack")
    assert not result["ok"]
    assert snapshot(global_root) == before


@pytest.mark.asyncio
async def test_demo_registration_is_never_auto_approved(sessions):
    _, workspaces = sessions
    workspace = workspaces["demo-one"]
    args = {"path": ".msryzen/toolpacks/same-pack"}
    decision = permissions.decide("register_toolpack", args, {"approval_mode": "auto"},
                                  workspace_root=str(workspace), thread_id="demo-one")
    assert decision.behavior == "ask"
    assert goal.review_ask("demo-one", decision.code, unsandboxed=False,
                           tool="register_toolpack", args=args,
                           workspace_root=str(workspace)) is None  # the card is shown
    assert goal.review_ask("demo-one", decision.code, unsandboxed=False,
                           tool="register_toolpack", args={"path": "../outside"},
                           workspace_root=str(workspace)) is None
    assert goal.review_ask("ordinary", decision.code, unsandboxed=False,
                           tool="register_toolpack", args=args,
                           workspace_root=str(workspaces["ordinary"])) is None


async def register_card(workspaces, thread_id, name):
    class Adapter:
        _svc = None
        _workspace_root = workspaces[thread_id]

        async def get_workspace_for_thread(self, requested):
            return Workspace(workspace_root=str(workspaces[requested]))

    card, err = await approval.build_register_toolpack_approval(
        Adapter(), {"path": f".msryzen/toolpacks/{name}"}, thread_id, f"tc-{name}")
    assert err is None, err
    return card


@pytest.mark.asyncio
async def test_register_card_scope_follows_the_registration_target(sessions):
    _, workspaces = sessions
    draft(workspaces["demo-one"], "scoped-demo", "Demo pack")
    demo_card = await register_card(workspaces, "demo-one", "scoped-demo")
    assert demo_card["toolpack"]["scope"] == "session"

    draft(workspaces["ordinary"], "scoped-ordinary", "Ordinary pack")
    ordinary_card = await register_card(workspaces, "ordinary", "scoped-ordinary")
    assert ordinary_card["toolpack"]["scope"] == "global"
