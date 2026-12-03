from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath
from uuid import uuid4

import pytest
import yaml

from tests.agent.tools.test_register_toolpack import PACK
from tests.helpers.state import make_thread_store, state_env
from tests.service._toolyaml import write_tool_yaml
from topdown_agent.agent.tools import toolpack
from topdown_agent.runtime import demo_presets
from topdown_agent.service import registry as tool_registry
from topdown_agent.service import sandbox, tool_settings, user_packs
from topdown_agent.workspace import Workspace


def _copy_demo(tmp_path: Path, *, with_registry: bool = False) -> tuple[Path, str, Path]:
    source = tmp_path / "源 workspace"
    source.mkdir()
    if with_registry:
        (source / ".msryzen/state/registry").mkdir(parents=True)
        (source / ".msryzen/state/registry" / "existing.txt").write_text("keep", encoding="utf-8")
    config = demo_presets.DemoConfig(tmp_path / "演示 copies", 1, ())
    thread_id = str(uuid4())
    workspace = demo_presets.copy_workspace(config, {"workspace": str(source)}, thread_id)
    return workspace, thread_id, source


def _draft(workspace: Path) -> Path:
    draft = workspace / ".msryzen" / "toolpacks" / "demo-pack"
    draft.mkdir(parents=True)
    write_tool_yaml(draft, yaml.safe_dump(PACK, sort_keys=False))
    return draft


async def _register(workspace: Path, thread_id: str) -> dict:
    class Adapter:
        _svc = None
        _workspace_root = workspace

        async def get_workspace_for_thread(self, requested):
            assert requested == thread_id
            return Workspace(workspace_root=str(workspace))

    tool = toolpack.build_toolpack_tools(Adapter())[0]
    return json.loads(await tool.ainvoke(
        {"path": ".msryzen/toolpacks/demo-pack"}, config={"configurable": {"thread_id": thread_id}}
    ))


@pytest.mark.parametrize("with_registry", [False, True])
def test_demo_copy_has_a_registry_directory_on_portable_paths(tmp_path, with_registry):
    workspace, _, source = _copy_demo(tmp_path, with_registry=with_registry)
    registry = workspace / ".msryzen/state/registry"
    assert registry.is_dir(), f"expected a directory at {registry}"
    if with_registry:
        assert (registry / "existing.txt").read_text(encoding="utf-8") == "keep"
    else:
        assert not (source / ".msryzen/state/registry").exists()


@pytest.mark.skipif(os.name == "nt", reason="demo sandbox mount leasing is POSIX-specific")
async def test_registration_succeeds_while_demo_sandbox_holds_its_mounts(tmp_path, monkeypatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setattr(sandbox, "mounted_paths", lambda: set())
    monkeypatch.setattr(user_packs, "startup_probe", lambda *args: {
        "ran": False, "ok": None, "reason": "not run", "output": "", "command": [],
    })
    workspace, thread_id, _ = _copy_demo(tmp_path)
    _draft(workspace)
    store = await make_thread_store(studio)
    await store.set_workspace(thread_id, str(workspace))
    await store.mark_demo(thread_id, str(workspace))
    plan = sandbox.demo_writable_mount_plan(str(workspace), None)
    points = sandbox.lease_demo_mount_points(plan, list(sandbox.DEFAULT_DENY_WRITE))
    try:
        result = await _register(workspace, thread_id)
        registry = workspace / ".msryzen/state/registry"
        assert registry.is_dir(), f"registry is_file={registry.is_file()}, result={result}"
        assert result["ok"], result
        assert (registry / "toolpacks" / "demo-pack" / "tool.yaml").is_file()
    finally:
        sandbox.release_mount_points(points)
        await store.close()


@pytest.mark.skipif(os.name == "nt", reason="sandbox mount leasing is POSIX-specific")
@pytest.mark.parametrize("demo", [True, False])
async def test_first_registry_mount_allows_registration(tmp_path, monkeypatch, demo):
    studio = tmp_path / "studio"
    studio.mkdir()
    workspace = tmp_path / "demo" if demo else studio
    if demo:
        workspace.mkdir()
    thread_id = str(uuid4())
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setattr(sandbox, "mounted_paths", lambda: set())
    monkeypatch.setattr(user_packs, "startup_probe", lambda *args: {
        "ran": False, "ok": None, "reason": "not run", "output": "", "command": [],
    })
    _draft(workspace)
    store = await make_thread_store(studio)
    await store.set_workspace(thread_id, str(workspace))
    if demo:
        await store.mark_demo(thread_id, str(workspace))
        plan = sandbox.demo_writable_mount_plan(str(workspace), None)
        points = sandbox.lease_demo_mount_points(plan, [".msryzen/state/registry"])
    else:
        points = sandbox.lease_mount_points(allow_write=[str(workspace)], deny_write=[".msryzen/state/registry"])
    registry = workspace / ".msryzen/state/registry"
    try:
        result = await _register(workspace, thread_id)
        assert registry.is_dir(), f"registry is_file={registry.is_file()}, result={result}"
        assert result["ok"], result
        empty = tmp_path / "empty"
        empty.mkdir()
        argv = sandbox.seccomp.detach(sandbox.build_bwrap_argv(
            bwrap="bwrap", command="true", allow_write=[str(workspace)], deny_read=[],
            deny_write=[".msryzen/state/registry"], cwd=str(workspace), empty_dir=str(empty),
        ))
        assert any(argv[i:i + 3] == ["--ro-bind", str(registry), str(registry)]
                   for i in range(len(argv) - 2))
        prod = workspace / ".msryzen"
        assert any(argv[i:i + 3] == ["--ro-bind", str(prod), str(prod)]
                   for i in range(len(argv) - 2))
    finally:
        sandbox.release_mount_points(points)
        await store.close()
    assert (registry / "toolpacks" / "demo-pack" / "tool.yaml").is_file()


@pytest.mark.skipif(os.name == "nt", reason="sandbox mount leasing is POSIX-specific")
@pytest.mark.parametrize("reverse", [False, True])
def test_overlapping_registry_mount_rules_keep_the_directory_visible(tmp_path, monkeypatch, reverse):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(sandbox, "mounted_paths", lambda: set())
    entries = [".msryzen/state/registry", ".msryzen/state/registry/toolpacks/config"]
    if reverse:
        entries.reverse()
    points = sandbox.lease_mount_points(allow_write=[str(workspace)], deny_write=entries)
    registry = workspace / ".msryzen"
    try:
        assert registry.is_dir()
        argv = sandbox.seccomp.detach(sandbox.build_bwrap_argv(
            bwrap="bwrap", command="true", allow_write=[str(workspace)], deny_read=[],
            deny_write=entries, cwd=str(workspace), empty_dir=str(empty),
        ))
        assert any(argv[i:i + 3] == ["--ro-bind", str(registry), str(registry)]
                   for i in range(len(argv) - 2))
    finally:
        sandbox.release_mount_points(points)
    assert [p.name for p in workspace.iterdir() if p.name != ".msryzen"] == []
    assert not (workspace / ".msryzen/state/registry/toolpacks/config").exists()


@pytest.mark.parametrize("demo", [True, False])
@pytest.mark.parametrize("contents", [b"", b"keep original contents"], ids=["empty", "nonempty"])
async def test_registry_file_is_reported_and_preserved(tmp_path, monkeypatch, demo, contents):
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    workspace = tmp_path / "演示 workspace"
    workspace.mkdir()
    thread_id = str(uuid4())
    draft = _draft(workspace)
    registry = (workspace if demo else studio) / tool_settings.REGISTRY_DIRNAME
    registry.parent.mkdir(parents=True)
    registry.write_bytes(contents)
    store = await make_thread_store(studio)
    await store.set_workspace(thread_id, str(workspace))
    if demo:
        await store.mark_demo(thread_id, str(workspace))
    try:
        result = await _register(workspace, thread_id)
    finally:
        await store.close()
    text = json.dumps(result, ensure_ascii=False)
    assert result["ok"] is False
    assert str(registry) in text and "not a directory" in text.lower(), result
    assert "move" in text.lower() or "rename" in text.lower(), result
    assert "Errno 20" not in text
    assert registry.read_bytes() == contents
    assert draft.is_dir()


def test_windows_style_registry_file_is_reported(tmp_path):
    workspace = tmp_path / "workspace"
    draft = _draft(workspace)
    actual = tmp_path / "registry-file"
    actual.write_bytes(b"keep")

    class WindowsRegistryPath:
        def __str__(self):
            return str(PureWindowsPath(r"C:\Users\审稿人\workspace\.msryzen/state/registry"))

        def exists(self):
            return actual.exists()

        def is_dir(self):
            return actual.is_dir()

        def __truediv__(self, name):
            return actual / name

    simulated = WindowsRegistryPath()
    result = user_packs.inspect(str(draft), tool_registry.default_locator, root=simulated)
    assert not result.report["ok"]
    assert str(simulated) in result.errors_en[0]
    assert "not a directory" in result.errors_en[0].lower()
    assert "rename" in result.errors_en[0].lower()
    assert actual.read_bytes() == b"keep"
