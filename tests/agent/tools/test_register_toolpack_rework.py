"""Fix 1 red/green tests: reopen/replace user/session toolpacks, isolation, atomicity, and deleted-draft hints."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
import yaml
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.agent.test_permission_gating import _build_graph
from tests.agent.tools.test_register_toolpack import PACK
from tests.api.conftest import _FakeService
from topdown_agent.agent import goal, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import file_ops, toolpack
from topdown_agent.runtime import state_db
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact, _utcnow
from topdown_agent.service.models import ToolResult
from topdown_agent.service import (
    pack_verification,
    registry,
    registry_cache,
    tool_settings,
    toolpacks,
    user_packs,
)
from topdown_agent.service.service import ToolService
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.workspace import Workspace
from tests.helpers.state import make_thread_store, seed_thread, state_env
from tests.helpers.user_pack import write_pack_from_legacy, write_user_pack


def _write_pack(
    root: Path,
    name: str,
    *,
    label: str = "Alpha Pack",
    version: str = "1.0",
    extra_files: dict[str, str] | None = None,
    manifest_overrides: dict | None = None,
) -> Path:
    manifest = {
        **PACK,
        "name": name,
        "version": version,
        "label": label,
        "default_binary": sys.executable,
        **(manifest_overrides or {}),
    }
    suite_files: dict[str, str] = {}
    tool_files: dict[str, str] = {}
    for rel, text in (extra_files or {}).items():
        if rel == "hooks.py":
            suite_files[rel] = text
        else:
            tool_files[rel] = text
    return write_pack_from_legacy(
        root,
        manifest,
        suite=name,
        version=version,
        files=suite_files or None,
        tool_files=tool_files or None,
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    if not root.exists():
        return {}
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _adapter_for(ws: Path, *, service: object | None = None, jm: object | None = None) -> AgentAdapter:
    svc = service if service is not None else _FakeService()
    return AgentAdapter(jm if jm is not None else Mock(), svc, ws)


async def _call_tool(adapter: AgentAdapter, args: dict, config: dict | None = None) -> dict:
    tool = toolpack.build_toolpack_tools(adapter)[0]
    return json.loads(await tool.ainvoke(args, config))


@pytest_asyncio.fixture
async def demo_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    studio = tmp_path / "studio"
    studio.mkdir()
    state_env(monkeypatch, studio)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    await state_db.aclose_stores()      # JobManager.create opens the process store of this state dir
    store = await make_thread_store(studio)
    workspaces: dict[str, Path] = {}
    for thread_id in ("demo-one", "demo-two", "ordinary"):
        ws = tmp_path / thread_id
        ws.mkdir()
        workspaces[thread_id] = ws
        await store.set_workspace(thread_id, str(ws))
        if thread_id != "ordinary":
            await store.mark_demo(thread_id, str(ws))
    monkeypatch.setattr(
        user_packs,
        "startup_probe",
        lambda *args: {
            "ran": True,
            "ok": True,
            "output": "ok",
            "command": ["synthetic", "--version"],
            "exit_code": 0,
        },
    )
    yield studio, workspaces
    await store.close()
    await state_db.aclose_stores()


# ── Reopen & Replace core workflow (trace #86/#108/#134/#155/#160) ───────────


@pytest.mark.asyncio
async def test_reopen_restores_registered_pack_for_rework_and_allows_re_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_workspace,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    draft = _write_pack(
        ws / ".msryzen" / "toolpacks",
        "alpha-pack",
        label="Alpha v1",
        extra_files={"tool.params.template": "threshold = 1\n"},
    )
    adapter = _adapter_for(ws)

    first = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"})
    assert first["ok"] is True and first["data"]["draft_removed"] is True
    assert not draft.exists()
    assert (tool_settings.user_packs_dir() / "alpha-pack").is_dir()

    # After draft removal, file tools give actionable reopen/replace hints instead of bare ENOENT.
    config = await file_workspace(adapter)
    file_tools = {tool.name: tool.with_config(config) for tool in file_ops.build_file_tools(adapter)}
    edit_err = await file_tools["edit_file"].ainvoke({
        "file_path": ".msryzen/toolpacks/alpha-pack/tool.params.template",
        "old_string": "threshold = 1",
        "new_string": "threshold = 2",
    })
    edit_err = json.loads(edit_err)
    assert edit_err["error_code"] == "FILE_NOT_FOUND", edit_err
    assert "reopen" in edit_err["next_step"] and "replace=True" in edit_err["next_step"], edit_err

    read_err = await file_tools["read_file"].ainvoke({
        "file_path": ".msryzen/toolpacks/alpha-pack/1.0/suite.yml",
    })
    read_err = json.loads(read_err)
    assert read_err["error_code"] == "FILE_NOT_FOUND", read_err
    assert "reopen" in read_err["next_step"] and "replace=True" in read_err["next_step"], read_err

    # Reopen restores the pack into workspace toolpacks/ and unregisters the installed copy cleanly.
    reopened = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack", "action": "reopen"})
    assert reopened["ok"] is True, reopened
    assert (draft / "suite.yml").is_file()
    assert (draft / "tools" / "alpha-pack" / "meta.yml").is_file()
    assert (draft / "tools" / "alpha-pack" / "tool.params.template").read_text(encoding="utf-8") == "threshold = 1\n"
    assert not (tool_settings.user_packs_dir() / "alpha-pack").exists()

    # Now edit the reopened draft; registry sees workspace version immediately.
    edited = await file_tools["edit_file"].ainvoke({
        "file_path": ".msryzen/toolpacks/alpha-pack/1.0/tools/alpha-pack/meta.yml",
        "old_string": "Alpha v1",
        "new_string": "Alpha v2",
    })
    assert edited.startswith("Edited"), edited
    view = registry.view(ws)
    assert view.invalid == {}
    assert view.tools["alpha-pack"].origin == "workspace"
    assert view.tools["alpha-pack"].label == "Alpha v2"

    # Re-register works again normally.
    second = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"})
    assert second["ok"] is True, second
    assert registry.view(ws).tools["alpha-pack"].label == "Alpha v2"
    assert registry.view(ws).tools["alpha-pack"].origin == "user"


@pytest.mark.asyncio
async def test_replace_true_overwrites_existing_user_pack_after_full_validation_and_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Alpha v1", version="1.0")
    adapter = _adapter_for(ws)

    first = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"})
    assert first["ok"] is True
    # Simulate an earlier verified smoke pass on v1 that MUST NOT carry over blindly to v2.
    installed_dir = tool_settings.user_packs_dir() / "alpha-pack" / "1.0"
    pack_verification.record(
        "alpha-pack",
        state="passed",
        digest=pack_verification.digest_tree(installed_dir),
        install_path=str(installed_dir),
    )

    # Create v2 draft in workspace; default register (replace=False) must still refuse with TOOLPACK_NAME_TAKEN.
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Alpha v2", version="2.0")
    conflict = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"})
    assert conflict["ok"] is False and conflict["error_code"] == "TOOLPACK_NAME_TAKEN"

    # Invalid v2 draft with replace=True must NOT bypass inspection or touch v1.
    _write_pack(
        ws / ".msryzen" / "toolpacks",
        "alpha-pack",
        label="Alpha broken",
        version="2.0",
        extra_files={"hooks.py": "raise SystemExit(1)\n"},
    )
    bad = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack", "replace": True})
    assert bad["ok"] is False and bad["error_code"] == "TOOLPACK_INVALID"
    assert registry.view(None).tools["alpha-pack"].label == "Alpha v1"

    # Fix v2 draft and test graph approval flow with replace=True.
    (ws / ".msryzen" / "toolpacks" / "alpha-pack" / "2.0" / "hooks.py").unlink()
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Alpha v2", version="2.0")

    monkeypatch.setattr(toolpack, "_locator", lambda _adapter: registry.default_locator)
    call_msg = AIMessage(content="", tool_calls=[{
        "name": "register_toolpack",
        "args": {"path": ".msryzen/toolpacks/alpha-pack", "replace": True},
        "id": "tc-rep-1",
        "type": "tool_call",
    }])
    compiled = _build_graph(tmp_path, [call_msg, AIMessage(content="Updated.")])
    cfg = {"configurable": {"thread_id": "t-replace"}}

    await compiled.ainvoke(
        {
            "messages": [HumanMessage(content="update alpha-pack")],
            "approval_mode": "auto",
            "pending_approval": None,
            "approved_call_ids": [],
        },
        cfg,
    )
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    pending = snap.values["pending_approval"]
    assert pending["action"] == "register_toolpack"
    assert pending["toolpack"]["replace"] is True
    # While awaiting approval, v1 remains untouched.
    assert registry.view(None).tools["alpha-pack"].version == "1.0"

    await compiled.ainvoke(
        Command(resume={"approved": True, "approval_id": pending["approval_id"]}),
        cfg,
    )
    done = await compiled.aget_state(cfg)
    assert done.next == ()
    msgs = [json.loads(m.content) for m in done.values["messages"] if isinstance(m, ToolMessage)]
    assert msgs and msgs[-1]["ok"] is True
    assert registry.view(None).tools["alpha-pack"].version == "2.0"
    assert registry.view(None).tools["alpha-pack"].label == "Alpha v2"
    # Replaced pack without example smoke did not inherit v1's passed verification record.
    assert pack_verification.state_of("alpha-pack", tool_settings.user_packs_dir() / "alpha-pack" / "2.0") != "passed"


@pytest.mark.asyncio
async def test_replace_true_runs_smoke_and_keeps_old_pack_on_smoke_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Good v1", version="1.0")
    adapter = _adapter_for(ws)
    assert (await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"}))["ok"] is True

    # v2 draft has a failing example -> ToolService smoke refuses it and preserves v1 untouched.
    _write_pack(
        ws / ".msryzen" / "toolpacks",
        "alpha-pack",
        label="Bad v2",
        version="2.0",
        extra_files={
            "example/example.yaml": yaml.safe_dump({"inputs": ["input.fasta"], "params": {"threads": "many"}}),
            "example/input.fasta": ">p1\nMKT\n",
        },
    )
    res = await _call_tool(
        _adapter_for(ws, service=ToolService()),
        {"path": ".msryzen/toolpacks/alpha-pack", "replace": True},
    )
    assert res["ok"] is False and res["error_code"] == "EXAMPLE_RUN_FAILED", res
    assert registry.view(None).tools["alpha-pack"].version == "1.0"
    assert registry.view(None).tools["alpha-pack"].label == "Good v1"
    assert (ws / ".msryzen" / "toolpacks" / "alpha-pack" / "2.0" / "suite.yml").is_file()


# ── Hard Condition (a): Ownership, Built-in Protection, Demo Session Isolation ─


@pytest.mark.asyncio
async def test_builtin_and_bundled_tools_cannot_be_reopened_or_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    ws.mkdir()
    builtin_name = next(n for n, s in TOOL_SPECS.items() if s.origin != "workspace")
    adapter = _adapter_for(ws)

    r1 = await _call_tool(adapter, {"path": f".msryzen/toolpacks/{builtin_name}", "action": "reopen"})
    assert r1["ok"] is False, r1
    assert not (ws / ".msryzen" / "toolpacks" / builtin_name).exists()

    _write_pack(ws / ".msryzen" / "toolpacks", builtin_name, label="Hijack")
    r2 = await _call_tool(adapter, {"path": f".msryzen/toolpacks/{builtin_name}", "replace": True})
    assert r2["ok"] is False and r2["error_code"] == "TOOLPACK_NAME_TAKEN", r2


@pytest.mark.asyncio
async def test_demo_isolation_reopen_and_replace_never_touch_other_sessions_or_global(
    demo_env, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio, workspaces = demo_env
    global_root = tool_settings.registry_root()
    global_root.mkdir(parents=True, exist_ok=True)

    # Install same-named pack in global and in demo-two, NOT yet in demo-one.
    g_src = _write_pack(workspaces["ordinary"] / ".msryzen" / "toolpacks", "shared-pack", label="Global Pack")
    user_packs.install(str(g_src), "shared-pack")
    _write_pack(workspaces["demo-two"] / ".msryzen" / "toolpacks", "shared-pack", label="Demo Two Pack")
    a_two = _adapter_for(workspaces["demo-two"])
    assert (await _call_tool(
        a_two, {"path": ".msryzen/toolpacks/shared-pack"}, {"configurable": {"thread_id": "demo-two"}},
    ))["ok"] is True

    g_before = _snapshot(global_root)
    two_before = _snapshot(workspaces["demo-two"])

    # demo-one cannot reopen global's or demo-two's pack.
    a_one = _adapter_for(workspaces["demo-one"])
    deny = await _call_tool(
        a_one,
        {"path": ".msryzen/toolpacks/shared-pack", "action": "reopen"},
        {"configurable": {"thread_id": "demo-one"}},
    )
    assert deny["ok"] is False, deny
    assert _snapshot(global_root) == g_before
    assert _snapshot(workspaces["demo-two"]) == two_before

    # Register demo-one's own local copy, then reopen and replace it: global and demo-two stay byte-identical.
    _write_pack(workspaces["demo-one"] / ".msryzen" / "toolpacks", "shared-pack", label="Demo One v1")
    reg1 = await _call_tool(
        a_one, {"path": ".msryzen/toolpacks/shared-pack"}, {"configurable": {"thread_id": "demo-one"}},
    )
    assert reg1["ok"] is True
    reopen1 = await _call_tool(
        a_one,
        {"path": ".msryzen/toolpacks/shared-pack", "action": "reopen"},
        {"configurable": {"thread_id": "demo-one"}},
    )
    assert reopen1["ok"] is True, reopen1
    assert _snapshot(global_root) == g_before
    assert _snapshot(workspaces["demo-two"]) == two_before
    assert registry.view(workspaces["demo-two"]).tools["shared-pack"].label == "Demo Two Pack"
    assert registry.view(None).tools["shared-pack"].label == "Global Pack"

    # Re-register and then replace=True on demo-one.
    assert (await _call_tool(
        a_one, {"path": ".msryzen/toolpacks/shared-pack"}, {"configurable": {"thread_id": "demo-one"}},
    ))["ok"] is True
    _write_pack(workspaces["demo-one"] / ".msryzen" / "toolpacks", "shared-pack", label="Demo One v2")
    rep1 = await _call_tool(
        a_one,
        {"path": ".msryzen/toolpacks/shared-pack", "replace": True},
        {"configurable": {"thread_id": "demo-one"}},
    )
    assert rep1["ok"] is True, rep1
    assert registry.view(workspaces["demo-one"]).tools["shared-pack"].label == "Demo One v2"
    assert _snapshot(global_root) == g_before
    assert _snapshot(workspaces["demo-two"]) == two_before

    # When STUDIO_DEMO_PRESETS is set without a demo session root, reopen/replace refuses global access.
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", "1")
    ro = await _call_tool(a_one, {"path": ".msryzen/toolpacks/shared-pack", "action": "reopen"}, None)
    assert ro["ok"] is False and ro["error_code"] == "DEMO_SETTINGS_READ_ONLY", ro


@pytest.mark.parametrize(
    "bad_path",
    ["../outside/toolpacks/alpha", "/etc/passwd", ".", "", "otherdir/alpha"],
)
@pytest.mark.asyncio
async def test_reopen_rejects_out_of_scope_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_path: str,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    ws.mkdir()
    src = _write_pack(tmp_path / "ext", "alpha")
    user_packs.install(str(src), "alpha")
    adapter = _adapter_for(ws)

    res = await _call_tool(adapter, {"path": bad_path, "action": "reopen"})
    assert res["ok"] is False and res["error_code"] == "PATH_OUT_OF_SCOPE", res
    assert (tool_settings.user_packs_dir() / "alpha").is_dir()


# ── Hard Condition (c): Atomicity & Active Run Protection ────────────────────


@pytest.mark.asyncio
async def test_replace_and_reopen_roll_back_atomically_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Stable v1", version="1.0")
    adapter = _adapter_for(ws)
    assert (await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"}))["ok"] is True
    installed_snap = _snapshot(tool_settings.user_packs_dir() / "alpha-pack")

    # 1. Inject failure mid-install (os.rename staging -> target): v1 must remain intact.
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Broken v2", version="2.0")
    real_rename = os.rename
    hits = {"rename": 0, "remove": 0}

    def fail_second_rename(src, dst):
        if Path(src).name.startswith("2.0.tmp-") and Path(dst).name == "2.0":
            hits["rename"] += 1
            raise OSError("simulated rename failure")
        return real_rename(src, dst)

    monkeypatch.setattr(user_packs.os, "rename", fail_second_rename)
    failed = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack", "replace": True})
    assert hits["rename"] == 1
    assert failed["ok"] is False and failed["error_code"] != "TOOLPACK_NAME_TAKEN", failed
    assert _snapshot(tool_settings.user_packs_dir() / "alpha-pack") == installed_snap
    assert registry.view(None).tools["alpha-pack"].label == "Stable v1"

    # 2. Remove draft, inject failure in user_packs.remove during reopen: installed remains & no shadow draft left.
    import shutil
    shutil.rmtree(ws / ".msryzen" / "toolpacks" / "alpha-pack")
    monkeypatch.undo()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))

    def fail_remove(name: str, *, root=None, target_dir=None):
        del name, root, target_dir
        hits["remove"] += 1
        raise PermissionError(13, "cannot uninstall")

    monkeypatch.setattr(user_packs, "remove", fail_remove)
    reopen_fail = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack", "action": "reopen"})
    assert hits["remove"] == 1
    assert reopen_fail["ok"] is False and reopen_fail["error_code"] != "PATH_OUT_OF_SCOPE", reopen_fail
    assert _snapshot(tool_settings.user_packs_dir() / "alpha-pack") == installed_snap
    assert not (ws / ".msryzen" / "toolpacks" / "alpha-pack").exists()
    assert registry.view(ws).invalid == {}


@pytest.mark.asyncio
async def test_active_run_blocks_reopen_and_replace_within_same_scope(
    demo_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio, workspaces = demo_env
    ws1 = workspaces["demo-one"]
    ws2 = workspaces["demo-two"]

    _write_pack(ws1 / ".msryzen" / "toolpacks", "alpha-pack", label="One v1")
    a1 = _adapter_for(ws1)
    assert (await _call_tool(a1, {"path": ".msryzen/toolpacks/alpha-pack"}, _cfg("demo-one")))["ok"]
    _write_pack(ws2 / ".msryzen" / "toolpacks", "alpha-pack", label="Two v1")
    a2 = _adapter_for(ws2)
    assert (await _call_tool(a2, {"path": ".msryzen/toolpacks/alpha-pack"}, _cfg("demo-two")))["ok"]

    # Real JobManager + real SQLite JobStore (no stub `.store` attribute).
    jm = JobManager.create(_FakeService(), studio)
    assert not hasattr(jm, "store")
    await jm.job_store.initialize()
    try:
        await jm.job_store.ensure_lineage_root("r-active", "/tmp/input.raw", thread_id="demo-one")
        await jm.job_store.insert_node(NodeFact(
            node_id="n-active",
            job_group_id="g-active",
            root_id="r-active",
            parent_node_id=None,
            tool="alpha-pack",
            status="PENDING",
        ))
        await jm.job_store.update_node_running("n-active", "run-active-1")

        a1_busy = _adapter_for(ws1, jm=jm)
        blocked_reopen = await _call_tool(
            a1_busy,
            {"path": ".msryzen/toolpacks/alpha-pack", "action": "reopen"},
            {"configurable": {"thread_id": "demo-one"}},
        )
        assert blocked_reopen["ok"] is False and blocked_reopen["error_code"] == "TOOLPACK_IN_USE", blocked_reopen
        assert (ws1 / ".msryzen/state/registry" / "toolpacks" / "alpha-pack").is_dir()
        assert registry.view(ws1).tools["alpha-pack"].label == "One v1"

        _write_pack(ws1 / ".msryzen" / "toolpacks", "alpha-pack", label="One v2", version="2.0")
        blocked_replace = await _call_tool(
            a1_busy,
            {"path": ".msryzen/toolpacks/alpha-pack", "replace": True},
            {"configurable": {"thread_id": "demo-one"}},
        )
        assert blocked_replace["ok"] is False and blocked_replace["error_code"] == "TOOLPACK_IN_USE", blocked_replace
        assert registry.view(ws1).tools["alpha-pack"].label == "One v1"

        from topdown_agent.agent import approval
        card, gate_err = await approval.build_register_toolpack_approval(
            a1_busy, {"path": ".msryzen/toolpacks/alpha-pack", "replace": True}, "demo-one", "tc-busy-rep",
        )
        assert card is None and gate_err is not None and gate_err["error_code"] == "TOOLPACK_IN_USE"

        # Different demo session sharing the same real JobManager/JobStore has no active run on its thread.
        a2_clear = _adapter_for(ws2, jm=jm)
        reopen_two = await _call_tool(
            a2_clear,
            {"path": ".msryzen/toolpacks/alpha-pack", "action": "reopen"},
            {"configurable": {"thread_id": "demo-two"}},
        )
        assert reopen_two["ok"] is True, reopen_two

        # Once the active node finishes cleanly, replace=True and reopen are allowed in demo-one.
        await jm.job_store.finalize_node("n-active", ToolResult(
            tool="alpha-pack",
            run_id="run-active-1",
            status="completed",
            output_dir=str(tmp_path / "out_done"),
            output_files=(),
            params_used={},
            exit_code=0,
            started_at=_utcnow(),
            finished_at=_utcnow(),
            duration_seconds=0.1,
        ))
        replaced_one = await _call_tool(
            a1_busy,
            {"path": ".msryzen/toolpacks/alpha-pack", "replace": True},
            {"configurable": {"thread_id": "demo-one"}},
        )
        assert replaced_one["ok"] is True, replaced_one
        assert registry.view(ws1).tools["alpha-pack"].label == "One v2"
        reopen_one = await _call_tool(
            a1_busy,
            {"path": ".msryzen/toolpacks/alpha-pack", "action": "reopen"},
            {"configurable": {"thread_id": "demo-one"}},
        )
        assert reopen_one["ok"] is True, reopen_one
    finally:
        await jm.job_store.close()


@pytest.mark.asyncio
async def test_active_run_blocks_global_user_pack_with_real_job_manager_then_releases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    studio = tmp_path / "global_studio"
    ws = tmp_path / "global_ws"
    studio.mkdir()
    ws.mkdir()
    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.delenv("STUDIO_DEMO_PRESETS", raising=False)
    monkeypatch.setattr(
        user_packs,
        "startup_probe",
        lambda *args: {
            "ran": True,
            "ok": True,
            "output": "ok",
            "command": ["synthetic", "--version"],
            "exit_code": 0,
        },
    )

    _write_pack(ws / ".msryzen" / "toolpacks", "beta-pack", label="Beta v1", version="1.0")
    adapter = _adapter_for(ws)
    first = await _call_tool(adapter, {"path": ".msryzen/toolpacks/beta-pack"}, _cfg("ordinary-1"))
    assert first["ok"] is True, first

    await state_db.aclose_stores()      # JobManager.create opens the process store of this state dir
    jm = JobManager.create(_FakeService(), ws)
    await jm.job_store.initialize()
    try:
        await seed_thread(jm.job_store, "ordinary-1")
        await jm.job_store.ensure_lineage_root("r-global", "/tmp/in.raw", thread_id="ordinary-1")
        await jm.job_store.insert_node(NodeFact(
            node_id="n-global",
            job_group_id="g-global",
            root_id="r-global",
            parent_node_id=None,
            tool="beta-pack",
            status="PENDING",
        ))
        await jm.job_store.update_node_running("n-global", "run-global-1")

        busy = _adapter_for(ws, jm=jm)
        blocked_reopen = await _call_tool(
            busy,
            {"path": ".msryzen/toolpacks/beta-pack", "action": "reopen"},
            {"configurable": {"thread_id": "ordinary-1"}},
        )
        assert blocked_reopen["ok"] is False and blocked_reopen["error_code"] == "TOOLPACK_IN_USE", blocked_reopen
        assert registry.view(None).tools["beta-pack"].label == "Beta v1"

        _write_pack(ws / ".msryzen" / "toolpacks", "beta-pack", label="Beta v2", version="2.0")
        blocked_replace = await _call_tool(
            busy,
            {"path": ".msryzen/toolpacks/beta-pack", "replace": True},
            {"configurable": {"thread_id": "ordinary-1"}},
        )
        assert blocked_replace["ok"] is False and blocked_replace["error_code"] == "TOOLPACK_IN_USE", blocked_replace
        assert registry.view(None).tools["beta-pack"].label == "Beta v1"

        await jm.job_store.finalize_node("n-global", ToolResult(
            tool="beta-pack",
            run_id="run-global-1",
            status="completed",
            output_dir=str(tmp_path / "global_out"),
            output_files=(),
            params_used={},
            exit_code=0,
            started_at=_utcnow(),
            finished_at=_utcnow(),
            duration_seconds=0.1,
        ))
        allowed_replace = await _call_tool(
            busy,
            {"path": ".msryzen/toolpacks/beta-pack", "replace": True},
            {"configurable": {"thread_id": "ordinary-1"}},
        )
        assert allowed_replace["ok"] is True, allowed_replace
        assert registry.view(None).tools["beta-pack"].label == "Beta v2"
        allowed_reopen = await _call_tool(
            busy,
            {"path": ".msryzen/toolpacks/beta-pack", "action": "reopen"},
            {"configurable": {"thread_id": "ordinary-1"}},
        )
        assert allowed_reopen["ok"] is True, allowed_reopen
    finally:
        await state_db.aclose_stores()


def test_extract_toolpacks_pack_name_handles_posix_and_windows_paths() -> None:
    name = file_ops._deleted_toolpack_name
    assert name(Path("/ws/demo"), ".msryzen/toolpacks/alpha-pack/manifest.yaml") == "alpha-pack"
    assert name(Path(r"C:\ws\demo"), r".msryzen\toolpacks\alpha-pack\manifest.yaml") == "alpha-pack"
    assert file_ops._deleted_toolpack_name(Path(r"C:\ws\demo"), r"C:\WS\demo\.MSRYZEN\Toolpacks\alpha-pack\tool.cfg") == "alpha-pack"
    assert name(Path("/ws/demo"), "../outside/.msryzen/toolpacks/alpha-pack/manifest.yaml") is None


@pytest.mark.asyncio
async def test_default_register_call_preserves_exact_baseline_card_and_envelope_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "alpha-pack", label="Alpha Base", version="1.0")
    adapter = _adapter_for(ws)

    from topdown_agent.agent.approval import build_register_toolpack_approval
    monkeypatch.setattr(toolpack, "_locator", lambda _adapter: registry.default_locator)
    card, err = await build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/alpha-pack"}, "t-base", "tc-base",
    )
    assert err is None and card is not None
    assert "replace" not in card["toolpack"]
    assert card["toolpack"]["operation"] == "register"

    res = await _call_tool(adapter, {"path": ".msryzen/toolpacks/alpha-pack"})
    assert res["ok"] is True and res["kind"] == "toolpack_registered"
    assert set(res["data"].keys()) == {"tool", "enabled", "smoke", "draft_path", "draft_removed"}


@pytest.mark.asyncio
async def test_register_toolpack_approval_validates_schema_before_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import approval

    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "existing-pack", label="Existing v1", version="1.0")
    adapter = _adapter_for(ws)
    assert (await _call_tool(adapter, {"path": ".msryzen/toolpacks/existing-pack"}))["ok"] is True

    _write_pack(ws / ".msryzen" / "toolpacks", "existing-pack", label="Existing v2", version="2.0")
    _write_pack(ws / ".msryzen" / "toolpacks", "fresh-pack", label="Fresh v1", version="1.0")

    monkeypatch.setattr(toolpack, "_locator", lambda _adapter: registry.default_locator)

    # Case A1: string "false" for replace MUST match RegisterToolpackSchema (replace=False),
    # refusing existing-pack before showing an approval card instead of bool("false") == True.
    card_false, err_false = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/existing-pack", "replace": "false"}, "t-p2-a1", "tc-p2-1",
    )
    assert card_false is None, card_false
    assert err_false is not None and err_false["error_code"] == "TOOLPACK_NAME_TAKEN", err_false

    # On a fresh pack, string "false" matches execution semantics (replace flag omitted from card).
    card_fresh_false, err_fresh_false = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/fresh-pack", "replace": "false"}, "t-p2-a1b", "tc-p2-1b",
    )
    assert err_fresh_false is None and card_fresh_false is not None
    assert "replace" not in card_fresh_false["toolpack"]

    # Case A2: invalid action enum or unparseable replace MUST be refused at pre-flight as INVALID_ARGUMENT.
    card_bogus, err_bogus = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/fresh-pack", "action": "bogus"}, "t-p2-a2", "tc-p2-2",
    )
    assert card_bogus is None
    assert err_bogus is not None and err_bogus["error_code"] == "INVALID_ARGUMENT", err_bogus
    assert err_bogus["field"] == "action"

    card_bad_bool, err_bad_bool = await approval.build_register_toolpack_approval(
        adapter, {"path": ".msryzen/toolpacks/fresh-pack", "replace": "not-a-bool"}, "t-p2-a3", "tc-p2-3",
    )
    assert card_bad_bool is None
    assert err_bad_bool is not None and err_bad_bool["error_code"] == "INVALID_ARGUMENT", err_bad_bool
    assert err_bad_bool["field"] == "replace"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tampered",
    [
        {"path": ".msryzen/toolpacks/existing-pack", "replace": True},
        {"path": ".msryzen/toolpacks/existing-pack"},
        {"replace": True},
        {"action": "reopen"},
    ],
)
async def test_register_toolpack_approval_rejects_confirmed_params_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tampered: dict,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    _write_pack(ws / ".msryzen" / "toolpacks", "existing-pack", label="Existing v1", version="1.0")
    reg_adapter = _adapter_for(ws)
    assert (await _call_tool(reg_adapter, {"path": ".msryzen/toolpacks/existing-pack"}))["ok"] is True

    _write_pack(ws / ".msryzen" / "toolpacks", "existing-pack", label="Existing v2", version="2.0")
    _write_pack(ws / ".msryzen" / "toolpacks", "fresh-pack", label="Fresh v1", version="1.0")
    monkeypatch.setattr(toolpack, "_locator", lambda _adapter: registry.default_locator)

    call_msg = AIMessage(content="", tool_calls=[{
        "name": "register_toolpack",
        "args": {"path": ".msryzen/toolpacks/fresh-pack"},
        "id": "tc-tamper-1",
        "type": "tool_call",
    }])
    compiled = _build_graph(tmp_path, [call_msg, AIMessage(content="Stopped.")])
    cfg = {"configurable": {"thread_id": "t-p2-tamper"}}

    await compiled.ainvoke({
        "messages": [HumanMessage(content="Register fresh-pack.")],
        "approval_mode": "auto",
        "pending_approval": None,
        "approved_call_ids": [],
    }, cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    pending = snap.values["pending_approval"]
    assert pending["toolpack"]["name"] == "fresh-pack"
    assert "replace" not in pending["toolpack"]

    await compiled.ainvoke(Command(resume={
        "approved": True,
        "approval_id": pending["approval_id"],
        "confirmed_params": tampered,
    }), cfg)
    after = await compiled.aget_state(cfg)
    assert after.next == ()
    msgs = [json.loads(m.content) for m in after.values["messages"] if isinstance(m, ToolMessage)]
    assert msgs and msgs[-1]["error_code"] == "APPROVAL_EXPIRED", msgs
    assert registry.view(None).tools["existing-pack"].label == "Existing v1"
    assert "fresh-pack" not in registry.view(None).tools


@pytest.mark.asyncio
async def test_reopen_suite_with_distinct_id_and_sibling_copies_to_suite_version_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    ws.mkdir()
    packs_dir = tool_settings.user_packs_dir()
    write_user_pack(
        packs_dir,
        "alpha-suite",
        "1.0",
        tools={
            "tool-a": {"label": "Tool A"},
            "tool-b": {"label": "Tool B"},
        },
        binary=sys.executable if sys.platform == "win32" else "/bin/true",
    )
    adapter = _adapter_for(ws)

    reopened = await _call_tool(adapter, {"path": ".msryzen/toolpacks/tool-a", "action": "reopen"})
    assert reopened["ok"] is True, reopened
    assert reopened["data"]["draft_path"] == ".msryzen/toolpacks/alpha-suite/1.0"

    draft_suite = ws / ".msryzen" / "toolpacks" / "alpha-suite" / "1.0"
    assert (draft_suite / "suite.yml").is_file()
    assert (draft_suite / "tools" / "tool-a" / "meta.yml").is_file()
    assert (draft_suite / "tools" / "tool-b" / "meta.yml").is_file()
    assert not (ws / ".msryzen" / "toolpacks" / "tool-a").exists()
    assert not (packs_dir / "alpha-suite").exists()

    view = registry.view(ws)
    assert view.invalid == {}
    assert view.tools["tool-a"].origin == "workspace"
    assert view.tools["tool-b"].origin == "workspace"
    assert view.tools["tool-a"].pack.suite_dir.resolve() == draft_suite.resolve()
    assert view.tools["tool-b"].pack.suite_dir.resolve() == draft_suite.resolve()


@pytest.mark.asyncio
async def test_reopen_refuses_when_different_version_draft_already_exists_in_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reopen must refuse TOOLPACK_DRAFT_EXISTS if another version draft already sits under the suite folder."""
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    ws = tmp_path / "ws"
    ws.mkdir()
    packs_dir = tool_settings.user_packs_dir()
    installed = write_user_pack(
        packs_dir,
        "alpha-suite",
        "1.0",
        tools={"tool-a": {"label": "Tool A v1"}},
        binary=sys.executable if sys.platform == "win32" else "/bin/true",
    )
    draft_v2 = write_user_pack(
        ws / ".msryzen" / "toolpacks",
        "alpha-suite",
        "2.0",
        tools={"tool-a": {"label": "Tool A v2"}},
        binary=sys.executable if sys.platform == "win32" else "/bin/true",
    )
    adapter = _adapter_for(ws)

    res = await _call_tool(adapter, {"path": ".msryzen/toolpacks/tool-a", "action": "reopen"})
    assert res["ok"] is False and res["error_code"] == "TOOLPACK_DRAFT_EXISTS", res
    assert ".msryzen/toolpacks/alpha-suite/2.0" in res["message"], res
    assert "draft_tools=['tool-a']" in res["next_step"] and "replace=True" in res["next_step"], res
    assert installed.is_dir() and draft_v2.is_dir()
    assert not (ws / ".msryzen" / "toolpacks" / "alpha-suite" / "1.0").exists()

