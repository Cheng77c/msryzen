"""register_toolpack: the agent proposes registering a workspace draft, the user approves on a card.

The service sequence (inspect → example run → install) is the settings page's,
pinned by tests/api/test_tool_management.py. What is new here: only a folder
inside the thread's workspace qualifies, a refused folder is answered without a
card, every call asks (auto mode and an earlier approval included), and the
draft is deleted once the tool is installed — or the failure to delete it said.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.api.conftest import _FakeService
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.agent import permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack
from topdown_agent.service import pack_verification, registry, tool_settings, user_packs
from topdown_agent.service.service import ToolService

HAN = re.compile(r"[㐀-鿿豈-﫿]")

PACK = {
    "schema_version": 1,
    "name": "demo-pack",
    "version": "0.3",
    "label": "Demo Pack",
    "summary": "a declarative demo pack",
    "family": ["utility"],
    "default_binary": "/bin/true",
    "supported_input_extensions": [".fasta"],
    "expected_output_patterns": ["*_out.fasta"],
    "params": [{"name": "threads", "type": "int", "default": 1, "primary": True,
                "description": "threads"}],
    "command": {
        "param_style": "openms",
        "inputs": [{"role": "database", "flag": "-in", "extensions": [".fasta"]}],
        "output": {"flag": "-out", "name": "{stem}_out.fasta"},
    },
}


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    return studio


def _draft(ws: Path, name: str = "demo-pack", *, files: dict[str, str] | None = None,
           example: dict | None = None) -> Path:
    ex_files = {"input.fasta": ">p\nPEPTIDE\n"} if example is not None else None
    return write_pack_from_legacy(
        ws / ".msryzen" / "toolpacks",
        {**PACK, "name": name},
        suite=name,
        files=files,
        example=example,
        example_files=ex_files,
    )


def _installed() -> list[str]:
    packs = tool_settings.user_packs_dir()
    return sorted(os.listdir(packs)) if packs.is_dir() else []


async def _call(ws: Path, path: str, service: object | None = None) -> dict:
    adapter = AgentAdapter(Mock(), service if service is not None else _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]
    return json.loads(await tool.ainvoke({"path": path}))


# ── the tool ─────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_draft_registers_as_a_user_tool_and_the_draft_is_deleted(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws)
    rev = registry.revision(registry.view(str(ws)))

    env = await _call(ws, ".msryzen/toolpacks/demo-pack")

    assert env["ok"] is True and env["kind"] == "toolpack_registered", env
    data = env["data"]
    assert data["tool"]["name"] == "demo-pack" and data["tool"]["origin"] == "user"
    assert data["enabled"] is True and data["tool"]["enabled"] is True
    assert data["smoke"]["ran"] is False and data["smoke"]["reasons"]
    assert data["draft_path"] == ".msryzen/toolpacks/demo-pack" and data["draft_removed"] is True
    assert not draft.exists()
    assert _installed() == ["demo-pack"]
    view = registry.view(str(ws))
    assert view.tools["demo-pack"].origin == "user" and view.invalid == {}
    assert registry.revision(view) != rev
    assert not HAN.search(env["message"]) and not HAN.search(json.dumps(data["smoke"]))


@pytest.mark.asyncio
async def test_an_absolute_path_inside_the_workspace_is_accepted_and_the_example_runs(
        tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws, example={"inputs": ["input.fasta"], "params": {}})
    service = _FakeService()

    env = await _call(ws, str(draft), service)

    assert env["ok"] is True, env
    smoke = env["data"]["smoke"]
    new_files = smoke["facts"].pop("example_new_files")
    modified_files = smoke["facts"].pop("example_modified_files")
    assert new_files == [] and modified_files == []
    assert smoke == {"ran": True, "ok": True, "reasons": [],
                     "facts": {"products": []}}
    assert service.calls[-1]["tool"] == "demo-pack"
    assert "example run passed" in env["message"]


@pytest.mark.asyncio
async def test_a_pack_that_fails_inspection_is_refused_and_nothing_is_installed(
        tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws, files={"hooks.py": "raise SystemExit"})

    env = await _call(ws, ".msryzen/toolpacks/demo-pack")

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_INVALID", env
    assert len(env["data"]["errors"]) == 1 and "hooks.py" in env["data"]["errors"][0]
    assert not HAN.search(json.dumps(env))
    assert _installed() == [] and draft.exists()


@pytest.mark.asyncio
async def test_a_name_already_registered_is_refused_as_taken(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    earlier = _draft(tmp_path / "elsewhere")
    user_packs.install(str(earlier), "demo-pack")
    draft = _draft(ws)

    env = await _call(ws, ".msryzen/toolpacks/demo-pack")

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_NAME_TAKEN", env
    assert "demo-pack" in env["message"] and not HAN.search(json.dumps(env))
    assert _installed() == ["demo-pack"] and draft.exists()


@pytest.mark.parametrize("case", ["parent", "absolute-outside", "root", "link-inside",
                                  "link-outside", "missing"])
@pytest.mark.asyncio
async def test_a_path_outside_the_workspace_or_through_a_link_is_refused(
        tmp_path: Path, case: str) -> None:
    ws = tmp_path / "ws"
    outside = _draft(tmp_path / "outside")
    if case == "parent":
        ws.mkdir()
        path = "../outside/toolpacks/demo-pack"
    elif case == "absolute-outside":
        ws.mkdir()
        path = str(outside)
    elif case == "root":
        ws.mkdir()
        write_pack_from_legacy(ws, PACK)
        path = "."
    elif case == "link-inside":
        real = _draft(ws / "real")
        (ws / ".msryzen" / "toolpacks").mkdir(parents=True)
        os.symlink(real, ws / ".msryzen" / "toolpacks" / "demo-pack")
        path = ".msryzen/toolpacks/demo-pack"
    elif case == "link-outside":
        (ws / ".msryzen" / "toolpacks").mkdir(parents=True)
        os.symlink(outside, ws / ".msryzen" / "toolpacks" / "demo-pack")
        path = ".msryzen/toolpacks/demo-pack"
    else:
        ws.mkdir()
        path = ".msryzen/toolpacks/demo-pack"

    env = await _call(ws, path)

    assert env["ok"] is False and env["error_code"] == "PATH_OUT_OF_SCOPE", env
    assert _installed() == [] and outside.exists()


@pytest.mark.asyncio
async def test_a_failing_example_installs_nothing_and_keeps_the_draft(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws, example={"inputs": ["input.fasta"], "params": {"threads": "many"}})

    env = await _call(ws, ".msryzen/toolpacks/demo-pack", ToolService())

    assert env["ok"] is False and env["error_code"] == "EXAMPLE_RUN_FAILED", env
    assert env["data"]["smoke"]["ran"] is True and env["data"]["smoke"]["ok"] is False
    assert env["data"]["smoke"]["reasons"]
    assert not HAN.search(env["message"])
    assert _installed() == [] and draft.exists()


@pytest.mark.asyncio
async def test_a_draft_that_cannot_be_deleted_is_reported_as_left_behind(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws)

    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(toolpack, "_delete_tree", refuse)
    env = await _call(ws, ".msryzen/toolpacks/demo-pack")

    assert env["ok"] is True and _installed() == ["demo-pack"], env
    assert env["data"]["draft_removed"] is False
    assert "Permission denied" in env["data"]["draft_error"]
    assert "could NOT be deleted" in env["message"] and "was deleted" not in env["message"]
    assert draft.exists()


# ── the permission ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["auto", "interactive"])
def test_every_call_asks_in_every_mode_and_no_approval_stands(mode: str) -> None:
    args = {"path": ".msryzen/toolpacks/demo-pack"}
    first = permissions.decide("register_toolpack", args, {"approval_mode": mode},
                               workspace_root="/ws")
    assert first.behavior == "ask" and first.category is None
    after = permissions.decide(
        "register_toolpack", args,
        {"approval_mode": mode, "approved_categories": ["tool:register_toolpack",
                                                        "risk:register_toolpack"]},
        workspace_root="/ws")
    assert after.behavior == "ask"


# ── the gate and its card ────────────────────────────────────────────────────


def _graph(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, responses: list):
    from tests.agent.test_permission_gating import _build_graph
    # The gating harness's service is a bare Mock, whose auto-attribute `locate`
    # would answer every lookup with another Mock.
    monkeypatch.setattr(toolpack, "_locator", lambda adapter: registry.default_locator)
    return _build_graph(tmp_path, responses)


def _call_msg(call_id: str = "tc-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "register_toolpack", "args": {"path": ".msryzen/toolpacks/demo-pack"},
        "id": call_id, "type": "tool_call"}])


def _auto(text: str) -> dict:
    return {"messages": [HumanMessage(content=text)], "approval_mode": "auto",
            "pending_approval": None, "approved_call_ids": []}


def _tool_results(snap) -> list[dict]:
    return [json.loads(m.content) for m in snap.values["messages"] if isinstance(m, ToolMessage)]


@pytest.mark.asyncio
async def test_auto_mode_pauses_on_a_card_that_says_what_is_registered_then_registers(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws)
    compiled = _graph(tmp_path, monkeypatch, [_call_msg(), AIMessage(content="Registered.")])
    cfg = {"configurable": {"thread_id": "t-reg"}}

    await compiled.ainvoke(_auto("register it"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ("await_approval",)
    pending = snap.values["pending_approval"]
    assert pending["action"] == "register_toolpack" and pending["rationale"] == ""
    assert pending["toolpack"] == {
        "name": "demo-pack", "label": "Demo Pack", "version": "0.3", "family": ["utility"],
        "params_count": 1, "inputs": [{"role": "database", "extensions": [".fasta"]}],
        "outputs": ["*_out.fasta"], "has_example": False, "available": True,
        # D116 起审批卡多带两项：光一个布尔说不出「查过并确认不可用」与
        # 「看不到真正要跑的程序」的区别（approval.py 的注释写了理由）。
        "availability_verified": True, "availability_reasons": [],
        "path": ".msryzen/toolpacks/demo-pack", "scope": "global",
        # D8-5: the card names the full source folder and its sha256, and that nothing is downloaded.
        "source": "workspace_draft", "source_path": str(draft.parent), "needs_network": False,
        "sha256": pack_verification.digest_tree(draft), "operation": "register",
    }
    # What the user approved is what runs: the tools node re-checks this before registering.
    assert pending["run_fp"] == {"toolpack_sha256": pending["toolpack"]["sha256"],
                                 "toolpack_target": ".msryzen/toolpacks/demo-pack"}
    assert not HAN.search(json.dumps(pending["toolpack"]))
    assert _installed() == [] and draft.exists()

    await compiled.ainvoke(Command(resume={"approved": True,
                                           "approval_id": pending["approval_id"]}), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == ()
    [result] = _tool_results(snap)
    assert result["ok"] is True and result["data"]["draft_removed"] is True
    assert _installed() == ["demo-pack"] and not draft.exists()
    assert not any("register_toolpack" in c for c in snap.values.get("approved_categories") or [])


@pytest.mark.asyncio
async def test_a_draft_changed_after_approval_is_not_registered(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws)
    compiled = _graph(tmp_path, monkeypatch, [_call_msg(), AIMessage(content="Stopped.")])
    cfg = {"configurable": {"thread_id": "t-reg-swap"}}
    await compiled.ainvoke(_auto("register it"), cfg)
    pending = (await compiled.aget_state(cfg)).values["pending_approval"]
    meta = next(draft.rglob("meta.yml"))
    meta.write_text(meta.read_text(encoding="utf-8") + "\n# changed after approval\n", encoding="utf-8")

    await compiled.ainvoke(Command(resume={"approved": True, "approval_id": pending["approval_id"]}), cfg)
    [result] = _tool_results(await compiled.aget_state(cfg))
    assert result["error_code"] == "APPROVAL_STALE", result
    assert _installed() == [] and draft.exists()


@pytest.mark.asyncio
async def test_a_refused_pack_is_answered_without_a_card(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    _draft(ws, files={"hooks.py": "raise SystemExit"})
    compiled = _graph(tmp_path, monkeypatch, [_call_msg(), AIMessage(content="It failed.")])
    cfg = {"configurable": {"thread_id": "t-reg-bad"}}

    await compiled.ainvoke(_auto("register it"), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == () and snap.values.get("pending_approval") is None
    [result] = _tool_results(snap)
    assert result["error_code"] == "TOOLPACK_INVALID" and _installed() == []


@pytest.mark.asyncio
async def test_a_rejected_registration_is_not_asked_again_in_the_same_turn(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    draft = _draft(ws)
    compiled = _graph(tmp_path, monkeypatch,
                      [_call_msg("tc-1"), _call_msg("tc-2"), AIMessage(content="Not registered.")])
    cfg = {"configurable": {"thread_id": "t-reg-no"}}

    await compiled.ainvoke(_auto("register it"), cfg)
    pending = (await compiled.aget_state(cfg)).values["pending_approval"]
    await compiled.ainvoke(Command(resume={"approved": False,
                                           "approval_id": pending["approval_id"]}), cfg)
    snap = await compiled.aget_state(cfg)
    assert snap.next == () and snap.values.get("pending_approval") is None
    codes = [r["error_code"] for r in _tool_results(snap)]
    assert codes == ["APPROVAL_REJECTED", "APPROVAL_REJECTED"]
    assert _installed() == [] and draft.exists()


@pytest.mark.asyncio
async def test_draft_cleanup_invalidates_intermediate_registry(tmp_path, monkeypatch):
    from topdown_agent.service import registry_cache
    monkeypatch.setattr(registry_cache, '_clock', lambda: 100.0)
    ws = tmp_path / 'ws'
    draft = _draft(ws)
    original = user_packs.register
    intermediate = []
    async def register(*args, **kwargs):
        result = await original(*args, **kwargs)
        intermediate.append(await registry_cache.revision(str(ws), None))
        assert draft.exists()
        return result
    monkeypatch.setattr(user_packs, 'register', register)
    env = await _call(ws, '.msryzen/toolpacks/demo-pack')
    assert env['ok'] and env['data']['draft_removed']
    assert await registry_cache.revision(str(ws), None) != intermediate[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["register", "check"])
async def test_missing_tool_yaml_refusal_instructs_parent_to_resume_integrate_tool(
    tmp_path: Path, action: str,
) -> None:
    ws = tmp_path / "ws"
    (ws / ".msryzen" / "toolpacks" / "demo-pack").mkdir(parents=True)
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]
    env = json.loads(await tool.ainvoke({"path": ".msryzen/toolpacks/demo-pack", "action": action}))

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_INVALID", env
    assert "suite.yml" in env["message"].lower()
    assert "resume" in env["next_step"].lower()
    assert "integrate_tool" in env["next_step"]
    assert "check" in env["next_step"].lower()


@pytest.mark.asyncio
async def test_subagent_check_missing_tool_yaml_instructs_writing_yaml_first(tmp_path: Path) -> None:
    """Inside narrowed subagent scope, missing suite.yml check refusal guides drafting suite.yml first."""
    from topdown_agent.service import sandbox_subagent

    ws = tmp_path / "ws"
    (ws / ".msryzen" / "toolpacks" / "demo-pack").mkdir(parents=True)
    adapter = AgentAdapter(Mock(), _FakeService(), ws)
    tool = toolpack.build_toolpack_tools(adapter)[0]
    with sandbox_subagent.narrowed_scope(str(ws), "demo-pack"):
        env = json.loads(await tool.ainvoke({"path": ".msryzen/toolpacks/demo-pack", "action": "check"}))

    assert env["ok"] is False and env["error_code"] == "TOOLPACK_INVALID", env
    assert "suite.yml" in env["message"].lower()
    assert "suite.yml" in env["next_step"].lower()
    assert "check" in env["next_step"].lower()
    assert "task(" not in env["next_step"]
    assert "resume task" not in env["next_step"].lower()
    assert not HAN.search(json.dumps(env))
