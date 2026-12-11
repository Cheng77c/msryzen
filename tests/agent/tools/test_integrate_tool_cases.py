"""integrate_tool drives each onboarding case of 05-tool-packs §6.2 to its end state.

The model is scripted; register_toolpack is the real tool except that ``check`` returns a
fixed receipt (no sandboxed run). Approval-gated actions must come back as proposals whose
approval card the parent's gate builds, never as executed actions.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ValidationError

from tests.api.conftest import _FakeService
from topdown_agent.agent import approval, bash_rules, permissions
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tool_registry import PROPOSABLE_ACTIONS
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools import task_integrate_actions, toolpack, toolpack_acquire, toolpack_actions
from topdown_agent.agent.tools._shared import _make_envelope
from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema
from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime.tool_tasks import ToolTaskManager
from topdown_agent.service import tool_settings
from topdown_agent.workspace import layout

_THREAD = "t-cases"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _meta(suite_id: str) -> dict[str, Any]:
    return {
        "id": suite_id, "label": f"Pack {suite_id}", "summary": "Synthetic test pack", "family": ["utility"],
        "binary": {"program": suite_id}, "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "extensions": [".fasta"], "required": True}],
        "outputs": [{"pattern": "*_out.tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "max": 64, "core": True,
                    "description": "Threads"}],
        "run": {"kind": "steps", "steps": {"inputs": {"database": {"suffixes": [".fasta"], "required": True}},
                                           "steps": [{"args": ["binary", "flag:--threads=int:threads", "input:database",
                                                                     "output_dir"]}]}},
    }


def _write_suite(suite_id: str, platform: dict[str, Any], *, acquire: dict[str, Any] | None = None,
                 version: str = "1.0.0") -> None:
    suite_dir = tool_settings.user_packs_dir() / suite_id / version
    (suite_dir / "tools" / suite_id).mkdir(parents=True, exist_ok=True)
    suite: dict[str, Any] = {
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": acquire is None},
        "platforms": {"linux-64": platform, "win-64": platform}, "requires_types": ["_formats>=1"],
        "probe": {"files": [suite_id]},
    }
    if acquire is not None:
        suite["acquire"] = acquire
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    (suite_dir / "tools" / suite_id / "meta.yml").write_text(yaml.safe_dump(_meta(suite_id)), encoding="utf-8")


def _program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


class _WriteArgs(BaseModel):
    file_path: str
    text: str = ""


class _Scripted:
    def __init__(self, responses: list[AIMessage]) -> None:
        self.responses, self.calls = list(responses), []

    async def ainvoke(self, messages: list[Any], config: Any = None, **_: Any) -> AIMessage:
        self.calls.append(list(messages))
        return self.responses.pop(0)


class _Harness:
    """Real register_toolpack (check faked), a write_file that writes to disk, a scripted model."""

    def __init__(self, adapter: AgentAdapter, ws: Path) -> None:
        self.adapter, self.ws = adapter, ws
        self.executed: list[str] = []
        real = toolpack.build_toolpack_tools(adapter)[0]

        async def register_toolpack(config: Any = None, **kwargs: Any) -> str:
            self.executed.append(str(kwargs.get("action")))
            if kwargs.get("action") == "check" or (kwargs.get("action") == "verify" and kwargs.get("path")):
                return json.dumps(_make_envelope(True, "toolpack_checked", data={
                    "ready_to_register": True, "missing": [], "trial": {"draft_digest": "d"},
                    "availability": {"available": True, "verified": True, "reasons": []},
                    "example": {"ran": True, "ok": True, "records": 2}}))
            return await real.ainvoke(kwargs, config=config)

        def write_file(file_path: str, text: str = "") -> str:
            target = ws / file_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            return json.dumps({"ok": True})

        self.tools: list[BaseTool] = [
            StructuredTool.from_function(coroutine=register_toolpack, name="register_toolpack",
                                         description="toolpack", args_schema=RegisterToolpackSchema),
            StructuredTool.from_function(func=write_file, name="write_file", description="write",
                                         args_schema=_WriteArgs),
        ]

    async def delegate(self, monkeypatch: pytest.MonkeyPatch, tool_name: str,
                       steps: list[list[dict[str, Any]]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Run one delegation; each step is one model turn of tool calls. Returns (data, tool replies)."""
        turns = [AIMessage(content="", tool_calls=[{**c, "id": c.get("id") or f"{tool_name}-{i}-{j}"}
                                                    for j, c in enumerate(s)]) for i, s in enumerate(steps)]
        model = _Scripted(turns)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model)
        task_tool = task_mod.build_task_tools(self.adapter, self.tools)[0]
        cfg = {"configurable": {"workspace_root": str(self.ws), "thread_id": _THREAD}}
        res = json.loads(await task_tool.ainvoke(
            {"instruction": "integrate", "profile": "integrate_tool", "tool_name": tool_name}, config=cfg))
        assert res["ok"] is True and res["kind"] == "subagent_result", res
        replies = {m.tool_call_id: json.loads(m.content) for m in model.calls[-1] if getattr(m, "type", "") == "tool"}
        return res["data"], replies


def _rt(action: str, **args: Any) -> dict[str, Any]:
    return {"name": "register_toolpack", "args": {"action": action, **args}}


def _submit(status: str, **extra: Any) -> dict[str, Any]:
    return {"name": "submit_result", "args": {"status": status, **extra}}


async def _gate_builds_card(adapter: AgentAdapter, call: dict[str, Any], ws: Path) -> dict[str, Any]:
    """What the parent's gate does with a proposed call: ask, then show this card."""
    dec = permissions.decide("register_toolpack", call, {"approval_mode": "auto"}, workspace_root=str(ws))
    assert (dec.behavior, dec.code) == ("ask", "every_call"), dec
    card, err = await approval.build_register_toolpack_approval(adapter, call, _THREAD, "tc-parent")
    assert err is None and card is not None, err
    return card["toolpack"]


@pytest.fixture(autouse=True)
def _env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "studio").mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "studio"))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)


@pytest.fixture
def harness(tmp_path: Path) -> _Harness:
    ws = tmp_path / "ws"
    ws.mkdir()
    return _Harness(AgentAdapter(Mock(), _FakeService(), ws), ws)


def _tools_root(tmp_path: Path) -> Path:
    return tmp_path / "data" / "tools"


@pytest.mark.asyncio
async def test_case1_offline_pack_import_is_proposed_and_only_the_card_follows(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("off-suite", {"source": "pixi"})
    archive = tmp_path / "media" / "off-suite@1.0.0-linux-64.tar.zst"
    archive.parent.mkdir()
    archive.write_bytes(b"offline pack bytes")
    acquire = _rt("acquire", suite="off-suite", archive_path=str(archive))
    data, replies = await harness.delegate(monkeypatch, "off-suite", [
        [_rt("catalog", suite="off-suite"), _rt("plan", suite="off-suite", archive_path=str(archive))],
        [{**acquire, "id": "acq"}],
        [_submit("needs_confirmation", note="offline pack provided")],
    ])
    assert data["status"] == "needs_confirmation", data
    assert data["proposed_calls"] == [acquire["args"]]
    assert replies["acq"]["kind"] == "toolpack_action_proposed"
    assert "acquire" not in harness.executed
    tp = await _gate_builds_card(harness.adapter, data["proposed_calls"][0], harness.ws)
    assert (tp["operation"], tp["source"], tp["source_path"]) == ("acquire", "offline_pack", str(archive))
    assert tp["sha256"] == _sha256(b"offline pack bytes")
    assert not (_tools_root(tmp_path) / "off-suite").exists()


@pytest.mark.asyncio
async def test_case2_program_on_disk_is_detected_then_link_is_proposed_not_run(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("disk-suite", {"source": "link"})
    prog = _program(tmp_path / "opt" / "disk-suite")
    link = _rt("link", suite="disk-suite", program_path=str(prog))
    data, replies = await harness.delegate(monkeypatch, "disk-suite", [
        [{**_rt("plan", suite="disk-suite"), "id": "plan"}],
        [{**_rt("detect", suite="disk-suite", scan_dir=str(prog.parent)), "id": "det"}],
        [{**link, "id": "link"}, {**_rt("link", suite="disk-suite", program_path=str(prog)), "id": "again"}],
        [_submit("needs_confirmation")],
    ])
    assert replies["det"]["data"]["candidates"][0]["path"] == str(prog), replies["det"]
    assert data["status"] == "needs_confirmation" and data["proposed_calls"] == [link["args"]], data
    assert "link" not in harness.executed
    assert tool_settings.read_paths().get("disk-suite") is None
    tp = await _gate_builds_card(harness.adapter, data["proposed_calls"][0], harness.ws)
    assert (tp["operation"], tp["path"], tp["sha256"]) == ("link", str(prog), _sha256(prog.read_bytes()))


@pytest.mark.asyncio
async def test_case3_licensed_download_waits_for_the_user_then_link_is_proposed(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as zf:
        zf.writestr("bin/lic-suite", b"x")
    _write_suite("lic-suite", {"source": "manual"}, acquire={
        "file": "lic-suite-1.0.0.zip", "sha256": _sha256(payload.getvalue()),
        "url": "https://vendor.example.org/download", "terms_url": "https://vendor.example.org/license",
        "instructions": "Sign in to the vendor portal and download the archive."})
    first, _ = await harness.delegate(monkeypatch, "lic-suite", [
        [_rt("plan", suite="lic-suite")], [_rt("acquire", suite="lic-suite")],
        [_submit("needs_confirmation", questions=[{"question": "Download the archive after accepting the license."}])],
    ])
    assert first["status"] == "needs_confirmation" and first["proposed_calls"] == [{"action": "acquire",
                                                                                 "suite": "lic-suite"}]
    tp = await _gate_builds_card(harness.adapter, first["proposed_calls"][0], harness.ws)
    assert (tp["operation"], tp["source"], tp["needs_network"]) == ("acquire", "manual", False)
    assert tp["license_url"] == "https://vendor.example.org/license"

    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        # The user approves the card; the platform then waits for the user's download.
        approved = await toolpack.build_toolpack_tools(harness.adapter)[0].ainvoke(
            first["proposed_calls"][0], config={"configurable": {"thread_id": _THREAD}})
        task_id = json.loads(approved)["data"]["task_id"]
        for _ in range(500):
            if (snap := await mgr.get_async(task_id)).status == "awaiting_user":
                break
            await asyncio.sleep(0.01)
        assert snap.status == "awaiting_user", snap

        prog = _program(tmp_path / "vendor" / "lic-suite")
        link = _rt("link", suite="lic-suite", program_path=str(prog))
        second, _ = await harness.delegate(monkeypatch, "lic-suite", [
            [_rt("catalog", suite="lic-suite")], [_rt("detect", suite="lic-suite", scan_dir=str(prog.parent))],
            [link], [_submit("needs_confirmation")],
        ])
        assert second["status"] == "needs_confirmation" and second["proposed_calls"] == [link["args"]], second
        assert (await mgr.get_async(task_id)).status == "awaiting_user"
    assert harness.executed.count("acquire") == 0 and "link" not in harness.executed
    tp = await _gate_builds_card(harness.adapter, second["proposed_calls"][0], harness.ws)
    assert (tp["operation"], tp["path"]) == ("link", str(prog))
    assert tool_settings.read_paths().get("lic-suite") is None


@pytest.mark.asyncio
async def test_case4_new_tool_is_scaffolded_checked_and_registration_is_left_to_the_card(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prog = _program(tmp_path / "opt" / "new-tool")
    draft = f"{layout.TOOLPACK_DRAFTS_DIR}/new-tool"
    tool_dir = f"{draft}/1.0.0/tools/new-tool"
    meta = {**_meta("new-tool"), "binary": {"program": str(prog)}}
    data, replies = await harness.delegate(monkeypatch, "new-tool", [
        [{**_rt("plan", suite="new-tool"), "id": "plan"}],
        [{**_rt("scaffold", suite="other-tool"), "id": "wrong"},
         {**_rt("scaffold", suite="new-tool", version="1.0.0", program_path=str(prog)), "id": "scaf"}],
        [{"name": "write_file", "args": {"file_path": f"{tool_dir}/meta.yml", "text": yaml.safe_dump(meta)}},
         {"name": "write_file", "args": {"file_path": f"{tool_dir}/example/db.fasta", "text": ">p\nPEPTIDE\n"}},
         {"name": "write_file", "args": {"file_path": f"{tool_dir}/example/example.yaml",
                                         "text": "inputs: [db.fasta]\n"}}],
        [_rt("check", path=draft)],
        [{**_rt("register", path=draft), "id": "reg"}, {**_rt("remove", suite="new-tool"), "id": "rm"}],
        [_submit("ready_to_register", note="checked")],
    ])
    assert replies["plan"]["data"]["case"] == "new_tool", replies["plan"]
    assert data["status"] == "ready_to_register" and data["register_args"] == {"path": draft}, data
    assert data["checks_run"] == 1 and data["proposed_calls"] == []
    assert replies["reg"]["error_code"] == "REGISTER_ACTION_FORBIDDEN_IN_SUBAGENT"
    assert replies["rm"]["error_code"] == "REGISTER_ACTION_FORBIDDEN_IN_SUBAGENT"
    assert harness.executed == ["plan", "scaffold", "check"]
    tp = await _gate_builds_card(harness.adapter, {"action": "register", **data["register_args"]}, harness.ws)
    assert (tp["operation"], tp["path"]) == ("register", draft)
    assert not (tool_settings.user_packs_dir() / "new-tool").exists()


@pytest.mark.asyncio
async def test_needs_confirmation_without_a_proposal_is_refused_and_not_recorded(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    data, _ = await harness.delegate(monkeypatch, "lone-tool", [
        [{**_submit("needs_confirmation"), "id": "early"}], [_submit("needs_user", note="no program found")],
    ])
    assert data["status"] == "needs_user" and data["proposed_calls"] == []


@pytest.mark.asyncio
async def test_reopen_and_case_variants_of_gated_actions_are_refused_and_never_run(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft = f"{layout.TOOLPACK_DRAFTS_DIR}/var-tool"
    data, replies = await harness.delegate(monkeypatch, "var-tool", [
        [{**_rt("reopen", path=draft), "id": "reopen"}, {**_rt("Acquire", suite="var-tool"), "id": "upper"},
         {**_rt("LINK", suite="var-tool", program_path="/opt/x"), "id": "link"}],
        [_submit("needs_user")],
    ])
    for tc in ("reopen", "upper", "link"):
        assert replies[tc]["error_code"] == "REGISTER_ACTION_FORBIDDEN_IN_SUBAGENT", replies[tc]
    assert all(a in replies["reopen"]["next_step"] for a in PROPOSABLE_ACTIONS)
    assert harness.executed == [] and data["proposed_calls"] == []


@pytest.mark.asyncio
async def test_verify_of_the_draft_consumes_the_check_budget(
    harness: _Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    draft = f"{layout.TOOLPACK_DRAFTS_DIR}/ver-tool"
    runs = [[{**_rt("verify" if i % 2 else "check", path=draft), "id": f"r{i}"}] for i in range(7)]
    data, replies = await harness.delegate(monkeypatch, "ver-tool", [*runs, [_submit("needs_user")]])
    assert data["checks_run"] == 6
    assert replies["r6"]["error_code"] == "CHECK_BUDGET_EXHAUSTED"
    assert harness.executed.count("verify") == 3 and harness.executed.count("check") == 3


@pytest.mark.asyncio
async def test_scaffold_takes_an_empty_folder_only_for_the_subagent_and_never_a_full_or_linked_one(
    harness: _Harness, tmp_path: Path,
) -> None:
    tool = toolpack.build_toolpack_tools(harness.adapter)[0]
    drafts = harness.ws / layout.TOOLPACK_DRAFTS_DIR

    async def scaffold(suite: str, *, subagent: bool) -> dict[str, Any]:
        cfg: dict[str, Any] = {"thread_id": _THREAD}
        if subagent:
            cfg[toolpack_actions.SUBAGENT_DRAFT_KEY] = suite
        return json.loads(await tool.ainvoke({"action": "scaffold", "suite": suite}, config={"configurable": cfg}))

    (drafts / "empty-tool").mkdir(parents=True)
    assert (await scaffold("empty-tool", subagent=False))["error_code"] == "TOOLPACK_DRAFT_EXISTS"
    assert (await scaffold("empty-tool", subagent=True))["kind"] == "toolpack_scaffolded"
    (drafts / "full-tool").mkdir()
    (drafts / "full-tool" / "notes.txt").write_text("mine", encoding="utf-8")
    assert (await scaffold("full-tool", subagent=True))["error_code"] == "TOOLPACK_DRAFT_EXISTS"
    (tmp_path / "elsewhere").mkdir()
    (drafts / "link-tool").symlink_to(tmp_path / "elsewhere")
    assert (await scaffold("link-tool", subagent=True))["error_code"] == "TOOLPACK_DRAFT_EXISTS"
    assert not any((tmp_path / "elsewhere").iterdir())
    assert (drafts / "full-tool" / "notes.txt").read_text(encoding="utf-8") == "mine"


@pytest.mark.asyncio
async def test_every_proposal_attempt_counts_and_the_budget_is_enforced(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("cap-suite", {"source": "link"})
    prog = _program(tmp_path / "opt" / "cap-suite")
    good = _rt("link", suite="cap-suite", program_path=str(prog))
    attempts = [good, good, _rt("link", suite="no-such-suite", program_path=str(prog)),
                _rt("acquire", suite="cap-suite")]
    assert len(attempts) == task_integrate_actions.MAX_PROPOSAL_ATTEMPTS
    data, replies = await harness.delegate(monkeypatch, "cap-suite", [
        *[[{**a, "id": f"p{i}"}] for i, a in enumerate(attempts)], [{**good, "id": "over"}],
        [_submit("needs_confirmation")],
    ])
    assert replies["p2"]["ok"] is False and replies["p3"]["ok"] is False
    assert replies["over"]["error_code"] == "PROPOSAL_LIMIT"
    assert data["proposed_calls"] == [good["args"]]


@pytest.mark.asyncio
async def test_proposals_need_absolute_paths_and_pass_the_permission_gate_before_any_file_is_hashed(
    harness: _Harness, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("gate-suite", {"source": "link"})
    prog = _program(tmp_path / "opt" / "gate-suite")
    hashed: list[str] = []
    real_validate = toolpack_actions.validate_program_file
    monkeypatch.setattr(toolpack_actions, "validate_program_file",
                        lambda p, *a: hashed.append(p) or real_validate(p, *a))

    def refuse_toolpack(name: str, args: dict[str, Any], state: dict[str, Any], **_: Any) -> Any:
        behavior = "refuse" if name == "register_toolpack" else "allow"
        return permissions.PermissionDecision(behavior=behavior, reason="blocked", category=f"tool:{name}")

    _data, replies = await harness.delegate(monkeypatch, "gate-suite", [
        [{**_rt("link", suite="gate-suite", program_path="opt/gate-suite"), "id": "rel"},
         {**_rt("acquire", suite="gate-suite", archive_path="dl/x.zip"), "id": "relarc"}],
        [_submit("needs_user")],
    ])
    assert replies["rel"]["field"] == "program_path" and replies["relarc"]["field"] == "archive_path"
    monkeypatch.setattr(task_mod, "decide", refuse_toolpack)
    data, replies = await harness.delegate(monkeypatch, "gate-suite", [
        [{**_rt("link", suite="gate-suite", program_path=str(prog)), "id": "denied"}], [_submit("needs_user")],
    ])
    assert replies["denied"]["error_code"] == "PERMISSION_DENIED"
    assert hashed == [] and data["proposed_calls"] == []


@pytest.mark.asyncio
async def test_plan_next_action_names_the_one_next_step_of_each_case(harness: _Harness, tmp_path: Path) -> None:
    tool = toolpack.build_toolpack_tools(harness.adapter)[0]
    _write_suite("r-link", {"source": "link"})
    _write_suite("r-pixi", {"source": "pixi"})
    _write_suite("r-manual", {"source": "manual"}, acquire={"file": "r.zip", "sha256": "0" * 64})
    prog = _program(tmp_path / "opt" / "r-link")

    async def nxt(**args: Any) -> tuple[str, str]:
        res = json.loads(await tool.ainvoke({"action": "plan", **args},
                                            config={"configurable": {"thread_id": _THREAD}}))
        return res["data"]["case"], res["data"]["next_action"]

    assert await nxt(suite="r-link") == ("existing_install", "detect")
    assert await nxt(suite="r-link", program_path=str(prog)) == ("existing_install", "link")
    assert await nxt(suite="r-pixi") == ("offline_pack", "ask_user")
    assert await nxt(suite="r-pixi", archive_path="/media/r-pixi@1.0.0-linux-64.tar.zst") == ("offline_pack",
                                                                                               "acquire")
    assert await nxt(suite="r-manual") == ("manual_guided", "acquire")
    assert await nxt(suite="r-absent") == ("new_tool", "scaffold")


def test_path_and_id_fields_are_length_bounded() -> None:
    for field in ("path", "program_path", "archive_path", "scan_dir", "suite", "tool", "version", "task_id"):
        with pytest.raises(ValidationError):
            RegisterToolpackSchema.model_validate({"action": "link", field: "a" * 5000})
