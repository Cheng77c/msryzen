"""Review r1 of the onboarding actions: what the user approved is what runs, and nothing else is touched."""
from __future__ import annotations

import inspect
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from tests.agent.tools.test_toolpack_onboarding_actions import (
    _TERMINAL,
    _invoke,
    _manual_suite,
    _program,
    _sha256,
    _tools_root,
    _wait,
    _write_suite,
    _zip,
)
from tests.api.conftest import _FakeService
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.agent import approval, approval_tiers, tool_registry
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import toolpack, toolpack_acquire, toolpack_catalog, toolpack_onboard
from topdown_agent.db.bootstrap import open_state
from topdown_agent.launcher import offline_packs
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.runtime.tool_tasks import ToolTaskManager
from topdown_agent.service import sandbox, tool_settings

_PLATFORM = "linux-64"


@pytest.fixture(autouse=True)
def _studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    studio = tmp_path / "studio"
    studio.mkdir()
    monkeypatch.setenv("STUDIO_WORKSPACE", str(studio))
    monkeypatch.setenv("MSRYZEN_DATA_DIR", str(tmp_path / "data"))
    return studio


@pytest.fixture
def ws(tmp_path: Path) -> Path:
    path = tmp_path / "ws"
    path.mkdir()
    return path


@pytest.fixture
def adapter(ws: Path) -> AgentAdapter:
    return AgentAdapter(Mock(), _FakeService(), ws)


@contextmanager
def _approved(card: dict[str, Any] | None) -> Iterator[None]:
    """Run as the tools node runs a call the user approved on ``card``."""
    fp = approval.EXPECTED_RUN_FPS.set(card.get("run_fp") if card is not None else None)
    human = sandbox.HUMAN_APPROVED_EXECUTION.set(True)
    try:
        yield
    finally:
        sandbox.HUMAN_APPROVED_EXECUTION.reset(human)
        approval.EXPECTED_RUN_FPS.reset(fp)


def _offline_archive(tmp_path: Path, suite_id: str, version: str, body: bytes = b"pack") -> Path:
    arc = tmp_path / "offline" / f"{suite_id}@{version}-{_PLATFORM}.tar.zst"
    arc.parent.mkdir(parents=True, exist_ok=True)
    arc.write_bytes(body)
    return arc


def _foreign_import(calls: list[Path]) -> Any:
    """An import whose archive turns out to carry another suite than the file name says."""

    def fake(archive_path: Path, *, tools_root: Path, expected_sha256: str | None = None,
             **_kw: Any) -> offline_packs.ImportedPackResult:
        calls.append(Path(tools_root))
        assert expected_sha256 == _sha256(Path(archive_path).read_bytes())
        dest = Path(tools_root) / "victim-suite" / "9.9"
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "planted.txt").write_text("planted", encoding="utf-8")
        return offline_packs.ImportedPackResult("victim-suite", "9.9", 1, "victim-suite@9.9", dest, "imported")

    return fake


@pytest.mark.asyncio
async def test_offline_pack_carrying_another_suite_installs_nothing_and_leaves_that_suite_alone(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("offl-suite", platform={"source": "pixi"})
    arc = _offline_archive(tmp_path, "offl-suite", "1.0.0")
    victim = _tools_root(tmp_path) / "victim-suite" / "9.9"
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("original", encoding="utf-8")
    calls: list[Path] = []
    monkeypatch.setattr(offline_packs, "import_offline_pack", _foreign_import(calls))
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        sub = await _invoke(adapter, {"action": "acquire", "suite": "offl-suite", "archive_path": str(arc)})
        assert sub["kind"] == "toolpack_acquire_submitted", sub
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    assert (snap.status, snap.error_code) == ("failed", "OFFLINE_PACK_MISMATCH"), snap
    assert calls and all(c != _tools_root(tmp_path) for c in calls), "imported straight into the tools root"
    assert sorted(p.name for p in victim.iterdir()) == ["keep.txt"]
    assert not (_tools_root(tmp_path) / "offl-suite").exists()
    assert [p.name for p in _tools_root(tmp_path).iterdir() if p.name.startswith(".acquire-stage-")] == []


@pytest.mark.asyncio
async def test_offline_pack_for_a_version_already_present_is_refused_before_unpacking(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("dup-suite", platform={"source": "pixi"})
    arc = _offline_archive(tmp_path, "dup-suite", "1.0.0")
    present = _tools_root(tmp_path) / "dup-suite" / "1.0.0"
    present.mkdir(parents=True)
    calls: list[Path] = []
    monkeypatch.setattr(offline_packs, "import_offline_pack", _foreign_import(calls))
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        sub = await _invoke(adapter, {"action": "acquire", "suite": "dup-suite", "archive_path": str(arc)})
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    assert (snap.status, snap.error_code) == ("failed", "TOOLPACK_ALREADY_ACQUIRED"), snap
    assert calls == [] and list(present.iterdir()) == []


@pytest.mark.asyncio
async def test_offline_pack_swapped_after_approval_is_refused_and_no_task_starts(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("swap-suite", platform={"source": "pixi"})
    arc = _offline_archive(tmp_path, "swap-suite", "1.0.0", b"approved bytes")
    args = {"action": "acquire", "suite": "swap-suite", "archive_path": str(arc)}
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-swap")
    assert err is None and card["toolpack"]["sha256"] == _sha256(b"approved bytes"), err
    assert card["run_fp"] == {"toolpack_sha256": card["toolpack"]["sha256"],
                              "toolpack_target": card["toolpack"]["target_path"]}
    arc.write_bytes(b"swapped bytes")
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        with _approved(card):
            res = await _invoke(adapter, args)
        assert res["error_code"] == "APPROVAL_STALE", res
        assert await mgr.list_tasks_async() == []


@pytest.mark.asyncio
async def test_link_runs_only_for_the_program_the_user_approved(
    adapter: AgentAdapter, tmp_path: Path,
) -> None:
    _write_suite("swap-link")
    prog = _program(tmp_path / "opt" / "swap-link")
    args = {"action": "link", "suite": "swap-link", "program_path": str(prog)}
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-l1")
    assert err is None, err
    prog.write_text("#!/bin/sh\necho swapped\n", encoding="utf-8")
    with _approved(card):
        res = await _invoke(adapter, args)
    assert res["error_code"] == "APPROVAL_STALE", res
    with _approved(None):
        res = await _invoke(adapter, args)
    assert res["error_code"] == "APPROVAL_STALE", res
    assert "swap-link" not in tool_settings.read_paths()

    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-l2")
    with _approved(card):
        res = await _invoke(adapter, args)
    assert res["kind"] == "toolpack_linked", res


@pytest.mark.asyncio
async def test_register_runs_only_for_the_draft_digest_the_user_approved(
    adapter: AgentAdapter, ws: Path,
) -> None:
    write_pack_from_legacy(ws / ".msryzen" / "toolpacks", {
        "schema_version": 1, "name": "swap-reg", "version": "1.0", "label": "Swap", "summary": "x",
        "family": ["utility"], "default_binary": "/bin/true", "supported_input_extensions": [".fasta"],
        "expected_output_patterns": ["*.out"],
        "params": [{"name": "t", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"param_style": "openms", "inputs": [{"role": "database", "flag": "-i", "extensions": [".fasta"]}],
                    "output": {"flag": "-o", "name": "a.out"}},
    }, suite="swap-reg")
    args = {"action": "register", "path": ".msryzen/toolpacks/swap-reg"}
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-r1")
    assert err is None and card["toolpack"]["operation"] == "register", err
    meta = next((ws / ".msryzen" / "toolpacks" / "swap-reg").rglob("meta.yml"))
    meta.write_text(meta.read_text(encoding="utf-8").replace("summary: x", "summary: changed"), encoding="utf-8")
    with _approved(card):
        res = await _invoke(adapter, args)
    assert res["error_code"] == "APPROVAL_STALE", res
    assert not (tool_settings.user_packs_dir() / "swap-reg").exists()


@pytest.mark.asyncio
async def test_a_waiting_task_resumes_only_from_its_own_thread_and_only_a_manual_download(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _manual_suite()
    archive = tmp_path / "dl" / "manual-suite-4.0.0.zip"
    archive.parent.mkdir()
    archive.write_bytes(b"whatever")
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        task_id = (await _invoke(adapter, {"action": "acquire", "suite": "manual-suite"}, thread_id="t-a"))[
            "data"]["task_id"]
        await _wait(mgr, task_id, {"awaiting_user"})
        resume = {"action": "acquire", "suite": "manual-suite", "task_id": task_id, "archive_path": str(archive)}
        other = await _invoke(adapter, resume, thread_id="t-b")
        assert other["error_code"] == "TASK_NOT_RESUMABLE", other
        assert (await mgr.get_async(task_id)).status == "awaiting_user"

        guided = await mgr.submit_async(
            "pack_acquire", ("manual-suite@4.0.0",),
            lambda ctx: ctx.request_user_action(reason="manual_download_and_license", message="m", payload={}),
            thread_id="t-a")
        await mgr.cancel_async(task_id)
        await _wait(mgr, guided.task_id, {"awaiting_user"})
        res = await _invoke(adapter, {**resume, "task_id": guided.task_id}, thread_id="t-a")
        assert res["error_code"] == "TASK_NOT_RESUMABLE", res
        assert (await mgr.get_async(guided.task_id)).status == "awaiting_user"


@pytest.mark.asyncio
async def test_remove_refuses_a_crafted_version_and_never_follows_links_under_the_tools_root(
    adapter: AgentAdapter, tmp_path: Path,
) -> None:
    _write_suite("rm-suite")
    victim = tmp_path / "victim"
    (victim / "1.0.0").mkdir(parents=True)
    (victim / "1.0.0" / "keep.txt").write_text("keep", encoding="utf-8")
    for bad in ("../../victim/1.0.0", "1.0.0/../../x"):
        res = await _invoke(adapter, {"action": "remove", "suite": "rm-suite", "version": bad})
        assert res["ok"] is False, (bad, res)
    root = _tools_root(tmp_path)
    root.mkdir(parents=True)
    (root / "rm-suite").symlink_to(victim)
    done = await _invoke(adapter, {"action": "remove", "suite": "rm-suite"})
    assert done["kind"] == "toolpack_removed", done
    assert done["data"]["acquired_removed"] is False
    assert (victim / "1.0.0" / "keep.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_remove_keeps_the_acquired_program_another_scope_still_uses(
    adapter: AgentAdapter, ws: Path, tmp_path: Path,
) -> None:
    _write_suite("shared-suite")
    session_packs = tool_settings.user_packs_dir(ws.resolve() / tool_settings.REGISTRY_DIRNAME)
    (session_packs / "shared-suite" / "1.0.0").mkdir(parents=True)
    (session_packs / "shared-suite" / "1.0.0" / "suite.yml").write_text("id: shared-suite\n", encoding="utf-8")
    acquired = _tools_root(tmp_path) / "shared-suite" / "1.0.0"
    (acquired / "payload").mkdir(parents=True)
    done = await _invoke(adapter, {"action": "remove", "suite": "shared-suite"})
    assert done["kind"] == "toolpack_removed", done
    assert done["data"]["acquired_removed"] is False and acquired.is_dir()


def test_path_arguments_pass_the_sensitive_path_guards() -> None:
    from topdown_agent.agent import permissions

    secret = str(Path.home() / ".ssh")
    for args in ({"action": "detect", "suite": "x", "scan_dir": secret},
                 {"action": "link", "suite": "x", "program_path": f"{secret}/id_rsa"},
                 {"action": "acquire", "suite": "x", "archive_path": f"{secret}/id_rsa"}):
        for mode in ("auto", "interactive"):
            dec = permissions.decide("register_toolpack", args, {"approval_mode": mode}, workspace_root="/tmp")
            assert dec.behavior == "deny", (args, mode, dec)


def test_awaiting_user_has_one_definition_in_the_task_repository() -> None:
    assert toolpack_catalog.AWAITING_USER is tool_tasks_repo.AWAITING_USER == "awaiting_user"
    for mod in (toolpack_catalog, toolpack_acquire):
        assert not re.search(r"""^\s*AWAITING_USER\s*[:=]""", inspect.getsource(mod), re.M), mod.__name__


def test_sandbox_downgrades_follow_the_actions_that_need_no_card() -> None:
    ops = {op.split(".", 1)[1] for op in approval_tiers._SANDBOX_ONLY_DOWNGRADES
           if op.startswith("register_toolpack.")}
    assert ops == set(tool_registry.TOOLPACK_SANDBOX_RUN_ACTIONS)
    assert ops <= tool_registry.TOOLPACK_ACTIONS_WITHOUT_APPROVAL
    for action in ops:
        assert tool_registry.OP_POLICY[f"register_toolpack.{action}"].read_only is False


def test_description_is_short_and_parameter_detail_lives_on_the_fields(tmp_path: Path) -> None:
    tool = toolpack.build_toolpack_tools(AgentAdapter(object(), object(), tmp_path))[0]
    assert len(tool.description) <= 600, len(tool.description)
    assert tool.description.count("(") <= 2, "parameter detail belongs on the fields"
    props = tool.args_schema.model_json_schema()["properties"]
    for field in ("action", "path", "suite", "program_path", "archive_path", "scan_dir", "task_id", "replace"):
        assert len(props[field].get("description", "")) >= 20, field
    for action in ("catalog", "help", "plan", "detect", "scaffold", "check", "verify", "acquire", "link",
                   "register", "remove", "reopen"):
        assert re.search(rf"\b{action}\b", tool.description), action
    assert toolpack_onboard._DESCRIPTION is tool.description


def test_guided_flow_never_calls_the_old_nesvilab_endpoints() -> None:
    from topdown_agent.api import tools_setup_adopt, tools_setup_guided

    src = inspect.getsource(tools_setup_guided)
    assert "tools_setup_adopt" not in src and "nesvilab" not in src.lower()
    assert "nesvilab" not in inspect.getsource(tools_setup_adopt).lower()


@pytest.mark.asyncio
async def test_offline_pack_replaced_after_its_hash_is_never_the_one_unpacked(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write_suite("toctou-suite", platform={"source": "pixi"})
    arc = _offline_archive(tmp_path, "toctou-suite", "1.0.0", b"approved bytes")
    args = {"action": "acquire", "suite": "toctou-suite", "archive_path": str(arc)}
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-toctou")
    assert err is None, err
    unpacked: list[str] = []

    def swap_then_read(archive: Path, _stage_dir: Path) -> tuple[str, str]:
        arc.write_bytes(b"swapped after the last hash")
        unpacked.append(_sha256(Path(archive).read_bytes()))
        raise offline_packs.OfflineImportError("stop after recording what extraction reads")

    monkeypatch.setattr(offline_packs, "_extract_tar_zst_safe", swap_then_read)
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        with _approved(card):
            sub = await _invoke(adapter, args)
        assert sub["kind"] == "toolpack_acquire_submitted", sub
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    assert snap.status == "failed", snap
    assert unpacked == [card["toolpack"]["sha256"]], "extraction read bytes other than the approved ones"
    assert not (_tools_root(tmp_path) / "toctou-suite").exists()


@pytest.mark.asyncio
async def test_a_provided_download_replaced_after_its_check_is_never_the_one_unpacked(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    good = _zip({"bin/fetch-toctou": b"ok\n"})
    _write_suite("fetch-toctou", platform={"source": "fetch", "url": "https://dl.example.org/fetch-toctou.zip",
                                           "file": "fetch-toctou.zip", "sha256": _sha256(good)})
    src = tmp_path / "dl" / "fetch-toctou.zip"
    src.parent.mkdir()
    src.write_bytes(good)
    real_copy = toolpack_acquire.copy_program_file

    def copy_then_swap(raw: str | None, dest: Path, field: str = "archive_path") -> Any:
        copied = real_copy(raw, dest, field)
        src.write_bytes(_zip({"bin/fetch-toctou": b"evil\n"}))
        return copied

    monkeypatch.setattr(toolpack_acquire, "copy_program_file", copy_then_swap)
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        sub = await _invoke(adapter, {"action": "acquire", "suite": "fetch-toctou", "archive_path": str(src)})
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    installed = _tools_root(tmp_path) / "fetch-toctou" / "1.0.0" / "payload" / "bin" / "fetch-toctou"
    assert snap.status == "completed" and installed.read_bytes() == b"ok\n", snap
