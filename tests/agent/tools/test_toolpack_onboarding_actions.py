"""The generic onboarding actions on register_toolpack (05-tool-packs §6.3, D8-5) and their attack list."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import threading
import zipfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from tests.api.conftest import _FakeService
from tests.helpers.user_pack import write_pack_from_legacy
from topdown_agent.agent import approval, permissions, wake
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tool_registry import TOOL_POLICY
from topdown_agent.agent.tools import toolpack, toolpack_acquire, toolpack_check
from topdown_agent.db.bootstrap import open_state
from topdown_agent.repos import tool_tasks as tool_tasks_repo
from topdown_agent.repos import wake_outbox
from topdown_agent.runtime.tool_tasks import ToolTaskManager
from topdown_agent.service import registry, tool_settings

_TERMINAL = {"completed", "failed", "cancelled"}
_NO_APPROVAL = ("catalog", "help", "plan", "detect", "scaffold", "verify")
_NEEDS_APPROVAL = ("acquire", "link", "register", "remove", "reopen")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for rel, data in entries.items():
            zf.writestr(rel, data)
    return buf.getvalue()


def _write_suite(suite_id: str, *, version: str = "1.0.0", platform: dict[str, Any] | None = None,
                 license_entry: dict[str, Any] | None = None, acquire: dict[str, Any] | None = None,
                 help_text: str | None = None) -> Path:
    suite_dir = tool_settings.user_packs_dir() / suite_id / version
    tool_dir = suite_dir / "tools" / suite_id
    tool_dir.mkdir(parents=True, exist_ok=True)
    entry = platform or {"source": "link"}
    suite: dict[str, Any] = {
        "pack_schema": 1, "id": suite_id, "version": version, "pack_rev": 1,
        "license": license_entry or {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": entry, "win-64": entry}, "requires_types": ["_formats>=1"],
        "probe": {"files": [suite_id]},
    }
    if acquire is not None:
        suite["acquire"] = acquire
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    meta = {
        "id": suite_id, "label": f"Pack {suite_id}", "summary": "Synthetic test pack", "family": ["utility"],
        "binary": {"program": suite_id}, "supported_input_extensions": [".fasta"],
        "inputs": [{"role": "database", "extensions": [".fasta"], "required": True}],
        "outputs": [{"pattern": "*_out.tsv", "required": True}],
        "params": [{"name": "threads", "type": "int", "default": 1, "min": 1, "max": 64, "core": True,
                    "description": "Threads"}],
        "run": {"kind": "steps", "steps": {"inputs": {"database": {"suffixes": [".fasta"], "required": True}},
                                           "steps": [{"args": ["binary", "input:database", "output_dir"]}]}},
    }
    (tool_dir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    if help_text is not None:
        (suite_dir / "tests").mkdir(exist_ok=True)
        (suite_dir / "tests" / f"{suite_id}.help.txt").write_text(help_text, encoding="utf-8")
    return suite_dir


def _program(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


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


async def _invoke(adapter: AgentAdapter, args: dict[str, Any], *, thread_id: str = "t-p5c") -> dict[str, Any]:
    tool = toolpack.build_toolpack_tools(adapter)[0]
    return json.loads(await tool.ainvoke(args, config={"configurable": {"thread_id": thread_id}}))


async def _wait(mgr: ToolTaskManager, task_id: str, statuses: set[str]) -> Any:
    snap = None
    for _ in range(500):
        snap = await mgr.get_async(task_id)
        if snap is not None and snap.status in statuses:
            return snap
        await asyncio.sleep(0.01)
    return snap


def _tools_root(tmp_path: Path) -> Path:
    return tmp_path / "data" / "tools"


def _decide(action: str, mode: str, root: Path) -> Any:
    return permissions.decide("register_toolpack", {"action": action}, {"approval_mode": mode},
                              workspace_root=str(root))


def test_one_tool_carries_every_action_and_approval_follows_section_6_3(tmp_path: Path) -> None:
    tools = toolpack.build_toolpack_tools(AgentAdapter(Mock(), _FakeService(), tmp_path))
    assert [t.name for t in tools] == ["register_toolpack"]
    assert len(TOOL_POLICY) == 37
    actions = set(tools[0].args_schema.model_json_schema()["properties"]["action"]["enum"])
    assert {*_NO_APPROVAL, *_NEEDS_APPROVAL, "check"} == actions
    for mode in ("auto", "interactive"):
        for act in _NO_APPROVAL:
            dec = _decide(act, mode, tmp_path)
            # verify runs the example in the tool sandbox, so it is judged exactly like check.
            same = _decide("check", mode, tmp_path)
            assert dec.behavior == "allow" or (act == "verify" and (dec.behavior, dec.code) == (
                same.behavior, same.code)), (act, mode, dec)
            assert dec.code != "every_call", (act, mode, dec)
        for act in _NEEDS_APPROVAL:
            dec = _decide(act, mode, tmp_path)
            assert (dec.behavior, dec.code) == ("ask", "every_call"), (act, mode, dec)
    assert _decide("verify", "auto", tmp_path).behavior == "allow"


@pytest.mark.asyncio
async def test_catalog_help_plan_detect_and_verify_read_the_pack_without_running_it(
    adapter: AgentAdapter, tmp_path: Path,
) -> None:
    help_text = "alpha 2.0.0\n  --threads INT\n"
    _write_suite("alpha-suite", version="2.0.0", help_text=help_text)
    found = _program(tmp_path / "scan" / "alpha-suite")

    cat = await _invoke(adapter, {"action": "catalog", "suite": "alpha-suite"})
    assert cat["kind"] == "toolpack_catalog", cat
    assert [i["suite_id"] for i in cat["data"]["items"]] == ["alpha-suite"]

    hlp = await _invoke(adapter, {"action": "help", "tool": "alpha-suite"})
    assert hlp["data"]["help_text"] == help_text and hlp["data"]["help_sha256"] == _sha256(help_text.encode())
    assert [p["name"] for p in hlp["data"]["params"]] == ["threads"]

    plan = await _invoke(adapter, {"action": "plan", "suite": "alpha-suite"})
    assert (plan["data"]["case"], plan["data"]["next_action"]) == ("existing_install", "detect"), plan

    det = await _invoke(adapter, {"action": "detect", "suite": "alpha-suite", "scan_dir": str(found.parent)})
    assert [Path(c["path"]) for c in det["data"]["candidates"]] == [found], det
    assert det["data"]["candidates"][0]["version_verified"] is False

    ver = await _invoke(adapter, {"action": "verify", "suite": "alpha-suite"})
    assert ver["kind"] == "toolpack_verified", ver
    assert len(ver["data"]["sha256"]) == 64
    assert ver["data"]["help_snapshots"]["alpha-suite"]["sha256"] == _sha256(help_text.encode())


@pytest.mark.asyncio
async def test_scaffold_drafts_a_marked_skeleton_once_and_never_over_a_builtin(
    adapter: AgentAdapter, ws: Path,
) -> None:
    res = await _invoke(adapter, {"action": "scaffold", "suite": "beta-tool", "version": "1.2.3"})
    assert res["kind"] == "toolpack_scaffolded", res
    draft = ws / res["data"]["draft_path"]
    assert res["data"]["draft_path"] == ".msryzen/toolpacks/beta-tool"
    meta = yaml.safe_load((draft / "1.2.3" / "tools" / "beta-tool" / "meta.yml").read_text(encoding="utf-8"))
    assert meta["summary"].startswith("TODO(subagent):")
    assert (draft / "1.2.3" / "suite.yml").is_file() and (draft / "1.2.3" / "skills" / "beta-tool").is_dir()

    again = await _invoke(adapter, {"action": "scaffold", "suite": "beta-tool", "version": "1.2.3"})
    assert again["error_code"] == "TOOLPACK_DRAFT_EXISTS"
    builtin = sorted(registry.view(str(ws)).tools)[0]
    clash = await _invoke(adapter, {"action": "scaffold", "suite": builtin})
    assert clash["error_code"] == "INVALID_ARGS"


@pytest.mark.asyncio
async def test_link_records_the_approved_program_with_its_full_path_and_sha256(
    adapter: AgentAdapter, tmp_path: Path,
) -> None:
    _write_suite("link-ok")
    prog = _program(tmp_path / "opt" / "link-ok")
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"action": "link", "suite": "link-ok", "program_path": str(prog)}, "t-p5c", "tc-1")
    assert err is None and card is not None, err
    tp = card["toolpack"]
    assert (tp["operation"], tp["path"], tp["sha256"]) == ("link", str(prog), _sha256(prog.read_bytes()))
    assert tool_settings.read_paths().get("link-ok") is None

    res = await _invoke(adapter, {"action": "link", "suite": "link-ok", "program_path": str(prog)})
    assert res["kind"] == "toolpack_linked", res
    assert tool_settings.read_paths()["link-ok"] == str(prog)


@pytest.mark.asyncio
async def test_attack_1_traversal_and_links_are_refused_by_link_and_register(
    adapter: AgentAdapter, ws: Path, tmp_path: Path,
) -> None:
    _write_suite("link-suite")
    real = _program(tmp_path / "real-bin" / "link-suite")
    (tmp_path / "leaf-link").symlink_to(real)
    (tmp_path / "dir-link").symlink_to(real.parent)
    for bad in (str(real.parent / ".." / "real-bin" / "link-suite"), str(tmp_path / "leaf-link"),
                str(tmp_path / "dir-link" / "link-suite"), f"/proc/self/root{real}", "link-suite"):
        res = await _invoke(adapter, {"action": "link", "suite": "link-suite", "program_path": bad})
        assert res["error_code"] == "INVALID_PATH", (bad, res)
        card, err = await approval.build_register_toolpack_approval(
            adapter, {"action": "link", "suite": "link-suite", "program_path": bad}, "t-p5c", "tc-l")
        assert card is None and err["error_code"] == "INVALID_PATH", (bad, err)
    assert "link-suite" not in tool_settings.read_paths()

    outside = tmp_path / "outside"
    write_pack_from_legacy(outside, {
        "schema_version": 1, "name": "evil-pack", "version": "1.0", "label": "Evil", "summary": "x",
        "family": ["utility"], "default_binary": "/bin/true", "supported_input_extensions": [".fasta"],
        "expected_output_patterns": ["*.out"],
        "params": [{"name": "t", "type": "int", "default": 1, "primary": True, "description": "t"}],
        "command": {"param_style": "openms", "inputs": [{"role": "database", "flag": "-i", "extensions": [".fasta"]}],
                    "output": {"flag": "-o", "name": "a.out"}},
    }, suite="evil-pack")
    drafts = ws / ".msryzen" / "toolpacks"
    drafts.mkdir(parents=True)
    (drafts / "evil-link").symlink_to(outside / "evil-pack")
    for bad in ("../outside/evil-pack", ".msryzen/toolpacks/evil-link"):
        res = await _invoke(adapter, {"action": "register", "path": bad})
        assert res["error_code"] == "PATH_OUT_OF_SCOPE", (bad, res)


def _fetch_suite(suite_id: str, payload_sha: str, version: str = "1.0.0") -> str:
    url = f"https://downloads.example.org/{suite_id}-{version}.zip"
    _write_suite(suite_id, version=version, platform={"source": "fetch", "url": url,
                                                      "file": f"{suite_id}-{version}.zip", "sha256": payload_sha})
    return url


class _Resp:
    def __init__(self, body: bytes, gate: threading.Event | None = None, entered: threading.Event | None = None):
        self._buf, self._gate, self._entered = io.BytesIO(body), gate, entered

    def read(self, n: int = -1) -> bytes:
        if self._entered is not None:
            self._entered.set()
            assert self._gate is not None and self._gate.wait(timeout=5.0)
        return self._buf.read(n)

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_a: object) -> None:
        self._buf.close()


@pytest.mark.asyncio
async def test_attack_2_sha256_mismatch_fails_closed_and_leaves_nothing_behind(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    good, bad = _zip({"bin/demo": b"ok\n"}), _zip({"bin/demo": b"tampered\n"})
    _fetch_suite("fetch-suite", _sha256(good))
    monkeypatch.setattr(toolpack_acquire, "_open_download_stream", lambda _url: _Resp(bad))
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        sub = await _invoke(adapter, {"action": "acquire", "suite": "fetch-suite"})
        assert sub["kind"] == "toolpack_acquire_submitted", sub
        snap = await _wait(mgr, sub["data"]["task_id"], _TERMINAL)
    assert (snap.status, snap.error_code) == ("failed", "SHA256_MISMATCH"), snap
    root = _tools_root(tmp_path)
    assert not (root / "fetch-suite").exists()
    assert [p.name for p in root.iterdir() if p.name.startswith(".acquire-stage-")] == []


@pytest.mark.asyncio
async def test_attack_3_two_acquisitions_of_one_suite_version_only_one_runs(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _zip({"bin/race-suite": b"#!/bin/sh\n"})
    _fetch_suite("race-suite", _sha256(payload), version="3.1.0")
    entered, gate = threading.Event(), threading.Event()
    monkeypatch.setattr(toolpack_acquire, "_open_download_stream", lambda _url: _Resp(payload, gate, entered))
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        first = await _invoke(adapter, {"action": "acquire", "suite": "race-suite"})
        assert await asyncio.to_thread(entered.wait, 3.0)
        second, third = await asyncio.gather(_invoke(adapter, {"action": "acquire", "suite": "race-suite"}),
                                             _invoke(adapter, {"action": "acquire", "suite": "race-suite"}))
        assert second["error_code"] == third["error_code"] == "ACQUIRE_IN_PROGRESS", (second, third)
        gate.set()
        snap = await _wait(mgr, first["data"]["task_id"], _TERMINAL)
        assert snap.status == "completed", snap
        assert len(await mgr.list_tasks_async()) == 1
    assert (_tools_root(tmp_path) / "race-suite" / "3.1.0" / "payload" / "bin" / "race-suite").is_file()


@pytest.mark.asyncio
async def test_attack_4_builtin_packs_cannot_be_removed_but_user_packs_can(
    adapter: AgentAdapter, ws: Path,
) -> None:
    builtin = sorted(registry.view(str(ws)).tools)[0]
    res = await _invoke(adapter, {"action": "remove", "tool": builtin})
    assert res["error_code"] == "TOOLPACK_BUILTIN_READ_ONLY", res
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"action": "remove", "tool": builtin}, "t-p5c", "tc-rm")
    assert card is None and err["error_code"] == "TOOLPACK_BUILTIN_READ_ONLY"

    suite_dir = _write_suite("gone-suite")
    card, err = await approval.build_register_toolpack_approval(
        adapter, {"action": "remove", "suite": "gone-suite"}, "t-p5c", "tc-rm2")
    assert err is None and card["toolpack"]["path"] == str(suite_dir), err
    assert len(card["toolpack"]["sha256"]) == 64
    done = await _invoke(adapter, {"action": "remove", "suite": "gone-suite"})
    assert done["kind"] == "toolpack_removed" and not suite_dir.exists(), done


def _manual_suite() -> None:
    _write_suite("manual-suite", version="4.0.0", platform={"source": "manual"},
                 license_entry={"spdx": "proprietary", "redistributable": False},
                 acquire={"file": "manual-suite-4.0.0.zip", "sha256": _sha256(_zip({"bin/manual-suite": b"x"})),
                          "url": "https://vendor.example.org/download",
                          "instructions": "Sign in to the vendor portal and download the archive.",
                          "terms_url": "https://vendor.example.org/license"})


@pytest.mark.asyncio
async def test_attack_5_awaiting_user_survives_restart_and_cancel_sends_no_further_notice(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _manual_suite()
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        sub = await _invoke(adapter, {"action": "acquire", "suite": "manual-suite"})
        task_id = sub["data"]["task_id"]
        snap = await _wait(mgr, task_id, {"awaiting_user"})
        assert snap.status == "awaiting_user" and snap.awaiting_payload["download_url"], snap

        restarted = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: restarted)
        assert await restarted.reconcile_on_startup(db) == []
        assert (await restarted.get_async(task_id)).status == "awaiting_user"
        cat = await _invoke(adapter, {"action": "catalog", "suite": "manual-suite"})
        assert cat["data"]["items"][0]["state"] == "awaiting_user", cat

        async with db.read() as conn:
            pending = await wake_outbox.pending(conn, thread_id="t-p5c")
        assert [r["event"] for r in pending] == ["tool_acquire_awaiting_user"]
        async with db.write() as tx:
            await wake_outbox.mark_delivered(tx, pending[0]["notice_id"], "run")
        assert (await restarted.cancel_async(task_id)).status == "cancelled"
        async with db.read() as conn:
            assert await wake_outbox.pending(conn, thread_id="t-p5c") == []
            assert (await tool_tasks_repo.get(conn, task_id))["status"] == "cancelled"
        again = await _invoke(adapter, {"action": "acquire", "suite": "manual-suite", "task_id": task_id,
                                        "archive_path": str(tmp_path / "x.zip")})
        assert again["error_code"] == "TASK_NOT_RESUMABLE", again


@pytest.mark.parametrize("event", ["tool_acquire_completed", "tool_acquire_failed", "tool_acquire_awaiting_user"])
@pytest.mark.parametrize("lang", ["zh", "en"])
def test_acquisition_notices_are_formal_templates_that_name_no_tool(event: str, lang: str) -> None:
    msg = wake.render_wake_message(
        wake.WakePlan(deliver="run", mode="continue"),
        {"event": event, "job_kind": "tool_acquire", "task_id": "tool-1", "status": "failed",
         "targets": ["some-suite@1.0"]}, lang=lang, objective=None)
    head = msg["content"].split("\n")[1]
    assert head == wake.tool_acquire_notice(event, lang)
    assert "TODO" not in msg["content"] and "some-suite" not in head


@pytest.mark.asyncio
async def test_manual_task_resumes_with_the_users_file_and_installs_it(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _manual_suite()
    archive = tmp_path / "downloads" / "manual-suite-4.0.0.zip"
    archive.parent.mkdir()
    archive.write_bytes(_zip({"bin/manual-suite": b"x"}))
    async with await open_state(tmp_path / "state") as db:
        mgr = ToolTaskManager(db=db)
        monkeypatch.setattr(toolpack_acquire, "task_manager", lambda: mgr)
        task_id = (await _invoke(adapter, {"action": "acquire", "suite": "manual-suite"}))["data"]["task_id"]
        await _wait(mgr, task_id, {"awaiting_user"})
        res = await _invoke(adapter, {"action": "acquire", "suite": "manual-suite", "task_id": task_id,
                                      "archive_path": str(archive)})
        assert res["kind"] == "toolpack_acquire_submitted", res
        snap = await _wait(mgr, task_id, _TERMINAL)
    assert snap.status == "completed" and snap.attempt == 2, snap
    assert (_tools_root(tmp_path) / "manual-suite" / "4.0.0" / "payload" / "bin" / "manual-suite").is_file()


@pytest.mark.asyncio
async def test_attack_6_network_only_after_approval_and_cards_show_full_fields(
    adapter: AgentAdapter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sha = _sha256(b"anything")
    url = _fetch_suite("net-suite", sha)
    calls: list[str] = []
    monkeypatch.setattr(toolpack_acquire, "_open_download_stream", lambda u: calls.append(u) or _Resp(b""))

    plan = await _invoke(adapter, {"action": "plan", "suite": "net-suite"})
    assert (plan["data"]["needs_network"], plan["data"]["url"], plan["data"]["sha256"]) == (True, url, sha)
    args = {"action": "acquire", "suite": "net-suite"}
    dec = permissions.decide("register_toolpack", args, {"approval_mode": "auto"}, workspace_root=str(tmp_path))
    assert (dec.behavior, dec.code) == ("ask", "every_call")
    card, err = await approval.build_register_toolpack_approval(adapter, args, "t-p5c", "tc-acq")
    assert err is None, err
    tp = card["toolpack"]
    assert (tp["operation"], tp["source"], tp["source_url"], tp["sha256"], tp["needs_network"]) == (
        "acquire", "fetch", url, sha, True)
    assert tp["target_path"] == str(_tools_root(tmp_path) / "net-suite" / "1.0.0")
    assert calls == []

    assert toolpack_check.approval_args_match(card, args, dict(args))
    assert not toolpack_check.approval_args_match(card, {**args, "action": "remove"}, {**args, "action": "remove"})
