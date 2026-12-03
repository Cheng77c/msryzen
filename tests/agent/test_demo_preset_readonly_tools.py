"""Copied preset workspaces use ordinary W2b overwrite judgement instead of preset read-only rules."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from topdown_agent import workspace as workspace_mod
from topdown_agent.agent import bash_rules, goal, permissions
from topdown_agent.agent.tools.bash_ops import run_sandboxed
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.runtime import demo_presets
from topdown_agent.workspace.paths import classify, resolve_user_path


def _state(mode: str = "auto", **kw) -> dict:
    base = {
        "approval_mode": mode,
        "approved_categories": [],
        "elevated_paths": [],
    }
    base.update(kw)
    return base


def _get(tools, name: str):
    for tool in tools:
        if tool.name == name:
            return tool
    raise AssertionError(f"tool {name!r} not found")


def _create_preset_workspace(tmp_path: Path, monkeypatch) -> tuple[Path, Path]:
    source = tmp_path / "preset_source"
    (source / "db").mkdir(parents=True)
    (source / "data").mkdir(parents=True)
    (source / "sample.txt").write_text("original\n", encoding="utf-8")
    (source / "db" / "ref.fasta").write_text(">p1\nMSEQ\n", encoding="utf-8")
    (source / "data" / "raw.mzML").write_text("<mzML/>", encoding="utf-8")

    cfg_path = tmp_path / "presets.json"
    cfg_path.write_text(json.dumps({
        "workspace_root": str(tmp_path / "sessions"),
        "max_concurrent": 1,
        "presets": [{
            "id": "synthetic-preset",
            "title": {"zh": "合成预设", "en": "Synthetic preset"},
            "description": {"zh": "测试预设", "en": "Test preset"},
            "duration_minutes": 1,
            "workspace": str(source),
            "prompt_file": str(source / "sample.txt"),
        }],
    }), encoding="utf-8")
    monkeypatch.setenv("STUDIO_DEMO_PRESETS", str(cfg_path))
    cfg = demo_presets.load_config()
    ws = demo_presets.copy_workspace(cfg, cfg.presets[0], str(uuid4()))
    return source, ws


@pytest.mark.parametrize("mode", ["auto", "interactive"])
@pytest.mark.parametrize("tool,args,target_rel", [
    ("write_file", {"file_path": "sample.txt", "text": "x"}, "sample.txt"),
    ("write_file", {"file_path": "db/ref.fasta", "text": "x"}, "db/ref.fasta"),
    ("edit_file", {"file_path": "db/ref.fasta", "old_string": "MSEQ", "new_string": "NEW"}, "db/ref.fasta"),
    ("copy_file", {"source_path": "sample.txt", "destination_path": "db/ref.fasta"}, "db/ref.fasta"),
    ("convert_library", {"action": "start", "source_path": "db/ref.fasta", "output_path": "db/ref.fasta"},
     "db/ref.fasta"),
])
def test_existing_preset_files_follow_normal_overwrite_judgement(
        tmp_path: Path, monkeypatch, mode: str, tool: str, args: dict, target_rel: str) -> None:
    _, ws = _create_preset_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    assert not (ws / ".preset-readonly.json").exists()
    assert not hasattr(permissions, "_preset_readonly_denial")
    assert not hasattr(workspace_mod, "check_preset_writable")

    d = permissions.decide(tool, args, _state(mode), workspace_root=str(ws), thread_id="session")
    assert (d.behavior, d.code, d.category) == ("ask", "overwrite_file", f"overwrite:{target_rel}")

    granted = permissions.decide(
        tool, args, _state(mode, approved_categories=[f"overwrite:{target_rel}"]),
        workspace_root=str(ws), thread_id="session",
    )
    assert granted.behavior == "allow"


def test_new_paths_inside_preset_subdirs_and_bash_overwrite_follow_normal_rules(
        tmp_path: Path, monkeypatch) -> None:
    _, ws = _create_preset_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)

    for tool, args in (
        ("write_file", {"file_path": "db/new_nested/extra.fasta", "text": "x"}),
        ("ptm_lookup", {"op": "protocol", "scenario": "histone", "output_path": "db/ptm.txt"}),
        ("uniprot_search", {"query": "TP53", "output_path": "data/uniprot.fasta"}),
        ("convert_library", {"source_path": "db/ref.fasta", "output_path": "db/out.tsv"}),
    ):
        d = permissions.decide(tool, args, _state("auto"), workspace_root=str(ws), thread_id="session")
        assert d.behavior == "allow", (tool, args, d)

    bash_ow = permissions.decide(
        "bash", {"commands": "printf hacked > db/ref.fasta"},
        _state("auto"), workspace_root=str(ws), thread_id="session",
    )
    assert (bash_ow.behavior, bash_ow.code) == ("ask", "bash_overwrite")


@pytest.mark.asyncio
async def test_file_tools_write_preset_paths_and_record_into_w2b_ledger(
        tmp_path: Path, monkeypatch, file_workspace) -> None:
    source, ws = _create_preset_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(goal, "is_demo", lambda _tid: False)
    adapter = _build_adapter(ws)
    config = await file_workspace(adapter)
    tid = config["configurable"]["thread_id"]
    context = await adapter.path_context(tid)

    assert classify("db/ref.fasta", context, purpose="write") == (ws / "db" / "ref.fasta").resolve()
    resolved_new = await resolve_user_path("db/new.fasta", context, purpose="write")
    assert resolved_new.host == (ws / "db" / "new.fasta").resolve()

    tools = build_file_tools(adapter)
    write_file = _get(tools, "write_file").with_config(config)
    edit_file = _get(tools, "edit_file").with_config(config)
    file_delete = _get(tools, "file_delete").with_config(config)

    res = await write_file.ainvoke({"file_path": "db/new.fasta", "text": "created\n"})
    assert "File written successfully" in res, res
    # Session write is recorded in W2b ledger, so re-writing db/new.fasta does not ask overwrite_file.
    d_agent = permissions.decide(
        "write_file", {"file_path": "db/new.fasta", "text": "updated\n"},
        _state("auto"), workspace_root=str(ws), thread_id=tid,
    )
    assert d_agent.behavior == "allow"

    assert "File written successfully" in await write_file.ainvoke({"file_path": "sample.txt", "text": "local\n"})
    assert "Edited" in await edit_file.ainvoke({"file_path": "db/ref.fasta", "old_string": "MSEQ", "new_string": "OK"})
    assert "Deleted" in await file_delete.ainvoke({"file_path": "data/raw.mzML"})

    assert (source / "sample.txt").read_text(encoding="utf-8") == "original\n"
    assert (source / "db" / "ref.fasta").read_text(encoding="utf-8") == ">p1\nMSEQ\n"
    assert (source / "data" / "raw.mzML").exists()
    demo_presets.remove_created_workspace(ws, ws.lstat())
    assert not ws.exists()


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")
async def test_bash_sandbox_allows_preset_writes_without_touching_source(tmp_path: Path, monkeypatch) -> None:
    source, ws = _create_preset_workspace(tmp_path, monkeypatch)
    out = await run_sandboxed("printf ok > db/ref.fasta && echo WRITTEN", workspace=str(ws), timeout_s=30)
    assert "WRITTEN" in out, out
    assert (ws / "db" / "ref.fasta").read_text(encoding="utf-8") == "ok"
    assert (source / "db" / "ref.fasta").read_text(encoding="utf-8") == ">p1\nMSEQ\n"


def _build_adapter(workspace_root: Path):
    from topdown_agent.agent.adapter import AgentAdapter

    return AgentAdapter(
        job_manager=Mock(),
        tool_service=Mock(),
        workspace_root=workspace_root,
        resolver=None,
    )
