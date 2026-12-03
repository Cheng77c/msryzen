from __future__ import annotations

import asyncio
import json

import pytest

from tests.agent.test_edit_workflow import TID, _edit, _tool, adapter
from topdown_agent.agent import goal
from topdown_agent.runtime import sample_manifest as sm
from tests.helpers.state import make_thread_store, state_env


@pytest.fixture(autouse=True)
def goal_directory(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)


@pytest.mark.asyncio
async def test_demo_goal_without_a_registered_copy_behaves_as_ordinary(tmp_path):
    threads = await make_thread_store(tmp_path)    # the real schema, with no demo session in it
    await threads.close()
    await asyncio.to_thread(goal.create, "demo-thread", "complete the demonstration", demo=True)
    await asyncio.to_thread(goal.create, "ordinary-goal", "complete the task")
    assert goal.is_demo("demo-thread") is False
    cases = [
        ("high_risk_auto", {"tool": "run_workflow", "args": {"action": "start"}}),
        ("destructive", {"tool": "file_delete", "args": {"file_path": "x"}}),
        ("high_risk_auto", {"tool": "python_kernel", "args": {"code": "pass"}}),
        ("bash_command", {"tool": "bash", "code_args": {"rules": ["rm"]}}),
        ("bash_command", {"tool": "bash", "code_args": {"rules": ["interpreter-script"]}}),
    ]
    assert goal.review_ask("ordinary-goal", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"action": "start"}) == "approve"
    for code, options in cases:
        assert goal.review_ask("demo-thread", code, unsandboxed=False, **options) == goal.review_ask(
            "ordinary-goal", code, unsandboxed=False, **options)
    assert goal.review_ask("ordinary-thread", "high_risk_auto", unsandboxed=False,
                           tool="run_workflow", args={"action": "start"}) is None


@pytest.mark.asyncio
async def test_demo_confirms_each_latest_sample_manifest_with_a_visible_note(adapter, tmp_path, monkeypatch):

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    threads = await make_thread_store(tmp_path)
    await threads.set_workspace(TID, str(tmp_path))
    await threads.mark_demo(TID, str(tmp_path))
    await threads.close()
    await asyncio.to_thread(goal.create, TID, "complete the demonstration", demo=True)
    first = await _edit(adapter, [{"op": "propose_samples", "name": "synthetic",
                                   "rows": [{"file": "one.mzML"}]}])
    assert first["ok"], first
    record = first["data"]["applied"][0]
    assert record["status"] == "confirmed"
    assert "演示模式已自动确认样本清单" in record["note"]
    second = await _edit(adapter, [{"op": "propose_samples", "name": "synthetic",
                                    "rows": [{"file": "two.mzML"}]}])
    record = second["data"]["applied"][0]
    assert record["version"] == 2 and record["status"] == "confirmed"
    version = await sm.get_version(adapter._jm._store, record["manifest_id"], 2)
    assert version["status"] == "confirmed"
    await asyncio.to_thread(goal.delete, TID)
    result = await _edit(adapter, [{"op": "propose_samples", "name": "after-goal",
                                    "rows": [{"file": "one.mzML"}]}])
    assert result["ok"], result
    assert result["data"]["applied"][0]["status"] == "confirmed"
    ordinary = json.loads(await _tool(adapter, "edit_workflow").ainvoke(
        {"ops": [{"op": "propose_samples", "name": "ordinary", "rows": [{"file": "one.mzML"}]}]},
        {"configurable": {"thread_id": "ordinary-thread"}},
    ))
    assert ordinary["ok"], ordinary
    assert ordinary["data"]["applied"][0]["status"] == "proposed"


@pytest.mark.asyncio
async def test_demo_identity_survives_goal_removal(adapter, tmp_path, monkeypatch):

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    threads = await make_thread_store(tmp_path)
    try:
        await threads.set_workspace(TID, str(tmp_path))
        await threads.mark_demo(TID, str(tmp_path))
        result = await _edit(adapter, [{"op": "propose_samples", "name": "still-demo",
                                        "rows": [{"file": "one.mzML"}]}])
        assert result["data"]["applied"][0]["status"] == "confirmed"
        assert goal.review_ask(TID, "high_risk_auto", unsandboxed=False,
                               tool="run_workflow", args={"action": "start"},
                               workspace_root=str(tmp_path)) == "approve"
        assert goal.review_ask(TID, "destructive", unsandboxed=False,
                               tool="file_delete", args={"file_path": "x"},
                               workspace_root=str(tmp_path)) == "approve"
        await asyncio.to_thread(goal.create, TID, "another objective")
        assert goal.review_ask(TID, "high_risk_auto", unsandboxed=False,
                               tool="python_kernel", args={"code": "pass"},
                               workspace_root=str(tmp_path)) == "approve"
    finally:
        await threads.close()


@pytest.mark.asyncio
async def test_a_user_confirmed_manifest_is_not_attributed_to_demo(adapter, tmp_path):
    from topdown_agent.path_bounds import path_key

    await sm.create_manifest(adapter._jm._store, project_key=path_key(tmp_path.resolve()),
                             name="user-list", rows=[{"file": "one.mzML"}], origin="user", actor="user")
    await asyncio.to_thread(goal.create, TID, "complete the demonstration", demo=True)
    result = await _edit(adapter, [{"op": "propose_samples", "name": "user-list",
                                    "rows": [{"file": "one.mzML"}]}])
    record = result["data"]["applied"][0]
    assert record["status"] == "confirmed"
    assert not record.get("auto_confirmed_demo", False)


@pytest.mark.asyncio
async def test_demo_identity_supports_a_relative_state_dir(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir()
    threads = await make_thread_store(tmp_path)
    try:
        await threads.set_workspace(TID, str(tmp_path))
        await threads.mark_demo(TID, str(tmp_path))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("STUDIO_STATE_DIR", "state")
        assert goal.is_demo(TID)
    finally:
        await threads.close()
