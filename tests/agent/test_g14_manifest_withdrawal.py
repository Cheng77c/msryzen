"""G14: an accidental proposal must not strand an unattended goal."""
from __future__ import annotations

import asyncio
import json

import pytest
from pydantic import ValidationError

from tests.agent.test_run_workflow import CFG, TID, _edit, _run, _tool, adapter  # noqa: F401
from tests.helpers.state import state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.path_bounds import path_key
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime.plan_run import RunRequest, plan_run


@pytest.fixture(autouse=True)
def goal(tmp_path, monkeypatch):
    from topdown_agent.agent import goal_ledger

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    goal_mode.create(TID, "Compare sampleA and sampleB using their filenames")
    goal_ledger._freeze_sync(TID, [{
        "excerpt": "Compare sampleA and sampleB", "source": "objective",
        "check_kind": "run", "acceptance": "samples compared",
    }])


async def _proposal(adapter, tmp_path):
    files = [tmp_path / f"{name}.mzML" for name in ("sampleA", "sampleB")]
    for path in files:
        path.write_text("<mzML></mzML>")
    env = await _edit(adapter, [
        {"op": "add_step", "step_id": "convert", "tool": "msconvert"},
        {"op": "propose_samples", "name": "samples", "files": [str(p) for p in files]},
    ])
    assert env["ok"], env
    return env["data"]["applied"][1], env["data"]["tab_id"], files


def _withdraw(rec):
    return {"op": "withdraw_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]}


async def test_accidental_proposal_can_be_withdrawn_and_run_again(adapter, tmp_path, monkeypatch):
    rec, tab, files = await _proposal(adapter, tmp_path)
    held = await _run(adapter, action="start", tab_id=tab, datasets=[str(p) for p in files])
    assert not held["ok"] and "SAMPLES_UNCONFIRMED" in held["message"], held

    withdrawn = await _edit(adapter, [_withdraw(rec)], tab_id=tab)
    assert withdrawn["ok"], withdrawn
    stored = await sm.get_version(adapter._jm._store, rec["manifest_id"], rec["version"])
    assert stored["status"] == sm.DISCARDED and stored["decided_by"] == "agent"
    from topdown_agent.agent import goal_controller

    async with adapter._jm._store.database.read() as conn:
        assert await goal_controller.pending_manifest_names_ro(conn, tmp_path) == []
    plan = await plan_run(adapter, RunRequest(
        thread_id=TID, steps=[{"step_id": "convert", "tool": "msconvert"}],
        raw_paths=[str(p) for p in files]), submitting=True)
    assert plan.valid, plan.codes()


@pytest.mark.parametrize("active", [True, False])
async def test_goal_receipt_explains_the_exception_and_withdrawal(adapter, tmp_path, active):
    if not active:
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user paused")
    rec, _, _ = await _proposal(adapter, tmp_path)
    note = rec["note"]
    assert "。。" not in note
    if active:
        assert all(s in note for s in ("目标模式", "文件名", "不提交清单", "withdraw_samples")), note
    else:
        assert "待用户在样本清单界面确认或放弃；确认或放弃前，引用该清单的任何运行（不论是否按样本展开）都会被拒绝，助手发起的运行读取清单所列文件时也会被拒绝" in note
        assert "withdraw_samples" not in note


@pytest.mark.parametrize("tool", ["run_workflow", "start_autosearch"])
@pytest.mark.parametrize("active", [True, False])
async def test_rejection_points_to_withdrawal_without_allowing_a_different_workflow(
        adapter, tmp_path, monkeypatch, tool, active):
    if not active:
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user paused")
    rec, tab, files = await _proposal(adapter, tmp_path)
    if tool == "run_workflow":
        held = await _run(adapter, action="start", tab_id=tab, datasets=[str(p) for p in files])
    else:
        import topdown_agent.runtime.experimentalist.agent_bridge as bridge
        monkeypatch.setattr(bridge, "SweepManager", lambda *a, **k: object())
        held = json.loads(await _tool(adapter, tool).ainvoke(
            {"fasta_path": str(tmp_path / "db.fasta"), "goal_value": 1.0,
             "mzml_path": str(files[0])}, CFG))
    assert not held["ok"] and "SAMPLES_UNCONFIRMED" in json.dumps(held), held
    if active:
        assert "withdraw_samples" in held["message"] and rec["manifest_id"] in held["message"], held
    else:
        assert "withdraw_samples" not in held["message"]
    assert "不要换一个流程绕过确认" in held["message"]


@pytest.mark.parametrize("tool", ["run_workflow", "start_autosearch"])
async def test_rejection_keeps_withdrawal_guidance_under_blockbuster(
        adapter, tmp_path, monkeypatch, tool):
    from blockbuster import blockbuster_ctx

    rec, tab, files = await _proposal(adapter, tmp_path)
    if tool == "run_workflow":
        args = {"action": "start", "tab_id": tab, "datasets": [str(p) for p in files]}
    else:
        import topdown_agent.runtime.experimentalist.agent_bridge as bridge
        monkeypatch.setattr(bridge, "SweepManager", lambda *a, **k: object())
        args = {"fasta_path": str(tmp_path / "db.fasta"), "goal_value": 1.0,
                "mzml_path": str(files[0])}
    entry = _tool(adapter, tool)
    with blockbuster_ctx():
        held = json.loads(await entry.ainvoke(args, CFG))

    assert not held["ok"] and "SAMPLES_UNCONFIRMED" in json.dumps(held), held
    assert "withdraw_samples" in held["message"] and rec["manifest_id"] in held["message"], held
    assert "不要换一个流程绕过确认" in held["message"]


@pytest.mark.parametrize("case", ["confirmed", "user", "import", "not_goal", "other_project"])
async def test_withdrawal_leaves_user_decisions_and_other_projects_untouched(adapter, tmp_path, case):
    store = adapter._jm._store
    rec, tab, _ = await _proposal(adapter, tmp_path)
    if case == "confirmed":
        await sm.decide(store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
    elif case in ("user", "import", "other_project"):
        rec = await sm.create_manifest(
            store, project_key=path_key(tmp_path / "other" if case == "other_project" else tmp_path),
            name=case, rows=[{"file": "sampleA.mzML"}],
            origin="agent" if case == "other_project" else case)
    elif case == "not_goal":
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user paused")
    before = await sm.get_version(store, rec["manifest_id"], rec["version"])
    doc = await store.get_graph_doc(TID)
    env = await _edit(adapter, [_withdraw(rec)], tab_id=tab)
    assert not env["ok"], env
    assert await sm.get_version(store, rec["manifest_id"], rec["version"]) == before
    assert await store.get_graph_doc(TID) == doc


async def test_invalid_batch_does_not_withdraw_or_release_another_pending_version(adapter, tmp_path):
    rec, tab, files = await _proposal(adapter, tmp_path)
    store = adapter._jm._store
    newer = await sm.propose(store, project_key=path_key(tmp_path), name="samples",
                             rows=[{"file": str(files[0]), "experiment": "A"}])
    bad_op_batch = [_withdraw(rec), {"op": "not_an_op"}]
    with pytest.raises(ValidationError):
        await _edit(adapter, bad_op_batch, tab_id=tab)
    assert {v["version"] for v in await sm.pending_versions(store, path_key(tmp_path))} == {1, 2}
    env = json.loads(await _tool(adapter, "edit_workflow").coroutine(
        ops=bad_op_batch, tab_id=tab, config=CFG,
    ))
    assert not env["ok"]
    assert {v["version"] for v in await sm.pending_versions(store, path_key(tmp_path))} == {1, 2}
    env = await _edit(adapter, [_withdraw(rec), {"op": "remove_step", "step_id": "no_such_step"}], tab_id=tab)
    assert not env["ok"]
    assert {v["version"] for v in await sm.pending_versions(store, path_key(tmp_path))} == {1, 2}
    env = await _edit(adapter, [_withdraw(rec)], tab_id=tab)
    assert env["ok"], env
    assert [v["version"] for v in await sm.pending_versions(store, path_key(tmp_path))] == [newer["version"]]
    held = await _run(adapter, action="start", tab_id=tab, datasets=[str(files[0])])
    assert not held["ok"] and "SAMPLES_UNCONFIRMED" in held["message"]


async def test_agent_cannot_use_the_decision_writer_to_confirm(adapter, tmp_path):
    rec, _, _ = await _proposal(adapter, tmp_path)
    with pytest.raises(sm.ManifestError):
        await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"],
                        to=sm.CONFIRMED, actor="agent")


@pytest.mark.parametrize("origin", ["user", "import"])
async def test_even_a_pending_user_version_cannot_be_withdrawn(adapter, tmp_path, origin):
    rec, tab, _ = await _proposal(adapter, tmp_path)
    store = adapter._jm._store
    # Public user writes are already confirmed; also protect pending records at the storage boundary.
    async with store.transaction() as db:
        await db.execute(
            "INSERT INTO sample_manifest_versions "
            "(manifest_id, version, status, origin, rows_json, plexes_json, content_hash, created_at) "
            "SELECT manifest_id, 2, status, ?, rows_json, plexes_json, content_hash, created_at "
            "FROM sample_manifest_versions WHERE manifest_id = ? AND version = 1",
            (origin, rec["manifest_id"]))
    rec = {**rec, "version": 2}
    env = await _edit(adapter, [_withdraw(rec)], tab_id=tab)
    assert not env["ok"], env
    with pytest.raises(sm.ManifestError):
        await sm.decide(store, rec["manifest_id"], 2, to=sm.DISCARDED, actor="agent")
    assert (await sm.get_version(store, rec["manifest_id"], 2))["status"] == sm.PROPOSED


async def test_confirmation_racing_with_withdrawal_is_preserved(adapter, tmp_path, monkeypatch):
    rec, tab, _ = await _proposal(adapter, tmp_path)
    store = adapter._jm._store
    decide = sm.decide

    async def user_wins(*args, **kwargs):
        await decide(store, rec["manifest_id"], rec["version"], to=sm.CONFIRMED, actor="user")
        return await decide(*args, **kwargs)

    monkeypatch.setattr(sm, "decide", user_wins)
    env = await _edit(adapter, [_withdraw(rec)], tab_id=tab)
    assert env["ok"], env  # the graph edit committed; the failed side effect is in its receipt
    assert env["data"]["applied"][0]["status"] == "not_withdrawn", env
    stored = await sm.get_version(store, rec["manifest_id"], rec["version"])
    assert stored["status"] == sm.CONFIRMED and stored["decided_by"] == "user"
