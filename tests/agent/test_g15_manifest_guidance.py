"""A chat acknowledgement triggers a fresh manifest lookup, not a stale refusal."""
import json

import pytest
from blockbuster import blockbuster_ctx

from tests.agent.test_edit_workflow import CFG, TID, _tool, adapter  # noqa: F401
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime.plan_run import RunRequest, plan_run
from topdown_agent.service import binding  # noqa: F401 — load the static type table before blockbuster


async def _propose(adapter, tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path))
    for name in ("S1", "S2"):
        (tmp_path / f"{name}.mzML").write_text("<mzML></mzML>")
    tool = _tool(adapter)
    with blockbuster_ctx():
        receipt = json.loads(await tool.ainvoke({"ops": [
            {"op": "add_step", "tool": "msconvert", "step_id": "convert"},
            {"op": "propose_samples", "name": "samples", "files": ["S1.mzML", "S2.mzML"]},
        ]}, CFG))
    assert receipt["ok"], receipt
    return tool, receipt["data"]["tab_id"], receipt["data"]["applied"][1]


async def test_proposal_receipt_tells_the_agent_to_check_after_user_confirmation(
    adapter, tmp_path, monkeypatch,
):
    _, _, rec = await _propose(adapter, tmp_path, monkeypatch)
    assert rec["status"] == sm.PROPOSED
    note = rec["note"]
    for text in ("已确认", "请开始", "set_samples", "当前状态", "confirmed",
                 "run_workflow", "不要凭旧回执", "放弃前", "会被拒绝"):
        assert text in note


@pytest.mark.parametrize("confirmed", [False, True])
async def test_set_samples_reports_live_ui_confirmation_and_preserves_run_gate(
    adapter, tmp_path, monkeypatch, confirmed,
):
    tool, tab_id, rec = await _propose(adapter, tmp_path, monkeypatch)
    if confirmed:
        # UI confirmation happens after the agent received the proposed receipt.
        await sm.decide(adapter._jm._store, rec["manifest_id"], rec["version"],
                        to=sm.CONFIRMED, actor="user")
    with blockbuster_ctx():
        receipt = json.loads(await tool.ainvoke({"tab_id": tab_id, "ops": [
            {"op": "set_samples", "manifest_id": rec["manifest_id"], "version": rec["version"]},
            {"op": "set_map_over", "step_id": "convert", "map_over": "samples"},
        ]}, CFG))
        plan = await plan_run(adapter, RunRequest(thread_id=TID, tab_id=tab_id), submitting=True)
    assert receipt["ok"], receipt
    current = receipt["data"]["applied"][0]
    assert current["status"] == (sm.CONFIRMED if confirmed else sm.PROPOSED)
    if confirmed:
        assert "run_workflow" in current["note"] and "无需再次确认" in current["note"]
        assert plan.valid, plan.codes()
    else:
        assert "尚未由用户确认" in current["note"]
        assert current["latest_confirmed_version"] is None
        assert not plan.valid and "SAMPLES_UNCONFIRMED" in plan.codes()


@pytest.mark.parametrize("newer_proposal", [False, True])
async def test_set_samples_points_to_the_version_edited_and_confirmed_in_ui(
    adapter, tmp_path, monkeypatch, newer_proposal,
):
    tool, tab_id, rec = await _propose(adapter, tmp_path, monkeypatch)
    store = adapter._jm._store
    mid = rec["manifest_id"]
    original = await sm.get_version(store, mid, rec["version"])
    edited = await sm.create_version(store, mid, base_version=rec["version"],
                                     rows=[{**r, "condition": "edited"} for r in original["rows"]])
    assert edited["version"] == 2 and edited["status"] == sm.CONFIRMED
    if newer_proposal:
        await sm.create_version(store, mid, base_version=2, rows=original["rows"],
                                origin="agent", actor="agent")
    before = await sm.list_manifests(store, original["project_path"])
    versions = [await sm.get_version(store, mid, v)
                for v in range(1, before[0]["latest"]["version"] + 1)]
    with blockbuster_ctx():
        receipt = json.loads(await tool.ainvoke({"tab_id": tab_id, "ops": [
            {"op": "set_samples", "manifest_id": mid, "version": rec["version"]},
        ]}, CFG))
    assert receipt["ok"], receipt
    current = receipt["data"]["applied"][0]
    assert current["version"] == 1 and current["status"] == sm.PROPOSED
    assert current["latest_confirmed_version"] == 2
    assert "set_samples" in current["note"] and "version=2" in current["note"]
    assert await sm.list_manifests(store, original["project_path"]) == before
    assert [await sm.get_version(store, mid, v["version"]) for v in versions] == versions

    # The receipt allows an explicit switch to the user's confirmed version.
    with blockbuster_ctx():
        receipt = json.loads(await tool.ainvoke({"tab_id": tab_id, "ops": [
            {"op": "set_samples", "manifest_id": mid,
             "version": current["latest_confirmed_version"]},
            {"op": "set_map_over", "step_id": "convert", "map_over": "samples"},
        ]}, CFG))
        plan = await plan_run(adapter, RunRequest(thread_id=TID, tab_id=tab_id), submitting=True)
    assert receipt["ok"], receipt
    assert receipt["data"]["applied"][0]["status"] == sm.CONFIRMED
    assert plan.valid, plan.codes()
