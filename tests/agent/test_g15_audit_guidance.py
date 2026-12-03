"""Completion audits must explain recovered LOST work without starting it again."""
import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from blockbuster import blockbuster_ctx

from tests.agent.test_adapter_tree_context import (  # noqa: F401
    _lost, _n, _seed2, adapter, store,
)
from tests.agent.test_goal import _Client, _SDK, _call, _isolated  # noqa: F401
from topdown_agent.agent import goal as goal_mode


@pytest.mark.parametrize("lost_tab,retry_tab", [
    ("tab-20ppm", "tab-5ppm"), ("tab-20ppm", None), (None, None),
])
async def test_unrelated_same_step_does_not_supersede_lost_work(
    adapter, store, lost_tab, retry_tab,
):
    await _seed2(store, "t-tabs",
                 _n("lost20pp", "msfragger-closed", "FAILED", "10:00:00",
                    error_code="LOST", params={"precursor_mass_lower": -20},
                    metadata={"workflow_step_id": "search", "tab_id": lost_tab}),
                 _n("done5ppm", "msfragger-closed", "COMPLETED", "11:00:00",
                    params={"precursor_mass_lower": -5},
                    metadata={"workflow_step_id": "search", "tab_id": retry_tab}))
    with blockbuster_ctx():
        block = await adapter.build_unresolved_failures_block("t-tabs", restart_only=True)
    assert "lost20pp" in block
    assert "尚未接替（仍需重跑或向用户说明）" in block
    assert "无需重跑" not in block and "done5ppm" not in block


async def test_recovered_interruption_distrust_applies_only_to_lost_node(adapter, store):
    await _seed2(store, "t-recovered", _lost(), replace(
        _n("redo0002", "maxquant", "COMPLETED", "11:00:00",
           metadata={"workflow_step_id": "search", "forked_from": "lost0001"}),
        job_group_id="rerun-group"))
    block = await adapter.build_unresolved_failures_block("t-recovered", restart_only=True)
    line = next(line for line in block.splitlines() if line.startswith("- node lost0001 "))
    sentences = line.split("。")

    assert [s for s in sentences if "不可信" in s] == [
        "- node lost0001 (maxquant) 被重启中断，其产物不可信",
    ]
    successor_sentence = next(s for s in sentences if "后续重试链" in s)
    assert "已被成功运行 rerun-group 取代" in successor_sentence
    assert "redo0002 COMPLETED" in successor_sentence
    assert "可直接使用" in successor_sentence
    assert "结果可直接使用，无需重跑或复制输入绕开复用" in successor_sentence


@pytest.mark.parametrize("retry_status", ["COMPLETED", "RUNNING", "FAILED"])
async def test_claim_triggers_platform_verification_without_audit_turn(
    adapter, store, monkeypatch, retry_status,
):
    tid = "thread-1"
    await _seed2(store, tid, _lost(), replace(
        _n("redo0002", "maxquant", retry_status, "11:00:00",
           metadata={"workflow_step_id": "search", "forked_from": "lost0001"}),
        job_group_id="rerun-group"))
    # Even when earlier replies disclosed the interruption, platform verification
    # still resolves the claim directly without launching an audit model turn.
    disclosed = await adapter.build_unresolved_failures_block(tid, {"lost0001"})
    assert "本任务中被后端重启中断的步骤" not in disclosed
    from topdown_agent.agent import goal_controller, goal_ledger, goal_verify

    monkeypatch.setattr(goal_controller, "_adapter_provider", lambda: adapter)
    monkeypatch.setattr(goal_ledger, "_runs_pending", AsyncMock(return_value=False))
    await asyncio.to_thread(goal_mode.create, tid, "run search and compare results")
    await store.create_run(
        run_id="r-ev", thread_id=tid, panel="top-down", tab_id="t1", job_group_id="g-ev", plan={},
    )
    await store.finish_run("r-ev", aggregate_status="COMPLETED")
    await _call(
        "update_goal",
        action="set_requirements",
        requirements=[
            {
                "excerpt": "run search", "source": "objective",
                "check_kind": "run", "acceptance": "search done",
            },
            {
                "excerpt": "compare results", "source": "objective",
                "check_kind": "judgment", "acceptance": "results compared",
            },
        ],
    )
    receipt = await _call(
        "update_goal",
        action="claim",
        requirements=[
            {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "r-ev"}]},
            {
                "id": "R2", "outcome": "met",
                "evidence": [{"kind": "judgment", "text": "compared with recovery details", "refs": ["R1#0"]}],
            },
        ],
        note="ready",
    )
    from topdown_agent.agent import goal_store

    assert receipt["ok"], receipt
    goal = goal_mode.load(tid)
    db = await asyncio.to_thread(goal_store._database)
    with blockbuster_ctx():
        await goal_verify.verify_and_apply_pending_claim(
            db, goal_id=goal["goal_id"], workspace=adapter._workspace_root,
        )
    updated = goal_mode.load(tid)
    assert updated["status"] == "waiting_user"
    assert updated["wait_kind"] == "confirm_closure"
    assert updated["wait_params"]["proposed_label"] == "complete"
    restart_block = await adapter.build_unresolved_failures_block(tid, restart_only=True)
    assert "lost0001" in restart_block and "redo0002" in restart_block
