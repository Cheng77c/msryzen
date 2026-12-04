"""P3-A4 / DEC-093 P4: the agent may retry failed samples on its own; leaving samples out is
asked of the user. The tool answers a waiting run as neither success nor failure."""
from __future__ import annotations

import json

import pytest

from topdown_agent.agent import permissions
from topdown_agent.runtime import run_table
from tests.runtime.test_group_cancel_and_tables import env  # noqa: F401
from tests.runtime.test_p3a4_adapter import _final, _ref, _running, _stub_second_pass

CFG = {"configurable": {"thread_id": "th"}}


@pytest.mark.parametrize("mode", ["auto", "interactive"])
def test_p4_retry_is_allowed_on_the_agents_own_exclude_asks_the_user(mode) -> None:
    state = {"approval_mode": mode}
    retry = permissions.decide("run_workflow", {"action": "retry_failed", "id": "g"}, state,
                               workspace_root=None)
    assert retry.behavior == "allow", retry
    excl = permissions.decide("run_workflow", {"action": "exclude_and_continue", "id": "g",
                                               "exclude": ["B"]}, state, workspace_root=None)
    assert excl.behavior == ("allow" if mode == "auto" else "ask"), excl


def test_the_exclusion_card_is_a_permission_card_not_a_run_card() -> None:
    import asyncio
    from topdown_agent.agent.approval import build_run_workflow_approval
    pending, err = asyncio.run(build_run_workflow_approval(
        None, {"action": "exclude_and_continue", "id": "g", "exclude": ["B"]}, "th", "tc1"))
    assert err is None and pending["action"] == "permission"
    assert pending["params"]["exclude"] == ["B"]


async def _tool(env):
    from topdown_agent.agent.tools.run_workflow import build_run_workflow_tools
    (t,) = build_run_workflow_tools(env["adapter"])
    return t


@pytest.mark.asyncio
async def test_retry_via_the_tool_runs_the_second_pass_and_a_new_failure_is_waiting_again(
    env, monkeypatch,
) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def again(kw):
        return _ref("g-ad", fail=True)
    _stub_second_pass(env, monkeypatch, again)
    t = await _tool(env)
    out = json.loads(await t.coroutine(action="retry_failed", id="g-ad", config=CFG))
    assert out["status"] == "NEEDS_DECISION" and out["ok"] is False, out
    assert out["data"]["pass"] == 2 and out["data"]["offered"]["failed"][0]["sample_key"] == "B"
    assert "retry_failed" in out["message"] and "approve" in out["message"]


@pytest.mark.asyncio
async def test_the_tool_reports_the_refusals_as_codes(env) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)
    t = await _tool(env)
    bad = json.loads(await t.coroutine(
        action="exclude_and_continue", id="g-ad", exclude=["A"], config=CFG))
    assert bad["ok"] is False and bad["error_code"] == "DECISION_INCOMPLETE", bad
    none = json.loads(await t.coroutine(action="retry_failed", id="nope", config=CFG))
    assert none["error_code"] == "RUN_NOT_FOUND"
    noid = json.loads(await t.coroutine(action="retry_failed", config=CFG))
    assert noid["error_code"] == "INVALID_ARGUMENT"
    assert (await env["store"].get_run(run_id=run_id))["state"] == run_table.NEEDS_DECISION


@pytest.mark.asyncio
async def test_exclusion_via_the_tool_finishes_the_run(env, monkeypatch) -> None:
    run_id = await _running(env)
    await env["adapter"]._stop_for_decision(run_id, _ref("g-ad", fail=True), True)

    async def ok(kw):
        return _ref("g-ad", fail=False)
    _stub_second_pass(env, monkeypatch, ok)
    t = await _tool(env)
    out = json.loads(await t.coroutine(
        action="exclude_and_continue", id="g-ad", exclude=["B"], config=CFG))
    assert out["status"] == "COMPLETED", out
    assert (await _final(env["store"], "g-ad"))["state"] == "COMPLETED"
