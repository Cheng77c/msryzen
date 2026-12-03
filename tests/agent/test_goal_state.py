"""Table-driven behavioral contract tests for ``agent/goal_state.py`` (L7 §1.3 & §8.2)."""
from __future__ import annotations

import asyncio
import dataclasses

import pytest

from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_state, goal_store
from topdown_agent.agent.goal_state import (
    ACTIVE,
    BUDGET_PAUSED,
    COMPLETE,
    COMPLETE_WITH_GAPS,
    ENDED,
    IMPOSSIBLE,
    PAUSED,
    WAITING_USER,
    AcceptClosure,
    BudgetReached,
    CreateGoal,
    ExtendBudget,
    GoalError,
    JobFinished,
    ModelCallFailed,
    StuckDetected,
    TurnError,
    UserClear,
    UserEnd,
    UserPause,
    UserResume,
    VerificationFailed,
    VerificationPassed,
    VerifyRepeatReached,
    WaitForUser,
    active_duration_seconds,
    transition,
)
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import state_db

NOW = 2_000_000.0


def _goal(
    status: str = ACTIVE,
    *,
    cause: str | None = None,
    wait_kind: str | None = None,
    wait_params: dict | None = None,
    turns: int = 3,
    tokens: int = 500,
    active_seconds: float = 120.0,
    active_since: float | None = 1_999_900.0,
    max_turns: int = 60,
    max_hours: float = 24.0,
    max_tokens: int = 8_000_000,
    **extra,
) -> dict:
    base = {
        "goal_id": "goal-1",
        "thread_id": "t-state",
        "objective": "Quantify proteoforms across cohorts",
        "status": status,
        "cause": cause,
        "wait_kind": wait_kind,
        "wait_params": wait_params,
        "turns": turns,
        "tokens": tokens,
        "tokens_total_incl_cache": tokens + 250,
        "active_seconds": active_seconds,
        "active_since": active_since if status == ACTIVE else None,
        "budget": {
            "max_turns": max_turns,
            "max_hours": max_hours,
            "max_turn_calls": 60,
            "max_tokens": max_tokens,
        },
        "auto_approvals": 1,
        "declines": 0,
        "error_streak": 0,
        "empty_streak": 0,
        "stall_streak": 0,
        "llm_error_streak": 0,
        "ledger_state": "draft",
        "created_at": 1_999_800.0,
        "updated_at": 1_999_900.0,
    }
    base.update(extra)
    return base


def test_status_constants_match_l7_section_1_1() -> None:
    assert set(goal_state.STATUSES) == {
        ACTIVE, PAUSED, BUDGET_PAUSED, WAITING_USER, COMPLETE, COMPLETE_WITH_GAPS, IMPOSSIBLE, ENDED,
    }
    expected_terminal = frozenset({COMPLETE, COMPLETE_WITH_GAPS, IMPOSSIBLE, ENDED})
    assert set(goal_state.TERMINAL_STATUSES) == expected_terminal
    for removed in ("blocked", "budget_limited", "stalled"):
        assert removed not in goal_state.STATUSES
        assert removed not in goal_state.TERMINAL_STATUSES


# Every row of L7 §1.3 + Acceptance 5 (budget_paused + JobFinished).
_VALID_CASES = [
    pytest.param(
        None,
        CreateGoal(
            goal_id="g-new",
            thread_id="t-1",
            objective="Compare PXD cohorts",
            budget={"max_turns": 60, "max_hours": 24.0, "max_turn_calls": 60, "max_tokens": 8_000_000},
        ),
        ACTIVE,
        {"ledger_state": "draft", "active_since": NOW, "active_seconds": 0.0},
        False,
        False,
        id="row01_create",
    ),
    pytest.param(
        _goal(ACTIVE, awaiting_manifest=True, cut_at=NOW - 5),
        UserPause(cause="user"),
        PAUSED,
        {"cause": "user", "active_since": None, "active_seconds": 220.0},
        False,
        False,
        id="row02a_user_pause",
    ),
    pytest.param(
        _goal(ACTIVE),
        UserPause(cause="stop"),
        PAUSED,
        {"cause": "stop", "active_since": None, "active_seconds": 220.0},
        False,
        False,
        id="row02b_user_stop",
    ),
    pytest.param(
        _goal(ACTIVE),
        ModelCallFailed(kind="rate_limit", retry_after=NOW + 60),
        PAUSED,
        {"cause": "model_unavailable", "active_since": None, "retry_after": NOW + 60},
        False,
        False,
        id="row03a_model_unavailable_immediate",
    ),
    pytest.param(
        _goal(ACTIVE, llm_error_streak=0),
        ModelCallFailed(kind="connection", backoff_until=NOW + 120),
        ACTIVE,
        {"llm_error_streak": 1, "retry_after": NOW + 120},
        False,
        True,
        id="row03b_transient_streak_1",
    ),
    pytest.param(
        _goal(ACTIVE, llm_error_streak=2),
        ModelCallFailed(kind="connection", backoff_until=NOW + 480),
        PAUSED,
        {"cause": "model_unavailable", "llm_error_streak": 3, "active_since": None},
        False,
        False,
        id="row03c_transient_streak_3_pauses",
    ),
    pytest.param(
        _goal(ACTIVE, error_streak=2),
        TurnError(),
        PAUSED,
        {"cause": "turn_errors", "error_streak": 3, "active_since": None},
        False,
        False,
        id="row04_turn_errors_3_pauses",
    ),
    pytest.param(
        _goal(ACTIVE, turns=60, max_turns=60),
        BudgetReached(limit="turns"),
        BUDGET_PAUSED,
        {"limit": "turns", "active_since": None},
        True,
        False,
        id="row05a_budget_reached_closing",
    ),
    pytest.param(
        _goal(ACTIVE, tokens=8_000_100, max_tokens=8_000_000),
        BudgetReached(limit="tokens", closing_already_sent=True),
        BUDGET_PAUSED,
        {"limit": "tokens", "active_since": None},
        False,
        False,
        id="row05b_budget_reached_in_turn_token_cap",
    ),
    pytest.param(
        _goal(ACTIVE, completion_claim={"id": "c1", "status": "complete", "reason": "verified"}),
        VerificationPassed(needs_user=False, closure_status=COMPLETE, agent_note="All proven"),
        COMPLETE,
        {"active_since": None, "agent_note": "All proven"},
        True,
        False,
        id="row06_verification_passed_complete",
    ),
    pytest.param(
        _goal(ACTIVE, completion_claim={"id": "c1", "status": "complete_with_gaps", "reason": "gaps"}),
        VerificationPassed(needs_user=True, proposed_label=COMPLETE_WITH_GAPS, agent_note="Review gaps"),
        WAITING_USER,
        {"wait_kind": "confirm_closure", "wait_params": {"proposed_label": COMPLETE_WITH_GAPS}, "active_since": None},
        True,
        False,
        id="row07_verification_passed_confirm_closure",
    ),
    pytest.param(
        _goal(ACTIVE, completion_claim={"id": "c1", "status": "complete", "reason": "draft"}),
        VerificationFailed(failures=["missing_artifact"]),
        ACTIVE,
        {"last_verification_failures": ["missing_artifact"]},
        False,
        True,
        id="row08_verification_failed_retains_active",
    ),
    pytest.param(
        _goal(ACTIVE, completion_claim={"id": "c1", "status": "complete", "reason": "draft"}),
        VerifyRepeatReached(failures=["replay_mismatch"]),
        WAITING_USER,
        {"wait_kind": "verify_repeat", "active_since": None},
        True,
        False,
        id="row09_verify_repeat_reached",
    ),
    pytest.param(
        _goal(ACTIVE, stall_streak=8),
        StuckDetected(kind="no_progress"),
        WAITING_USER,
        {"wait_kind": "no_progress", "active_since": None},
        True,
        False,
        id="row10a_stuck_no_progress",
    ),
    pytest.param(
        _goal(ACTIVE),
        StuckDetected(kind="repeat_call", params={"tool": "read_file", "count": 4}),
        WAITING_USER,
        {"wait_kind": "repeat_call", "wait_params": {"tool": "read_file", "count": 4}, "active_since": None},
        True,
        False,
        id="row10b_stuck_repeat_call",
    ),
    pytest.param(
        _goal(ACTIVE, empty_streak=3),
        StuckDetected(kind="empty_turns"),
        WAITING_USER,
        {"wait_kind": "empty_turns", "active_since": None},
        True,
        False,
        id="row10c_stuck_empty_turns",
    ),
    pytest.param(
        _goal(ACTIVE),
        WaitForUser(kind="needs_user", agent_note="Need credentials"),
        WAITING_USER,
        {"wait_kind": "needs_user", "agent_note": "Need credentials", "active_since": None},
        True,
        False,
        id="row11a_wait_needs_user",
    ),
    pytest.param(
        _goal(ACTIVE),
        WaitForUser(kind="sample_manifest", params={"names": ["exp1"]}),
        WAITING_USER,
        {"wait_kind": "sample_manifest", "wait_params": {"names": ["exp1"]}, "active_since": None},
        True,
        False,
        id="row11b_wait_sample_manifest",
    ),
    pytest.param(
        _goal(ACTIVE),
        WaitForUser(kind="confirm_ledger", params={"ambiguous": ["R1"]}),
        WAITING_USER,
        {"wait_kind": "confirm_ledger", "wait_params": {"ambiguous": ["R1"]}, "active_since": None},
        True,
        False,
        id="row11c_wait_confirm_ledger",
    ),
    pytest.param(
        _goal(PAUSED, cause="user", error_streak=2, empty_streak=1, stall_streak=4, llm_error_streak=2,
              retry_after=NOW + 99, usage_final={"turns": 3}),
        UserResume(),
        ACTIVE,
        {"cause": None, "error_streak": 0, "empty_streak": 0, "stall_streak": 0, "llm_error_streak": 0,
         "retry_after": None, "usage_final": None, "active_since": NOW, "active_seconds": 120.0},
        False,
        True,
        id="row12a_user_resume_from_paused",
    ),
    pytest.param(
        _goal(WAITING_USER, wait_kind="no_progress", stall_streak=8, usage_final={"turns": 8},
              repeat_call_counts={"fp1": 4}, repeat_call_tools={"fp1": "read_file"}),
        UserResume(),
        ACTIVE,
        {"wait_kind": None, "wait_params": None, "stall_streak": 0, "repeat_call_counts": None,
         "repeat_call_tools": None, "usage_final": None, "active_since": NOW},
        False,
        True,
        id="row12b_user_resume_from_waiting_user",
    ),
    pytest.param(
        _goal(BUDGET_PAUSED, turns=60, max_turns=60, limit="turns", usage_final={"turns": 60}),
        ExtendBudget(extend={"turns": 10}),
        ACTIVE,
        {"active_since": NOW, "usage_final": None},
        False,
        True,
        id="row13_extend_budget_turns",
    ),
    pytest.param(
        _goal(WAITING_USER, wait_kind="confirm_closure", wait_params={"proposed_label": COMPLETE_WITH_GAPS}),
        AcceptClosure(label=COMPLETE_WITH_GAPS),
        COMPLETE_WITH_GAPS,
        {"wait_kind": None, "wait_params": None},
        False,
        False,
        id="row14a_accept_closure_with_gaps",
    ),
    pytest.param(
        _goal(WAITING_USER, wait_kind="confirm_closure", wait_params={"proposed_label": IMPOSSIBLE}),
        AcceptClosure(),
        IMPOSSIBLE,
        {"wait_kind": None, "wait_params": None},
        False,
        False,
        id="row14b_accept_closure_impossible_default_label",
    ),
    pytest.param(
        _goal(ACTIVE, completion_claim={"id": "c1", "status": "complete"}),
        UserEnd(),
        ENDED,
        {"active_since": None, "active_seconds": 220.0},
        False,
        False,
        id="row15a_user_end_from_active",
    ),
    pytest.param(
        _goal(BUDGET_PAUSED, limit="tokens"),
        UserEnd(),
        ENDED,
        {"active_since": None},
        False,
        False,
        id="row15b_user_end_from_budget_paused",
    ),
    pytest.param(
        _goal(ENDED),
        UserClear(),
        None,
        {},
        False,
        False,
        id="row16a_user_clear_from_ended",
    ),
    pytest.param(
        _goal(COMPLETE),
        UserClear(),
        None,
        {},
        False,
        False,
        id="row16b_user_clear_from_complete",
    ),
    pytest.param(
        _goal(BUDGET_PAUSED, turns=60, max_turns=60, limit="turns", usage_final={"turns": 60}),
        JobFinished(job_id="run-123"),
        BUDGET_PAUSED,
        {},
        False,
        False,
        id="acc5_budget_paused_job_finished_no_continue",
    ),
    pytest.param(
        _goal(ACTIVE),
        JobFinished(job_id="run-456"),
        ACTIVE,
        {},
        False,
        True,
        id="acc5b_active_job_finished_continues",
    ),
]


@pytest.mark.parametrize(
    ("initial", "event", "expected_status", "checks", "closing_turn", "continue_intent"),
    _VALID_CASES,
)
def test_transition_table_covers_every_valid_row(
    initial: dict | None,
    event: object,
    expected_status: str | None,
    checks: dict,
    closing_turn: bool,
    continue_intent: bool,
) -> None:
    outcome = transition(initial, event, now=NOW)
    assert outcome.closing_turn is closing_turn
    assert outcome.continue_intent is continue_intent
    if expected_status is None:
        assert outcome.goal is None and outcome.delete_row is True
        return
    assert outcome.goal is not None
    assert outcome.goal["status"] == expected_status
    for key, val in checks.items():
        assert outcome.goal.get(key) == val
    if expected_status in goal_state.USAGE_FINAL_STATUSES:
        assert isinstance(outcome.goal.get("usage_final"), dict)
    if expected_status == ENDED:
        for transient in ("cause", "wait_kind", "wait_params", "completion_claim"):
            assert transient not in outcome.goal
    if isinstance(event, ExtendBudget):
        assert outcome.goal["budget"]["max_turns"] == 70


_ILLEGAL_CASES = [
    pytest.param(_goal(ACTIVE), CreateGoal("g2", "t", "obj", {}), id="create_while_open"),
    pytest.param(None, CreateGoal("g2", "t", "   ", {}), id="create_empty_objective"),
    pytest.param(_goal(PAUSED, cause="user"), UserPause("user"), id="pause_from_paused"),
    pytest.param(_goal(BUDGET_PAUSED), UserPause("stop"), id="pause_from_budget_paused"),
    pytest.param(_goal(ENDED), UserPause("user"), id="pause_from_ended"),
    pytest.param(_goal(PAUSED, cause="user"), BudgetReached("turns"), id="budget_from_paused"),
    pytest.param(_goal(PAUSED, cause="user"), StuckDetected("no_progress"), id="stuck_from_paused"),
    pytest.param(_goal(COMPLETE), VerificationFailed(["x"]), id="verify_fail_from_complete"),
    pytest.param(_goal(ACTIVE), UserResume(), id="resume_from_active"),
    pytest.param(_goal(BUDGET_PAUSED, turns=60, max_turns=60), UserResume(), id="resume_from_budget_paused"),
    pytest.param(_goal(COMPLETE), UserResume(), id="resume_from_complete"),
    pytest.param(_goal(ENDED), UserResume(), id="resume_from_ended"),
    pytest.param(_goal(ACTIVE), ExtendBudget({"turns": 10}), id="extend_from_active"),
    pytest.param(_goal(PAUSED, cause="user"), ExtendBudget({"turns": 10}), id="extend_from_paused"),
    pytest.param(_goal(ENDED), ExtendBudget({"turns": 10}), id="extend_from_ended"),
    pytest.param(_goal(BUDGET_PAUSED, turns=65, max_turns=60), ExtendBudget({"turns": 5}),
                 id="extend_not_above_used_turns"),
    pytest.param(_goal(BUDGET_PAUSED, turns=60, max_turns=60, tokens=1200, max_tokens=1000),
                 ExtendBudget({"turns": 10}), id="extend_leaves_other_dim_over_used"),
    pytest.param(_goal(WAITING_USER, wait_kind="no_progress"), AcceptClosure(COMPLETE),
                 id="accept_closure_wrong_wait_kind"),
    pytest.param(_goal(WAITING_USER, wait_kind="confirm_closure"), AcceptClosure(ENDED),
                 id="accept_closure_invalid_label"),
    pytest.param(_goal(COMPLETE), UserEnd(), id="end_from_complete"),
    pytest.param(_goal(ENDED), UserEnd(), id="end_from_ended"),
    pytest.param(_goal(ACTIVE), UserClear(), id="clear_from_active"),
    pytest.param(_goal(PAUSED, cause="stop"), UserClear(), id="clear_from_paused"),
    pytest.param(_goal(BUDGET_PAUSED), UserClear(), id="clear_from_budget_paused"),
    pytest.param(_goal(WAITING_USER, wait_kind="sample_manifest"), UserClear(), id="clear_from_waiting_user"),
]


@pytest.mark.parametrize(("initial", "event"), _ILLEGAL_CASES)
def test_illegal_transitions_are_rejected_with_goal_error(initial: dict | None, event: object) -> None:
    with pytest.raises(GoalError):
        transition(initial, event, now=NOW)


def test_negative_clock_jump_clamps_active_seconds_to_zero() -> None:
    goal = _goal(ACTIVE, active_seconds=45.0, active_since=1_000.0)
    assert active_duration_seconds(goal, now=900.0) == 45.0
    paused = transition(goal, UserPause(cause="user"), now=900.0).goal
    assert paused is not None and paused["active_seconds"] == 45.0
    assert paused["active_since"] is None


@pytest.mark.asyncio
async def test_cas_conflict_and_reload_rejects_stale_transition(tmp_path, monkeypatch) -> None:
    from tests.helpers.state import state_env

    state_env(monkeypatch, tmp_path)
    db = state_db.get_job_store().database
    await ensure_open(db)
    created = await asyncio.to_thread(goal_mode.create, "t-cas", "CAS race check")
    async with db.write() as tx:
        # Concurrent write advances rev from 0 to 1 (ended).
        saved = await goals_repo.save(
            tx, created["goal_id"], 0, {"status": "ended", "active_since": None},
        )
        assert saved is not None and saved["rev"] == 1
        # Stale rev CAS write fails cleanly.
        stale = await goals_repo.save(tx, created["goal_id"], 0, {"turns": 1})
        assert stale is None
        latest = await goals_repo.get(tx, created["goal_id"])
    assert latest is not None
    # Re-reading and feeding ended state to transition rejects resume cleanly.
    with pytest.raises(GoalError):
        transition(goal_store._row_to_goal(latest, None), UserResume(), now=NOW)


def test_extend_budget_omits_dead_pending_tokens() -> None:
    assert [f.name for f in dataclasses.fields(ExtendBudget)] == ["extend"]
    paused = _goal(BUDGET_PAUSED, tokens=100, max_tokens=100)
    res = transition(paused, ExtendBudget(extend={"tokens": 50}), now=NOW)
    assert res.goal is not None and res.goal["budget"]["max_tokens"] == 150
