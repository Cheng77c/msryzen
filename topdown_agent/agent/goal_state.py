"""Pure table-driven state machine and budget accounting for thread goals."""
from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

ACTIVE = "active"
PAUSED = "paused"
BUDGET_PAUSED = "budget_paused"
WAITING_USER = "waiting_user"
COMPLETE = "complete"
COMPLETE_WITH_GAPS = "complete_with_gaps"
IMPOSSIBLE = "impossible"
ENDED = "ended"

STATUSES = (
    ACTIVE,
    PAUSED,
    BUDGET_PAUSED,
    WAITING_USER,
    COMPLETE,
    COMPLETE_WITH_GAPS,
    IMPOSSIBLE,
    ENDED,
)
OPEN_STATUSES = frozenset({ACTIVE, PAUSED, BUDGET_PAUSED, WAITING_USER})
TERMINAL_STATUSES = frozenset({COMPLETE, COMPLETE_WITH_GAPS, IMPOSSIBLE, ENDED})
USAGE_FINAL_STATUSES = TERMINAL_STATUSES | frozenset({WAITING_USER, BUDGET_PAUSED})
AUDITED_STATUSES = (COMPLETE, COMPLETE_WITH_GAPS)
AGENT_STATUSES = (COMPLETE, COMPLETE_WITH_GAPS, WAITING_USER)
CLOSURE_LABELS = frozenset({COMPLETE, COMPLETE_WITH_GAPS, IMPOSSIBLE})

PAUSE_CAUSES = frozenset({"user", "stop", "model_unavailable", "turn_errors"})
WAIT_KINDS = frozenset({
    "confirm_closure",
    "confirm_ledger",
    "needs_user",
    "sample_manifest",
    "no_progress",
    "repeat_call",
    "verify_repeat",
    "empty_turns",
})
STUCK_KINDS = frozenset({"no_progress", "repeat_call", "empty_turns"})
WAIT_FOR_USER_KINDS = frozenset({"needs_user", "sample_manifest", "confirm_ledger"})

LLM_UNAVAILABLE_KINDS = frozenset({"rate_limit", "quota", "authentication", "permission", "not_configured"})
LLM_TRANSIENT_KINDS = frozenset({
    "connection",
    "upstream",
    "stream_interrupted",
    "read_timeout",
    "total_timeout",
    "error_envelope",
    "empty_response",
    "unknown",
    "timeout",
})

ERROR_LIMIT = 3
EMPTY_LIMIT = 3
LLM_TRANSIENT_LIMIT = 3
NOTICE_ID_PREFIX = "do-not-render-goal-"
EXTEND_KEYS = ("turns", "hours", "tokens")
CONTROLLER_OPTIONAL_KEYS = (
    "stall_streak", "llm_error_streak", "accounted_run_ids",
    "declined", "awaiting_manifest", "block_reports", "limit", "token_capped",
    "last_verification_failures", "draft_turns", "progress_snapshot",
    "repeat_call_counts", "repeat_call_tools",
)
KNOWN_RUNTIME_KEYS = frozenset({
    "goal_id", "thread_id", "objective", "status", "cause", "wait_kind", "wait_params",
    "created_at", "updated_at", "assistant_id", "config", "budget", "turns",
    "active_seconds", "active_since", "tokens", "tokens_total_incl_cache", "tokens_while_paused",
    "auto_approvals", "declines", "error_streak", "empty_streak", "reason",
    "agent_note", "usage_final", "origin", "rev", "demo", "retry_after",
    "completion_claim", "_pause_cause", "ledger_state", "ledger_version",
    "ledger_confirmed_by_user", "pending_changes", *CONTROLLER_OPTIONAL_KEYS,
})

_TRANSIENT_END_KEYS = (
    "_pause_cause",
    "cause",
    "wait_kind",
    "wait_params",
    "awaiting_manifest",
    "completion_claim",
    "limit",
    "token_capped",
    "retry_after",
    "progress_snapshot",
    "repeat_call_counts",
    "repeat_call_tools",
)
_RESUME_CLEAR_KEYS = (
    "_pause_cause",
    "cause",
    "wait_kind",
    "wait_params",
    "awaiting_manifest",
    "retry_after",
    "usage_final",
    "limit",
    "token_capped",
)


class GoalError(ValueError):
    """Error raised when a requested goal state transition is invalid."""


class GoalValidationError(GoalError):
    """Malformed user input such as an empty objective or invalid extend delta."""


class GoalConflictError(GoalError):
    """Valid input shape that conflicts with current goal state."""


@dataclass(frozen=True, slots=True)
class TransitionOutcome:
    """Pure output of applying one event to the current goal state."""

    goal: dict[str, Any] | None
    closing_turn: bool = False
    continue_intent: bool = False
    delete_row: bool = False


@dataclass(frozen=True, slots=True)
class CreateGoal:
    goal_id: str
    thread_id: str
    objective: str
    budget: Mapping[str, Any]
    assistant_id: str = "topdown_agent"
    config: Mapping[str, Any] | None = None
    origin: str | None = None
    demo: bool = False


@dataclass(frozen=True, slots=True)
class UserPause:
    cause: str = "user"


@dataclass(frozen=True, slots=True)
class ModelCallFailed:
    kind: str
    retry_after: float | None = None
    backoff_until: float | None = None


@dataclass(frozen=True, slots=True)
class TurnError:
    pass


@dataclass(frozen=True, slots=True)
class BudgetReached:
    limit: str = "turns_or_hours"
    closing_already_sent: bool = False


@dataclass(frozen=True, slots=True)
class VerificationPassed:
    needs_user: bool = False
    closure_status: str = COMPLETE
    proposed_label: str | None = None
    agent_note: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationFailed:
    failures: Sequence[str] = ()


@dataclass(frozen=True, slots=True)
class VerifyRepeatReached:
    failures: Sequence[str] = ()
    agent_note: str | None = None


@dataclass(frozen=True, slots=True)
class StuckDetected:
    kind: str
    params: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class WaitForUser:
    kind: str
    params: Mapping[str, Any] | None = None
    agent_note: str | None = None


@dataclass(frozen=True, slots=True)
class UserResume:
    pass


@dataclass(frozen=True, slots=True)
class ExtendBudget:
    extend: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class AcceptClosure:
    label: str | None = None


@dataclass(frozen=True, slots=True)
class UserEnd:
    pass


@dataclass(frozen=True, slots=True)
class UserClear:
    pass


@dataclass(frozen=True, slots=True)
class JobFinished:
    job_id: str | None = None


GoalEvent = (
    CreateGoal
    | UserPause
    | ModelCallFailed
    | TurnError
    | BudgetReached
    | VerificationPassed
    | VerificationFailed
    | VerifyRepeatReached
    | StuckDetected
    | WaitForUser
    | UserResume
    | ExtendBudget
    | AcceptClosure
    | UserEnd
    | UserClear
    | JobFinished
)


def clamp_active_delta(active_since: Any, now: float) -> float:
    """Return non-negative elapsed seconds since ``active_since``."""
    if active_since is None:
        return 0.0
    return max(0.0, float(now) - float(active_since))


def active_duration_seconds(goal: Mapping[str, Any], *, now: float | None = None) -> float:
    """Return accumulated active duration in seconds without counting paused intervals."""
    base = max(0.0, float(goal.get("active_seconds") or 0.0))
    if goal.get("status") != ACTIVE:
        return base
    since = goal.get("active_since")
    if since is None and "active_since" not in goal:
        since = goal.get("created_at")
    if since is None:
        return base
    current = time.time() if now is None else float(now)
    return max(base, base + clamp_active_delta(since, current))


def build_usage_final(goal: Mapping[str, Any], *, active_seconds: float | None = None) -> dict[str, Any]:
    """Snapshot usage counters written when pausing, waiting, or closing."""
    elapsed = active_duration_seconds(goal) if active_seconds is None else max(0.0, float(active_seconds))
    tokens = int(goal.get("tokens") or 0)
    incl = goal.get("tokens_total_incl_cache")
    return {
        "turns": int(goal.get("turns") or 0),
        "active_seconds": elapsed,
        "tokens": tokens,
        "tokens_total_incl_cache": tokens if incl is None else int(incl),
        "auto_approvals": int(goal.get("auto_approvals") or 0),
        "declines": int(goal.get("declines") or 0),
    }


def _parse_extend_value(key: str, val: Any) -> int | float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise GoalValidationError(f"extend.{key} must be a finite positive number")
    if key == "hours":
        num_f = float(val)
        if num_f <= 0.0:
            raise GoalValidationError("extend.hours must be positive")
        return num_f
    if int(val) != val or int(val) <= 0:
        raise GoalValidationError(f"extend.{key} must be a positive integer")
    return int(val)


def validate_extend(raw: Any) -> dict[str, int | float]:
    """Validate and normalize positive budget extend deltas."""
    if not isinstance(raw, Mapping) or not raw:
        raise GoalValidationError("extend must be a non-empty object of turns, hours, or tokens deltas")
    unknown = sorted(set(raw.keys()) - set(EXTEND_KEYS))
    if unknown:
        raise GoalValidationError(f"unsupported extend dimension(s): {', '.join(unknown)}")
    parsed = {key: _parse_extend_value(key, raw[key]) for key in EXTEND_KEYS if raw.get(key) is not None}
    if not parsed:
        raise GoalValidationError("extend must specify at least one positive dimension")
    return parsed


def _require_status(goal: Mapping[str, Any] | None, allowed: frozenset[str], action: str) -> dict[str, Any]:
    if goal is None:
        raise GoalError(f"no goal on this thread for {action}")
    status = str(goal.get("status") or "")
    if status not in allowed:
        raise GoalConflictError(f"cannot apply {action} while goal is {status}")
    return copy.deepcopy(dict(goal))


def _settle_elapsed(target: dict[str, Any], now: float) -> float:
    elapsed = active_duration_seconds(target, now=now)
    target["active_seconds"] = elapsed
    target["active_since"] = None
    target["updated_at"] = now
    target["_timing_applied"] = True
    return elapsed


def _clear_keys(target: dict[str, Any], keys: tuple[str, ...]) -> None:
    for key in keys:
        target.pop(key, None)


def _reset_streaks(target: dict[str, Any]) -> None:
    target["error_streak"] = 0
    target["empty_streak"] = 0
    target["stall_streak"] = 0
    target["llm_error_streak"] = 0
    target.pop("repeat_call_counts", None)
    target.pop("repeat_call_tools", None)


def _on_create(goal: Mapping[str, Any] | None, event: CreateGoal, now: float) -> TransitionOutcome:
    if goal is not None:
        raise GoalConflictError("this conversation already has an unfinished goal")
    objective = (event.objective or "").strip()
    if not objective:
        raise GoalValidationError("the objective is empty")
    configurable = (event.config or {}).get("configurable") or {}
    created: dict[str, Any] = {
        "goal_id": event.goal_id,
        "thread_id": event.thread_id,
        "objective": objective,
        "status": ACTIVE,
        "cause": None,
        "wait_kind": None,
        "wait_params": None,
        "ledger_state": "draft",
        "created_at": now,
        "updated_at": now,
        "active_seconds": 0.0,
        "active_since": now,
        "assistant_id": str(event.assistant_id or "topdown_agent"),
        "config": {"configurable": {k: configurable[k] for k in ("ui_lang", "model_id") if configurable.get(k)}},
        "budget": dict(event.budget),
        "turns": 0,
        "tokens": 0,
        "tokens_total_incl_cache": 0,
        "auto_approvals": 0,
        "declines": 0,
        "reason": "",
        "origin": event.origin,
    }
    _reset_streaks(created)
    if event.demo:
        created["demo"] = True
    return TransitionOutcome(created)


def _on_user_pause(goal: Mapping[str, Any] | None, event: UserPause, now: float) -> TransitionOutcome:
    if event.cause not in {"user", "stop"}:
        raise GoalValidationError(f"unsupported user pause cause: {event.cause}")
    g = _require_status(goal, frozenset({ACTIVE}), "UserPause")
    _settle_elapsed(g, now)
    g["status"] = PAUSED
    g["cause"] = g["_pause_cause"] = event.cause
    g["reason"] = ""
    _clear_keys(g, ("awaiting_manifest", "cut_at", "wait_kind", "wait_params", "usage_final"))
    return TransitionOutcome(g)


def _on_turn_error(goal: Mapping[str, Any] | None, _event: TurnError, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "TurnError")
    g["llm_error_streak"] = 0
    g.pop("retry_after", None)
    g["error_streak"] = int(g.get("error_streak") or 0) + 1
    if g["error_streak"] >= ERROR_LIMIT:
        _settle_elapsed(g, now)
        g["status"] = PAUSED
        g["cause"] = g["_pause_cause"] = "turn_errors"
        g["reason"] = ""
        g.pop("agent_note", None)
        return TransitionOutcome(g)
    g["updated_at"] = now
    return TransitionOutcome(g, continue_intent=True)


def _on_model_failed(goal: Mapping[str, Any] | None, event: ModelCallFailed, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "ModelCallFailed")
    if event.kind in LLM_UNAVAILABLE_KINDS:
        _settle_elapsed(g, now)
        g["status"] = PAUSED
        g["cause"] = g["_pause_cause"] = "model_unavailable"
        g["error_streak"] = g["llm_error_streak"] = 0
        g["reason"] = ""
        g.pop("agent_note", None)
        if event.retry_after is not None:
            g["retry_after"] = event.retry_after
        else:
            g.pop("retry_after", None)
        return TransitionOutcome(g)
    if event.kind in LLM_TRANSIENT_KINDS:
        g["error_streak"] = 0
        streak = int(g.get("llm_error_streak") or 0) + 1
        g["llm_error_streak"] = streak
        if event.backoff_until is not None:
            g["retry_after"] = event.backoff_until
        if streak >= LLM_TRANSIENT_LIMIT:
            _settle_elapsed(g, now)
            g["status"] = PAUSED
            g["cause"] = g["_pause_cause"] = "model_unavailable"
            g["reason"] = ""
            g.pop("agent_note", None)
            return TransitionOutcome(g)
        g["updated_at"] = now
        return TransitionOutcome(g, continue_intent=True)
    return _on_turn_error(goal, TurnError(), now)


def _on_budget_reached(goal: Mapping[str, Any] | None, event: BudgetReached, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "BudgetReached")
    elapsed = _settle_elapsed(g, now)
    g["status"] = BUDGET_PAUSED
    g["limit"] = event.limit or "turns_or_hours"
    g["reason"] = ""
    _clear_keys(g, ("agent_note", "cause", "_pause_cause", "wait_kind", "wait_params"))
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    closing = not event.closing_already_sent
    return TransitionOutcome(g, closing_turn=closing)


def _on_verification_passed(
    goal: Mapping[str, Any] | None, event: VerificationPassed, now: float,
) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "VerificationPassed")
    elapsed = _settle_elapsed(g, now)
    _clear_keys(g, ("cause", "_pause_cause"))
    if event.needs_user:
        label = event.proposed_label or event.closure_status
        if label not in CLOSURE_LABELS:
            raise GoalValidationError(f"unsupported closure label: {label}")
        g["status"] = WAITING_USER
        g["wait_kind"] = "confirm_closure"
        g["wait_params"] = {"proposed_label": label}
    else:
        if event.closure_status != COMPLETE:
            raise GoalValidationError("only complete auto-closes without user confirmation")
        g["status"] = COMPLETE
        _clear_keys(g, ("wait_kind", "wait_params"))
    if event.agent_note:
        g["agent_note"] = g["reason"] = event.agent_note
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g, closing_turn=True)


def _on_verification_failed(
    goal: Mapping[str, Any] | None, event: VerificationFailed, now: float,
) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "VerificationFailed")
    g.pop("completion_claim", None)
    g["last_verification_failures"] = list(event.failures)
    g["updated_at"] = now
    return TransitionOutcome(g, continue_intent=True)


def _on_verify_repeat(
    goal: Mapping[str, Any] | None, event: VerifyRepeatReached, now: float,
) -> TransitionOutcome:
    g = _require_status(goal, frozenset({ACTIVE}), "VerifyRepeatReached")
    elapsed = _settle_elapsed(g, now)
    _clear_keys(g, ("cause", "_pause_cause"))
    g["status"] = WAITING_USER
    g["wait_kind"] = "verify_repeat"
    g["wait_params"] = {"failures": list(event.failures)} if event.failures else None
    if event.agent_note:
        g["agent_note"] = g["reason"] = event.agent_note
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g, closing_turn=True)


def _on_stuck(goal: Mapping[str, Any] | None, event: StuckDetected, now: float) -> TransitionOutcome:
    if event.kind not in STUCK_KINDS:
        raise GoalValidationError(f"unsupported stuck kind: {event.kind}")
    g = _require_status(goal, frozenset({ACTIVE}), "StuckDetected")
    elapsed = _settle_elapsed(g, now)
    _clear_keys(g, ("cause", "_pause_cause", "agent_note"))
    g["status"] = WAITING_USER
    g["wait_kind"] = event.kind
    g["wait_params"] = dict(event.params) if event.params else None
    g["reason"] = ""
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g, closing_turn=True)


def _on_wait_for_user(goal: Mapping[str, Any] | None, event: WaitForUser, now: float) -> TransitionOutcome:
    if event.kind not in WAIT_FOR_USER_KINDS:
        raise GoalValidationError(f"unsupported wait_for_user kind: {event.kind}")
    g = _require_status(goal, frozenset({ACTIVE}), "WaitForUser")
    elapsed = _settle_elapsed(g, now)
    _clear_keys(g, ("cause", "_pause_cause"))
    g["status"] = WAITING_USER
    g["wait_kind"] = event.kind
    g["wait_params"] = dict(event.params) if event.params else None
    if event.agent_note:
        g["agent_note"] = g["reason"] = event.agent_note
    else:
        g.pop("agent_note", None)
        g["reason"] = ""
    if event.kind == "sample_manifest":
        g["awaiting_manifest"] = True
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g, closing_turn=True)


def _on_resume(goal: Mapping[str, Any] | None, _event: UserResume, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({PAUSED, WAITING_USER}), "UserResume")
    g["status"] = ACTIVE
    g["active_since"] = now
    g["updated_at"] = now
    g["_timing_applied"] = True
    g["reason"] = ""
    _reset_streaks(g)
    _clear_keys(g, _RESUME_CLEAR_KEYS)
    return TransitionOutcome(g, continue_intent=True)


def _apply_extend_deltas(budget: dict[str, Any], deltas: Mapping[str, int | float]) -> None:
    if "turns" in deltas:
        budget["max_turns"] = int(budget.get("max_turns") or 0) + int(deltas["turns"])
    if "hours" in deltas:
        budget["max_hours"] = float(budget.get("max_hours") or 0.0) + float(deltas["hours"])
    if "tokens" in deltas:
        budget["max_tokens"] = int(budget.get("max_tokens") or 0) + int(deltas["tokens"])


def _verify_extend_exceeds_used(budget: Mapping[str, Any], goal: Mapping[str, Any]) -> None:
    max_turns = budget.get("max_turns")
    if max_turns is not None and int(max_turns) <= int(goal.get("turns") or 0):
        raise GoalConflictError("extended max_turns must exceed turns used")
    max_hours = budget.get("max_hours")
    if max_hours is not None and float(max_hours) * 3600.0 <= float(goal.get("active_seconds") or 0.0):
        raise GoalConflictError("extended max_hours must exceed active duration used")
    max_tokens = budget.get("max_tokens")
    tokens_used = int(goal.get("tokens") or 0)
    if max_tokens is not None and int(max_tokens) <= tokens_used:
        raise GoalConflictError("extended max_tokens must exceed tokens used")


def _on_extend(goal: Mapping[str, Any] | None, event: ExtendBudget, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({BUDGET_PAUSED}), "ExtendBudget")
    deltas = validate_extend(event.extend)
    budget = dict(g.get("budget") or {})
    _apply_extend_deltas(budget, deltas)
    _verify_extend_exceeds_used(budget, g)

    g["budget"] = budget
    g["status"] = ACTIVE
    g["active_since"] = now
    g["updated_at"] = now
    g["_timing_applied"] = True
    g["reason"] = ""
    _reset_streaks(g)
    _clear_keys(g, _RESUME_CLEAR_KEYS)
    return TransitionOutcome(g, continue_intent=True)


def _on_accept_closure(goal: Mapping[str, Any] | None, event: AcceptClosure, now: float) -> TransitionOutcome:
    g = _require_status(goal, frozenset({WAITING_USER}), "AcceptClosure")
    if g.get("wait_kind") != "confirm_closure":
        raise GoalConflictError(f"cannot accept closure from wait_kind {g.get('wait_kind')}")
    target = event.label or (g.get("wait_params") or {}).get("proposed_label")
    if target not in CLOSURE_LABELS:
        raise GoalValidationError(f"invalid closure label: {target}")
    elapsed = _settle_elapsed(g, now)
    g["status"] = str(target)
    _clear_keys(g, ("wait_kind", "wait_params", "cause", "_pause_cause"))
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g)


def _on_end(goal: Mapping[str, Any] | None, _event: UserEnd, now: float) -> TransitionOutcome:
    g = _require_status(goal, OPEN_STATUSES, "UserEnd")
    elapsed = _settle_elapsed(g, now)
    g["status"] = ENDED
    g["reason"] = ""
    _clear_keys(g, _TRANSIENT_END_KEYS)
    g["usage_final"] = build_usage_final(g, active_seconds=elapsed)
    return TransitionOutcome(g)


def _on_clear(goal: Mapping[str, Any] | None, _event: UserClear, _now: float) -> TransitionOutcome:
    _require_status(goal, TERMINAL_STATUSES, "UserClear")
    return TransitionOutcome(None, delete_row=True)


def _on_job_finished(goal: Mapping[str, Any] | None, _event: JobFinished, _now: float) -> TransitionOutcome:
    if goal is None:
        raise GoalError("no goal on this thread")
    return TransitionOutcome(copy.deepcopy(dict(goal)), continue_intent=goal.get("status") == ACTIVE)


_HANDLERS: dict[type[Any], Callable[[Mapping[str, Any] | None, Any, float], TransitionOutcome]] = {
    CreateGoal: _on_create,
    UserPause: _on_user_pause,
    ModelCallFailed: _on_model_failed,
    TurnError: _on_turn_error,
    BudgetReached: _on_budget_reached,
    VerificationPassed: _on_verification_passed,
    VerificationFailed: _on_verification_failed,
    VerifyRepeatReached: _on_verify_repeat,
    StuckDetected: _on_stuck,
    WaitForUser: _on_wait_for_user,
    UserResume: _on_resume,
    ExtendBudget: _on_extend,
    AcceptClosure: _on_accept_closure,
    UserEnd: _on_end,
    UserClear: _on_clear,
    JobFinished: _on_job_finished,
}


def resolve_wait_fields(
    goal: Mapping[str, Any], prev_kind: str | None = None, prev_params_json: str | None = None,
) -> tuple[str, str | None]:
    """Validate and serialize ``waiting_user`` kind and parameters."""
    import json

    kind = goal.get("wait_kind") or prev_kind or "needs_user"
    if kind not in WAIT_KINDS:
        raise GoalError(f"unsupported wait_kind: {kind}")
    if "wait_params" in goal:
        params = goal.get("wait_params")
        return str(kind), json.dumps(params, ensure_ascii=False) if isinstance(params, Mapping) else None
    if prev_kind == kind:
        return str(kind), prev_params_json
    return str(kind), None


def resolve_agent_note(
    goal: Mapping[str, Any], prev_note: str | None = None, *, has_prev: bool = False,
) -> str | None:
    """Resolve persisted ``agent_note`` matching prior ``reason`` semantics."""
    cur_note = goal.get("agent_note")
    cur_reason = str(goal.get("reason") or "")
    if has_prev and cur_note == prev_note and cur_reason != (prev_note or ""):
        return cur_reason or None
    if cur_note is not None:
        return str(cur_note) or None
    return cur_reason or None


def resolve_pause_cause(goal: Mapping[str, Any], prev_cause: str | None = None, prev_status: str | None = None) -> str:
    """Resolve the canonical pause cause for persistence."""
    explicit = goal.get("_pause_cause") or goal.get("cause")
    if isinstance(explicit, str) and explicit in PAUSE_CAUSES:
        return explicit
    if prev_status == PAUSED and prev_cause in PAUSE_CAUSES:
        return str(prev_cause)
    return "user"


def build_controller_payload(goal: Mapping[str, Any], row_created_ts: float | None) -> dict[str, Any]:
    """Serialize controller metadata stored in ``goal.controller_json``."""
    ctrl: dict[str, Any] = {
        "assistant_id": goal.get("assistant_id") or "topdown_agent",
        "config": goal.get("config") or {"configurable": {}},
        "error_streak": int(goal.get("error_streak") or 0),
        "empty_streak": int(goal.get("empty_streak") or 0),
    }
    if goal.get("origin") is not None:
        ctrl["origin"] = goal.get("origin")
    if goal.get("demo"):
        ctrl["demo"] = True
    for key in CONTROLLER_OPTIONAL_KEYS:
        if key in goal and goal[key] is not None:
            ctrl[key] = goal[key]
    created_at = goal.get("created_at")
    if created_at is not None and (row_created_ts is None or abs(float(created_at) - row_created_ts) > 1e-6):
        ctrl["created_at"] = float(created_at)
    for key, value in goal.items():
        if key not in KNOWN_RUNTIME_KEYS:
            ctrl[key] = value
    return ctrl


def transition(
    goal: Mapping[str, Any] | None,
    event: GoalEvent,
    *,
    now: float | None = None,
) -> TransitionOutcome:
    """Apply ``event`` to ``goal`` and return the next state, or raise ``GoalError``."""
    handler = _HANDLERS.get(type(event))
    if handler is None:
        raise GoalError(f"unsupported goal event: {type(event).__name__}")
    ts = time.time() if now is None else float(now)
    return handler(goal, event, ts)
