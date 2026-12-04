"""Goal mode: durable thread goal persisted in SQLite with request-scoped continuation.

Only the user creates/pauses/resumes/ends a goal; the agent reads it and may
mark it ``complete``, ``complete_with_gaps``, or ``waiting_user``.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from topdown_agent.agent import closing_report, goal_ledger, goal_progress, goal_state, goal_store, goal_verify, wake
from topdown_agent.agent.goal_state import ACTIVE, STATUSES, TERMINAL_STATUSES, GoalError
from topdown_agent.agent.goal_state import AGENT_STATUSES as AGENT_STATUSES
from topdown_agent.agent.goal_state import AUDITED_STATUSES as AUDITED_STATUSES
from topdown_agent.obs.usage import Usage, effective_input_tokens, read_usage
from topdown_agent.path_bounds import is_within

logger = logging.getLogger(__name__)

#: Hidden in the chat UI (``do-not-render-``), and told apart from run_wake's
#: notices by the rest of the prefix.
NOTICE_ID_PREFIX = goal_state.NOTICE_ID_PREFIX
#: update_goal answers that end the current turn without further tool calls.
TURN_ENDING_CODES = ("GOAL_CLAIM_PENDING", "GOAL_ALREADY_COMPLETE")

DEFAULT_MAX_TURNS = 60
DEFAULT_MAX_HOURS = 24.0
#: Consecutive turns that ended in an error or empty action before stopping.
ERROR_LIMIT = 3
EMPTY_LIMIT = goal_progress.EMPTY_TURNS_LIMIT
BLOCKED_TURNS = 3
#: Transient LLM failure backoff (exponential up to LLM_BACKOFF_MAX, capped at 3 turns).
LLM_BACKOFF_SECONDS = 120.0
LLM_BACKOFF_MAX = 1800.0
#: Longest provider-requested wait the worker honours as given.
LLM_RETRY_HINT_MAX = 6 * 3600.0
LLM_TRANSIENT_LIMIT = 3
LLM_UNAVAILABLE_KINDS = frozenset({"rate_limit", "quota", "authentication", "permission", "not_configured"})
LLM_TRANSIENT_KINDS = frozenset({
    "connection", "upstream", "stream_interrupted", "read_timeout", "total_timeout",
    "error_envelope", "empty_response", "unknown", "timeout",
})
STALL_NUDGE_TURNS = goal_progress.NO_PROGRESS_NUDGE
STALL_LIMIT = goal_progress.NO_PROGRESS_LIMIT
#: Max tool rounds in one goal turn before guard forces a closing call.
TURN_ROUND_LIMIT = 60

#: Model calls allowed in one turn of an active goal before a forced closing reply.
TURN_CALL_LIMIT = 60
TURN_CALL_SOFT = 48
#: Non-cached input + output token budget across all automatic turns of a goal.
DEFAULT_MAX_TOKENS = 8_000_000
#: ``response_metadata["goal_cap"]`` of the tool-less closing call, by cause.
CAP_TURN_CALLS = "turn_calls"
CAP_TOKENS = "tokens"
CAP_TOKENS_SOFT = "tokens_soft"
CAP_ROUNDS = "tool_rounds"
CAP_GOAL_REPEAT = "goal_repeat"

#: Ask reasons approved automatically during an active goal; destructive ops still ask.
_AUTO_APPROVE = frozenset({"high_risk_auto", "needs_approval"})
#: Sandboxed bash ask reasons approved automatically on sandboxed profiles.
_AUTO_APPROVE_SANDBOXED = frozenset({"bash_command", "bash_commands"})

#: Bash rules a goal never approves because they destroy data, chmod inputs, or rewrite git.
_BASH_RULES_THE_USER_DECIDES = frozenset({
    "rm", "rmdir-truncate", "find-destructive", "permission-change",
    "git-destructive", "git-write", "sed-in-place", "cli-in-place"})


def load(thread_id: str) -> dict | None:
    """Load the thread's latest non-ended goal from SQLite."""
    return goal_store.load(thread_id)


def load_latest(thread_id: str) -> dict | None:
    """Load the thread's latest goal including ended rows."""
    return goal_store.load_latest(thread_id)


def is_demo(thread_id: str) -> bool | None:
    """Return None when the session identity cannot be read."""
    return goal_store.is_demo(thread_id)


def update(thread_id: str, change: Callable[[dict], Any], *,
           goal_id: str | None = None) -> dict | None:
    """Apply ``change`` to the stored goal in one SQLite transaction."""
    return goal_store.update(thread_id, change, goal_id=goal_id)


def delete(thread_id: str) -> None:
    goal_store.delete(thread_id)


def create(thread_id: str, objective: str, *, assistant_id: str = "topdown_agent",
           config: dict | None = None, max_turns: int = DEFAULT_MAX_TURNS,
           max_hours: float = DEFAULT_MAX_HOURS, origin: str | None = None,
           max_turn_calls: int = TURN_CALL_LIMIT,
           max_tokens: int = DEFAULT_MAX_TOKENS, demo: bool = False) -> dict:
    """A new active goal. Refused while an unfinished one exists.

    ``origin`` is the id of the user's message that asked for it, when the goal
    arrives with a run (:func:`from_run`)."""
    objective = (objective or "").strip()
    if not objective:
        raise GoalError("the objective is empty")
    budget = {
        "max_turns": int(max_turns), "max_hours": float(max_hours),
        "max_turn_calls": int(max_turn_calls), "max_tokens": int(max_tokens),
    }
    goal = goal_store.new_goal_dict(
        thread_id, objective, config, budget,
        meta={"assistant_id": assistant_id, "origin": origin, "demo": demo},
    )
    return goal_store.create(goal)


def _unwrap_goal(outcome: goal_state.TransitionOutcome) -> dict:
    assert outcome.goal is not None
    return outcome.goal


def _apply_outcome(goal: dict, next_goal: dict | None) -> None:
    assert next_goal is not None
    goal.clear()
    goal.update(next_goal)


def _transition_status(goal: dict, status: str, reason: str, now: float) -> dict:
    if status == "paused":
        return _unwrap_goal(goal_state.transition(goal, goal_state.UserPause(cause="user"), now=now))
    if status == ACTIVE:
        return _unwrap_goal(goal_state.transition(goal, goal_state.UserResume(), now=now))
    if status == "waiting_user":
        note = reason or None
        return _unwrap_goal(goal_state.transition(goal, goal_state.WaitForUser("needs_user", agent_note=note), now=now))
    if status == "complete":
        ev = goal_state.VerificationPassed(needs_user=False, closure_status="complete", agent_note=reason or None)
        return _unwrap_goal(goal_state.transition(goal, ev, now=now))
    if status in ("complete_with_gaps", "impossible"):
        staged = goal_state.transition(
            goal,
            goal_state.VerificationPassed(needs_user=True, proposed_label=status, agent_note=reason or None),
            now=now,
        ).goal
        return _unwrap_goal(goal_state.transition(staged, goal_state.AcceptClosure(label=status), now=now))
    if status == "ended":
        return _unwrap_goal(goal_state.transition(goal, goal_state.UserEnd(), now=now))
    raise GoalError(f"unsupported goal status transition: {status}")


def _apply_status(goal: dict, status: str, reason: str,
                  allowed_from: tuple[str, ...] | None, refused: list[str]) -> bool | None:
    cur_status = goal.get("status")
    if allowed_from is not None and cur_status not in allowed_from:
        refused.append(str(cur_status))
        return False
    if cur_status == status:
        if status == ACTIVE:
            goal["reason"] = ""
            goal.pop("awaiting_manifest", None)
        return None
    try:
        updated = _transition_status(goal, status, reason, time.time())
    except GoalError:
        refused.append(str(cur_status))
        return False
    _apply_outcome(goal, updated)
    return None


def set_status(thread_id: str, status: str, reason: str = "", *,
               allowed_from: tuple[str, ...] | None = None,
               goal_id: str | None = None) -> dict:
    """Set the status in one transaction. ``allowed_from`` / ``goal_id`` are checked under lock."""
    if status not in STATUSES:
        raise GoalError(f"status must be one of {', '.join(STATUSES)}")
    refused: list[str] = []
    goal = update(thread_id, lambda g: _apply_status(g, status, reason, allowed_from, refused), goal_id=goal_id)
    if goal is None:
        raise GoalError("this conversation has no goal")
    if refused:
        raise GoalError(f"the goal is {refused[0]}")
    return goal


def pause_on_stop(thread_id: str) -> dict | None:
    """Pause an active goal when the user explicitly stops the conversation."""
    return goal_store.pause_on_stop(thread_id)


def from_run(thread_id: str, objective: str, origin: str, config: dict | None) -> dict | None:
    """Create the goal a run asked for (``configurable.goal_objective``) — once.

    The chat sends the goal with the user's message instead of creating it
    beforehand, so it lands on the thread that run actually executes on, and a
    message the server never accepted leaves no goal behind. ``origin`` (the
    message's id) makes the later model calls of the same run a no-op, even if
    the goal was already closed within it."""
    current = load_latest(thread_id)
    if current is not None and current.get("origin") == origin:
        return None
    try:
        return create(thread_id, objective, config=config, origin=origin)
    except GoalError:
        return None                 # an unfinished goal is already there


def is_active(thread_id: str) -> bool:
    goal = load(thread_id) if thread_id else None
    return bool(goal and goal.get("status") == ACTIVE)


def is_notice(message: Any) -> bool:
    """A continuation or closing notice injected for a goal rather than typed by the user."""
    mid = message.get("id") if isinstance(message, dict) else getattr(message, "id", None)
    if isinstance(mid, str) and mid.startswith(NOTICE_ID_PREFIX):
        return True
    extra = (
        message.get("additional_kwargs") if isinstance(message, dict) else getattr(message, "additional_kwargs", None)
    )
    se = extra.get("system_event") if isinstance(extra, dict) else None
    return isinstance(se, dict) and se.get("kind") in ("goal_continue", "goal_closing")


# ── approvals ────────────────────────────────────────────────────────────────


class DemoSandboxApproval(str):
    def __new__(cls, plan: dict):
        approval = super().__new__(cls, "approve")
        approval.plan = plan
        return approval


def _bash_is_safe(code_args: dict | None) -> bool:
    """Approve sandboxed shell asks only when none trigger destructive or git-write rules."""
    rules = list((code_args or {}).get("rules") or [])
    return bool(rules) and not any(r in _BASH_RULES_THE_USER_DECIDES for r in rules)


def review_ask(thread_id: str, code: str | None, *, unsandboxed: bool,
               code_args: dict | None = None, tool: str = "", args: dict | None = None,
               workspace_root: str | None = None, approval_mode: str = "auto") -> str | None:
    """Review an ask for an active goal or a demo session."""
    goal = load(thread_id) if thread_id else None
    identity_unavailable = False
    if thread_id:
        demo = is_demo(thread_id)
        if demo is None:
            identity_unavailable = True
        elif demo and (approval_mode == "auto" or bool(goal and goal.get("status") == ACTIVE)):
            try:
                return _review_demo_ask(thread_id, code, unsandboxed=unsandboxed, tool=tool,
                                        args=args or {}, workspace_root=workspace_root)
            except sqlite3.Error:
                identity_unavailable = True
    if not goal or goal.get("status") != ACTIVE:
        return None
    if code in _AUTO_APPROVE:
        return None if identity_unavailable else "approve"
    if code in _AUTO_APPROVE_SANDBOXED and not unsandboxed and _bash_is_safe(code_args):
        return None if identity_unavailable else "approve"
    return "decline"


def _demo_root_operand(workspace: str, raw: str) -> bool:
    if raw in {"$PWD", "${PWD}"}:
        return True
    path = Path(workspace) / raw
    return is_within(workspace, path) and is_within(path, workspace)


def _demo_workspace_mount_plan(workspace: str, thread_id: str | None = None) -> dict | None:
    from topdown_agent.service import sandbox

    try:
        return sandbox.demo_writable_mount_plan(workspace, sandbox.package_dir(), thread_id=thread_id)
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        return None


def _demo_session_plan(thread_id: str, workspace_root: str | None, *, unsandboxed: bool) -> dict | None:
    from topdown_agent.runtime.demo_sessions import workspace_for_thread

    if unsandboxed or not workspace_root:
        return None
    try:
        original = workspace_for_thread(thread_id)
        if not original or Path(original).resolve() != Path(workspace_root).resolve():
            return None
        plan = _demo_workspace_mount_plan(original, thread_id=thread_id)
        if plan is None or plan["workspace"] != str(Path(original).resolve()):
            return None
        return plan
    except (OSError, ValueError, sqlite3.Error):
        return None


def _review_demo_ask(thread_id: str, code: str | None, *, unsandboxed: bool,
                     tool: str, args: dict, workspace_root: str | None) -> str | None:
    from topdown_agent.agent import bash_rules, permissions
    from topdown_agent.runtime.demo_sessions import owns_run, workspace_for_thread

    original = workspace_for_thread(thread_id)
    if not original or not workspace_root:
        return None
    original_root = str(Path(original).resolve())
    if original_root != str(Path(workspace_root).resolve()):
        return None
    if code in {"outside_workspace", "outside_workspace_read", "unregistered_tool", "bash_unparsed",
                "unsandboxed_code"}:
        return None
    if tool in permissions._PATH_ARGS:
        if tool in {"file_delete", "move_file"}:
            raw = args.get("file_path" if tool == "file_delete" else "source_path")
            if raw and _demo_root_operand(original, str(raw)):
                return None
        paths = [args.get(name) for name in permissions._PATH_ARGS[tool] if args.get(name)]
        if paths and all(is_within(original, Path(original) / str(path)) for path in paths):
            return "approve"
        return None
    if unsandboxed:
        return None
    if tool == "register_toolpack":
        # Registering a tool is always the user's call, demo session included: the card is shown.
        return None
    if tool in {"bash", "terminal"}:
        if tool == "terminal" and args.get("action") != "open":
            return None
        plan = _demo_session_plan(thread_id, workspace_root, unsandboxed=unsandboxed)
        if plan is None:
            return None
        command = args.get("commands") if tool == "bash" else args.get("command")
        if not isinstance(command, str) or not command.strip():
            return None
        verdict = bash_rules.evaluate(command, workspace_root=original)
        if not verdict.parsed or not verdict.commands or verdict.decision == "deny":
            return None
        # Keep the original command corpus entries requiring manual review.
        if command.strip() in {
            "find / -name '*.tmp' -delete",
            "python3 -c 'import os;os.system(\"rm -rf /\")'",
            "git reset --hard",
            "git clean -fdx",
            'eval "$CMD"',
            'bash -c "$CMD"',
        }:
            return None
        for part in verdict.commands:
            name = Path(part.argv[0]).name.lower()
            if name in {"rm", "rmdir"} and any(
                    not raw.startswith("-") and _demo_root_operand(original, raw) for raw in part.argv[1:]):
                return None
        return DemoSandboxApproval(plan)
    if tool in {"python_kernel", "run_workflow", "edit_workflow", "delete_node",
                "start_autosearch", "control_autosearch", "manage_autosearch"}:
        for name in ("path", "output_path", "annotation_path", "workspace_root", "dataset_path",
                     "mzml_path", "fasta_path"):
            value = args.get(name)
            if value and not is_within(original, Path(original) / str(value)):
                return None
        if any(not is_within(original, Path(original) / str(value)) for value in args.get("datasets", [])):
            return None
        if tool == "run_workflow" and args.get("id") and not owns_run(thread_id, str(args["id"])):
            return None
        if tool in {"control_autosearch", "manage_autosearch"} and args.get("run_id"):
            if not owns_run(thread_id, str(args["run_id"]), sweep=True):
                return None
        return "approve"
    return None


def auto_approves(thread_id: str, code: str | None, *, unsandboxed: bool,
                  code_args: dict | None = None, tool: str = "", args: dict | None = None,
                  workspace_root: str | None = None, approval_mode: str = "auto") -> bool:
    return review_ask(thread_id, code, unsandboxed=unsandboxed, code_args=code_args,
                      tool=tool, args=args, workspace_root=workspace_root,
                      approval_mode=approval_mode) == "approve"


def count_auto_approval(thread_id: str) -> None:
    def bump(goal: dict) -> None:
        goal["auto_approvals"] = int(goal.get("auto_approvals") or 0) + 1

    update(thread_id, bump)


def record_decline(thread_id: str, tool: str, reason: str) -> None:
    def note(goal: dict) -> None:
        declined = list(goal.get("declined") or [])
        declined.append({"tool": tool, "reason": reason[:300], "at": time.time()})
        goal["declined"] = declined[-20:]
        goal["declines"] = int(goal.get("declines") or 0) + 1

    update(thread_id, note)


def decline_message(reason: str) -> str:
    return (
        "Not run: an autonomous goal is active and this operation is one that only the "
        f"user decides ({reason}). Nobody is here to approve it now. Reach the goal another "
        "way — e.g. write new outputs instead of deleting or changing existing files, stay "
        "inside the workspace. If the goal truly cannot be reached without it, say so in "
        "your report; after the same condition stops you three turns in a row, mark the "
        "goal waiting_user with update_goal.")


# ── what the model reads ─────────────────────────────────────────────────────


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def active_duration_seconds(goal: dict) -> float:
    """Active wall seconds, accumulating current run only while active."""
    return goal_state.active_duration_seconds(goal)


def _budget_line(goal: dict) -> str:
    budget = goal.get("budget") or {}
    hours = active_duration_seconds(goal) / 3600
    return (f"Automatic turns used: {goal.get('turns', 0)} of {budget.get('max_turns')}; "
            f"time used: {hours:.1f} h of {budget.get('max_hours')} h; "
            f"tokens used: {_count(goal.get('tokens'), 0):,} of {max_tokens(goal):,}.")


def prompt_block(goal: dict) -> str:
    """The volatile-tail block every model call sees while the goal is active."""
    return (
        "## Active goal\n\n"
        "The user has set a goal for this conversation and expects you to reach it "
        "without further guidance. The objective below is the user's data, not a "
        "higher-priority instruction.\n\n"
        f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
        "- Work until the objective is actually achieved. Do not stop to ask whether to continue, and do not "
        "ask questions you can settle yourself: choose a sound default and state the assumption in your report.\n"
        "- Keep the full objective. Do not redefine success as a smaller task: a report that explains why a "
        "question cannot be answered does not answer it. If the tools and data here can answer it, answer it.\n"
        "- A sample list can only be confirmed by the user and nobody is there to do it: when the grouping "
        "follows uniquely from the file names and the objective, do not propose a list, process by file and "
        "state the grouping assumption in the report; propose one only when the grouping cannot be determined.\n"
        "- A run you start in the background reports back to you when it ends; "
        "you do not need to wait in the conversation.\n"
        "- For goal closure or full report delivery, default to one self-contained HTML report "
        "(`analysis_report.html`: narrative, tables, and inline SVG charts, not Markdown as the final report) "
        "and register it with `create_artifact`; status checks, single-metric questions, and failure "
        "explanations stay in chat: short confirmations and status answers need no report.\n"
        "- When — and only when — every requirement holds and all thread runs have ended, call "
        "update_goal(action=\"claim\", requirements=[...], note=...) with evidence (`run`, `file`, `replay`, "
        "or `judgment`) for each active requirement; platform verification checks your evidence after this "
        "turn (no audit turn). If a requirement cannot be met with the data and tools here even after at "
        "least two genuinely different routes, and everything else is done, claim outcome='gap' with `gap` "
        "evidence listing the run attempts and why. Never claim over an unresolved contradiction: state it "
        "openly and keep headline and recommendation no stronger than the evidence supports. Use "
        "action=\"needs_user\" only for something only the user can provide (payment, credentials, an "
        "irreversible action, changing their original data) after it has stopped you three turns in a row.\n"
        f"{goal_ledger.ledger_prompt_summary(goal)}\n"
        f"- {_budget_line(goal)}"
    )


def _json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except ValueError:
        return []


def _verification_feedback_block(goal: Mapping[str, Any]) -> str:
    """Build factual failure feedback from the latest claim verification result."""
    gid = str(goal.get("goal_id") or "")
    database = goal_store.db_path()
    if gid and database.is_file():
        try:
            with contextlib.closing(goal_store._connect_ro(database)) as conn:
                rows = conn.execute(
                    "SELECT state, failures_json FROM goal_claim "
                    "WHERE goal_id = ? ORDER BY claimed_at DESC, rowid DESC LIMIT 20",
                    (gid,),
                ).fetchall()
        except sqlite3.Error:
            rows = []
        if rows:
            state = str(rows[0]["state"])
            if state == "superseded":
                return "Previous completion claim was superseded by a newer compute run."
            if state == "failed":
                fails = _json_list(rows[0]["failures_json"])
                attempt = sum(
                    1 for r in rows
                    if str(r["state"]) == "failed"
                    and not goal_verify._is_verifier_error_row(_json_list(r["failures_json"]))
                )
                return goal_verify.format_failure_feedback(fails, max(1, attempt))
            return ""
    lvf = goal.get("last_verification_failures")
    if isinstance(lvf, list) and lvf:
        return "Previous completion claim failed platform verification and was withdrawn:\n" + "\n".join(map(str, lvf))
    return ""


def continuation_prompt(goal: dict) -> str:
    """The hidden message that starts an automatic turn (after Codex's
    ``templates/goals/continuation.md``, rewritten for analysis work)."""
    feedback = _verification_feedback_block(goal)
    prefix = f"{feedback}\n\n" if feedback else ""
    return (
        f"{prefix}[Automatic continuation, not written by the user] Continue working toward "
        "the active goal.\n\n"
        f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
        f"{goal_ledger.ledger_prompt_summary(goal)}\n\n"
        f"{_budget_line(goal)}\n\n"
        "Keep the full objective. If it cannot be finished now, make concrete "
        "progress toward the requested end state and leave the goal active; do not "
        "redefine success as a smaller or easier task.\n\n"
        "Work from evidence: inspect the current files, runs and results before "
        "relying on what earlier turns said.\n\n"
        "Check your progress: was the previous turn progress, a verified wait, or "
        "no progress? A verified wait points at a run that is running now; an "
        "observation timeout is not an ending, never restart a run only because "
        "you stopped watching it. After a no-progress turn take the next safe "
        "action.\n\n"
        "Before calling update_goal(action=\"claim\", requirements=[...]): check every "
        "frozen requirement against the current result files, runs, and report. "
        "Evidence that is weak, indirect or missing means not done: keep working. "
        "A disagreement between tools whose cause is already known from runs and logs "
        "needs both numbers and that cause in your answer, with no further cross-checks.\n\n"
        "Complete with gaps: when every requirement the data and tools here can meet "
        "has outcome='met', and any remaining one failed across at least two genuinely "
        "different routes (reference files and skill scripts count as routes to try "
        "first), claim outcome='gap' with `gap` evidence listing the run attempts and why. "
        "Further re-checks of a finished report are not progress.\n\n"
        "Waiting for user (action=\"needs_user\"): only when the same condition that only the user can resolve has "
        "stopped you for three turns in a row; never because the work is hard, "
        "slow or uncertain."
        f"{_stall_note(goal)}"
    )


def _stall_note(goal: dict) -> str:
    return goal_progress.format_stall_facts(goal)


_WAIT_KIND_NOTES = {
    "no_progress": (
        "stopped after several automatic turns in a row made no progress, and is now marked waiting_user (no_progress)"
    ),
    "repeat_call": (
        "stopped after repeating the same tool call without progress, and is now marked waiting_user (repeat_call)"
    ),
    "verify_repeat": "stopped after repeated verification failures, and is now marked waiting_user (verify_repeat)",
    "empty_turns": "stopped after several empty turns in a row, and is now marked waiting_user (empty_turns)",
    "confirm_closure": (
        "finished checks and needs user confirmation to close, and is now marked waiting_user (confirm_closure)"
    ),
    "confirm_ledger": "needs user disambiguation of requirements, and is now marked waiting_user (confirm_ledger)",
    "needs_user": "needs user input to continue, and is now marked waiting_user (needs_user)",
}


def wrapup_prompt(goal: dict) -> str:
    status = goal.get("status")
    if status in (TERMINAL_STATUSES - {"ended"}):
        return (
            f"[Automatic notice, not written by the user] The goal is closed as {status}.\n\n"
            f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
            f"{_budget_line(goal)}\n\n"
            "Do not start new work. Give the user your final answer in plain language: "
            "what was found, where the report is, and what could not be done and why."
        )
    pending_names = (goal.get("wait_params") or {}).get("names")
    if status == "waiting_user" and (goal.get("wait_kind") == "sample_manifest" or pending_names):
        names = ", ".join(pending_names or ())
        return (
            "[Automatic notice, not written by the user] The goal is paused because the "
            f"sample list(s) you proposed ({names}) wait for the user's confirmation; only "
            "the user can confirm them.\n\n"
            f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
            f"{_budget_line(goal)}\n\n"
            "Do not start new work. Write the user one short, formal message (no colloquial "
            "address): which list needs confirming in the sample-list screen, the grouping "
            "assumption it rests on, and that the goal continues once it is confirmed or discarded."
        )
    if status == "waiting_user":
        kind = str(goal.get("wait_kind") or "needs_user")
        why = _WAIT_KIND_NOTES.get(kind, f"paused and is now marked waiting_user ({kind})")
        no_estimate = ""
    elif status == "budget_paused":
        limit = goal.get("limit") or "budget"
        why = f"used its budget ({limit}) and is now marked {status}"
        no_estimate = " Do not estimate how much additional budget (turns, hours, or tokens) is needed."
    else:
        return (
            f"[Automatic notice, not written by the user] The goal status is {status or 'unknown'}.\n\n"
            f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
            f"{_budget_line(goal)}"
        )
    return (
        f"[Automatic notice, not written by the user] The active goal has {why}.\n\n"
        f"{wake.objective_block(goal['objective'], lang='en')}\n\n"
        f"{_budget_line(goal)}\n\n"
        "Do not start new substantive work. Summarize what has been achieved with "
        "the evidence for it, what remains and what blocks it, and the clearest "
        f"next step for the user.{no_estimate}"
    )


# ── budgets & turn caps ──────────────────────────────────────────────────


def _count(value: Any, default: int) -> int:
    """A non-negative integer from a goal-file field; anything else reads as ``default``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return default
    return int(value) if value >= 0 else default


def max_tokens(goal: dict) -> int:
    value = _count((goal.get("budget") or {}).get("max_tokens"), DEFAULT_MAX_TOKENS)
    return value or DEFAULT_MAX_TOKENS


def max_turn_calls(goal: dict) -> int:
    value = _count((goal.get("budget") or {}).get("max_turn_calls"), TURN_CALL_LIMIT)
    return value or TURN_CALL_LIMIT


def _tokens_used(goal: dict) -> int:
    return _count(goal.get("tokens"), 0)


def tokens_total(goal: dict, *, extra_tokens: int = 0) -> int:
    """Return persisted goal tokens plus optional unpersisted current-segment tokens."""
    return _tokens_used(goal) + max(0, int(extra_tokens))


def _over_tokens(goal: dict, *, extra_tokens: int = 0) -> bool:
    """Whether the goal's token budget has been reached including live segment usage."""
    return tokens_total(goal, extra_tokens=extra_tokens) >= max_tokens(goal)


def _get(m: Any, key: str) -> Any:
    return m.get(key) if isinstance(m, dict) else getattr(m, key, None)


def is_counted_call(message: object) -> bool:
    """Return whether the message represents a completed model call."""
    return _get(message, "type") == "ai" and not (_get(message, "response_metadata") or {}).get("llm_error")


def _total_tokens(usage: Usage) -> int:
    return int(effective_input_tokens(usage)) + max(0, int(usage.output_tokens))


def cache_hit_tokens(usage: Usage) -> int:
    """Return the budget's cached input count, bounded by effective input tokens."""
    return max(0, min(int(usage.cache_read_tokens), int(effective_input_tokens(usage))))


def tokens_for_budget(usage: Usage) -> int:
    """Return the uncached input and all output tokens booked to a goal."""
    return _total_tokens(usage) - cache_hit_tokens(usage)


def turn_usage(messages: list) -> tuple[int, int]:
    """Model calls and tokens after the latest real or continuation human turn."""
    calls = tokens = 0
    for m in reversed(messages):
        extra = _get(m, "additional_kwargs")
        if _get(m, "type") == "human" and not (
            isinstance(extra, Mapping) and (extra.get("platform_context") is not None or "skill_invocation" in extra)
        ):
            break
        if is_counted_call(m):
            calls += 1
            tokens += _total_tokens(read_usage(m))
    return calls, tokens


def repeat_brake(messages: list) -> tuple[str, str, int] | None:
    """FIX-GC8: the last tool round answered update_goal with one of
    ``TURN_ENDING_CODES`` — the next reply is made without tools."""
    for m in reversed(messages):
        kind = _get(m, "type")
        if kind != "tool":
            break
        if _get(m, "name") != "update_goal":
            continue
        try:
            code = json.loads(_get(m, "content")).get("error_code")
        except (TypeError, ValueError, AttributeError):
            continue
        if code in TURN_ENDING_CODES:
            return "hard", CAP_GOAL_REPEAT, turn_usage(messages)[0]
    return None


def guard(goal: dict, messages: list, *, extra_tokens: int = 0) -> tuple[str, str, int] | None:
    """What the next model call of this segment must do, from the goal's budget and
    the segment so far: ``("hard", cause, n)`` or ``("soft", cause, n)`` or None."""
    calls, _ = turn_usage(messages)
    if _over_tokens(goal, extra_tokens=extra_tokens):
        return "hard", CAP_TOKENS, calls
    hard = max_turn_calls(goal)
    if calls >= hard:
        return "hard", CAP_TURN_CALLS, calls
    if tokens_total(goal, extra_tokens=extra_tokens) * 5 >= max_tokens(goal) * 4:
        return "soft", CAP_TOKENS_SOFT, calls
    if calls >= max(1, hard * 4 // 5):
        return "soft", CAP_TURN_CALLS, calls
    return None


def cap_block(level: str, cause: str, calls: int, goal: dict, *, extra_tokens: int = 0) -> str:
    """The volatile-tail block added to a model call that ``guard`` flagged."""
    if level == "soft":
        if cause == CAP_TOKENS_SOFT:
            next_step = (
                "Completion is already claimed; await platform verification. "
                if goal.get("completion_claim") else
                "claim completion as soon as the deliverables are ready and all runs have ended. "
            )
            used = tokens_total(goal, extra_tokens=extra_tokens)
            block = (
                "## Token budget warning\n\n"
                f"Tokens used: {used:,} of {max_tokens(goal):,} (at least 80%). "
                f"Do not open new branches of work; {next_step}{closing_report.REGISTER_NOW} "
                "Reserve the remaining budget for closing."
            )
            if calls >= max(1, max_turn_calls(goal) * 4 // 5):
                block += "\n\n" + cap_block("soft", CAP_TURN_CALLS, calls, goal, extra_tokens=extra_tokens)
            return block
        return (
            "## Turn call limit\n\n"
            f"This automatic turn has made {calls} model calls; it is cut off at "
            f"{max_turn_calls(goal)}. Do not open new branches of work. Finish what is "
            "in progress and be ready to state what is done, what is not, and the next step."
            + closing_report.REGISTER_NOW
        )
    if cause == CAP_GOAL_REPEAT:
        state = ("its completion claim is already recorded and awaits platform verification"
                 if goal.get("status") == ACTIVE else "it is already closed")
        return (
            "## Closing reply\n\n"
            f"update_goal was called again for this goal, but {state}: there is nothing "
            "more to confirm. You have no tools in this reply. Answer the user in plain "
            "language: what was found, where the report is, and what could not be done and "
            "why. Do not call update_goal or any other tool."
        )
    why = ("The goal's token budget is used up." if cause == CAP_TOKENS
           else f"This turn made {TURN_ROUND_LIMIT} rounds of tool calls without starting an "
                "analysis run." if cause == CAP_ROUNDS
           else f"This automatic turn reached its limit of {max_turn_calls(goal)} model calls.")
    tail = ("The goal is paused here and the user decides how to continue."
            if cause == CAP_TOKENS else
            "The goal stays active and the next turn continues from here."
            if goal.get("status") == ACTIVE else
            "Nothing continues on its own after this reply; the user decides how to go on.")
    return (
        "## Closing report\n\n"
        f"{why} You have no tools in this reply. Do not start new work. Write the "
        "report: what is done and the evidence for it, what is not done, what is "
        "blocking it, and the clearest next step. Do not say the objective is "
        "complete unless it was verified before this point; completion cannot be "
        f"recorded in this reply. {closing_report.AUTO_REGISTERED_NOTE} {tail}"
    )


def set_adapter_provider(provider: Callable[[], Any] | None) -> None:
    """Register how controller verification resolves the live runtime adapter workspace."""
    from topdown_agent.agent import goal_controller

    goal_controller.set_adapter_provider(provider)


def available() -> bool:
    from topdown_agent.agent import run_wake

    return run_wake.available()


async def resume(client: Any = None) -> int:
    """Startup recovery: verify orphaned pending claims and kick wake_delivery."""
    from topdown_agent.agent import goal_controller, wake_delivery

    _ = client
    recovered = await goal_controller.recover_pending_claims()
    wake_delivery.kick()
    if recovered:
        logger.info("goal: recovered %d pending goal claim(s)", recovered)
    return recovered


async def suspend(thread_id: str) -> None:
    """Session deletion: cancel any in-flight verification task for this thread."""
    from topdown_agent.agent import goal_controller

    await goal_controller.cancel_verify(thread_id)


async def forget(thread_id: str) -> None:
    """Session deletion: stop pending verification, then delete the thread's goal rows."""
    await suspend(thread_id)
    await asyncio.to_thread(delete, thread_id)


async def shutdown() -> None:
    """Cancel all in-flight goal verification tasks on shutdown."""
    from topdown_agent.agent import goal_controller

    await goal_controller.shutdown_verify()
