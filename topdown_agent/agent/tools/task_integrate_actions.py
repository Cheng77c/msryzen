"""register_toolpack inside ``integrate_tool``: which actions run there and which become proposals.

The sub-agent has no approval card of its own, so an action that changes what the platform
runs (acquire, link) is never executed inside it. It passes the same gate as every other call,
is checked exactly as its approval card would be, recorded, and handed to the parent, whose own
call then goes through the approval gate (05-tool-packs §6.3, §6.4).
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from topdown_agent import path_bounds
from topdown_agent.agent.tool_registry import PROPOSABLE_ACTIONS, TOOLPACK_ACTIONS_WITHOUT_APPROVAL
from topdown_agent.agent.tools._shared import _json, _make_envelope, exception_to_error, tool_error
from topdown_agent.agent.tools.toolpack_onboard import RegisterToolpackSchema

if TYPE_CHECKING:
    from pathlib import Path

    from topdown_agent.agent.tools.task_integrate import _LoopContext

#: Proposal attempts per delegation, refused and repeated ones included.
MAX_PROPOSAL_ATTEMPTS = 4
_DRAFT_RUN_ACTIONS = frozenset({"check", "verify"})
_HOST_PATH_ARGS = ("program_path", "archive_path")
_PROPOSE_HINT = (f"Propose only {', '.join(sorted(PROPOSABLE_ACTIONS))}; submit_result reports "
                 "ready_to_register for the parent.")


def is_proposal(name: str, args: dict[str, Any]) -> bool:
    return name == "register_toolpack" and args.get("action") in PROPOSABLE_ACTIONS


def counts_as_check(args: dict[str, Any]) -> bool:
    """check, or verify of the draft (the same validation and sandboxed example run)."""
    return args.get("action") in _DRAFT_RUN_ACTIONS and bool(str(args.get("path") or "").strip())


def _in_draft(raw: Any, ctx: _LoopContext, resolve: Any) -> bool:
    target: Path | None = resolve(raw, ctx.tracker.ws_real)
    return target is not None and path_bounds.is_within(ctx.tracker.draft_dir, target)


def _gate_proposal(args: dict[str, Any], ctx: _LoopContext) -> str | None:
    ctx.tracker.proposal_attempts += 1
    if ctx.tracker.proposal_attempts > MAX_PROPOSAL_ATTEMPTS:
        return tool_error("PROPOSAL_LIMIT", f"At most {MAX_PROPOSAL_ATTEMPTS} proposals per delegation.",
                          "Call submit_result now.")
    for key in _HOST_PATH_ARGS:
        raw = args.get(key)
        if raw is not None and not (isinstance(raw, str) and os.path.isabs(raw)):
            return tool_error("INVALID_ARGS", f"{key} must be an absolute path.",
                              f"Pass the absolute {key}, e.g. from detect.", field=key)
    return None


def _gate_scaffold_or_help(args: dict[str, Any], ctx: _LoopContext, resolve: Any) -> str | None:
    action = args.get("action")
    if action == "scaffold":
        if args.get("suite") != ctx.tool_name:
            return tool_error("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", "scaffold must draft this tool.",
                              f"Pass suite={ctx.tool_name!r}.", field="suite")
        raw_path = str(args.get("path") or "").strip()
        if raw_path and not _in_draft(raw_path, ctx, resolve):
            return tool_error("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", "scaffold path out of scope.",
                              f"Omit path or stay inside {ctx.tool_name} draft.", field="path")
    if action == "help" and args.get("program_path"):
        for key in ("suite", "tool"):
            val = str(args.get(key) or "").strip()
            if val and val != ctx.tool_name:
                return tool_error("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", f"help probe {key} must match this tool.",
                                  f"Pass {key}={ctx.tool_name!r}.", field=key)
    return None


def gate_register_call(args: dict[str, Any], ctx: _LoopContext, resolve: Any) -> str | None:
    """None when the action may go on (run here, or be proposed); otherwise the refusal it receives."""
    action = args.get("action")
    if action in PROPOSABLE_ACTIONS:
        return _gate_proposal(args, ctx)
    if action not in TOOLPACK_ACTIONS_WITHOUT_APPROVAL:
        return tool_error("REGISTER_ACTION_FORBIDDEN_IN_SUBAGENT", f"action={action!r} is not available here.",
                          _PROPOSE_HINT)
    if (scope_err := _gate_scaffold_or_help(args, ctx, resolve)) is not None:
        return scope_err
    if action == "check" or counts_as_check(args):
        if not _in_draft(args.get("path"), ctx, resolve):
            return tool_error("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", "check path out of scope.",
                              f"Use {ctx.tool_name} draft.")
        if ctx.tracker.checks_run >= ctx.prof.max_checks:
            return tool_error("CHECK_BUDGET_EXHAUSTED", "Maximum check calls reached.", "Call submit_result now.")
    return None


def _call_args(args: dict[str, Any]) -> dict[str, Any]:
    parsed = RegisterToolpackSchema.model_validate(args)
    return {"action": parsed.action, **parsed.model_dump(exclude_defaults=True, exclude={"action"})}


async def propose(args: dict[str, Any], ctx: _LoopContext) -> str:
    """Check a gated acquire/link as its approval card would and record it for the parent; never run it."""
    from topdown_agent.agent import approval

    try:
        call = _call_args(args)
    except ValidationError as exc:
        return exception_to_error(exc, "register_toolpack", args)
    thread_id = str((ctx.sub_cfg.get("configurable") or {}).get("thread_id") or "")
    card, refusal = await approval.build_register_toolpack_approval(ctx.adapter, call, thread_id, "proposal")
    if card is None:
        return _json(refusal) if refusal is not None else tool_error(
            "PROPOSAL_REFUSED", "This call cannot be approved.", "Run plan again and follow its next_action.")
    if call not in ctx.tracker.proposed_calls:
        ctx.tracker.proposed_calls.append(call)
    tp = card["toolpack"]
    return _json(_make_envelope(
        True, "toolpack_action_proposed",
        message="Recorded for the user's approval and not run here. Call submit_result(status='needs_confirmation'); "
                "the parent issues this call and the user approves it on a card.",
        data={"call": call, "operation": tp.get("operation"), "target_path": tp.get("target_path"),
              "sha256": tp.get("sha256")}))
