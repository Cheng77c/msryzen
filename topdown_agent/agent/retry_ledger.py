"""Per-request checkpointed retry ledger and escalation policy."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import ToolMessage

from topdown_agent.agent import permissions, tool_result
from topdown_agent.agent.tools._shared import error_envelope
from topdown_agent.common.timeutil import isoformat_z

ESCALATION_THRESHOLD = 3
_READ_ONLY_EXIT_OK = 1

NEVER_RAN_CODES: frozenset[str] = frozenset({
    "PERMISSION_DENIED",
    "APPROVAL_REJECTED",
    "BATCH_ABORTED",
    "BATCH_CONFLICT",
    "ESCALATED",
    "CANCELLED",
    "GOAL_DECLINED",
    "BASH_SYNTAX_ERROR",
})

IMMEDIATE_ESCALATION_CODES: frozenset[str] = frozenset({"SUBAGENT_LIMIT"})

_ESCALATED_NEXT_STEP = (
    "Escalated: stop retrying this tool in the current request and explain the failure "
    "to the user or ask for guidance."
)

_BASH_FOOTER_RE = re.compile(r"^\[Command (succeeded|failed) with exit code (-?\d+)\]$")
_REASON_BACKTICKED = re.compile(r"`[^`]*`")
_REASON_QUOTED = re.compile(r"'[^']*'|\"[^\"]*\"")
_REASON_URL = re.compile(r"\b[a-z][a-z0-9+.\-]*://\S+")
_REASON_PATH = re.compile(r"(?<![\w.\-])~?/[^\s,;:)'\"]*")
_REASON_HEX_RE = re.compile(r"\b[0-9a-f]{8,}\b")
_REASON_NUM_RE = re.compile(r"\b\d[\d.,_\-]*\b")
_REASON_WS_RE = re.compile(r"\s+")


def normalize_reason(message: Any) -> str:
    """Normalize transient paths, numbers, quoted literals, URLs, and hex tokens."""
    if not isinstance(message, str):
        return ""
    text = _REASON_BACKTICKED.sub(" <cmd> ", message)
    text = _REASON_QUOTED.sub(" <str> ", text)
    text = _REASON_URL.sub(" <url> ", text)
    text = _REASON_PATH.sub(" <path> ", text)
    text = _REASON_HEX_RE.sub(" <id> ", text)
    text = _REASON_NUM_RE.sub(" <n> ", text)
    return _REASON_WS_RE.sub(" ", text).strip().lower()[:200]


def args_key(args: Mapping[str, Any] | None) -> str:
    """Build a canonical key for tool-call arguments."""
    return json.dumps(dict(args or {}), sort_keys=True, ensure_ascii=False, default=str)


def _streak_key(tool_name: str, error_code: str, disc: str, *, has_field: bool) -> str:
    return json.dumps([tool_name, error_code, "field" if has_field else "msg", disc], ensure_ascii=False)


def resolve_request_id(
    state: Mapping[str, Any], thread_id: str = "", *, seg: Any = None
) -> str:
    """Return the active segment's request_id when present, else state['request_id']."""
    if seg is None and thread_id:
        from topdown_agent.agent.request_scope import segments

        seg = segments.for_thread(thread_id)
    if seg is not None and getattr(seg, "request_id", ""):
        return str(seg.request_id)
    return str(state.get("request_id") or "")


def new_ledger(request_id: str) -> dict[str, Any]:
    """Return a fresh retry ledger scoped to ``request_id``."""
    return {"request_id": request_id, "streaks": {}, "escalated": None}


def ensure_ledger(tool_failures: Mapping[str, Any] | None, request_id: str) -> dict[str, Any]:
    """Copy ``tool_failures`` when scoped to ``request_id`` or return an empty ledger."""
    if not isinstance(tool_failures, Mapping) or str(tool_failures.get("request_id") or "") != request_id:
        return new_ledger(request_id)
    raw_streaks = tool_failures.get("streaks")
    streaks = {
        str(k): dict(v)
        for k, v in (raw_streaks.items() if isinstance(raw_streaks, Mapping) else ())
        if isinstance(v, Mapping)
    }
    raw_esc = tool_failures.get("escalated")
    escalated = dict(raw_esc) if isinstance(raw_esc, Mapping) else None
    return {"request_id": request_id, "streaks": streaks, "escalated": escalated}


def active_escalation(
    tool_failures: Mapping[str, Any] | None, request_id: str | None = None
) -> dict[str, Any] | None:
    """Return the active escalation record when present (and matching ``request_id`` if given)."""
    if not isinstance(tool_failures, Mapping):
        return None
    if request_id is not None and str(tool_failures.get("request_id") or "") != request_id:
        return None
    esc = tool_failures.get("escalated")
    return dict(esc) if isinstance(esc, Mapping) and esc.get("tool") else None


def _streak_reason(ledger: Mapping[str, Any] | None, esc: Mapping[str, Any]) -> str:
    if not isinstance(ledger, Mapping):
        return ""
    streaks = ledger.get("streaks")
    if not isinstance(streaks, Mapping):
        return ""
    tool, code, fld = esc.get("tool"), esc.get("error_code"), esc.get("field")
    for entry in streaks.values():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("tool") == tool and entry.get("error_code") == code and (not fld or entry.get("field") == fld):
            return str(entry.get("last_message") or "")
    return ""


def escalated_envelope(
    tool_name: str,
    error_code: str,
    reason: str = "",
    *,
    repeated: bool = True,
) -> dict[str, Any]:
    """Build the tool error envelope returned when a tool call is blocked due to escalation."""
    detail = f": {reason}" if reason else ""
    cause = f"after repeated '{error_code}' failures" if repeated else f"due to '{error_code}'"
    msg = (
        f"Not run: tool '{tool_name}' is escalated {cause}{detail}. "
        "Explain the issue to the user instead of retrying."
    )
    return error_envelope("ESCALATED", msg, _ESCALATED_NEXT_STEP, needs_human=True)


def gate_escalation_verdict(
    tool_failures: Mapping[str, Any] | None, *, request_id: str, tool_name: str
) -> dict[str, Any] | None:
    """Return an ``ESCALATED`` error envelope if ``tool_name`` is already escalated for ``request_id``."""
    esc = active_escalation(tool_failures, request_id)
    if esc is None or esc.get("tool") != tool_name:
        return None
    reason = _streak_reason(tool_failures, esc)
    return escalated_envelope(
        tool_name,
        str(esc.get("error_code") or "ERROR"),
        reason,
        repeated=bool(esc.get("repeated", True)),
    )


def _matching_pre_escalate_entry(
    ledger: Mapping[str, Any], tool_name: str, args: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    streaks = ledger.get("streaks")
    if not isinstance(streaks, Mapping):
        return None
    ak = args_key(args)
    for entry in streaks.values():
        if not isinstance(entry, Mapping):
            continue
        if entry.get("tool") != tool_name or int(entry.get("count") or 0) < ESCALATION_THRESHOLD - 1:
            continue
        if entry.get("same_args", True) and entry.get("last_args_key") == ak:
            return dict(entry)
    return None


def should_pre_escalate(
    tool_failures: Mapping[str, Any] | None, tool_name: str, args: Mapping[str, Any] | None
) -> bool:
    """Return whether ``tool_name`` with ``args`` should skip execution and escalate immediately."""
    if not isinstance(tool_failures, Mapping):
        return False
    esc = active_escalation(tool_failures)
    if esc is not None and esc.get("tool") == tool_name:
        return True
    return _matching_pre_escalate_entry(tool_failures, tool_name, args) is not None


def _build_escalation_record(
    tool_name: str, error_code: str, field: str | None = None, *, repeated: bool = True
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "tool": tool_name,
        "error_code": error_code,
        "repeated": repeated,
        "at": isoformat_z(),
    }
    if field:
        rec["field"] = field
    return rec


def maybe_pre_escalate_call(
    ledger: dict[str, Any], tool_name: str, args: Mapping[str, Any] | None
) -> dict[str, Any] | None:
    """Check whether a call must pre-escalate, updating ``ledger['escalated']`` if triggered."""
    esc = active_escalation(ledger)
    if esc is not None and esc.get("tool") == tool_name:
        reason = _streak_reason(ledger, esc)
        return escalated_envelope(
            tool_name,
            str(esc.get("error_code") or "ERROR"),
            reason,
            repeated=bool(esc.get("repeated", True)),
        )
    entry = _matching_pre_escalate_entry(ledger, tool_name, args)
    if entry is None:
        return None
    error_code = str(entry.get("error_code") or "ERROR")
    if ledger.get("escalated") is None:
        ledger["escalated"] = _build_escalation_record(tool_name, error_code, entry.get("field"), repeated=True)
    return escalated_envelope(tool_name, error_code, str(entry.get("last_message") or ""), repeated=True)


def _parse_bash_exit(content: Any) -> tuple[int, str, int] | None:
    if not isinstance(content, str) or not content:
        return None
    lines = content.splitlines()
    footer_idx = -1
    match: re.Match[str] | None = None
    for idx in range(len(lines) - 1, -1, -1):
        match = _BASH_FOOTER_RE.match(lines[idx].strip())
        if match is not None:
            footer_idx = idx
            break
    if match is None or match.group(1) != "failed":
        return None
    exit_code = int(match.group(2))
    if exit_code == 0:
        return None
    last_line = next((ln.strip() for ln in reversed(lines[:footer_idx]) if ln.strip()), "")
    return exit_code, last_line, footer_idx


def _classify_receipt(tc: Mapping[str, Any], msg: ToolMessage) -> tuple[str, dict[str, Any] | None]:
    out = tool_result.outcome(msg)
    if out in (tool_result.Outcome.PENDING_DECISION, tool_result.Outcome.BACKGROUND):
        return "skip", None
    env = tool_result._envelope(msg.content)
    if env is not None and str(env.get("error_code") or "") in NEVER_RAN_CODES:
        return "skip", None
    if out == tool_result.Outcome.FAILED:
        code = str((env or {}).get("error_code") or "TOOL_ERROR")
        raw_field = str((env or {}).get("field") or "").strip() if env else ""
        raw_msg = str((env or {}).get("message") or (msg.content if isinstance(msg.content, str) else ""))
        immediate = bool(env and env.get("needs_human") is True) or (code in IMMEDIATE_ESCALATION_CODES)
        disc = raw_field or normalize_reason(raw_msg)
        return "fail", {
            "code": code,
            "field": raw_field or None,
            "disc": disc,
            "msg": raw_msg,
            "immediate": immediate,
            "env": env,
        }
    parsed = _parse_bash_exit(msg.content) if tc.get("name") == "bash" else None
    if parsed is not None:
        exit_code, last_line, footer_idx = parsed
        args = dict(tc.get("args") or {})
        if exit_code == _READ_ONLY_EXIT_OK and permissions.is_read_only("bash", args):
            return "skip", None
        raw_msg = last_line or f"exit code {exit_code}"
        return "fail", {
            "code": f"EXIT_{exit_code}",
            "field": None,
            "disc": normalize_reason(raw_msg),
            "msg": raw_msg,
            "immediate": False,
            "env": None,
            "footer_idx": footer_idx,
        }
    return "ok", None


def _clear_tool_streaks(ledger: dict[str, Any], incremented: set[str], tool_name: str) -> None:
    streaks = ledger["streaks"]
    for key in [k for k, v in streaks.items() if v.get("tool") == tool_name]:
        streaks.pop(key, None)
        incremented.discard(key)


def _bump_streak(
    streaks: dict[str, dict[str, Any]],
    key: str,
    tool_name: str,
    failure: Mapping[str, Any],
    args: Any,
) -> int:
    prev = streaks.get(key)
    ak = args_key(args)
    if prev is None:
        count = 1
        same_args = True
    else:
        count = int(prev.get("count") or 0) + 1
        same_args = bool(prev.get("same_args", True)) and (prev.get("last_args_key") == ak)
    streaks[key] = {
        "tool": tool_name,
        "error_code": failure["code"],
        "field": failure["field"],
        "discriminator": failure["disc"],
        "count": count,
        "last_message": failure["msg"],
        "last_args_key": ak,
        "same_args": same_args,
    }
    return count


def _rewrite_escalated_message(msg: ToolMessage, failure: Mapping[str, Any]) -> ToolMessage:
    env = failure.get("env")
    if isinstance(env, Mapping):
        updated = dict(env)
        updated["needs_human"] = True
        updated["next_step"] = _ESCALATED_NEXT_STEP
        return msg.model_copy(update={"content": json.dumps(updated, ensure_ascii=False), "status": "error"})
    lines = str(msg.content).splitlines()
    idx = int(failure.get("footer_idx", len(lines)))
    note = f"[{_ESCALATED_NEXT_STEP}]"
    if note not in lines:
        lines.insert(min(max(idx, 0), len(lines)), note)
    return msg.model_copy(update={"content": "\n".join(lines)})


def _record_failure(
    ledger: dict[str, Any],
    incremented: set[str],
    tc: Mapping[str, Any],
    msg: ToolMessage,
    failure: Mapping[str, Any],
) -> ToolMessage:
    tool_name = str(tc.get("name") or msg.name or "")
    key = _streak_key(tool_name, failure["code"], failure["disc"], has_field=bool(failure["field"]))
    first_hit = key not in incremented
    if first_hit:
        incremented.add(key)
        count = _bump_streak(ledger["streaks"], key, tool_name, failure, tc.get("args"))
    else:
        count = int(ledger["streaks"][key]["count"])
    immediate = bool(failure["immediate"])
    if immediate or (first_hit and count >= ESCALATION_THRESHOLD):
        if ledger.get("escalated") is None:
            ledger["escalated"] = _build_escalation_record(
                tool_name, failure["code"], failure["field"], repeated=not immediate
            )
        return _rewrite_escalated_message(msg, failure)
    return msg


def record_batch(
    tool_failures: Mapping[str, Any] | None,
    *,
    request_id: str,
    calls: Sequence[Mapping[str, Any]],
    messages: Sequence[ToolMessage],
) -> tuple[dict[str, Any], list[ToolMessage]]:
    """Update the retry ledger from a single tool batch and rewrite escalating receipts."""
    ledger = ensure_ledger(tool_failures, request_id)
    calls_by_id = {str(tc.get("id") or ""): tc for tc in calls}
    incremented: set[str] = set()
    updated_messages: list[ToolMessage] = []
    for msg in messages:
        tc = calls_by_id.get(str(msg.tool_call_id or "")) or {"name": msg.name, "args": {}}
        tool_name = str(tc.get("name") or msg.name or "")
        kind, failure = _classify_receipt(tc, msg)
        if kind == "ok":
            _clear_tool_streaks(ledger, incremented, tool_name)
            updated_messages.append(msg)
        elif kind == "fail" and failure is not None:
            updated_messages.append(_record_failure(ledger, incremented, tc, msg, failure))
        else:
            updated_messages.append(msg)
    return ledger, updated_messages
