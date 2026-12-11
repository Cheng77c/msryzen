"""Profile-driven tool integration sub-agent runtime, gates, and result contract."""
from __future__ import annotations

import json
import os
import re
import stat
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from topdown_agent import path_bounds
from topdown_agent.agent import bash_rules
from topdown_agent.agent.permissions import PermissionFacts
from topdown_agent.agent.tools import task_integrate_actions as _actions
from topdown_agent.agent.tools import task_integrate_lint as _lint
from topdown_agent.agent.tools import task_subagent_job as _subjob
from topdown_agent.agent.tools import toolpack_actions
from topdown_agent.agent.tools._shared import (
    Field,
    StableStructuredTool,
    ToolArgsSchema,
    _json,
    _make_envelope,
    exception_to_error,
    tool_error,
)
from topdown_agent.obs.usage import read_usage
from topdown_agent.service import pack_verification, sandbox_subagent, toolpacks
from topdown_agent.workspace import layout

_MAX_Q_LEN, _MAX_NOTE_LEN, _MAX_QUESTIONS, _MAX_ACTIONS = 300, 1500, 5, 6
_MAX_PARAMS, _MAX_LIST_ITEMS, _MAX_SMOKE_BYTES = 12, 12, 262144
_TRIAL_FILE_RE = re.compile(r"^trial-(\d+)\.json$")
_CHECK_DIR_RE = re.compile(r"^check-(\d+)$")

_INTEGRATE_PLATFORM_TOOLS = frozenset({
    "read_file", "list_directory", "file_search", "write_file", "edit_file", "register_toolpack",
})
_INTEGRATE_ALLOWED_TOOLS = _INTEGRATE_PLATFORM_TOOLS | frozenset({"bash"})
_collect_lint_warnings = _lint.collect_lint_warnings

_SUBAGENT_CARD_PATH = Path(__file__).resolve().parents[2] / "skills" / "tool-integration" / "SUBAGENT.md"
_PARENT_ISOLATION_NEXT = (
    "Act only on this structured receipt (status, check, smoke, failure reason, and next); "
    "on wake, treat this receipt as the recorded facts and do not read transcript, "
    "subagents/*.jsonl, or raw probe files or logs under record_dir (help.txt, tool.ini). "
    "Direct the user to inspect details in the UI if needed."
)


def tool_integration_script_path(script_name: str) -> str:
    """Return the resolved absolute path for a bundled tool-integration script."""
    return str((_SUBAGENT_CARD_PATH.parent / "scripts" / script_name).resolve())


@lru_cache(maxsize=1)
def _load_subagent_card() -> str:
    return _SUBAGENT_CARD_PATH.read_text(encoding="utf-8")


@dataclass(frozen=True)
class SubagentProfile:
    """Budget and capability profile for a sub-agent invocation."""

    name: str
    max_iterations: int
    wall_clock_s: float
    max_checks: int
    max_summary_chars: int


PROFILES: dict[str, SubagentProfile] = {
    "investigate": SubagentProfile(
        name="investigate", max_iterations=12, wall_clock_s=300.0, max_checks=0, max_summary_chars=4000,
    ),
    "integrate_tool": SubagentProfile(
        name="integrate_tool", max_iterations=50, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    ),
}


@dataclass(frozen=True)
class TaskRunHooks:
    """Dynamic references into ``task.py`` helpers so test monkeypatches apply."""

    bound_model: Callable[[list[BaseTool]], Any]
    decide: Callable[..., Any]
    emit: Callable[..., None]
    persist_transcript: Callable[..., Awaitable[str]]
    workspace_root: Callable[[Any, RunnableConfig | None], Any]


@dataclass(frozen=True)
class IntegrateRequest:
    """Input parameters forwarded from ``task`` for a profiled sub-agent call."""

    instruction: str
    expect: str
    profile: str
    tool_name: str | None
    parent_permissions: dict[str, Any] | None
    task_id: str


class QuestionItem(BaseModel):
    """Single structured user question returned in ``submit_result``."""

    question: str
    why: str = ""
    options: list[str] = Field(default_factory=list)
    default: str | None = None


class ActionItem(BaseModel):
    """Suggested parent action when user intervention or parent work is needed."""

    kind: str
    detail: str = ""


class ParamItem(BaseModel):
    """Exposed manifest parameter summary."""

    name: str
    meaning: str = ""


class SubmitResultSchema(ToolArgsSchema):
    """Schema for the closing ``submit_result`` tool inside ``integrate_tool``."""

    status: Literal["ready_to_register", "needs_confirmation", "needs_user", "needs_parent",
                    "cannot_integrate"] = Field(
        description="Proposed completion status; mechanically verified against check results.",
    )
    questions: list[QuestionItem] = Field(default_factory=list, description="Up to 5 concise questions.")
    parent_actions: list[ActionItem] = Field(default_factory=list, description="Actions for parent.")
    exposed_params: list[ParamItem] = Field(default_factory=list, description="Exposed tool parameters.")
    note: str = Field(default="", description="Brief factual summary of what worked or failed.")


@dataclass
class IntegrationTracker:
    """Mechanical state observed across tool calls inside ``integrate_tool``."""

    ws_real: Path
    draft_dir: Path
    integ_dir: Path
    checks_run: int = 0
    last_check_raw: dict[str, Any] | None = None
    has_disk_snapshot: bool = False
    disk_digest_after_check: str | None = None
    check_draft_digest: str | None = None
    draft_modified_after_check: bool = False
    submitted: dict[str, Any] | None = None
    proposed_calls: list[dict[str, Any]] = field(default_factory=list)
    proposal_attempts: int = 0
    lint_warnings: list[str] = field(default_factory=list)
    example_sources: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    rounds_done: int = 0
    last_tool: str | None = None
    last_outcome: str | None = None


@dataclass
class _LoopContext:
    subtools: dict[str, BaseTool]
    allowed_names: set[str]
    tracker: IntegrationTracker
    parent_state: dict[str, Any]
    sub_cfg: dict[str, Any]
    hooks: TaskRunHooks
    ws_real_str: str
    tool_name: str
    prof: SubagentProfile
    adapter: Any


def _clamp_str(text: Any, limit: int) -> str:
    s = str(text or "")
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _coerce_model(item: Any, cls: type[BaseModel]) -> Any | None:
    if isinstance(item, cls):
        return item
    return cls.model_validate(item) if isinstance(item, dict) else None


def _normalize_questions(raw: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for raw_item in raw[:_MAX_QUESTIONS]:
        q: QuestionItem | None = _coerce_model(raw_item, QuestionItem)
        if q is None:
            continue
        q_dict: dict[str, Any] = {"question": _clamp_str(q.question, _MAX_Q_LEN), "why": _clamp_str(q.why, _MAX_Q_LEN)}
        opts = [_clamp_str(o, _MAX_Q_LEN) for o in q.options[:6]]
        if opts:
            q_dict["options"] = opts
        if q.default is not None:
            q_dict["default"] = _clamp_str(q.default, _MAX_Q_LEN)
        out.append(q_dict)
    return out


def _normalize_actions(raw: list[Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for raw_item in raw[:_MAX_ACTIONS]:
        a: ActionItem | None = _coerce_model(raw_item, ActionItem)
        if a is not None:
            out.append({"kind": _clamp_str(a.kind, 80), "detail": _clamp_str(a.detail, _MAX_Q_LEN)})
    return out


def _normalize_params(raw: list[Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for raw_item in raw[:_MAX_PARAMS]:
        p: ParamItem | None = _coerce_model(raw_item, ParamItem)
        if p is not None:
            out.append({"name": _clamp_str(p.name, 80), "meaning": _clamp_str(p.meaning, _MAX_Q_LEN)})
    return out


def _normalize_submission(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": str(args.get("status") or "needs_user"),
        "questions": _normalize_questions(list(args.get("questions") or [])),
        "parent_actions": _normalize_actions(list(args.get("parent_actions") or [])),
        "exposed_params": _normalize_params(list(args.get("exposed_params") or [])),
        "note": _clamp_str(args.get("note"), _MAX_NOTE_LEN),
    }


def _build_submit_result_tool(tracker: IntegrationTracker) -> BaseTool:
    async def submit_result(
        status: str, questions: list[QuestionItem] | None = None, parent_actions: list[ActionItem] | None = None,
        exposed_params: list[ParamItem] | None = None, note: str = "",
    ) -> str:
        if status == "needs_confirmation" and not tracker.proposed_calls:
            return tool_error("NO_PROPOSED_ACTION", "needs_confirmation requires a proposed acquire or link.",
                              "Propose it with register_toolpack first, or submit another status.", field="status")
        tracker.submitted = _normalize_submission({
            "status": status, "questions": questions or [], "parent_actions": parent_actions or [],
            "exposed_params": exposed_params or [], "note": note,
        })
        return _json(_make_envelope(True, "submit_result", status=tracker.submitted["status"], data={"recorded": True}))

    return StableStructuredTool.from_function(
        coroutine=submit_result, name="submit_result", args_schema=SubmitResultSchema,
        description="Close the tool integration sub-agent run and submit structured findings.",
    )


def _list_safe_files(root: Path, base: Path, *, limit: int = 20) -> list[str]:
    if not root.exists() or os.path.islink(root) or not root.is_dir():
        return []
    found: list[str] = []
    for cur_dir, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not os.path.islink(Path(cur_dir) / d))
        for fname in sorted(files):
            fp = Path(cur_dir) / fname
            if not os.path.islink(fp):
                found.append(fp.relative_to(base).as_posix())
            if len(found) >= limit:
                return found
    return found


def build_resume_state(ws_real: Path, tool_name: str, *, prior_summary: str = "") -> str:
    """Build deterministic resume context when draft or integration artifacts exist."""
    draft_dir = ws_real / layout.TOOLPACK_DRAFTS_DIR / tool_name
    integ_dir = ws_real / layout.INTEGRATIONS_DIR / tool_name
    draft_files, integ_files = _list_safe_files(draft_dir, draft_dir), _list_safe_files(integ_dir, integ_dir)
    checks: list[str] = []
    if integ_dir.exists() and not os.path.islink(integ_dir):
        checks = sorted(
            p.name for p in integ_dir.iterdir()
            if p.is_dir() and not os.path.islink(p) and _CHECK_DIR_RE.match(p.name)
        )
    if not draft_files and not integ_files and not checks and not prior_summary:
        return ""
    parts = ["[续跑状态]"]
    if draft_files:
        parts.append("draft_files: " + ", ".join(draft_files))
    if checks:
        parts.append("checks (prior runs, not counted toward this delegation's limit): " + ", ".join(checks[-5:]))
    if integ_files:
        parts.append("integration_files: " + ", ".join(integ_files))
    if prior_summary:
        parts.append("prior_attempt: " + prior_summary)
    return "\n".join(parts)


def _no_symlink_in_tail(base: Path, target: Path) -> bool:
    if not path_bounds.str_within(str(base), str(target)):
        return True
    cur = base
    for part in target.parts[len(base.parts):]:
        cur = cur / part
        if os.path.islink(cur):
            return False
    return True


def _resolve_in_ws(raw_path: Any, ws_real: Path) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        return None
    cleaned = raw_path.strip()
    if ".." in cleaned.replace("\\", "/").split("/") or ".." in Path(cleaned).parts:
        return None
    cand = Path(os.path.expanduser(cleaned))
    joined = cand if cand.is_absolute() else (ws_real / cand)
    if not _no_symlink_in_tail(ws_real, joined):
        return None
    try:
        resolved = joined.resolve()
    except (OSError, RuntimeError, ValueError):
        return None
    if not path_bounds.is_within(ws_real, resolved):
        return None
    return resolved


def _is_writable_target(args: dict[str, Any], tracker: IntegrationTracker) -> bool:
    if args.get("elevated_paths"):
        return False
    raw = args.get("file_path") or args.get("path")
    target = _resolve_in_ws(raw, tracker.ws_real)
    if target is None:
        return False
    in_draft = path_bounds.is_within(tracker.draft_dir, target) and target != tracker.draft_dir
    in_integ = path_bounds.is_within(tracker.integ_dir, target) and target != tracker.integ_dir
    return in_draft or in_integ


def _gate_integrate_call(tc: dict[str, Any], ctx: _LoopContext) -> tuple[str | None, dict[str, Any] | None]:
    name, args = str(tc.get("name") or ""), tc.get("args") or {}
    if name not in ctx.allowed_names:
        err = tool_error("TOOL_NOT_ALLOWED_IN_SUBAGENT", f"'{name}' disabled.", "Use allowed tool or submit_result.")
        return err, None
    if name == "submit_result":
        return None, None
    if name in {"write_file", "edit_file"} and not _is_writable_target(args, ctx.tracker):
        err = tool_error("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", "Write out of scope.", "Stay inside draft/integ dirs.")
        return err, None
    if name == "register_toolpack" and (reg_err := _actions.gate_register_call(args, ctx, _resolve_in_ws)):
        return reg_err, None
    tid_raw = (ctx.sub_cfg.get("configurable") or {}).get("thread_id")
    thread_id = str(tid_raw) if tid_raw else None
    decision = _subjob.decide_with_thread(
        ctx.hooks.decide, (name, args, ctx.parent_state), workspace_root=ctx.ws_real_str,
        thread_id=thread_id, facts=PermissionFacts(subagent_draft_dir=ctx.tracker.draft_dir),
    )
    if decision.behavior == "ask" and _actions.is_proposal(name, args):
        return None, None  # the approval it asks for is the parent's; a proposal is never run here
    if decision.behavior == "ask":
        err = tool_error("TOOL_NEEDS_APPROVAL", decision.reason or f"'{name}' needs ask.", "Report via submit_result.")
        return err, None
    if decision.behavior != "allow":
        err = tool_error("PERMISSION_DENIED", decision.reason or f"'{name}' refused.", "Report via submit_result.")
        return err, None
    return None, getattr(decision, "demo_sandbox_plan", None)


def _parse_json_dict(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def _check_body(payload: dict[str, Any]) -> dict[str, Any]:
    inner = payload.get("data")
    return inner if isinstance(inner, dict) else payload


def _extract_digest(payload: dict[str, Any] | None) -> str | None:
    if not isinstance(payload, dict):
        return None
    trial = _check_body(payload).get("trial")
    if isinstance(trial, dict) and isinstance(trial.get("draft_digest"), str) and trial["draft_digest"]:
        return trial["draft_digest"]
    return None


def _record_example_path(raw: str, tracker: IntegrationTracker) -> None:
    target = _resolve_in_ws(raw, tracker.ws_real)
    if target is None or not path_bounds.is_within(tracker.draft_dir, target):
        return
    rel_in_draft = target.relative_to(tracker.draft_dir)
    if "example" in rel_in_draft.parts[:-1]:
        rel = target.relative_to(tracker.ws_real).as_posix()
        if rel not in tracker.example_sources and len(tracker.example_sources) < _MAX_LIST_ITEMS:
            tracker.example_sources.append(rel)


def _record_tool_outcome(name: str, args: dict[str, Any], result_str: str, tracker: IntegrationTracker) -> None:
    if name in {"write_file", "edit_file"}:
        target = _resolve_in_ws(args.get("file_path") or args.get("path"), tracker.ws_real)
        if target is not None and path_bounds.is_within(tracker.draft_dir, target):
            tracker.draft_modified_after_check = True
        if target is not None:
            _record_example_path(str(target), tracker)
        return
    if name == "register_toolpack" and _actions.counts_as_check(args):
        tracker.checks_run += 1
        tracker.last_check_raw = _parse_json_dict(result_str)
        tracker.draft_modified_after_check = False
        tracker.has_disk_snapshot = True
        tracker.disk_digest_after_check = pack_verification.digest_tree(tracker.draft_dir)
        tracker.check_draft_digest = _extract_digest(tracker.last_check_raw) or tracker.disk_digest_after_check
        tracker.lint_warnings = _lint.extract_check_lint_codes(tracker.last_check_raw)
        return
    if name == "bash":
        if (
            tracker.has_disk_snapshot
            and pack_verification.digest_tree(tracker.draft_dir) != tracker.disk_digest_after_check
        ):
            tracker.draft_modified_after_check = True
        _lint.collect_lint_warnings(result_str, tracker, commands=_lint.bash_commands(args))


def _collect_disk_examples(tracker: IntegrationTracker) -> list[str]:
    out = list(tracker.example_sources)
    for rel in _list_safe_files(tracker.draft_dir, tracker.ws_real, limit=_MAX_LIST_ITEMS * 4):
        if "/example/" in rel and rel not in out and len(out) < _MAX_LIST_ITEMS:
            out.append(rel)
    return out


def _read_json_nofollow(path: Path) -> dict[str, Any] | None:
    if os.path.islink(path):
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_SMOKE_BYTES:
            return None
        with os.fdopen(fd, "r", encoding="utf-8", errors="replace") as fh:
            fd = -1
            raw = fh.read(_MAX_SMOKE_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(raw) > _MAX_SMOKE_BYTES:
        return None
    return _parse_json_dict(raw)


def _as_str_list(val: Any) -> list[str]:
    if not isinstance(val, list):
        return []
    return [str(x) for x in val[:_MAX_LIST_ITEMS] if x is not None]


def _int_or_none(val: Any) -> int | None:
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def _normalize_products(primary: Any, fallback: Any = None) -> list[dict[str, Any]]:
    if isinstance(primary, list) and primary:
        items = primary
    elif isinstance(fallback, list):
        items = fallback
    else:
        items = []
    out: list[dict[str, Any]] = []
    for item in items[:_MAX_LIST_ITEMS]:
        if isinstance(item, dict):
            rows = item.get("data_rows", item.get("rows", item.get("records")))
            out.append({"file": item.get("file") or item.get("path"), "data_rows": _int_or_none(rows)})
    return out


def _max_numbered_entry(parent: Path, pattern: re.Pattern[str], *, sub: str | None = None) -> tuple[int, Path] | None:
    if not parent.exists() or os.path.islink(parent) or not parent.is_dir():
        return None
    best: tuple[int, Path] | None = None
    for entry in parent.iterdir():
        m = pattern.match(entry.name)
        if not m or os.path.islink(entry):
            continue
        target = (entry / sub) if sub else entry
        valid = (target.is_dir() and entry.is_dir()) if sub else target.is_file()
        if not valid or os.path.islink(target):
            continue
        idx = int(m.group(1))
        if best is None or idx > best[0]:
            best = (idx, target)
    return best


def _smoke_from_check_run(run_dir: Path) -> dict[str, Any] | None:
    status = _read_json_nofollow(run_dir / "status.json") or {}
    exec_doc = _read_json_nofollow(run_dir / "execution.json") or {}
    facts_doc = _read_json_nofollow(run_dir / "facts.json") or {}
    if not status and not exec_doc and not facts_doc:
        return None
    obs = exec_doc.get("observation") if isinstance(exec_doc.get("observation"), dict) else {}
    exec_facts = exec_doc.get("facts") if isinstance(exec_doc.get("facts"), dict) else {}
    facts = facts_doc or exec_facts
    raw_exit = obs.get("exit_code") if obs.get("exit_code") is not None else exec_doc.get("exit_code")
    if raw_exit is None:
        raw_exit = status.get("exit_code")
    exit_code = _int_or_none(raw_exit)
    status_low = str(status.get("status") or "").strip().lower()
    failed = exit_code not in (None, 0) or status.get("ok") is False or status_low in {"failed", "error"}
    outputs = obs.get("outputs") if isinstance(obs.get("outputs"), list) else exec_doc.get("outputs")
    return {
        "exit_code": exit_code,
        "products": _normalize_products(facts.get("products"), outputs),
        "processed": _as_str_list(facts.get("processed")),
        "verdict": "failed" if failed else "unverified",
    }


def _summarize_smoke(integ_dir: Path) -> dict[str, Any] | None:
    latest_trial = _max_numbered_entry(integ_dir, _TRIAL_FILE_RE)
    latest_check = _max_numbered_entry(integ_dir, _CHECK_DIR_RE, sub=".run")
    if latest_check is not None and (latest_trial is None or latest_check[0] > latest_trial[0]):
        return _smoke_from_check_run(latest_check[1])
    data = _read_json_nofollow(latest_trial[1]) if latest_trial is not None else None
    if data is None:
        return None
    return {
        "exit_code": _int_or_none(data.get("exit_code")),
        "products": _normalize_products(data.get("products")),
        "processed": _as_str_list(data.get("processed")),
        "verdict": str(data.get("verdict") or "unverified"),
    }


def _summarize_check(tracker: IntegrationTracker) -> dict[str, Any] | None:
    raw = tracker.last_check_raw
    if raw is None:
        return None
    if not raw.get("ok"):
        err = raw.get("error") if isinstance(raw.get("error"), dict) else {}
        return {
            "ready_to_register": False,
            "error_code": raw.get("error_code") or err.get("code", "CHECK_FAILED"),
            "draft_digest": tracker.check_draft_digest,
        }
    body = _check_body(raw)
    avail = body.get("availability") if isinstance(body.get("availability"), dict) else {}
    ex = body.get("example") if isinstance(body.get("example"), dict) else {}
    return {
        "ready_to_register": bool(body.get("ready_to_register")),
        "missing": _as_str_list(body.get("missing")),
        "availability": {
            "available": bool(avail.get("available")),
            "verified": bool(avail.get("verified", True)),
            "reasons": _as_str_list(avail.get("reasons")),
        },
        "example": {"ran": ex.get("ran"), "ok": ex.get("ok"), "records": _int_or_none(ex.get("records"))},
        "draft_digest": tracker.check_draft_digest,
    }


def _compute_final_status(tracker: IntegrationTracker, check_summary: dict[str, Any] | None) -> str:
    if (
        tracker.has_disk_snapshot
        and pack_verification.digest_tree(tracker.draft_dir) != tracker.disk_digest_after_check
    ):
        tracker.draft_modified_after_check = True
    check_ready = bool(check_summary and check_summary.get("ready_to_register"))
    clean_ready = tracker.submitted is not None and check_ready and not tracker.draft_modified_after_check
    if tracker.submitted is None:
        return "partial"
    if clean_ready:
        return "ready_to_register"
    if tracker.submitted["status"] == "ready_to_register":
        return "partial"
    return tracker.submitted["status"]


def _clamp_envelope(data: dict[str, Any], limit: int, builder: Callable[[dict[str, Any]], dict[str, Any]]) -> str:
    if len(_json(builder(data))) <= limit:
        return _json(builder(data))
    trimmed = dict(data)
    note = str(trimmed.get("note") or "")
    while note and len(_json(builder(trimmed))) > limit:
        note = note[: max(0, len(note) // 2)] + ("..." if len(note) > 20 else "")
        if len(note) <= 20:
            note = ""
        trimmed["note"] = note
    for key in ("parent_actions", "exposed_params", "questions", "example_sources", "lint_warnings"):
        items = list(trimmed.get(key) or [])
        while items and len(_json(builder(trimmed))) > limit:
            items.pop()
            trimmed[key] = items
    if len(_json(builder(trimmed))) > limit and isinstance(trimmed.get("check"), dict):
        trimmed["check"] = {"ready_to_register": trimmed["check"].get("ready_to_register"), "truncated": True}
    return _json(builder(trimmed))


def _req_err(code: str, msg: str, step: str) -> tuple[str, None]:
    return tool_error(code, msg, step), None


def _validate_integrate_request(req: IntegrateRequest, ws_root: str | None) -> tuple[str | None, str | None]:
    if req.profile != "integrate_tool":
        return _req_err("INVALID_ARGS", f"tool_name requires integrate_tool, got {req.profile!r}.", "Omit tool_name.")
    if not isinstance(req.tool_name, str) or not req.tool_name:
        return _req_err("INVALID_NAME", "tool_name is required for integrate_tool.", "Pass a kebab-case tool_name.")
    try:
        sandbox_subagent.validate_tool_name(req.tool_name)
    except ValueError as exc:
        return _req_err("INVALID_NAME", str(exc), "Pass a lowercase kebab-case tool_name.")
    if not ws_root or not os.path.isdir(ws_root):
        return _req_err("INVALID_ARGS", "Workspace directory is unavailable.", "Ensure workspace exists.")
    try:
        sandbox_subagent.scope_dirs(ws_root, req.tool_name, create=True)
    except ValueError as exc:
        return _req_err("WRITE_OUT_OF_SCOPE_IN_SUBAGENT", str(exc), "Remove symlink components under .msryzen.")
    return None, os.path.realpath(ws_root)


def _build_initial_messages(req: IntegrateRequest, ws_real: Path, prof: SubagentProfile,
                            *, prior_summary: str = "") -> list[BaseMessage]:
    draft_rel = f"{layout.TOOLPACK_DRAFTS_DIR}/{req.tool_name}"
    integ_rel = f"{layout.INTEGRATIONS_DIR}/{req.tool_name}"
    header = (
        f"You are the tool-integration sub-agent for `{req.tool_name}`.\n"
        f"Writable paths are strictly `{draft_rel}` and `{integ_rel}`; all other workspace files are read-only.\n"
        "Use `register_toolpack` actions (`plan`, `catalog`, `detect`, `help`, `scaffold`, `check`, `verify`; "
        "`acquire`/`link` are recorded as proposals) and file tools (`read_file`, `write_file`, `edit_file`, "
        "`list_directory`, `file_search`). Start with `register_toolpack(action='plan', suite=...)` and follow "
        f"`next_action`. Check/lint/smoke the draft via register_toolpack(action='check', path='{draft_rel}') "
        f"(at most {prof.max_checks} check/verify calls per delegation; prior `check-*` dirs do not count). "
        f"Never ask the user mid-run; stop via `submit_result`. Max rounds: {prof.max_iterations}.\n\n"
    )
    sys_prompt = header + _load_subagent_card()
    brief = req.instruction if not req.expect.strip() else f"{req.instruction}\n\n期望的答案形状：{req.expect}"
    resume_block = build_resume_state(ws_real, str(req.tool_name), prior_summary=prior_summary)
    human_text = brief if not resume_block else f"{brief}\n\n{resume_block}"
    return [SystemMessage(content=sys_prompt), HumanMessage(content=human_text)]


def _resume_gap(has_yaml: bool, chk: dict[str, Any] | None, *, modified: bool) -> str:
    if not has_yaml:
        return "draft suite.yml and meta.yml and pass check"
    if chk is None:
        return "run and pass check"
    return "pass check after edits" if modified else "fix check errors and pass check"


def _resume_guidance(
    ctx: _LoopContext, final_status: str, stopped_by: str, chk: dict[str, Any] | None, submitted: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """Append parent resume rules on partial/budget/timeout when pack manifest or check is incomplete."""
    actions = list(submitted.get("parent_actions") or [])
    has_yaml = toolpacks.has_draft_manifest(ctx.tracker.draft_dir)
    ok = bool(chk and chk.get("ready_to_register")) and not ctx.tracker.draft_modified_after_check
    if (final_status != "partial" and stopped_by not in {"budget", "timeout"}) or (has_yaml and ok):
        return _PARENT_ISOLATION_NEXT, actions
    gap = _resume_gap(has_yaml, chk, modified=ctx.tracker.draft_modified_after_check)
    note = (
        f" Resume via task(profile='integrate_tool', tool_name={ctx.tool_name!r}, instruction=...) within the 3-call"
        f" delegation limit to {gap}; do not run integration in bash or call register_toolpack prematurely."
    )
    return _PARENT_ISOLATION_NEXT + note, actions or [{"kind": "resume_integrate_tool", "detail": note.strip()}]


async def _build_payload(
    req: IntegrateRequest, ctx: _LoopContext, history: list[BaseMessage], outcome: tuple[int, str],
) -> dict[str, Any]:
    iterations, stopped_by = outcome
    tr = ctx.tracker
    check_summary, submitted = _summarize_check(tr), tr.submitted or {}
    final_status = _compute_final_status(tr, check_summary)
    tx = await ctx.hooks.persist_transcript(
        history, task_id=req.task_id, workspace_root=ctx.ws_real_str,
        thread_id=(ctx.sub_cfg.get("configurable") or {}).get("thread_id"), config=ctx.sub_cfg)
    nxt, p_act = _resume_guidance(ctx, final_status, stopped_by, check_summary, submitted)
    pack_rel = f"{layout.TOOLPACK_DRAFTS_DIR}/{ctx.tool_name}"
    return {
        "status": final_status, "tool_name": ctx.tool_name, "pack_path": pack_rel, "check": check_summary,
        "smoke": _summarize_smoke(tr.integ_dir), "lint_warnings": tr.lint_warnings,
        "example_sources": _collect_disk_examples(tr), "parent_actions": p_act, "next": nxt,
        "register_args": {"path": pack_rel} if final_status == "ready_to_register" else None,
        "proposed_calls": list(tr.proposed_calls),
        "questions": list(submitted.get("questions") or []), "note": str(submitted.get("note") or ""),
        "exposed_params": list(submitted.get("exposed_params") or []), "rounds": iterations, "stopped_by": stopped_by,
        "checks_run": tr.checks_run, "record_dir": f"{layout.INTEGRATIONS_DIR}/{ctx.tool_name}", "transcript": tx,
        "usage": {"input_tokens": tr.input_tokens, "output_tokens": tr.output_tokens},
    }


async def run_integrate_tool(
    adapter: Any, config: RunnableConfig | None, sibling_by_name: dict[str, BaseTool],
    req: IntegrateRequest, hooks: TaskRunHooks,
) -> str:
    """Execute a sandbox-narrowed, contract-enforced ``integrate_tool`` sub-agent run."""
    ws_root = await hooks.workspace_root(adapter, config)
    err, ws_real_str = _validate_integrate_request(req, ws_root)
    if err is not None or ws_real_str is None or req.tool_name is None:
        return err or tool_error("INVALID_ARGS", "Invalid integrate_tool request.", "Provide profile and tool_name.")

    ws_real = Path(ws_real_str)
    draft_dir, integ_dir = sandbox_subagent.scope_dirs(ws_real_str, req.tool_name, create=True)
    tracker = IntegrationTracker(ws_real=ws_real, draft_dir=draft_dir, integ_dir=integ_dir)
    allowed = _INTEGRATE_PLATFORM_TOOLS if bash_rules.unsandboxed() else _INTEGRATE_ALLOWED_TOOLS
    subtools = {k: v for k, v in sibling_by_name.items() if k in allowed}
    subtools["submit_result"] = _build_submit_result_tool(tracker)

    try:
        chain = hooks.bound_model(list(subtools.values()))
    except Exception as exc:  # noqa: BLE001 — provider misconfiguration
        return exception_to_error(exc, "task", {"instruction": req.instruction, "profile": req.profile})

    prof = PROFILES["integrate_tool"]
    parent_state = {**dict(req.parent_permissions or {}), "approval_mode": "auto"}
    cfg_extra = {**((config or {}).get("configurable") or {}), "skill_scope": req.task_id,
                 toolpack_actions.SUBAGENT_DRAFT_KEY: req.tool_name}
    sub_cfg = {**(config or {}), "configurable": cfg_extra}
    ctx = _LoopContext(
        subtools=subtools, allowed_names=set(subtools), tracker=tracker, parent_state=parent_state,
        sub_cfg=sub_cfg, hooks=hooks, ws_real_str=ws_real_str, tool_name=req.tool_name, prof=prof, adapter=adapter,
    )
    history = _build_initial_messages(req, ws_real, prof)
    return await _subjob.run_integrate_with_background(
        _subjob.IntegrateRunSpec(adapter, config, req, chain, history, ctx))


async def _run_round(chain: Any, history: list[BaseMessage], ctx: _LoopContext) -> str | None:
    try:
        ai: AIMessage = await chain.ainvoke(history, ctx.sub_cfg)
    except Exception:  # noqa: BLE001 — return partial contract on model error
        return "blocked"
    u = read_usage(ai)
    ctx.tracker.input_tokens += u.input_tokens
    ctx.tracker.output_tokens += u.output_tokens
    history.append(ai)
    tcs = list(getattr(ai, "tool_calls", None) or [])
    if not tcs:
        return "no_submit_result"
    for tc in tcs:
        history.append(await _exec_tool_call(tc, ctx))
        if ctx.tracker.submitted is not None:
            return "done"
    return None


async def _run_loop(chain: Any, history: list[BaseMessage], ctx: _LoopContext) -> tuple[int, str]:
    started = time.monotonic()
    iterations = 0
    with sandbox_subagent.narrowed_scope(ctx.ws_real_str, ctx.tool_name):
        for iteration in range(1, ctx.prof.max_iterations + 1):
            if time.monotonic() - started > ctx.prof.wall_clock_s:
                return iterations, "timeout"
            iterations = iteration
            ctx.tracker.rounds_done = iterations
            stop_reason = await _run_round(chain, history, ctx)
            if stop_reason is not None:
                return iterations, stop_reason
    return iterations, "budget"


async def _exec_tool_call(tc: dict[str, Any], ctx: _LoopContext) -> ToolMessage:
    name, tc_id, args = str(tc.get("name") or ""), str(tc.get("id") or ""), tc.get("args") or {}
    gate_err, demo_plan = _gate_integrate_call(tc, ctx)
    if gate_err is None and _actions.is_proposal(name, args):
        gate_err = await _actions.propose(args, ctx)
    if gate_err is not None:
        ctx.tracker.last_tool, ctx.tracker.last_outcome = name, _subjob.tool_outcome_code(gate_err)
        return ToolMessage(content=gate_err, tool_call_id=tc_id, name=name)
    ctx.tracker.last_tool, ctx.tracker.last_outcome = name, "running"
    try:
        raw = await _subjob.ainvoke_with_demo_plan(
            ctx.subtools[name], args, ctx.sub_cfg, demo_plan, tool_call_id=tc_id,
        )
        result_str = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
    except Exception as exc:  # noqa: BLE001 — surface tool failure back to sub-agent
        result_str = exception_to_error(exc, name, args)
    ctx.tracker.last_outcome = _subjob.tool_outcome_code(result_str)
    _record_tool_outcome(name, args, result_str, ctx.tracker)
    return ToolMessage(content=result_str, tool_call_id=tc_id, name=name)
