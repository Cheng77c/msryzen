"""Goal requirements ledger: validation, excerpts, fallback freeze, compute gate, and tool/API mutations."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import sqlite3
import time
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from topdown_agent.agent import goal_replay, goal_state, goal_store, goal_verify
from topdown_agent.agent.tools._shared import _json, _make_envelope, error_envelope, tool_error
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database, WriteTx
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import thread_events

logger = logging.getLogger(__name__)

MAX_REQUIREMENTS = 12
DRAFT_FALLBACK_TURNS = 2
CHECK_KINDS = frozenset({"run", "artifact", "replay", "judgment"})
AGENT_SOURCES = frozenset({"objective", "implied"})
ALL_SOURCES = frozenset({"objective", "implied", "user"})
VALID_JOB_KINDS = frozenset({"workflow", "autosearch", "conversion", "bash"})
CHANGE_OPS = frozenset({"modify", "retire"})

_NEXT_EXCERPT = (
    "Quote a contiguous phrase from the objective (whitespace ignored), "
    "or set source='implied' with a reason."
)
_NEXT_RUNS_PENDING = (
    "For runs still in flight, end this turn and wait for their end notifications "
    "(they arrive automatically, so do not poll); if any run is NEEDS_DECISION or "
    "INTERRUPTED, it will not finish on its own—inspect it and decide or resubmit "
    "before claiming completion."
)
_NEXT_NOT_BLOCKED = (
    "Keep working: background runs report back automatically; "
    "waiting_user is only for what only the user provides."
)
_NO_ACTIVE_GOAL = (
    "GOAL_NOT_ACTIVE",
    "There is no active goal in this conversation.",
    "Goal mode is not active in this conversation; continue handling the request with ordinary conversation tools.",
)


def normalize_whitespace(text: str) -> str:
    """Collapse whitespace runs for excerpt comparison against objective text."""
    return " ".join(str(text or "").split())


def _parse_json(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except ValueError:
        return fallback


def serialize_requirement_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Serialize one goal_requirement row to the API and tool whitelist view shape."""
    return {
        "id": str(row["req_id"]),
        "excerpt": str(row["excerpt"]),
        "source": str(row["source"]),
        "check": str(row["check_kind"]),
        "acceptance": str(row["acceptance"]),
        "added_by": str(row["added_by"]),
        "ambiguous": bool(row["ambiguous"]),
        "interpretations": _parse_json(row["interpretations_json"], []) if row["interpretations_json"] else [],
        "status": str(row["status"]),
        "last_failures": _parse_json(row["last_failures_json"], []),
    }


def load_ledger_view(goal_id: str | None) -> dict[str, Any]:
    """Read the serialized goal ledger metadata and active requirements read-only."""
    empty = {"items": [], "state": "draft", "confirmed_by_user": False, "pending_changes": []}
    database = goal_store.db_path()
    if not goal_id or not database.is_file():
        return empty
    try:
        with contextlib.closing(goal_store._connect_ro(database)) as conn:
            row = conn.execute(
                "SELECT ledger_state, ledger_confirmed_by_user, pending_changes_json FROM goal WHERE goal_id = ?",
                (goal_id,),
            ).fetchone()
            if row is None:
                return empty
            reqs = conn.execute(
                "SELECT req_id, excerpt, source, check_kind, acceptance, ambiguous, "
                "interpretations_json, status, last_failures_json, added_by "
                "FROM goal_requirement WHERE goal_id = ? AND retired_at IS NULL ORDER BY ordinal",
                (goal_id,),
            ).fetchall()
    except (sqlite3.Error, OSError):
        return empty
    return {
        "items": [serialize_requirement_row(r) for r in reqs],
        "state": str(row["ledger_state"]),
        "confirmed_by_user": bool(row["ledger_confirmed_by_user"]),
        "pending_changes": _parse_json(row["pending_changes_json"], []),
    }


def ledger_prompt_summary(goal: Mapping[str, Any]) -> str:
    """Render concise model-facing instructions and current ledger entries."""
    view = load_ledger_view(goal.get("goal_id"))
    state = view["state"] if goal.get("goal_id") and view["items"] else str(goal.get("ledger_state") or "draft")
    if state != "frozen":
        return (
            "- Requirements ledger is in DRAFT: before calling run_workflow, start_autosearch, "
            "convert_library(start/verify), or claiming completion, freeze requirements with "
            "update_goal(action=\"set_requirements\", requirements=[...]). Every item needs an "
            "excerpt matching the objective (whitespace normalized) or source=\"implied\" with reason, "
            "plus check_kind in (run, artifact, replay, judgment) and acceptance. Set ambiguous=true "
            "with >=2 interpretations only when genuine ambiguity blocks freezing."
        )
    status_note = "confirmed" if view["confirmed_by_user"] else "unconfirmed"
    lines = [f"Ledger requirements (frozen, {status_note}):"]
    for item in view["items"]:
        lines.append(f"  - {item['id']} [{item['status']} | {item['check']}] {item['excerpt']} -> {item['acceptance']}")
    if view["pending_changes"]:
        lines.append(f"  - Pending proposed changes awaiting user review: {len(view['pending_changes'])}")
    return "\n".join(lines)


def _validate_ambiguity(raw: Mapping[str, Any]) -> tuple[bool, list[str], tuple[str, str, str, str] | None]:
    ambiguous = bool(raw.get("ambiguous"))
    interps = list(dict.fromkeys(str(x).strip() for x in (raw.get("interpretations") or []) if str(x).strip()))
    if ambiguous and len(interps) < 2:
        return True, interps, ("INVALID_ARGUMENT", "ambiguous requirements need >= 2 distinct interpretations.",
                               "Provide interpretations=[option_a, option_b, ...].", "interpretations")
    return ambiguous, interps, None


def _validate_single_requirement(
    raw: Mapping[str, Any], objective: str, *, require_reason: bool, default_source: str | None,
) -> tuple[dict[str, Any] | None, tuple[str, str, str, str] | None]:
    excerpt = str(raw.get("excerpt") or "").strip()
    if not excerpt:
        return None, ("INVALID_ARGUMENT", "requirement excerpt is required.", "Provide excerpt.", "excerpt")
    source_raw = raw.get("source")
    source = default_source if source_raw is None else str(source_raw).strip()
    if source not in AGENT_SOURCES:
        return None, ("INVALID_ARGUMENT", "source must be objective or implied.", "Set source.", "source")
    check_kind = str(raw.get("check_kind") or raw.get("check") or "").strip()
    if check_kind not in CHECK_KINDS:
        return None, ("INVALID_ARGUMENT", "Invalid check_kind.", "Use run|artifact|replay|judgment.", "check_kind")
    acceptance = str(raw.get("acceptance") or "").strip()
    if not acceptance:
        return None, ("INVALID_ARGUMENT", "acceptance criterion is required.", "Provide acceptance.", "acceptance")
    reason = str(raw.get("reason") or "").strip() or None
    if (require_reason or source == "implied") and not reason:
        return None, ("INVALID_ARGUMENT", "reason is required for implied or added items.", "Explain why.", "reason")
    if source == "objective" and normalize_whitespace(excerpt) not in normalize_whitespace(objective):
        return None, ("excerpt_not_in_objective", f"Excerpt {excerpt!r} not in objective.", _NEXT_EXCERPT, "excerpt")
    ambiguous, unique_interps, amb_err = _validate_ambiguity(raw)
    if amb_err is not None:
        return None, amb_err
    return {
        "excerpt": excerpt, "source": source, "check_kind": check_kind, "acceptance": acceptance,
        "reason": reason, "ambiguous": 1 if ambiguous else 0,
        "interpretations_json": json.dumps(unique_interps, ensure_ascii=False) if ambiguous else None,
    }, None


def _err_from_tuple(err: tuple[str, str, str, str]) -> str:
    return tool_error(err[0], err[1], err[2], field=err[3])


def _thread_id(config: Any) -> str:
    return str(((config or {}).get("configurable") or {}).get("thread_id") or "")


async def compute_launch_refusal(config: Any, job_kind: str) -> dict[str, Any] | None:
    """Shared compute-launch gate for workflow, autosearch, conversion, and background bash."""
    if job_kind not in VALID_JOB_KINDS:
        raise ValueError(f"Unsupported computation job_kind: {job_kind}")
    tid = _thread_id(config)
    if tid and (goal := await asyncio.to_thread(goal_store.load, tid)) is not None:
        from topdown_agent.agent import goal_controller

        if (paused := goal_controller.paused_launch_refusal(tid, job_kind, goal)) is not None:
            return paused
        if (job_kind != "bash" and goal.get("status") == goal_state.ACTIVE
                and goal.get("ledger_state", "draft") != "frozen"):
            return error_envelope(
                "GOAL_REQUIREMENTS_FIRST",
                f"Cannot launch {job_kind} computation before the goal requirements ledger is frozen.",
                'Call update_goal(action="set_requirements", requirements=[...]) first, then launch computation.',
                field="requirements", data={"job_kind": job_kind},
            )
    return None


def _freeze_wait_extra(
    row: Mapping[str, Any], claim_row: Mapping[str, Any] | None, validated: list[dict[str, Any]],
) -> dict[str, Any] | None:
    amb_rows = [r for r in validated if r["ambiguous"]]
    if not amb_rows:
        return None
    wait_params = {
        "ambiguous": [r["req_id"] for r in amb_rows],
        "items": [{"id": r["req_id"], "excerpt": r["excerpt"],
                   "interpretations": json.loads(r["interpretations_json"] or "[]")} for r in amb_rows],
    }
    cur = goal_store._row_to_goal(row, claim_row)
    next_g = goal_state.transition(cur, goal_state.WaitForUser("confirm_ledger", wait_params), now=time.time()).goal
    assert next_g is not None
    ctrl = goal_state.build_controller_payload(next_g, goal_store._iso_to_ts(row["created_at"]))
    return {**goal_store._db_status_fields(next_g, row), "controller_json": json.dumps(ctrl, ensure_ascii=False)}


def _validate_batch_for_row(
    objective: str, goal_id: str, raw_items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, tuple[str, str, str, str] | None]:
    validated: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_items, start=1):
        item, err = _validate_single_requirement(raw, objective, require_reason=False, default_source="objective")
        if err is not None:
            return None, err
        assert item is not None
        validated.append({**item, "goal_id": goal_id, "req_id": f"R{idx}", "ordinal": idx, "added_by": "agent"})
    return validated, None


def _freeze_sync(thread_id: str, raw_items: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
    goal_store.validate_thread_id(thread_id)
    err_box: list[tuple[str, str, str, str]] = []
    code_box: list[str] = []

    async def _do(db: Database) -> dict[str, Any] | None:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, thread_id)
            if row is None or row["status"] != goal_state.ACTIVE:
                code_box.append("NOT_FOUND")
                return None
            if row["ledger_state"] != "draft":
                code_box.append("LEDGER_ALREADY_FROZEN")
                return None
            gid = str(row["goal_id"])
            validated, err = _validate_batch_for_row(str(row["objective"]), gid, raw_items)
            if err is not None or validated is None:
                err_box.append(err or ("INVALID_ARGUMENT", "Invalid requirements.", "Retry.", "requirements"))
                return None
            extra = _freeze_wait_extra(row, await goals_repo.pending_claim(tx, gid), validated)
            saved = await goals_repo.freeze_ledger(
                tx, gid, int(row["rev"]), validated, confirmed_by_user=False, extra_goal_changes=extra,
            )
            if saved is None:
                code_box.append("LEDGER_ALREADY_FROZEN")
                return None
            return goal_store._row_to_goal(saved, await goals_repo.pending_claim(tx, gid))

    updated = goal_store._run_write(_do)
    if err_box:
        return None, _err_from_tuple(err_box[0])
    if code_box:
        if code_box[0] == "NOT_FOUND":
            return None, tool_error(*_NO_ACTIVE_GOAL)
        return None, tool_error("LEDGER_ALREADY_FROZEN", "The ledger is already frozen.",
                                "Use add_requirement or propose_change instead.")
    if updated is not None:
        thread_events.publish(thread_id, "goal")
    return updated, None


def _next_req_id(all_rows: list[Any]) -> tuple[str, int]:
    max_ord = max((int(r["ordinal"]) for r in all_rows), default=0)
    rids = [str(r["req_id"]) for r in all_rows]
    nums = [int(rid[1:]) for rid in rids if rid.startswith("R") and rid[1:].isdigit()]
    return f"R{max(nums, default=0) + 1}", max_ord + 1


async def _append_precheck(tx: Any, row: Mapping[str, Any] | None) -> tuple[str, str, str] | None:
    if row is None or row["status"] != goal_state.ACTIVE:
        return _NO_ACTIVE_GOAL
    if row["ledger_state"] != "frozen":
        return ("LEDGER_NOT_FROZEN", "Freeze the ledger with set_requirements first.", "Call set_requirements.")
    gid = str(row["goal_id"])
    has_claim = (
        _parse_json(row["controller_json"], {}).get("completion_claim")
        or await goals_repo.pending_claim(tx, gid)
    )
    if has_claim:
        return ("GOAL_CLAIM_PENDING", "Cannot add requirements while a claim is pending.", "Resolve claim first.")
    if len(await goals_repo.active_requirements(tx, gid)) >= MAX_REQUIREMENTS:
        return ("INVALID_ARGUMENT", f"At most {MAX_REQUIREMENTS} active requirements allowed.", "Use propose_change.")
    return None


def _append_sync(thread_id: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    goal_store.validate_thread_id(thread_id)
    err_box: list[tuple[str, str, str, str]] = []
    state_err: list[tuple[str, str, str]] = []

    async def _do(db: Database) -> dict[str, Any] | None:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, thread_id)
            if (pre := await _append_precheck(tx, row)) is not None:
                state_err.append(pre)
                return None
            assert row is not None
            gid = str(row["goal_id"])
            item, err = _validate_single_requirement(
                payload, str(row["objective"]), require_reason=True, default_source=None,
            )
            if err is not None or item is None:
                err_box.append(err or ("INVALID_ARGUMENT", "Invalid requirement.", "Check fields.", "requirements"))
                return None
            all_reqs = await goals_repo.requirements(tx, gid)
            req_id, ordinal = _next_req_id(all_reqs)
            req_row = {**item, "goal_id": gid, "req_id": req_id, "ordinal": ordinal, "added_by": "agent"}
            claim = await goals_repo.pending_claim(tx, gid)
            extra = _freeze_wait_extra(row, claim, [*(r for r in all_reqs if r["retired_at"] is None), req_row])
            if extra is not None:
                extra["ledger_confirmed_by_user"] = 0
            res = await goals_repo.append_requirement(tx, gid, int(row["rev"]), req_row, extra_goal_changes=extra)
            if res is None:
                state_err.append(("GOAL_CLAIM_PENDING", "Cannot add requirement while a claim is pending.", "Retry."))
                return None
            return goal_store._row_to_goal(res[0], claim)

    updated = goal_store._run_write(_do)
    if err_box:
        return None, _err_from_tuple(err_box[0])
    if state_err:
        return None, tool_error(*state_err[0])
    if updated is not None:
        thread_events.publish(thread_id, "goal")
    return updated, None


def _propose_sync(thread_id: str, payload: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    req_id, op = str(payload.get("req_id") or "").strip(), str(payload.get("op") or "").strip()
    reason = str(payload.get("reason") or "").strip()
    if not req_id or op not in CHANGE_OPS or not reason:
        return None, tool_error("INVALID_ARGUMENT", "propose_change requires req_id, op, and reason.", "Retry.")
    proposed = {k: payload[k] for k in ("excerpt", "check_kind", "acceptance") if payload.get(k)}
    if op == "modify" and not proposed:
        return None, tool_error(
            "INVALID_ARGUMENT", "op='modify' requires excerpt, check_kind, or acceptance.", "Retry.",
        )
    if "check_kind" in proposed and proposed["check_kind"] not in CHECK_KINDS:
        return None, tool_error("INVALID_ARGUMENT", "Invalid check_kind in proposed change.", "Use valid check_kind.")
    goal_store.validate_thread_id(thread_id)
    state_err: list[tuple[str, str, str]] = []

    async def _do(db: Database) -> dict[str, Any] | None:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, thread_id)
            if row is None or row["status"] != goal_state.ACTIVE:
                state_err.append(_NO_ACTIVE_GOAL)
                return None
            if row["ledger_state"] != "frozen":
                state_err.append(("LEDGER_NOT_FROZEN", "Freeze the ledger first.", "Call set_requirements."))
                return None
            gid = str(row["goal_id"])
            if req_id not in {str(r["req_id"]) for r in await goals_repo.active_requirements(tx, gid)}:
                state_err.append((
                    "INVALID_ARGUMENT",
                    f"Unknown active requirement {req_id!r}.",
                    "Check the active requirement IDs in the goal ledger and pass a valid req_id.",
                ))
                return None
            pending = _parse_json(row["pending_changes_json"], [])
            entry = {"id": f"chg-{uuid.uuid4().hex[:8]}", "req_id": req_id, "op": op, "reason": reason, **proposed}
            pending.append(entry)
            chg = {"pending_changes_json": json.dumps(pending, ensure_ascii=False)}
            saved = await goals_repo.save(tx, gid, int(row["rev"]), chg)
            return goal_store._row_to_goal(saved, await goals_repo.pending_claim(tx, gid)) if saved else None

    updated = goal_store._run_write(_do)
    if state_err:
        return None, tool_error(*state_err[0])
    if updated is not None:
        thread_events.publish(thread_id, "goal")
    return updated, None


def _ok_goal(goal: Mapping[str, Any] | None, msg: str) -> str:
    return _json(_make_envelope(ok=True, kind="goal", data={"goal": _tool_goal_view(goal)}, message=msg))


async def _handle_set_requirements(config: Any, payload: dict[str, Any]) -> str:
    raw_reqs = payload.get("requirements")
    if not isinstance(raw_reqs, list) or not (1 <= len(raw_reqs) <= MAX_REQUIREMENTS):
        return tool_error("INVALID_ARGUMENT", f"set_requirements needs 1 to {MAX_REQUIREMENTS} requirement items.",
                          "Pass requirements=[...].", field="requirements")
    items = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in raw_reqs]
    updated, err = await asyncio.to_thread(_freeze_sync, _thread_id(config), items)
    if err is not None:
        return err
    if updated and updated.get("wait_kind") == "confirm_ledger":
        return _ok_goal(updated, "Requirements ledger frozen; waiting for user confirmation of ambiguous items.")
    view = load_ledger_view(updated["goal_id"]) if updated else {}
    return _ok_goal(updated, f"Requirements ledger frozen ({len(view.get('items', []))} items).")


async def _handle_add_requirement(config: Any, payload: dict[str, Any]) -> str:
    updated, err = await asyncio.to_thread(_append_sync, _thread_id(config), payload)
    if err is not None:
        return err
    msg = ("Requirement appended to ledger; waiting for user confirmation of ambiguous items."
           if updated and updated.get("wait_kind") == "confirm_ledger" else "Requirement appended to ledger.")
    return _ok_goal(updated, msg)


async def _handle_propose_change(config: Any, payload: dict[str, Any]) -> str:
    updated, err = await asyncio.to_thread(_propose_sync, _thread_id(config), payload)
    return err if err is not None else _ok_goal(updated, "Change proposal recorded; continue under the frozen ledger.")


def load_last_verification(goal_id: str | None) -> dict[str, Any] | None:
    """Read the latest completed claim verification summary for API/tool goal views."""
    database = goal_store.db_path()
    if not goal_id or not database.is_file():
        return None
    try:
        with contextlib.closing(goal_store._connect_ro(database)) as conn:
            c = conn.execute(
                "SELECT verified_at, state, failures_json FROM goal_claim WHERE goal_id = ? "
                "AND state != 'pending' ORDER BY COALESCE(verified_at, claimed_at) DESC, rowid DESC LIMIT 1",
                (goal_id,),
            ).fetchone()
    except (sqlite3.Error, OSError):
        return None
    return ({"at": goal_store._iso_to_ts(c["verified_at"]), "result": str(c["state"]),
             "failures": _parse_json(c["failures_json"], [])} if c is not None else None)


def _tool_goal_view(goal: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if goal is None:
        return None
    gid = str(goal.get("goal_id") or "")
    keys = ("objective", "status", "cause", "wait_kind", "turns", "budget", "auto_approvals", "agent_note")
    return {**{k: goal.get(k) for k in keys}, "ledger": load_ledger_view(gid),
            "last_verification": load_last_verification(gid)}


async def _handle_needs_user(config: Any, payload: dict[str, Any]) -> str:
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent import request_scope, request_state
    if not (reason := str(payload.get("reason") or "").strip()):
        return tool_error("INVALID_ARGUMENT", "reason is required for needs_user.",
                          "Send update_goal again with a non-empty reason.", field="reason")
    tid = _thread_id(config)
    seg, sk = request_scope.segments.for_thread(tid), request_state.SegmentKind
    auto = seg is not None and (seg.kind == sk.GOAL_CONTINUE or (seg.kind == sk.WAKE and seg.mode == "continue"))
    fallback = str(((config or {}).get("configurable") or {}).get("run_id") or "")
    turn = seg.run_id if auto else ("" if seg is not None else fallback)
    res: dict[str, Any] = {"reported": 0, "waiting": False}

    def _apply(goal: dict[str, Any]) -> bool | None:
        if goal.get("status") != goal_mode.ACTIVE:
            return False
        reports = [r for r in goal.get("block_reports") or [] if isinstance(r, str)]
        if turn and turn not in reports:
            reports.append(turn)
        goal["block_reports"] = reports[-goal_mode.BLOCKED_TURNS:]
        res["reported"] = len(goal["block_reports"]) or -1
        if len(goal["block_reports"]) < goal_mode.BLOCKED_TURNS:
            return None
        nxt = goal_state.transition(goal, goal_state.WaitForUser("needs_user", agent_note=reason), now=time.time()).goal
        assert nxt is not None
        goal.clear()
        goal.update(nxt)
        res["waiting"] = True
        return None

    updated = await asyncio.to_thread(goal_mode.update, tid, _apply)
    if not res["reported"]:
        return tool_error(*_NO_ACTIVE_GOAL)
    if res["waiting"]:
        return _ok_goal(updated, "Goal marked waiting_user.")
    return tool_error(
        "NOT_BLOCKED_YET",
        f"Not marked waiting_user (reported in {max(res['reported'], 0)} "
        f"of {goal_mode.BLOCKED_TURNS} consecutive turns).",
        _NEXT_NOT_BLOCKED,
    )


async def _claim_workspace(adapter: Any, thread_id: str) -> Path:
    root: Any = None
    with contextlib.suppress(Exception):
        if adapter is not None and hasattr(adapter, "_workspace_root_for"):
            root = await adapter._workspace_root_for(thread_id)
        if root is None and adapter is not None:
            root = getattr(adapter, "_workspace_root", None)
    return await asyncio.to_thread(lambda: Path(root).resolve()) if root else Path("/__no_workspace__")


def _claim_pending_tuple(goal: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    return ("GOAL_CLAIM_PENDING", "A completion claim is already recorded and waits for platform verification.",
            "End this turn without calling update_goal again.", {"goal": _tool_goal_view(goal)})


def _format_precheck_error(goal: Mapping[str, Any], errors: list[dict[str, Any]]) -> str:
    first = errors[0]
    code, msg = str(first.get("code") or "INVALID_ARGUMENT"), "; ".join(
        f"{e.get('code')}: {e.get('message')}" for e in errors)
    nxt = (_NEXT_RUNS_PENDING if code == "GOAL_RUNS_PENDING"
           else str(first.get("hint") or "Fix the listed claim evidence errors and call action='claim' again."))
    return tool_error(code, msg, nxt, field=first.get("field"), data={"goal": _tool_goal_view(goal), "errors": errors})


async def _insert_claim_cas(tid: str, pre: goal_verify.PrecheckResult, note: str | None) -> str:
    claim_id = uuid.uuid4().hex
    err_box: list[tuple[str, str, str, dict[str, Any] | None]] = []

    async def _do(db: Database) -> dict[str, Any] | None:
        async with db.write() as tx:
            row = await goals_repo.open_for_thread(tx, tid)
            if row is None or row["status"] != goal_state.ACTIVE:
                err_box.append((*_NO_ACTIVE_GOAL, None))
                return None
            gid = str(row["goal_id"])
            if (existing := await goals_repo.pending_claim(tx, gid)) is not None:
                err_box.append(_claim_pending_tuple(goal_store._row_to_goal(row, existing)))
                return None
            from topdown_agent.agent.request_scope import segments

            seg = segments.for_thread(tid)
            try:
                claim_row = await goals_repo.insert_claim(tx, {
                    "claim_id": claim_id, "goal_id": gid,
                    "segment_run_id": seg.run_id if seg is not None else "",
                    "ledger_version": int(row["ledger_version"]), "note": note,
                    "evidence_json": json.dumps(list(pre.normalized_requirements), ensure_ascii=False),
                    "signatures_json": json.dumps(pre.signatures, ensure_ascii=False),
                }, expect_rev=int(row["rev"]))
            except sqlite3.IntegrityError:
                cur = goal_store._row_to_goal(row, await goals_repo.pending_claim(tx, gid))
                err_box.append(_claim_pending_tuple(cur))
                return None
            if claim_row is None:
                err_box.append(("CONFLICT", "Goal changed during claim submission; retry.", "Retry.", None))
                return None
            return goal_store._row_to_goal(row, claim_row)

    saved = await asyncio.to_thread(goal_store._run_write, _do)
    if err_box:
        return tool_error(err_box[0][0], err_box[0][1], err_box[0][2], data=err_box[0][3])
    thread_events.publish(tid, "goal")
    return _ok_goal(saved, "Completion claim recorded for platform verification after this turn ends; "
                           "summarize findings for the user and do not call update_goal again.")


async def _runs_pending(thread_id: str) -> bool:
    try:
        from topdown_agent.runtime.state_db import get_job_store
        return await get_job_store().thread_has_active_jobs(thread_id, unresolved=True)
    except Exception:  # noqa: BLE001 - no store in unit tests or API-only process
        return False


async def _handle_claim(adapter: Any, config: Any, payload: dict[str, Any]) -> str:
    from topdown_agent.agent import goal as goal_mode

    if not (tid := _thread_id(config)):
        return tool_error(*_NO_ACTIVE_GOAL)
    goal_store.validate_thread_id(tid)
    if (latest := await asyncio.to_thread(goal_store.load_latest, tid)) is None:
        return tool_error(*_NO_ACTIVE_GOAL)
    if latest.get("status") in (*goal_mode.AUDITED_STATUSES, goal_state.IMPOSSIBLE):
        return tool_error("GOAL_ALREADY_COMPLETE", f"The goal is already complete ({latest.get('status')}).",
                          "Give the user your final answer in plain language.", data={"goal": _tool_goal_view(latest)})
    if latest.get("status") != goal_state.ACTIVE:
        return tool_error(*_NO_ACTIVE_GOAL)
    if latest.get("ledger_state", "draft") != "frozen":
        return tool_error("GOAL_REQUIREMENTS_FIRST", "Freeze the requirements ledger before claiming completion.",
                          'Call update_goal(action="set_requirements", requirements=[...]) first.')
    if latest.get("completion_claim"):
        err = _claim_pending_tuple(latest)
        return tool_error(err[0], err[1], err[2], data=err[3])
    workspace, runs_pending, db = (
        await _claim_workspace(adapter, tid), await _runs_pending(tid), await asyncio.to_thread(goal_store._database),
    )
    if not db.is_open:
        await ensure_open(db)
    async with db.read() as conn:
        pre = await goal_verify.precheck_claim(
            conn, goal_id=str(latest["goal_id"]), thread_id=tid, workspace=workspace,
            claim={"requirements": payload.get("requirements")},
        )
    errs = list(pre.errors)
    if runs_pending and not any(e.get("code") == "GOAL_RUNS_PENDING" for e in errs):
        errs.insert(0, goal_replay.make_precheck_error("GOAL_RUNS_PENDING", "Thread still has active or pending runs."))
    return (_format_precheck_error(latest, errs) if errs
            else await _insert_claim_cas(tid, pre, str(payload.get("note") or "").strip() or None))


async def execute_update_goal(adapter: Any, config: Any, payload: dict[str, Any]) -> str:
    """Dispatch update_goal actions cleanly across ledger management, claims, and user waits."""
    action = str(payload.get("action") or "").strip()
    if action == "set_requirements":
        return await _handle_set_requirements(config, payload)
    if action == "add_requirement":
        return await _handle_add_requirement(config, payload)
    if action == "propose_change":
        return await _handle_propose_change(config, payload)
    if action == "needs_user":
        return await _handle_needs_user(config, payload)
    if action == "claim":
        return await _handle_claim(adapter, config, payload)
    return tool_error("INVALID_ARGUMENT", f"Unsupported action {action!r}.",
                      "Use set_requirements, add_requirement, propose_change, claim, or needs_user.", field="action")


async def freeze_fallback_in_tx(tx: WriteTx, row: Mapping[str, Any] | None) -> Any:
    """Freeze the R1 platform fallback requirement inside caller's write transaction."""
    draft_ok = row is not None and row["status"] == goal_state.ACTIVE and row["ledger_state"] == "draft"
    turns = int(_parse_json(row["controller_json"], {}).get("draft_turns") or 0) if row is not None else 0
    if not draft_ok or turns < DRAFT_FALLBACK_TURNS:
        return None
    item = {
        "goal_id": str(row["goal_id"]), "req_id": "R1", "ordinal": 1, "excerpt": str(row["objective"]),
        "source": "objective", "check_kind": "judgment", "added_by": "platform",
        "acceptance": "Fulfill the user's objective completely with verifiable evidence.",
    }
    return await goals_repo.freeze_ledger(tx, str(row["goal_id"]), int(row["rev"]), [item], confirmed_by_user=False)


def advance_draft_turn_in_memory(goal: dict[str, Any]) -> None:
    """Increment settled draft turn count before auto-freeze check."""
    if goal.get("ledger_state", "draft") == "draft":
        goal["draft_turns"] = int(goal.get("draft_turns") or 0) + 1


def _validate_patch_items(raw_items: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    if not isinstance(raw_items, list) or not (1 <= len(raw_items) <= MAX_REQUIREMENTS):
        return None, f"ledger.items must be a list of 1 to {MAX_REQUIREMENTS} items"
    cleaned: list[dict[str, Any]] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            return None, "each ledger item must be an object"
        excerpt, acceptance = str(raw.get("excerpt") or "").strip(), str(raw.get("acceptance") or "").strip()
        check = str(raw.get("check") or raw.get("check_kind") or "").strip()
        source = str(raw.get("source") or "user").strip()
        if not excerpt or not acceptance or check not in CHECK_KINDS or source not in ALL_SOURCES:
            return None, "each ledger item requires excerpt, valid check, source, and acceptance"
        interps = [str(x).strip() for x in (raw.get("interpretations") or []) if str(x).strip()]
        cleaned.append({
            "req_id": str(raw["id"]) if raw.get("id") else None,
            "excerpt": excerpt, "source": source, "check_kind": check, "acceptance": acceptance,
            "reason": str(raw["reason"]).strip() if raw.get("reason") else None,
            "ambiguous": 1 if raw.get("ambiguous") else 0, "added_by": "user",
            "interpretations_json": json.dumps(interps, ensure_ascii=False) if interps else None,
        })
    return cleaned, None


def _validate_patch_ledger(raw_l: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_l, dict) or not raw_l or (set(raw_l.keys()) - {"confirmed", "items", "dismiss_pending"}):
        return None, "ledger must be an object with confirmed, items, or dismiss_pending"
    parsed: dict[str, Any] = {}
    if "confirmed" in raw_l:
        if not isinstance(raw_l["confirmed"], bool):
            return None, "ledger.confirmed must be a boolean"
        parsed["confirmed"] = raw_l["confirmed"]
    if "items" in raw_l:
        items, err = _validate_patch_items(raw_l["items"])
        if err is not None:
            return None, err
        parsed["items"] = items
    if "dismiss_pending" in raw_l:
        dp = raw_l["dismiss_pending"]
        if not isinstance(dp, list) or not all(isinstance(x, str) for x in dp):
            return None, "ledger.dismiss_pending must be a list of strings"
        parsed["dismiss_pending"] = dp
    return parsed, None


def validate_patch_body(body: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate PATCH /threads/{id}/goal JSON supporting status, extend, ledger, and closure accept."""
    if not isinstance(body, dict) or not body or (set(body.keys()) - {"status", "extend", "ledger", "accept_closure"}):
        return None, "body must include status, ledger, or accept_closure"
    status, extend = body.get("status"), body.get("extend")
    has_extend, has_ledger = "extend" in body and extend is not None, "ledger" in body and body["ledger"] is not None
    if "accept_closure" in body:
        if body["accept_closure"] is not True or status is not None or has_extend or has_ledger:
            err = "accept_closure must be true" if body["accept_closure"] is not True else (
                "accept_closure cannot be combined with status, extend, or ledger")
            return None, err
        return {"status": None, "has_extend": False, "extend": None, "ledger": None, "accept_closure": True}, None
    if status is not None and status not in ("paused", goal_state.ACTIVE):
        return None, 'status must be "paused" or "active"'
    if has_extend and status != goal_state.ACTIVE:
        return None, 'extend requires status "active"'
    if status is None and not has_ledger:
        return None, 'status must be "paused" or "active"'
    parsed_ledger, err = _validate_patch_ledger(body["ledger"]) if has_ledger else (None, None)
    if err is not None:
        return None, err
    out = {"status": status, "has_extend": has_extend, "extend": extend,
           "ledger": parsed_ledger, "accept_closure": False}
    return out, None


def _compute_patch_transition(
    row: Mapping[str, Any], current: dict[str, Any], parsed: dict[str, Any],
) -> dict[str, Any] | None:
    status, ledger = parsed["status"], parsed["ledger"]
    confirmed = ledger.get("confirmed", True if "items" in ledger else None) if ledger else None
    if parsed.get("accept_closure"):
        ev: Any = goal_state.AcceptClosure()
    elif parsed["has_extend"]:
        ev = goal_state.ExtendBudget(goal_state.validate_extend(parsed["extend"]))
    elif status == goal_state.ACTIVE:
        if row["status"] == goal_state.ACTIVE:
            return None
        if row["status"] not in ("paused", "waiting_user"):
            raise goal_store.GoalConflictError(f"cannot set active from {row['status']}")
        ev = goal_state.UserResume()
    elif status == "paused":
        if row["status"] == "paused":
            return None
        if row["status"] != goal_state.ACTIVE:
            raise goal_store.GoalConflictError(f"cannot pause from {row['status']}")
        ev = goal_state.UserPause(cause="user")
    elif confirmed is True and row["status"] == goal_state.WAITING_USER and row["wait_kind"] == "confirm_ledger":
        ev = goal_state.UserResume()
    else:
        return None
    next_g = goal_state.transition(current, ev, now=time.time()).goal
    assert next_g is not None
    return goal_store._shared_goal_columns(next_g, row)


async def _sync_outbox_after_patch_tx(tx: WriteTx, thread_id: str, gid: str,
                                      prev_row: Mapping[str, Any], saved: Mapping[str, Any]) -> bool:
    from topdown_agent.agent import goal_controller
    from topdown_agent.repos import wake_outbox
    if saved["status"] == goal_state.ACTIVE and prev_row["status"] != goal_state.ACTIVE:
        await goal_controller.enqueue_goal_event_tx(tx, thread_id, gid, "goal_continue", seq=int(saved["rev"]))
        return True
    if saved["status"] == goal_state.PAUSED:
        await wake_outbox.drop_pending_goal_events(tx, thread_id)
    return False


def _merge_dismiss_pending(row: Mapping[str, Any], ledger: Mapping[str, Any] | None,
                           extra: dict[str, Any] | None) -> dict[str, Any] | None:
    if not ledger or "dismiss_pending" not in ledger:
        return extra
    dismiss = set(ledger["dismiss_pending"])
    keep = [c for c in _parse_json(row["pending_changes_json"], []) if c.get("id") not in dismiss]
    return {**(extra or {}), "pending_changes_json": json.dumps(keep, ensure_ascii=False)}


def apply_api_patch_sync(thread_id: str, parsed: dict[str, Any]) -> dict[str, Any]:
    """Apply status/extend and/or ledger updates in one single-transaction CAS write."""
    goal_store.validate_thread_id(thread_id)
    if parsed["has_extend"]:
        goal_state.validate_extend(parsed["extend"])

    async def _do(db: Database) -> tuple[dict[str, Any], bool]:
        async with db.write() as tx:
            if (row := await goals_repo.open_for_thread(tx, thread_id)) is None:
                latest = await goals_repo.latest_for_thread(tx, thread_id)
                err = "no goal on this thread" if latest is None else f"goal is {latest['status']}"
                raise goal_store.GoalError(err)
            gid, ledger = str(row["goal_id"]), parsed["ledger"]
            confirmed = ledger.get("confirmed", True if "items" in ledger else None) if ledger else None
            if parsed["has_extend"] and await goal_store._closing_turn_in_flight(tx, thread_id):
                raise goal_store.GoalConflictError("closing turn is pending or in flight")
            if confirmed is True and row["ledger_state"] == "draft" and "items" not in ledger:
                raise goal_store.GoalConflictError("cannot confirm a draft ledger without requirements")
            current = goal_store._row_to_goal(row, await goals_repo.pending_claim(tx, gid))
            extra = _merge_dismiss_pending(row, ledger, _compute_patch_transition(row, current, parsed))
            saved = await goals_repo.edit_ledger(
                tx, gid, int(row["rev"]), items=ledger.get("items") if ledger else None,
                confirmed_by_user=confirmed, extra_goal_changes=extra)
            if saved is None:
                raise goal_store.GoalConflictError("goal was concurrently updated; retry")
            kick = await _sync_outbox_after_patch_tx(tx, thread_id, gid, row, saved)
            return goal_store._row_to_goal(saved, await goals_repo.pending_claim(tx, gid)), kick

    updated, kick = goal_store._run_write(_do)
    thread_events.publish(thread_id, "goal")
    if kick:
        from topdown_agent.agent import wake_delivery
        wake_delivery.kick(thread_id)
    return updated
