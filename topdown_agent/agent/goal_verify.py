"""Claim precheck, five-kind verification engine, status/label derivation, and repeat handling."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from topdown_agent.agent import anomaly, goal_replay, goal_state
from topdown_agent.agent.goal_replay import (
    DEGRADED_CODES,
    HASH_MAX_BYTES,
    MTIME_COARSE_SLACK_S,
    REPLAY_TIMEOUT_S,
    FailureRecord,
    FileVerifyEnv,
    ItemOutcome,
)
from topdown_agent.agent.goal_replay import (
    compute_file_signature as compute_file_signature,
)
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.db.connection import Database, ReadConn, WriteTx
from topdown_agent.path_bounds import is_within
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import run_table, thread_events
from topdown_agent.workspace import ledger as ws_ledger

MAX_EVIDENCE_PER_REQ = goal_replay.MAX_EVIDENCE_PER_REQ
MAX_EVIDENCE_TOTAL = goal_replay.MAX_EVIDENCE_TOTAL
APPEARS_IN_MAX_BYTES = goal_replay.APPEARS_IN_MAX_BYTES
REPLAY_REL_TOL = goal_replay.REPLAY_REL_TOL
VERIFY_REPEAT_K = 3
VERIFIER_RETRY_DELAY_S = 30.0
MIN_GAP_ATTEMPTS = goal_replay.MIN_GAP_ATTEMPTS

PLATFORM_WRITE_TOOLS = frozenset({
    "write_file", "edit_file", "copy_file", "move_file", "edit_artifact", "revert_artifact",
})
COMPUTE_RUN_KINDS = frozenset({"workflow", "conversion", "autosearch"})
CHECK_TO_EVIDENCE_KIND = goal_replay.CHECK_TO_EVIDENCE_KIND

SCOPE_DECLARATION = (
    "Verification proves that evidence exists, originated from runs in this goal, "
    "was not modified after the claim, and key values can be replayed; "
    "it does not prove scientific correctness."
)


@dataclass(frozen=True, slots=True)
class PrecheckResult:
    """Synchronous claim validation output recorded at claim submission."""

    ok: bool
    errors: tuple[dict[str, Any], ...] = ()
    signatures: dict[str, dict[str, Any]] = field(default_factory=dict)
    normalized_requirements: tuple[dict[str, Any], ...] = ()
    ledger_version: int = 0


@dataclass(frozen=True, slots=True)
class RequirementVerifyResult:
    """Per-requirement verification status and reasons."""

    req_id: str
    check_kind: str
    outcome: str
    status: str
    failures: tuple[FailureRecord, ...] = ()
    degraded_codes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClaimVerifyResult:
    """Complete claim verification outcome across requirements and closure derivation."""

    claim_id: str
    claim_state: str
    proposed_label: str | None
    needs_user: bool
    requirements: tuple[RequirementVerifyResult, ...]
    failures: tuple[FailureRecord, ...]
    verify_repeat: bool = False
    repeat_attempt: int = 0
    feedback_text: str = ""
    agent_note: str | None = None


@dataclass(slots=True)
class _VerifyContext:
    goal_row: Mapping[str, Any]
    claim_row: Mapping[str, Any]
    workspace: Path
    created_ts: float
    signatures: dict[str, Any]
    runs_by_id: dict[str, Mapping[str, Any]]
    run_meta_cache: dict[str, tuple[bool, float, set[Path], set[Path]]]
    grounded_inputs: set[Path]
    written_paths: set[Path]
    replay_by_ref: dict[str, goal_replay.ReplayResult] = field(default_factory=dict)
    replay_by_global: dict[int, goal_replay.ReplayResult] = field(default_factory=dict)
    item_outcomes: dict[str, ItemOutcome] = field(default_factory=dict)
    gap_cancel_notes: list[str] = field(default_factory=list)


_parse_json = goal_replay.parse_json
_parse_ts = goal_replay.parse_ts


async def _has_running_jobs(conn: ReadConn | WriteTx, thread_id: str) -> bool:
    open_states = tuple(sorted(run_table.ACTIVE_STATES | run_table.RESUMABLE_STATES))
    placeholders = ", ".join("?" for _ in open_states)
    async with conn.execute(
        f"SELECT 1 FROM runs WHERE thread_id = ? AND state IN ({placeholders}) LIMIT 1",
        (thread_id, *open_states),
    ) as cur:
        return await cur.fetchone() is not None


async def precheck_claim(
    conn: ReadConn | WriteTx, *, goal_id: str, thread_id: str, workspace: Path, claim: Mapping[str, Any],
) -> PrecheckResult:
    """Synchronously validate claim structure, ledger coverage, limits, and freeze file signatures."""
    goal_row = await goals_repo.get(conn, goal_id)
    if goal_row is None:
        return PrecheckResult(ok=False, errors=(goal_replay.make_precheck_error("NOT_FOUND", "Goal not found."),))
    active_reqs = await goals_repo.active_requirements(conn, goal_id)
    req_by_id = {str(r["req_id"]): r for r in active_reqs}
    errors: list[dict[str, Any]] = []
    if await _has_running_jobs(conn, thread_id):
        errors.append(goal_replay.make_precheck_error("GOAL_RUNS_PENDING", "Thread still has active or pending runs."))
    raw_reqs = claim.get("requirements")
    if not isinstance(raw_reqs, Sequence) or isinstance(raw_reqs, (str, bytes)) or not raw_reqs:
        msg = "Claim must include non-empty 'requirements'."
        errors.append(goal_replay.make_precheck_error("requirement_uncovered", msg))
        return PrecheckResult(ok=False, errors=tuple(errors), ledger_version=int(goal_row["ledger_version"]))
    signatures: dict[str, dict[str, Any]] = {}
    normalized, seen_ids, total_ev = goal_replay.validate_claim_entries(raw_reqs, req_by_id, errors)
    if total_ev > MAX_EVIDENCE_TOTAL:
        msg = f"Total evidence items exceed {MAX_EVIDENCE_TOTAL}."
        errors.append(goal_replay.make_precheck_error("evidence_limit_exceeded", msg))
    for req_id in req_by_id:
        if req_id not in seen_ids:
            msg = f"Requirement {req_id} missing from claim."
            errors.append(goal_replay.make_precheck_error("requirement_uncovered", msg, req_id=req_id))
    slot_kinds = {
        f"{entry['id']}#{idx}": str(ev.get("kind") or "")
        for entry in normalized for idx, ev in enumerate(entry["evidence"]) if isinstance(ev, Mapping)
    }
    precheck_env = goal_replay.PrecheckEnv(
        conn=conn, workspace=workspace, thread_id=thread_id, signatures=signatures,
        slot_kinds=slot_kinds, goal_created_ts=_parse_ts(goal_row["created_at"]),
    )
    for entry in normalized:
        for idx, ev in enumerate(entry["evidence"]):
            errors.extend(await goal_replay.precheck_single_item(precheck_env, f"{entry['id']}#{idx}", ev))
    return PrecheckResult(
        ok=len(errors) == 0, errors=tuple(errors), signatures=signatures,
        normalized_requirements=tuple(normalized), ledger_version=int(goal_row["ledger_version"]),
    )


async def _load_verify_context(
    conn: ReadConn | WriteTx, goal_row: Mapping[str, Any], claim_row: Mapping[str, Any], workspace: Path,
) -> _VerifyContext:
    thread_id = str(goal_row["thread_id"])
    created_ts = _parse_ts(goal_row["created_at"]) or 0.0
    async with conn.execute("SELECT * FROM runs WHERE thread_id = ?", (thread_id,)) as cur:
        thread_runs = await cur.fetchall()
    runs_by_id = {str(r["run_id"]): r for r in thread_runs}
    meta_cache: dict[str, tuple[bool, float, set[Path], set[Path]]] = {}
    grounded_inputs: set[Path] = set()
    for rid, r in runs_by_id.items():
        changed, out_dirs, out_files = await goal_replay.collect_run_facts(conn, r)
        started_ts = _parse_ts(r["started_at"]) or _parse_ts(r["submitted_at"]) or 0.0
        facts = (changed, started_ts, out_dirs, out_files)
        meta_cache[rid] = facts
        sub_ts = _parse_ts(r["submitted_at"]) or 0.0
        if (
            str(r["kind"] or "") in COMPUTE_RUN_KINDS
            and str(r["state"]) == run_table.COMPLETED
            and not changed
            and sub_ts >= created_ts - MTIME_COARSE_SLACK_S
        ):
            grounded_inputs.update(out_files)
    written_paths: set[Path] = set()
    for entry in await asyncio.to_thread(ws_ledger.read_written, workspace, thread_id):
        at_ts = _parse_ts(entry.at)
        if at_ts is None or at_ts < created_ts - MTIME_COARSE_SLACK_S:
            continue
        resolved, err = goal_replay.resolve_workspace_path(workspace, entry.rel)
        if err is not None or resolved is None:
            continue
        if entry.by in PLATFORM_WRITE_TOOLS:
            written_paths.add(resolved)
        else:
            written_paths.discard(resolved)
    return _VerifyContext(
        goal_row=goal_row, claim_row=claim_row, workspace=workspace, created_ts=created_ts,
        signatures=_parse_json(claim_row["signatures_json"], {}), runs_by_id=runs_by_id,
        run_meta_cache=meta_cache, grounded_inputs=grounded_inputs, written_paths=written_paths,
    )


def _fail_item(req_id: str, idx: int, code: str, detail: str) -> ItemOutcome:
    return ItemOutcome(ok=False, failures=(FailureRecord(req_id, code, detail, idx),))


async def _verify_run_item(
    conn: ReadConn | WriteTx, ctx: _VerifyContext, req_id: str, idx: int, item: Mapping[str, Any],
) -> ItemOutcome:
    run_id = str(item.get("run_id") or "")
    row = ctx.runs_by_id.get(run_id) or await run_table.get_run(conn, run_id=run_id)
    if row is None:
        return _fail_item(req_id, idx, "run_unknown", f"run {run_id} does not exist")
    if str(row["thread_id"]) != str(ctx.goal_row["thread_id"]):
        return _fail_item(req_id, idx, "run_foreign", f"run {run_id} belongs to another thread")
    if str(row["kind"] or "") not in COMPUTE_RUN_KINDS:
        return _fail_item(req_id, idx, "not_compute_run", f"run {run_id} is {row['kind']!r}, not a compute run")
    if (_parse_ts(row["submitted_at"]) or 0.0) < ctx.created_ts - MTIME_COARSE_SLACK_S:
        return _fail_item(req_id, idx, "stale_goal", f"run {run_id} started before current goal")
    state = str(row["state"])
    if state not in run_table.FINAL_STATES:
        return _fail_item(req_id, idx, "run_not_terminal", f"run {run_id} is {state}")
    if state != run_table.COMPLETED:
        return _fail_item(req_id, idx, "run_failed", f"run {run_id} ended with {state}")
    if ctx.run_meta_cache.get(run_id, (False, 0.0, set(), set()))[0]:
        return _fail_item(req_id, idx, "input_changed", f"run {run_id} has invalidated input integrity")
    return ItemOutcome(ok=True)


def _run_covers_file(ctx: _VerifyContext, run_id: str, resolved: Path, mtime: float) -> bool:
    row = ctx.runs_by_id.get(run_id)
    if row is None or str(row["kind"] or "") not in COMPUTE_RUN_KINDS or str(row["state"]) != run_table.COMPLETED:
        return False
    if (_parse_ts(row["submitted_at"]) or 0.0) < ctx.created_ts - MTIME_COARSE_SLACK_S:
        return False
    changed, started_ts, out_dirs, out_files = ctx.run_meta_cache[run_id]
    if changed or mtime < started_ts - MTIME_COARSE_SLACK_S:
        return False
    return resolved in out_files or any(is_within(d, resolved) for d in out_dirs)


async def _collect_gap_attempts(
    conn: ReadConn | WriteTx, ctx: _VerifyContext, req_id: str, idx: int, raw_attempts: Sequence[Any],
) -> tuple[list[str], list[Mapping[str, Any]], ItemOutcome | None]:
    thread_id = str(ctx.goal_row["thread_id"])
    valid_run_ids, uc_rows = [], []
    for raw_att in raw_attempts:
        parsed = goal_replay.parse_gap_attempt(raw_att)
        if not parsed.is_run_ref:
            continue
        row, err = await goal_replay.resolve_gap_attempt_row(
            conn, thread_id, parsed, cached_row=ctx.runs_by_id.get(parsed.run_id),
        )
        if err is not None or row is None:
            return [], [], _fail_item(req_id, idx, *(err or ("run_unknown", "unknown gap attempt")))
        if str(row["state"]) in run_table.FINAL_STATES and (
            (_parse_ts(row["submitted_at"]) or 0.0) >= ctx.created_ts - MTIME_COARSE_SLACK_S
        ):
            valid_run_ids.append(parsed.run_id)
            if goal_replay.is_operator_cancelled_run(row, thread_id=thread_id, submitted_after_ts=ctx.created_ts):
                uc_rows.append(row)
    return valid_run_ids, uc_rows, None


def _record_operator_cancel_notes(ctx: _VerifyContext, rows: Sequence[Mapping[str, Any]]) -> None:
    for row in rows:
        rid, reason = str(row["run_id"]), str(row["cancel_reason"] or "").strip()
        entry = f"operator cancelled run {rid}: {reason}" if reason else f"operator cancelled run {rid}"
        if entry not in ctx.gap_cancel_notes:
            ctx.gap_cancel_notes.append(entry)


async def _verify_gap_item(
    conn: ReadConn | WriteTx, ctx: _VerifyContext, req_id: str, idx: int, item: Mapping[str, Any],
) -> ItemOutcome:
    if not str(item.get("why") or "").strip():
        return _fail_item(req_id, idx, "gap_attempts_insufficient", "gap 'why' must be non-empty")
    raw_attempts = item.get("attempts")
    if not isinstance(raw_attempts, Sequence) or isinstance(raw_attempts, (str, bytes)):
        return _fail_item(req_id, idx, "gap_attempts_insufficient", "gap requires attempts list")
    valid_run_ids, uc_rows, err_out = await _collect_gap_attempts(conn, ctx, req_id, idx, raw_attempts)
    if err_out is not None:
        return err_out
    if uc_rows:
        _record_operator_cancel_notes(ctx, uc_rows)
        return ItemOutcome(ok=True)
    if len(valid_run_ids) < MIN_GAP_ATTEMPTS:
        return _fail_item(req_id, idx, "gap_attempts_insufficient", "fewer than 2 terminal goal runs in attempts")
    identities: set[tuple[tuple[str, str, str], ...]] = set()
    for rid in valid_run_ids:
        key = await anomaly.run_identity_key(conn, rid)
        if key is not None:
            identities.add(key)
    if len(identities) < MIN_GAP_ATTEMPTS:
        msg = "gap attempts share identical tool, parameters, and input data"
        return _fail_item(req_id, idx, "gap_attempts_not_distinct", msg)
    return ItemOutcome(ok=True)


def _verify_judgment_item(ctx: _VerifyContext, req_id: str, idx: int, item: Mapping[str, Any]) -> ItemOutcome:
    if not str(item.get("text") or "").strip():
        return _fail_item(req_id, idx, "judgment_unreferenced", "judgment text must be non-empty")
    refs = item.get("refs")
    if not isinstance(refs, Sequence) or isinstance(refs, (str, bytes)) or not refs:
        return _fail_item(req_id, idx, "judgment_unreferenced", "judgment must cite evidence refs")
    for ref in refs:
        outcome = ctx.item_outcomes.get(str(ref))
        if outcome is None or not outcome.ok or outcome.degraded_codes:
            return _fail_item(req_id, idx, "judgment_ref_failed", f"referenced evidence {ref} did not pass")
    return ItemOutcome(ok=True)


async def _run_db_item(
    conn: ReadConn | WriteTx, ctx: _VerifyContext, req_id: str, idx: int, item: Mapping[str, Any],
) -> ItemOutcome:
    kind = str(item.get("kind") or "")
    if kind == "run":
        return await _verify_run_item(conn, ctx, req_id, idx, item)
    if kind == "gap":
        return await _verify_gap_item(conn, ctx, req_id, idx, item)
    return ItemOutcome(ok=True)


async def _run_replay_item(
    ctx: _VerifyContext, req_id: str, idx: int, item: Mapping[str, Any], replay_timeout_s: float,
) -> ItemOutcome:
    rp = await goal_replay.execute_replay(ctx.workspace, item, ctx.grounded_inputs, timeout_s=replay_timeout_s)
    r_idx = len(ctx.replay_by_global)
    ctx.replay_by_global[r_idx] = rp
    ctx.replay_by_ref[f"{req_id}#{idx}"] = rp
    if rp.degraded_code:
        return ItemOutcome(False, (FailureRecord(req_id, rp.degraded_code, rp.detail, idx),),
                           degraded_codes=(rp.degraded_code,))
    if not rp.ok:
        return _fail_item(req_id, idx, rp.code or "replay_failed", rp.detail)
    return ItemOutcome(ok=True)


def _finalize_req_result(
    req_id: str, check_kind: str, outcome: str,
    ev_outcomes: Sequence[ItemOutcome], extra_failures: Sequence[FailureRecord],
) -> RequirementVerifyResult:
    failures: list[FailureRecord] = [*extra_failures]
    degraded: list[str] = []
    for ev_out in ev_outcomes:
        failures.extend(ev_out.failures)
        degraded.extend(ev_out.degraded_codes)
    if not ev_outcomes and all(f.code == "requirement_uncovered" for f in failures):
        status = "missing"
    elif any(f.code not in DEGRADED_CODES for f in failures):
        status = "failed"
    elif not ev_outcomes:
        status = "missing"
    elif check_kind != "judgment" and outcome == "met" and not degraded:
        status = "proven"
    else:
        status = "needs_user"
    return RequirementVerifyResult(
        req_id=req_id, check_kind=check_kind, outcome=outcome, status=status,
        failures=tuple(failures), degraded_codes=tuple(dict.fromkeys(degraded)),
    )


def _derive_closure(
    active_reqs: Sequence[Mapping[str, Any]], req_results: Sequence[RequirementVerifyResult],
    entry_by_id: Mapping[str, Mapping[str, Any]], ledger_failures: Sequence[FailureRecord],
    confirmed_by_user: bool,
) -> tuple[str, str | None, bool]:
    if ledger_failures or any(r.status in ("failed", "missing") for r in req_results) or not req_results:
        return "failed", None, False
    statuses = {r.status for r in req_results}
    has_unconfirmed_implied = (not confirmed_by_user) and any(str(r["source"]) == "implied" for r in active_reqs)
    if statuses == {"proven"}:
        if has_unconfirmed_implied:
            return "needs_user", goal_state.COMPLETE, True
        return "passed", goal_state.COMPLETE, False
    gap_ids = {rid for rid, ent in entry_by_id.items() if ent.get("outcome") == "gap"}
    needs_user_reqs = [r for r in req_results if r.status == "needs_user"]
    all_nu_are_pure_gap = bool(needs_user_reqs) and all(
        r.req_id in gap_ids and not r.degraded_codes for r in needs_user_reqs
    )
    if "proven" in statuses and all_nu_are_pure_gap:
        return "needs_user", goal_state.COMPLETE_WITH_GAPS, True
    if "proven" not in statuses and all_nu_are_pure_gap:
        return "needs_user", goal_state.IMPOSSIBLE, True
    return "needs_user", goal_state.COMPLETE, True


def _failure_signature(failures: Sequence[Mapping[str, Any]] | Sequence[FailureRecord]) -> frozenset[tuple[str, str]]:
    sig: set[tuple[str, str]] = set()
    for item in failures:
        req_id, code = (
            (item.req_id or "", item.code) if isinstance(item, FailureRecord)
            else (str(item.get("req_id") or ""), str(item.get("code") or ""))
        )
        if code and code != "verifier_error":
            sig.add((req_id, code))
    return frozenset(sig)


def _is_verifier_error_row(failures: Sequence[Mapping[str, Any]]) -> bool:
    codes = {str(f.get("code") or "") for f in failures if isinstance(f, Mapping)}
    return codes == {"verifier_error"}


def count_consecutive_same_failures(
    claim_rows: Sequence[Mapping[str, Any]], current_failures: Sequence[FailureRecord],
) -> tuple[int, int]:
    """Return ``(consecutive_streak, attempt_no)`` excluding ``verifier_error`` and superseded rows."""
    cur_sig = _failure_signature(current_failures)
    prior_failed, streak, streak_open = 0, 1, bool(cur_sig)
    for row in claim_rows:
        state = str(row["state"])
        if state in ("pending", "void", "superseded"):
            continue
        row_fails = _parse_json(row["failures_json"], [])
        if state == "failed" and _is_verifier_error_row(row_fails):
            continue
        if state != "failed":
            streak_open = False
            continue
        prior_failed += 1
        if streak_open and _failure_signature(row_fails) == cur_sig:
            streak += 1
        else:
            streak_open = False
    return streak, prior_failed + 1


def format_failure_feedback(failures: Sequence[FailureRecord | Mapping[str, Any]], attempt_no: int) -> str:
    """Format factual withdrawal block strictly from platform verification failures."""
    lines = [f"Previous completion claim failed platform verification and was withdrawn (attempt {attempt_no})."]
    has_mismatch = False
    for item in failures:
        if isinstance(item, FailureRecord):
            lines.append(item.line())
            has_mismatch = has_mismatch or item.code == "replay_mismatch"
        else:
            req = item.get("req_id")
            lines.append(f"{f'{req} ' if req else ''}{item.get('code', '')}: {item.get('detail', '')}")
            has_mismatch = has_mismatch or str(item.get("code") or "") == "replay_mismatch"
    if has_mismatch:
        lines.append("Note: exclude nondeterministic outputs (random seeds, timestamps) from replay expect.")
    return "\n".join(lines)


async def _superseded_by_compute(conn: ReadConn | WriteTx, thread_id: str, claimed_at: str) -> bool:
    placeholders = ", ".join("?" for _ in COMPUTE_RUN_KINDS)
    async with conn.execute(
        f"SELECT 1 FROM runs WHERE thread_id = ? AND kind IN ({placeholders}) AND submitted_at > ? LIMIT 1",
        (thread_id, *sorted(COMPUTE_RUN_KINDS), claimed_at),
    ) as cur:
        return await cur.fetchone() is not None


_ParsedEntries = tuple[list[FailureRecord], dict[str, dict[str, Any]]]
_DbVerifySnapshot = tuple[_VerifyContext, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]], _ParsedEntries]


async def _load_db_snapshot(
    conn: ReadConn | WriteTx, goal_row: Mapping[str, Any], claim_row: Mapping[str, Any], workspace: Path,
) -> ClaimVerifyResult | _DbVerifySnapshot:
    claim_id, goal_id = str(claim_row["claim_id"]), str(goal_row["goal_id"])
    if await _superseded_by_compute(conn, str(goal_row["thread_id"]), str(claim_row["claimed_at"])):
        sup_fail = (FailureRecord(None, "claim_superseded", "Compute run submitted after claim."),)
        return ClaimVerifyResult(claim_id=claim_id, claim_state="superseded", proposed_label=None, needs_user=False,
                                 requirements=(), failures=sup_fail,
                                 feedback_text="Previous completion claim was superseded by a newer compute run.")
    if int(claim_row["ledger_version"]) != int(goal_row["ledger_version"]):
        lc_fail = (FailureRecord(None, "ledger_changed", "Requirements ledger changed after claim."),)
        return ClaimVerifyResult(claim_id=claim_id, claim_state="failed", proposed_label=None, needs_user=False,
                                 requirements=(), failures=lc_fail, feedback_text=format_failure_feedback(lc_fail, 1))
    active_reqs = await goals_repo.active_requirements(conn, goal_id)
    claims_hist = await goals_repo.claims_for_goal(conn, goal_id)
    ctx = await _load_verify_context(conn, goal_row, claim_row, workspace)
    raw_entries = _parse_json(ctx.claim_row["evidence_json"], [])
    parsed = _index_claim_entries(raw_entries, {str(r["req_id"]): r for r in active_reqs})
    for req_row in active_reqs:
        req_id = str(req_row["req_id"])
        ent = parsed[1].get(req_id)
        if ent is None:
            continue
        for idx, ev in enumerate(ent["evidence"]):
            if isinstance(ev, Mapping) and str(ev.get("kind") or "") in ("run", "gap"):
                ctx.item_outcomes[f"{req_id}#{idx}"] = await _run_db_item(conn, ctx, req_id, idx, ev)
    return ctx, active_reqs, claims_hist, parsed


async def verify_claim(
    conn: ReadConn | WriteTx | Database, *, goal_row: Mapping[str, Any], claim_row: Mapping[str, Any],
    workspace: Path, replay_timeout_s: float = REPLAY_TIMEOUT_S, hash_max_bytes: int = HASH_MAX_BYTES,
) -> ClaimVerifyResult:
    """Verify a pending claim read-only across ledger rules and all 5 evidence kinds."""
    if isinstance(conn, Database):
        async with conn.read() as rd:
            snap = await _load_db_snapshot(rd, goal_row, claim_row, workspace)
    else:
        snap = await _load_db_snapshot(conn, goal_row, claim_row, workspace)
    if isinstance(snap, ClaimVerifyResult):
        return snap
    ctx, active_reqs, claims_hist, parsed = snap
    return await _evaluate_all_requirements(ctx, active_reqs, claims_hist, parsed, (replay_timeout_s, hash_max_bytes))


def _closure_agent_note(claim_note: str | None, gap_cancel_notes: Sequence[str], claim_state: str) -> str | None:
    if claim_state not in ("passed", "needs_user") or not gap_cancel_notes:
        return claim_note
    base = (claim_note or "").strip()
    missing = [entry for entry in gap_cancel_notes if entry not in base]
    if not missing:
        return claim_note
    extra = "; ".join(missing)
    return f"{base}; {extra}" if base else extra


async def _evaluate_all_requirements(
    ctx: _VerifyContext, active_reqs: Sequence[Mapping[str, Any]], claims_hist: Sequence[Mapping[str, Any]],
    parsed: tuple[list[FailureRecord], dict[str, dict[str, Any]]], limits: tuple[float, int],
) -> ClaimVerifyResult:
    claim_id = str(ctx.claim_row["claim_id"])
    note = str(ctx.claim_row["note"]) if ctx.claim_row["note"] else None
    ledger_failures, entry_by_id = parsed
    replay_timeout_s, hash_max_bytes = limits
    req_ev_outcomes: dict[str, list[ItemOutcome]] = {str(r["req_id"]): [] for r in active_reqs}
    req_extra_fails: dict[str, list[FailureRecord]] = {str(r["req_id"]): [] for r in active_reqs}
    for req_row in active_reqs:
        await _run_stage_one_req(ctx, req_row, entry_by_id, req_extra_fails, replay_timeout_s)
    file_env = FileVerifyEnv(
        workspace=ctx.workspace, created_ts=ctx.created_ts, signatures=ctx.signatures,
        written_paths=ctx.written_paths, run_covers_file=lambda rid, res, mt: _run_covers_file(ctx, rid, res, mt),
        all_run_ids=tuple(ctx.runs_by_id.keys()), replay_by_ref=ctx.replay_by_ref,
        replay_by_global=ctx.replay_by_global, hash_max_bytes=hash_max_bytes,
    )
    for req_row in active_reqs:
        _evaluate_req_stage_two(ctx, str(req_row["req_id"]), entry_by_id, req_ev_outcomes, file_env)
    for req_row in active_reqs:
        _evaluate_req_stage_three(ctx, str(req_row["req_id"]), entry_by_id, req_ev_outcomes)
    req_results = tuple(
        _finalize_req_result(
            str(r["req_id"]), str(r["check_kind"]),
            str((entry_by_id.get(str(r["req_id"])) or {}).get("outcome") or ""),
            req_ev_outcomes[str(r["req_id"])], req_extra_fails[str(r["req_id"])],
        )
        for r in active_reqs
    )
    claim_state, label, needs_user = _derive_closure(
        active_reqs, req_results, entry_by_id, ledger_failures, bool(ctx.goal_row["ledger_confirmed_by_user"]),
    )
    all_fails = _collect_claim_failures(ledger_failures, req_results, claim_state)
    streak, attempt = count_consecutive_same_failures(claims_hist, all_fails) if claim_state == "failed" else (0, 0)
    verify_repeat = claim_state == "failed" and streak >= VERIFY_REPEAT_K
    feedback = format_failure_feedback(all_fails, attempt) if claim_state == "failed" else ""
    closure_note = _closure_agent_note(note, ctx.gap_cancel_notes, claim_state)
    return ClaimVerifyResult(
        claim_id=claim_id, claim_state=claim_state, proposed_label=label, needs_user=needs_user,
        requirements=req_results, failures=tuple(all_fails), verify_repeat=verify_repeat,
        repeat_attempt=attempt, feedback_text=feedback, agent_note=closure_note)


async def _run_stage_one_req(
    ctx: _VerifyContext, req_row: Mapping[str, Any],
    entry_by_id: Mapping[str, Mapping[str, Any]], req_extra_fails: dict[str, list[FailureRecord]],
    replay_timeout_s: float,
) -> None:
    req_id = str(req_row["req_id"])
    ent = entry_by_id.get(req_id)
    if ent is None:
        req_extra_fails[req_id].append(FailureRecord(req_id, "requirement_uncovered", "missing from claim"))
        return
    ev_list = ent["evidence"]
    if len(ev_list) > MAX_EVIDENCE_PER_REQ:
        req_extra_fails[req_id].append(FailureRecord(req_id, "evidence_limit_exceeded", "too many items"))
    kind_err = goal_replay.validate_kind_match(req_row, str(ent["outcome"]), ev_list)
    if kind_err is not None:
        req_extra_fails[req_id].append(FailureRecord(req_id, kind_err, "evidence kind mismatch"))
    for idx, ev in enumerate(ev_list):
        if isinstance(ev, Mapping) and str(ev.get("kind") or "") == "replay":
            ctx.item_outcomes[f"{req_id}#{idx}"] = await _run_replay_item(ctx, req_id, idx, ev, replay_timeout_s)


def _index_claim_entries(
    raw_entries: Sequence[Any], req_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[FailureRecord], dict[str, dict[str, Any]]]:
    ledger_failures: list[FailureRecord] = []
    entry_by_id: dict[str, dict[str, Any]] = {}
    total = 0
    for ent in raw_entries:
        if not isinstance(ent, Mapping):
            ledger_failures.append(FailureRecord(None, "evidence_kind_mismatch", "invalid requirement entry"))
            continue
        req_id = str(ent.get("id") or "")
        if req_id not in req_by_id:
            ledger_failures.append(FailureRecord(req_id or None, "unknown_requirement", f"unknown req {req_id}"))
            continue
        ev_raw = ent.get("evidence")
        ev_list = list(ev_raw) if isinstance(ev_raw, Sequence) and not isinstance(ev_raw, (str, bytes)) else []
        total += len(ev_list)
        entry_by_id[req_id] = {"id": req_id, "outcome": str(ent.get("outcome") or ""), "evidence": ev_list}
    if total > MAX_EVIDENCE_TOTAL:
        ledger_failures.append(FailureRecord(None, "evidence_limit_exceeded", f"total evidence > {MAX_EVIDENCE_TOTAL}"))
    return ledger_failures, entry_by_id


def _evaluate_req_stage_two(
    ctx: _VerifyContext, req_id: str, entry_by_id: Mapping[str, Mapping[str, Any]],
    req_ev_outcomes: dict[str, list[ItemOutcome]], file_env: FileVerifyEnv,
) -> None:
    ent = entry_by_id.get(req_id)
    if ent is None:
        return
    for idx, ev in enumerate(ent["evidence"]):
        if not isinstance(ev, Mapping):
            ctx.item_outcomes[f"{req_id}#{idx}"] = _fail_item(req_id, idx, "evidence_kind_mismatch", "bad item")
        elif str(ev.get("kind") or "") == "file":
            ctx.item_outcomes[f"{req_id}#{idx}"] = goal_replay.verify_file_item(file_env, req_id, idx, ev)
    for idx in range(len(ent["evidence"])):
        if f"{req_id}#{idx}" in ctx.item_outcomes:
            req_ev_outcomes[req_id].append(ctx.item_outcomes[f"{req_id}#{idx}"])


def _evaluate_req_stage_three(
    ctx: _VerifyContext, req_id: str, entry_by_id: Mapping[str, Mapping[str, Any]],
    req_ev_outcomes: dict[str, list[ItemOutcome]],
) -> None:
    ent = entry_by_id.get(req_id)
    if ent is None:
        return
    for idx, ev in enumerate(ent["evidence"]):
        if isinstance(ev, Mapping) and str(ev.get("kind") or "") == "judgment":
            out = _verify_judgment_item(ctx, req_id, idx, ev)
            ctx.item_outcomes[f"{req_id}#{idx}"] = out
            req_ev_outcomes[req_id].append(out)


def _collect_claim_failures(
    ledger_failures: Sequence[FailureRecord], req_results: Sequence[RequirementVerifyResult], claim_state: str,
) -> list[FailureRecord]:
    out = [*ledger_failures]
    for r in req_results:
        out.extend(f for f in r.failures if claim_state != "failed" or f.code not in DEGRADED_CODES)
    return out


def _goal_row_to_transition_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    ctrl = _parse_json(row["controller_json"], {})
    created_ts = ctrl.get("created_at") or _parse_ts(row["created_at"]) or 0.0
    return {
        "goal_id": row["goal_id"], "thread_id": row["thread_id"], "objective": row["objective"],
        "status": str(row["status"]), "cause": row["cause"], "wait_kind": row["wait_kind"],
        "wait_params": _parse_json(row["wait_params_json"], {}) if row["wait_params_json"] else None,
        "created_at": created_ts, "updated_at": _parse_ts(row["updated_at"]) or created_ts,
        "turns": int(row["turns"]), "active_seconds": float(row["active_seconds"] or 0.0),
        "active_since": _parse_ts(row["active_since"]), "tokens": int(row["tokens"]),
        "tokens_total_incl_cache": int(row["tokens_total_incl_cache"] or 0),
        "auto_approvals": int(row["auto_approvals"]), "declines": int(row["declines"] or 0),
        "agent_note": row["agent_note"], "rev": int(row["rev"]),
        "usage_final": _parse_json(row["usage_final_json"], {}) if row["usage_final_json"] else None,
        **{k: v for k, v in ctrl.items() if k != "created_at"},
    }


def _transition_event_for_result(res: ClaimVerifyResult) -> goal_state.GoalEvent:
    if res.claim_state in ("passed", "needs_user"):
        return goal_state.VerificationPassed(
            needs_user=res.needs_user, closure_status=res.proposed_label or goal_state.COMPLETE,
            proposed_label=res.proposed_label, agent_note=res.agent_note)
    lines = [f.line() for f in res.failures]
    if res.verify_repeat:
        return goal_state.VerifyRepeatReached(failures=lines, agent_note=res.agent_note)
    return goal_state.VerificationFailed(failures=lines)


def _changes_for_outcome(goal_row: Mapping[str, Any], outcome: goal_state.TransitionOutcome) -> dict[str, Any]:
    ng = outcome.goal
    assert ng is not None
    status = str(ng["status"])
    active_since_ts = ng.get("active_since")
    active_since_iso = None
    if status == goal_state.ACTIVE:
        active_since_iso = (
            isoformat_z(datetime.fromtimestamp(float(active_since_ts), UTC))
            if active_since_ts is not None else isoformat_z()
        )
    wait_kind, wait_params_json = (
        goal_state.resolve_wait_fields(ng, goal_row["wait_kind"], goal_row["wait_params_json"])
        if status == goal_state.WAITING_USER else (None, None)
    )
    ctrl = goal_state.build_controller_payload(ng, _parse_ts(goal_row["created_at"]))
    usage = ng.get("usage_final")
    return {
        "status": status, "cause": goal_state.resolve_pause_cause(ng) if status == goal_state.PAUSED else None,
        "wait_kind": wait_kind, "wait_params_json": wait_params_json,
        "active_seconds": float(ng.get("active_seconds") or 0.0), "active_since": active_since_iso,
        "usage_final_json": json.dumps(usage, ensure_ascii=False) if isinstance(usage, Mapping) else None,
        "agent_note": goal_state.resolve_agent_note(ng, goal_row["agent_note"], has_prev=True),
        "controller_json": json.dumps(ctrl, ensure_ascii=False),
    }


async def _commit_verification_result(db: Database, goal_id: str, res: ClaimVerifyResult) -> bool:
    from topdown_agent.agent import goal_controller, wake_delivery

    published_thread: str | None = None
    kick_delivery = False
    async with db.write() as tx:
        goal_row = await goals_repo.get(tx, goal_id)
        claim_row = await goals_repo.pending_claim(tx, goal_id)
        if goal_row is None or claim_row is None or str(claim_row["claim_id"]) != res.claim_id:
            return False
        expect_rev = int(goal_row["rev"])
        fails_json = json.dumps([f.to_dict() for f in res.failures], ensure_ascii=False)
        if await goals_repo.record_claim_result(
            tx, res.claim_id, expect_rev,
            state=res.claim_state, proposed_label=res.proposed_label, failures_json=fails_json,
        ) is None:
            return False
        published_thread = str(goal_row["thread_id"])
        for req_res in res.requirements:
            req_fails = json.dumps([{"code": f.code, "detail": f.detail} for f in req_res.failures], ensure_ascii=False)
            await goals_repo.set_requirement_status(tx, goal_id, req_res.req_id, req_res.status, req_fails)
        if str(goal_row["status"]) == goal_state.ACTIVE:
            outcome = goal_state.transition(_goal_row_to_transition_dict(goal_row), _transition_event_for_result(res))
            saved = await goals_repo.save(tx, goal_id, expect_rev, _changes_for_outcome(goal_row, outcome))
            if saved is None:
                return False
            if outcome.closing_turn:
                await goal_controller.enqueue_goal_event_tx(
                    tx, published_thread, goal_id, "goal_closing", seq=int(saved["rev"]))
                kick_delivery = True
            elif outcome.continue_intent:
                await goal_controller.enqueue_goal_event_tx(
                    tx, published_thread, goal_id, "goal_continue", seq=int(saved["rev"]))
                kick_delivery = True
    if published_thread:
        thread_events.publish(published_thread, "goal")
        if kick_delivery:
            wake_delivery.kick(published_thread)
    return True


async def verify_and_apply_pending_claim(
    db: Database, *, goal_id: str, workspace: Path,
    retry_delay_s: float = VERIFIER_RETRY_DELAY_S,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    verifier: Callable[..., Awaitable[ClaimVerifyResult]] | None = None,
) -> ClaimVerifyResult | None:
    """Verify the goal's pending claim outside a transaction, retrying once on platform errors."""
    if not db.is_open:
        await ensure_open(db)
    async with db.read() as conn:
        goal_row = await goals_repo.get(conn, goal_id)
        claim_row = await goals_repo.pending_claim(conn, goal_id)
    if goal_row is None or claim_row is None:
        return None
    claim_id = str(claim_row["claim_id"])
    try:
        res = await _run_verifier_with_retry(
            db, goal_row, claim_row, workspace, retry_delay_s, (sleep_fn, verifier or verify_claim))
    except Exception as exc:  # noqa: BLE001 - convert repeated platform errors into verifier_error wait
        err_fail = (FailureRecord(None, "verifier_error", f"platform verification error: {exc}"),)
        res = ClaimVerifyResult(
            claim_id=claim_id, claim_state="failed", proposed_label=None, needs_user=False, requirements=(),
            failures=err_fail, verify_repeat=True, repeat_attempt=0, feedback_text=format_failure_feedback(err_fail, 1),
        )
    await _commit_verification_result(db, goal_id, res)
    return res


async def _run_verifier_with_retry(
    db: Database, goal_row: Mapping[str, Any], claim_row: Mapping[str, Any],
    workspace: Path, retry_delay_s: float,
    callbacks: tuple[Callable[[float], Awaitable[None]], Callable[..., Awaitable[ClaimVerifyResult]]],
) -> ClaimVerifyResult:
    sleep_fn, verifier = callbacks
    for attempt in (1, 2):
        try:
            return await verifier(db, goal_row=goal_row, claim_row=claim_row, workspace=workspace)
        except Exception:
            if attempt == 2:
                raise
            await sleep_fn(retry_delay_s)
    raise AssertionError("unreachable")  # pragma: no cover
