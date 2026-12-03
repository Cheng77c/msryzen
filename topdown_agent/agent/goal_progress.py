"""L7 §4 goal progress fingerprint, verified wait, repeat call, and stuck detection."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from topdown_agent.agent import anomaly, goal_replay, goal_state, goal_store, goal_verify, permissions, request_state
from topdown_agent.agent.tool_result import _envelope as _tool_envelope
from topdown_agent.obs import segment_row
from topdown_agent.path_bounds import is_within
from topdown_agent.repos import agent_segments
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import run_table
from topdown_agent.workspace import ledger as ws_ledger

NO_PROGRESS_NUDGE = 4
NO_PROGRESS_LIMIT = 8
REPEAT_CALL_NUDGE = 3
REPEAT_CALL_LIMIT = 4
EMPTY_TURNS_LIMIT = 3
FAILED_RETRY_PROGRESS_LIMIT = 1
AUTOSEARCH_HEARTBEAT_MAX_AGE_S = 60.0
OWNER_CTIME_TOLERANCE_S = 2.0
PROCESS_RUN_KINDS = frozenset({"workflow", "bash", "conversion"})
_BLOCKING_RUN_STATES = frozenset(run_table.ACTIVE_STATES) | {run_table.COMPLETED}
_STALL_NUDGE_TMPL = "Recent {n} segments showed no change in authoritative state."
_REPEAT_NUDGE_TMPL = "Call {tool} has repeated {n} times with the same result."


@dataclass(frozen=True, slots=True)
class ProgressEval:
    """Outcome of comparing authoritative goal state snapshots."""

    has_progress: bool
    reason: str
    digest: str
    excluded_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TurnSettleFacts:
    """Read-only per-segment measurements gathered before the settle transaction."""

    snapshot: dict[str, Any]
    verified_wait: bool
    acted: bool
    repeat_deltas: dict[str, int]
    repeat_tools: dict[str, str]
    seg_row: Mapping[str, Any] | None


def _parse_ts(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _canonical_digest(payload: Mapping[str, Any]) -> str:
    core = {
        "runs": sorted([rid, state] for rid, state in (payload.get("runs") or {}).items()),
        "artifacts": list(payload.get("artifacts") or []),
        "ledger_version": int(payload.get("ledger_version") or 0),
        "req_statuses": list(payload.get("req_statuses") or []),
        "latest_claim_failure_codes": list(payload.get("latest_claim_failure_codes") or []),
    }
    raw = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def empty_snapshot() -> dict[str, Any]:
    """Return an empty authoritative state snapshot with its canonical digest."""
    snap: dict[str, Any] = {
        "runs": {},
        "run_identities": {},
        "node_output_runs": {},
        "excluded_run_ids": [],
        "artifacts": [],
        "ledger_version": 0,
        "req_statuses": [],
        "latest_claim_failure_codes": [],
        "latest_claim_state": None,
        "tracked_paths": [],
    }
    snap["digest"] = _canonical_digest(snap)
    return snap


def _msg_get(msg: Any, key: str, default: Any = None) -> Any:
    return msg.get(key, default) if isinstance(msg, Mapping) else getattr(msg, key, default)


def _msg_kind(msg: Any) -> str:
    kind = _msg_get(msg, "type")
    if isinstance(kind, str) and kind:
        return kind
    cls_name = type(msg).__name__.lower()
    if "human" in cls_name:
        return "human"
    if "ai" in cls_name:
        return "ai"
    if "tool" in cls_name:
        return "tool"
    return ""


def _messages_after(messages: Sequence[Any], after_message_id: str | None) -> list[Any]:
    if not after_message_id:
        return list(messages)
    out: list[Any] = []
    seen = False
    for msg in messages:
        if not seen:
            seen = _msg_get(msg, "id") == after_message_id
            continue
        out.append(msg)
    return out if seen else []


def _parse_receipt_body(content: Any) -> dict[str, Any] | None:
    body = _tool_envelope(content)
    if body is not None:
        return body
    if isinstance(content, str) and content.startswith("<persisted-tool-result"):
        idx = content.find("\n{")
        if idx >= 0:
            try:
                parsed = json.loads(content[idx + 1 :])
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
    return None


def _normalize_call_args(name: str, args: Any, workspace_root: str | None) -> dict[str, Any]:
    out = dict(args) if isinstance(args, Mapping) else {}
    if not workspace_root:
        return out
    for key in permissions._PATH_ARGS.get(name, ()):
        raw = out.get(key)
        if isinstance(raw, str) and raw:
            out[key] = os.path.abspath(os.path.join(workspace_root, raw))
    return out


def extract_tool_repeats(
    messages: Sequence[Any],
    after_message_id: str | None = None,
    workspace: Path | str | None = None,
) -> tuple[dict[str, int], dict[str, str]]:
    """Extract normalized receipted call-fingerprint counts from segment messages."""
    tail = _messages_after(messages, after_message_id)
    calls_by_id: dict[str, tuple[str, dict[str, Any]]] = {}
    ws_str = os.fspath(workspace) if workspace else None
    for msg in tail:
        if _msg_kind(msg) != "ai":
            continue
        for tc in _msg_get(msg, "tool_calls") or ():
            cid = str(tc.get("id") or "") if isinstance(tc, Mapping) else ""
            name = str(tc.get("name") or "") if isinstance(tc, Mapping) else ""
            if cid and name:
                calls_by_id[cid] = (name, _normalize_call_args(name, tc.get("args"), ws_str))
    counts: Counter[str] = Counter()
    tools: dict[str, str] = {}
    for msg in tail:
        if _msg_kind(msg) != "tool":
            continue
        cid = str(_msg_get(msg, "tool_call_id") or "")
        call = calls_by_id.get(cid)
        if call is None:
            continue
        name, args = call
        body = _parse_receipt_body(_msg_get(msg, "content")) or {}
        failed = _msg_get(msg, "status") == "error"
        ok = (not failed) and (body.get("ok") is not False)
        fp = segment_row.call_fingerprint(name, args, ok=ok, error_code=body.get("error_code"))
        counts[fp] += 1
        tools[fp] = name
    return dict(counts), tools


def _declined_receipt_id(msg: Any) -> str | None:
    body = _parse_receipt_body(_msg_get(msg, "content"))
    if isinstance(body, dict) and body.get("ok") is False and body.get("error_code") == "GOAL_DECLINED":
        cid = _msg_get(msg, "tool_call_id")
        return str(cid) if cid else None
    return None


def is_acted(messages: Sequence[Any], after_message_id: str | None, seg_row: Mapping[str, Any] | None = None) -> bool:
    """Whether the segment performed at least one non-declined tool call."""
    tail = _messages_after(messages, after_message_id)
    calls: list[str] = []
    declined: set[str] = set()
    for msg in tail:
        kind = _msg_kind(msg)
        if kind == "ai":
            calls.extend(
                str(tc["id"])
                for tc in (_msg_get(msg, "tool_calls") or ())
                if isinstance(tc, Mapping) and tc.get("id")
            )
        elif kind == "tool":
            cid = _declined_receipt_id(msg)
            if cid is not None:
                declined.add(cid)
    if calls:
        return any(cid not in declined for cid in calls)
    return bool(seg_row is not None and int(seg_row["tool_calls"] or 0) > 0)


def _row_str(row: Any, key: str) -> str:
    try:
        val = row[key]
    except (KeyError, IndexError, TypeError):
        return ""
    return str(val or "")


def count_goal_turns(segments: Sequence[Any]) -> int:
    """Count unique goal-turn segments (goal_continue + continue-mode wake), deduplicated by run_id."""
    seen: set[str] = set()
    total = 0
    for row in segments:
        rid = _row_str(row, "run_id")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        kind = _row_str(row, "segment_kind")
        mode = _row_str(row, "segment_mode")
        if kind == "goal_continue" or (kind == "wake" and mode == "continue"):
            total += 1
    return total


def is_owner_alive(owner_pid: Any, owner_ctime: Any) -> bool:
    """Check whether ``owner_pid`` (including current process) exists with matching start time."""
    if isinstance(owner_pid, bool) or not isinstance(owner_pid, int) or owner_pid <= 0:
        return False
    if owner_ctime is None or isinstance(owner_ctime, bool):
        return False
    try:
        import psutil

        proc = psutil.Process(owner_pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False
        ctime = float(proc.create_time())
    except Exception:  # noqa: BLE001  reason: psutil process lookup failure means process is gone or inaccessible
        return False
    return abs(ctime - float(owner_ctime)) < OWNER_CTIME_TOLERANCE_S


async def is_verified_wait(
    conn: Any,
    seg_row: Mapping[str, Any] | None,
    *,
    now: float | None = None,
) -> bool:
    """Return True iff segment exited in ``waiting_background`` for at least one live run."""
    if seg_row is None or str(seg_row["exit"] or "") != "waiting_background":
        return False
    waiting_ids = [str(x) for x in goal_replay.parse_json(seg_row["waiting_run_ids_json"], []) if x]
    if not waiting_ids:
        return False
    cur_ts = datetime.now().timestamp() if now is None else float(now)
    for rid in waiting_ids:
        async with conn.execute(
            "SELECT kind, state, owner_pid, owner_ctime FROM runs WHERE run_id = ?", (rid,),
        ) as cur:
            run_row = await cur.fetchone()
        if run_row is None or str(run_row["state"]) != run_table.RUNNING:
            continue
        kind = str(run_row["kind"] or "")
        if kind in PROCESS_RUN_KINDS and is_owner_alive(run_row["owner_pid"], run_row["owner_ctime"]):
            return True
        if kind == "autosearch" and await _autosearch_heartbeat_fresh(conn, rid, cur_ts):
            return True
    return False


async def _autosearch_heartbeat_fresh(conn: Any, run_id: str, now_ts: float) -> bool:
    async with conn.execute("SELECT state, heartbeat_at FROM sweep_runs WHERE run_id = ?", (run_id,)) as cur:
        row = await cur.fetchone()
    if row is None or str(row["state"]) != "RUNNING":
        return False
    hb_ts = _parse_ts(row["heartbeat_at"])
    return hb_ts is not None and (now_ts - hb_ts) <= AUTOSEARCH_HEARTBEAT_MAX_AGE_S


def _clean_workspace_hint(hint: Path | str | None) -> Path | None:
    if hint is None:
        return None
    resolved = Path(hint).resolve()
    return None if resolved == Path("/__no_workspace__") else resolved


async def _resolve_workspace_async(conn: Any, thread_id: str, hint: Path | str | None) -> Path | None:
    clean = _clean_workspace_hint(hint)
    if clean is not None:
        return clean
    async with conn.execute(
        "SELECT r.abs_path FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id WHERE t.thread_id = ?",
        (thread_id,),
    ) as cur:
        row = await cur.fetchone()
    return Path(str(row["abs_path"])).resolve() if row and row["abs_path"] else None


async def _with_ro_conn[T](fn: Callable[[Any], Awaitable[T]]) -> T | None:
    database = await asyncio.to_thread(goal_store.db_path)
    if not database.is_file():
        return None
    db = await asyncio.to_thread(goal_store._database)
    if db.is_open:
        async with db.read() as conn:
            return await fn(conn)
    return await goals_repo.run_ro(database, fn)


async def _load_goal_runs(
    conn: Any,
    thread_id: str,
    created_ts: float,
    prior_identities: Mapping[str, Any] | None = None,
) -> tuple[dict[str, str], dict[str, list[list[str]]], list[str], list[str]]:
    async with conn.execute(
        "SELECT run_id, state, submitted_at, job_group_id FROM runs WHERE thread_id = ? ORDER BY submitted_at, run_id",
        (thread_id,),
    ) as cur:
        rows = await cur.fetchall()
    run_states: dict[str, str] = {}
    run_identities: dict[str, list[list[str]]] = {}
    run_ids: list[str] = []
    job_groups: list[str] = []
    cached = prior_identities or {}
    cutoff = created_ts - goal_replay.MTIME_COARSE_SLACK_S
    for row in rows:
        sub_ts = _parse_ts(row["submitted_at"])
        if sub_ts is not None and sub_ts < cutoff:
            continue
        rid = str(row["run_id"])
        run_ids.append(rid)
        if row["job_group_id"]:
            job_groups.append(str(row["job_group_id"]))
        run_states[rid] = str(row["state"])
        if cached.get(rid):
            run_identities[rid] = cached[rid]
        else:
            ident = await anomaly.run_identity_key(conn, rid)
            if ident is not None:
                run_identities[rid] = [list(triple) for triple in ident]
    return run_states, run_identities, run_ids, job_groups


async def _node_output_paths(conn: Any, run_ids: Sequence[str], job_groups: Sequence[str]) -> dict[str, list[str]]:
    if not run_ids and not job_groups:
        return {}
    clauses: list[str] = []
    params: list[str] = []
    if run_ids:
        clauses.append(f"n.run_id IN ({', '.join('?' for _ in run_ids)})")
        params.extend(run_ids)
    if job_groups:
        clauses.append(f"n.job_group_id IN ({', '.join('?' for _ in job_groups)})")
        params.extend(job_groups)
    sql = (
        "SELECT DISTINCT r.abs_path, o.output_rel, COALESCE(n.run_id, rr.run_id) AS owner_run_id "
        "FROM node_outputs o "
        "JOIN nodes n ON n.node_id = o.node_id JOIN roots r ON r.root_id = o.output_root_id "
        "LEFT JOIN runs rr ON rr.job_group_id = n.job_group_id "
        f"WHERE ({' OR '.join(clauses)}) AND n.status != 'DATASET'"
    )
    async with conn.execute(sql, tuple(params)) as cur:
        rows = await cur.fetchall()
    owners: dict[str, list[str]] = {}
    for row in rows:
        real = os.path.realpath(os.fspath((Path(str(row["abs_path"])) / str(row["output_rel"])).resolve()))
        rid = str(row["owner_run_id"] or "")
        bucket = owners.setdefault(real, [])
        if rid and rid not in bucket:
            bucket.append(rid)
    return owners


def _resolve_claim_item_paths(item: Any, workspace: Path) -> list[Path]:
    if not isinstance(item, Mapping):
        return []
    out: list[Path] = []
    for raw in _item_paths(item):
        resolved, err = goal_replay.resolve_workspace_path(workspace, raw)
        if err is None and resolved is not None and is_within(workspace, resolved):
            out.append(resolved)
    return out


def _collect_claim_paths(evidence: Any, workspace: Path | None) -> set[Path]:
    out: set[Path] = set()
    if workspace is None or not isinstance(evidence, Sequence) or isinstance(evidence, (str, bytes)):
        return out
    for req_entry in evidence:
        items = req_entry.get("evidence") if isinstance(req_entry, Mapping) else None
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            continue
        for item in items:
            out.update(_resolve_claim_item_paths(item, workspace))
    return out


def _item_paths(item: Mapping[str, Any]) -> list[Any]:
    kind = str(item.get("kind") or "")
    if kind == "file":
        return [item.get("path")]
    if kind == "replay":
        inputs = item.get("inputs")
        extra = list(inputs) if isinstance(inputs, Sequence) and not isinstance(inputs, (str, bytes)) else []
        return [item.get("script"), item.get("appears_in"), *extra]
    return []


async def _load_ledger_and_claims(
    conn: Any, goal_id: str, workspace: Path | None,
) -> tuple[int, list[list[str]], set[Path], list[str], str | None]:
    async with conn.execute("SELECT ledger_version FROM goal WHERE goal_id = ?", (goal_id,)) as cur:
        g_row = await cur.fetchone()
    ledger_version = int(g_row["ledger_version"]) if g_row is not None else 0
    async with conn.execute(
        "SELECT req_id, status FROM goal_requirement WHERE goal_id = ? AND retired_at IS NULL ORDER BY ordinal",
        (goal_id,),
    ) as cur:
        req_rows = await cur.fetchall()
    req_statuses = [[str(r["req_id"]), str(r["status"])] for r in req_rows]

    async with conn.execute(
        "SELECT state, evidence_json, failures_json FROM goal_claim "
        "WHERE goal_id = ? ORDER BY claimed_at DESC, rowid DESC",
        (goal_id,),
    ) as cur:
        claim_rows = await cur.fetchall()
    ev_paths: set[Path] = set()
    for row in claim_rows:
        ev_paths.update(_collect_claim_paths(goal_replay.parse_json(row["evidence_json"], []), workspace))
    latest_codes: list[str] = []
    latest_state: str | None = None
    if claim_rows:
        latest_state = str(claim_rows[0]["state"])
        failures = goal_replay.parse_json(claim_rows[0]["failures_json"], [])
        latest_codes = sorted(
            f"{f.get('req_id') or '*'}:{f.get('code') or ''}" for f in failures if isinstance(f, Mapping)
        )
    return ledger_version, req_statuses, ev_paths, latest_codes, latest_state


def _ledger_written_paths(workspace: Path | None, thread_id: str, created_ts: float) -> set[Path]:
    if workspace is None or not workspace.is_dir():
        return set()
    try:
        entries = ws_ledger.read_written(workspace, thread_id)
    except (OSError, ValueError):
        return set()
    cutoff = created_ts - goal_replay.MTIME_COARSE_SLACK_S
    paths: set[Path] = set()
    for entry in entries:
        if entry.by not in goal_verify.PLATFORM_WRITE_TOOLS:
            continue
        at_ts = _parse_ts(entry.at)
        if at_ts is not None and at_ts < cutoff:
            continue
        resolved = (workspace / entry.rel).resolve()
        if is_within(workspace, resolved):
            paths.add(resolved)
    return paths


def _stat_paths(paths: set[Path]) -> tuple[list[list[Any]], list[str]]:
    artifacts: list[list[Any]] = []
    tracked: list[str] = []
    for path in sorted({os.path.realpath(os.fspath(p)) for p in paths}):
        tracked.append(path)
        try:
            st = os.stat(path)
        except OSError:
            artifacts.append([path, -1, -1])
        else:
            artifacts.append([path, int(st.st_size), int(st.st_mtime_ns)])
    return artifacts, tracked


async def _build_snapshot_from_conn(
    conn: Any,
    thread_id: str,
    goal_id: str,
    created_ts: float,
    workspace: Path | None,
    prev_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    prior_idents = (prev_snapshot or {}).get("run_identities")
    run_states, run_identities, run_ids, job_groups = await _load_goal_runs(
        conn, thread_id, created_ts, prior_idents,
    )
    out_owners = await _node_output_paths(conn, run_ids, job_groups)
    ledger_ver, req_statuses, ev_paths, claim_codes, claim_state = await _load_ledger_and_claims(
        conn, goal_id, workspace,
    )
    written_paths = await asyncio.to_thread(_ledger_written_paths, workspace, thread_id, created_ts)
    all_paths = {Path(p) for p in out_owners} | ev_paths | written_paths
    artifacts, tracked = await asyncio.to_thread(_stat_paths, all_paths)
    non_run_paths = {os.path.realpath(os.fspath(p)) for p in (ev_paths | written_paths)}
    pure_output_owners = {p: rids for p, rids in out_owners.items() if p not in non_run_paths and rids}
    snap: dict[str, Any] = {
        "runs": run_states,
        "run_identities": run_identities,
        "node_output_runs": pure_output_owners,
        "excluded_run_ids": [],
        "artifacts": artifacts,
        "ledger_version": ledger_ver,
        "req_statuses": req_statuses,
        "latest_claim_failure_codes": claim_codes,
        "latest_claim_state": claim_state,
        "tracked_paths": tracked,
    }
    if prev_snapshot is not None:
        _, all_excl = _classify_new_runs(prev_snapshot, snap)
        snap["excluded_run_ids"] = sorted(all_excl)
    snap["digest"] = _canonical_digest(snap)
    return snap


async def capture_state_snapshot(
    thread_id: str,
    goal_id: str,
    *,
    created_at: Any,
    workspace: Path | str | None = None,
    conn: Any = None,
    prev_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture authoritative state fingerprint S from job/goal DB and tracked paths."""
    created_ts = _parse_ts(created_at) or 0.0
    if conn is not None:
        ws = await _resolve_workspace_async(conn, thread_id, workspace)
        return await _build_snapshot_from_conn(conn, thread_id, goal_id, created_ts, ws, prev_snapshot)

    async def _run(ro: Any) -> dict[str, Any]:
        ws = await _resolve_workspace_async(ro, thread_id, workspace)
        return await _build_snapshot_from_conn(ro, thread_id, goal_id, created_ts, ws, prev_snapshot)

    snap = await _with_ro_conn(_run)
    return empty_snapshot() if snap is None else snap


def _freeze_key(raw: Any) -> tuple[tuple[str, str, str], ...] | None:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return None
    return tuple((str(p[0]), str(p[1]), str(p[2])) for p in raw if isinstance(p, Sequence) and len(p) == 3)


def _classify_new_runs(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[bool, set[str]]:
    b_runs: Mapping[str, str] = before.get("runs") or {}
    a_runs: Mapping[str, str] = after.get("runs") or {}
    prev_excluded = {str(x) for x in (before.get("excluded_run_ids") or ()) if x}
    existing_changed = any(
        rid not in prev_excluded and (rid not in a_runs or a_runs[rid] != st)
        for rid, st in b_runs.items()
    )
    b_idents = {rid: _freeze_key((before.get("run_identities") or {}).get(rid)) for rid in b_runs}
    a_idents = {rid: _freeze_key((after.get("run_identities") or {}).get(rid)) for rid in a_runs}
    prior_states: list[tuple[tuple[tuple[str, str, str], ...] | None, str]] = [
        (b_idents[rid], str(b_runs[rid])) for rid in b_runs
    ]
    substantive_new = False
    excluded_new: set[str] = set()
    for rid, state in a_runs.items():
        if rid in b_runs:
            continue
        key = a_idents.get(rid)
        if key is None or _is_substantive_new_run(key, prior_states):
            substantive_new = True
        else:
            excluded_new.add(rid)
        prior_states.append((key, str(state)))
    return (existing_changed or substantive_new), (prev_excluded | excluded_new)


def _filter_non_excluded(
    arts: list[Any], owners: Mapping[str, Sequence[str]], excluded_runs: set[str],
) -> list[Any]:
    return [
        item for item in arts
        if not (item and owners.get(str(item[0])) and set(owners[str(item[0])]) <= excluded_runs)
    ]


def _artifacts_changed_substantively(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    excluded_runs: set[str],
) -> bool:
    b_arts = list(before.get("artifacts") or ())
    a_arts = list(after.get("artifacts") or ())
    if b_arts == a_arts:
        return False
    if not excluded_runs:
        return True
    a_owners: Mapping[str, Sequence[str]] = after.get("node_output_runs") or {}
    b_owners: Mapping[str, Sequence[str]] = before.get("node_output_runs") or a_owners
    return (
        _filter_non_excluded(a_arts, a_owners, excluded_runs)
        != _filter_non_excluded(b_arts, b_owners, excluded_runs)
    )


def _is_substantive_new_run(
    key: tuple[tuple[str, str, str], ...],
    prior_states: Sequence[tuple[tuple[tuple[str, str, str], ...] | None, str]],
) -> bool:
    matching = [st for pkey, st in prior_states if pkey == key]
    if any(st in _BLOCKING_RUN_STATES for st in matching):
        return False
    failed_prior = sum(1 for st in matching if st == run_table.FAILED)
    return failed_prior <= FAILED_RETRY_PROGRESS_LIMIT


def _req_statuses_substantive(before: Mapping[str, Any], after: Mapping[str, Any]) -> bool:
    b_map = {str(item[0]): str(item[1]) for item in (before.get("req_statuses") or ()) if len(item) == 2}
    a_map = {str(item[0]): str(item[1]) for item in (after.get("req_statuses") or ()) if len(item) == 2}
    if b_map == a_map:
        return False
    if set(b_map) != set(a_map):
        return True
    if any(status == "proven" and b_map.get(req_id) != "proven" for req_id, status in a_map.items()):
        return True
    return str(after.get("latest_claim_state") or "") != "failed"


def evaluate_progress(before: Mapping[str, Any] | None, after: Mapping[str, Any]) -> ProgressEval:
    """Apply L7 §4.2 progress criterion comparing ``before`` and ``after`` snapshots."""
    prev = before if before is not None else empty_snapshot()
    digest = str(after.get("digest") or _canonical_digest(after))
    prev_digest = str(prev.get("digest") or _canonical_digest(prev))
    prev_excl = tuple(sorted({str(x) for x in (prev.get("excluded_run_ids") or ()) if x}))
    if digest == prev_digest:
        return ProgressEval(False, "unchanged", digest, prev_excl)
    run_changed, excluded_runs = _classify_new_runs(prev, after)
    excl_tuple = tuple(sorted(excluded_runs))
    if _artifacts_changed_substantively(prev, after, excluded_runs):
        return ProgressEval(True, "artifact_changed", digest, excl_tuple)
    if int(after.get("ledger_version") or 0) != int(prev.get("ledger_version") or 0):
        return ProgressEval(True, "ledger_changed", digest, excl_tuple)
    if _req_statuses_substantive(prev, after):
        return ProgressEval(True, "requirement_changed", digest, excl_tuple)
    if run_changed:
        return ProgressEval(True, "run_changed", digest, excl_tuple)
    return ProgressEval(False, "non_substantive_change", digest, excl_tuple)


merge_repeat_counts = anomaly.merge_repeat_counts


def max_repeat_entry(
    counts: Mapping[str, int] | None,
    tools: Mapping[str, str] | None = None,
) -> tuple[str | None, str, int]:
    """Return ``(fingerprint, tool_name, count)`` of the most repeated call."""
    if not counts:
        return None, "", 0
    best_fp, best_count = max(
        ((str(k), int(v)) for k, v in counts.items()),
        key=lambda item: (item[1], item[0]),
    )
    tool = str((tools or {}).get(best_fp) or "tool")
    return best_fp, tool, best_count


def format_stall_facts(goal: Mapping[str, Any]) -> str:
    """Build purely factual L7 §4.4 state lines (no imperative wording)."""
    lines: list[str] = []
    stall_n = int(goal.get("stall_streak") or 0)
    if stall_n >= NO_PROGRESS_NUDGE:
        lines.append(_STALL_NUDGE_TMPL.format(n=stall_n))
    _, tool, rep_n = max_repeat_entry(goal.get("repeat_call_counts"), goal.get("repeat_call_tools"))
    if rep_n >= REPEAT_CALL_NUDGE:
        lines.append(_REPEAT_NUDGE_TMPL.format(tool=tool, n=rep_n))
    return "\n\n" + "\n".join(lines) if lines else ""


async def gather_turn_facts(
    thread_id: str,
    goal: Mapping[str, Any],
    *,
    run_id: str | None,
    messages: Sequence[Any],
    after_message_id: str | None,
    workspace: Path | str | None = None,
) -> TurnSettleFacts:
    """Collect segment row, snapshot S, verified_wait, and repeat deltas outside DB write tx."""
    created_ts = _parse_ts(goal.get("created_at")) or 0.0
    goal_id = str(goal["goal_id"])
    ws_resolved: Path | None = _clean_workspace_hint(workspace)

    async def _read_db(conn: Any) -> tuple[Mapping[str, Any] | None, bool, dict[str, Any], Path | None]:
        ws = await _resolve_workspace_async(conn, thread_id, workspace)
        seg = await agent_segments.get_by_run_id(conn, run_id) if run_id else None
        vwait = await is_verified_wait(conn, seg) if seg is not None else False
        snap = await _build_snapshot_from_conn(
            conn, thread_id, goal_id, created_ts, ws, goal.get("progress_snapshot"),
        )
        return seg, vwait, snap, ws

    loaded = await _with_ro_conn(_read_db)
    if loaded is None:
        seg_row, verified_wait, snap = None, False, empty_snapshot()
    else:
        seg_row, verified_wait, snap, ws_resolved = loaded
    delta_counts, delta_tools = extract_tool_repeats(messages, after_message_id, ws_resolved)
    if seg_row is not None and seg_row["repeat_fingerprint"] and int(seg_row["max_repeat_call"] or 0) > 0:
        fp = str(seg_row["repeat_fingerprint"])
        delta_counts[fp] = max(delta_counts.get(fp, 0), int(seg_row["max_repeat_call"]))
    return TurnSettleFacts(
        snapshot=snap,
        verified_wait=verified_wait,
        acted=is_acted(messages, after_message_id, seg_row=seg_row),
        repeat_deltas=delta_counts,
        repeat_tools=delta_tools,
        seg_row=seg_row,
    )


def _merge_snapshot_tracking(
    prev_snap: Mapping[str, Any] | None, snap: dict[str, Any], ev: ProgressEval,
) -> dict[str, Any]:
    merged_idents = dict(snap.get("run_identities") or {})
    for rid, ident in ((prev_snap or {}).get("run_identities") or {}).items():
        if rid in merged_idents and ident:
            merged_idents[rid] = ident
    merged_excl = sorted({*(snap.get("excluded_run_ids") or ()), *ev.excluded_run_ids})
    return {**snap, "run_identities": merged_idents, "excluded_run_ids": merged_excl}


def escalation_stuck(seg_row: Mapping[str, Any] | None) -> goal_state.StuckDetected | None:
    """Return a ``repeat_call`` stuck event when ``seg_row`` exited on tool escalation."""
    if seg_row is None:
        return None
    if (
        _row_str(seg_row, "exit") == request_state.SegmentExit.WAITING_USER
        and _row_str(seg_row, "exit_code") == request_state.ExitCode.ESCALATED
    ):
        return goal_state.StuckDetected(
            "repeat_call",
            params={"reason": "tool_escalated", "exit_code": request_state.ExitCode.ESCALATED},
        )
    return None


def apply_turn_accounting(g: dict[str, Any], facts: TurnSettleFacts) -> goal_state.StuckDetected | None:
    """Update repeat counts, progress snapshot, and stall streak inside settle tx."""
    if (esc := escalation_stuck(facts.seg_row)) is not None:
        return esc
    if facts.repeat_deltas:
        tools = dict(g.get("repeat_call_tools") or {})
        tools.update(facts.repeat_tools)
        g["repeat_call_counts"] = merge_repeat_counts(g.get("repeat_call_counts"), facts.repeat_deltas)
        g["repeat_call_tools"] = tools
        best_fp, best_tool, best_n = max_repeat_entry(g["repeat_call_counts"], tools)
        if best_n >= REPEAT_CALL_LIMIT:
            params = {"tool": best_tool, "count": best_n, "fingerprint": best_fp}
            return goal_state.StuckDetected("repeat_call", params=params)
    if g.get("completion_claim"):
        return None
    prev_snap = g.get("progress_snapshot")
    ev = evaluate_progress(prev_snap, facts.snapshot)
    g["progress_snapshot"] = _merge_snapshot_tracking(prev_snap, facts.snapshot, ev)
    if ev.has_progress:
        g["stall_streak"] = 0
        return None
    if facts.verified_wait:
        return None
    g["stall_streak"] = int(g.get("stall_streak") or 0) + 1
    if g["stall_streak"] >= NO_PROGRESS_LIMIT:
        return goal_state.StuckDetected("no_progress")
    return None
