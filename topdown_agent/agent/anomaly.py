"""Anomaly detection, U-047 thresholds, and attention card payload builder."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from topdown_agent.agent import retry_ledger
from topdown_agent.agent.request_state import ExitCode, SegmentExit, SegmentKind
from topdown_agent.config.settings import AnomalySettings, studio_anomaly_thresholds
from topdown_agent.obs.segment_row import SegmentCounters, SegmentOutcome
from topdown_agent.repos import agent_requests, agent_segments
from topdown_agent.runtime import thread_events
from topdown_agent.runtime.models import compute_params_fingerprint

if TYPE_CHECKING:
    from topdown_agent.agent.request_scope import Segment
    from topdown_agent.db.connection import Database

_log = logging.getLogger(__name__)

_LLM_EXIT_PREFIX = "LLM_"
_STEP_LIMIT_CODES = {ExitCode.STEP_BUDGET, ExitCode.RECURSION_LIMIT, None}
_DISK_KINDS = {"disk_scratch_over", "disk_state_over", "disk_volume_low"}
_DEFAULT_SETTINGS = AnomalySettings()


@dataclass(frozen=True, slots=True)
class AnomalyThresholds:
    """User-confirmed anomaly thresholds (U-047)."""

    repeated_call: int = _DEFAULT_SETTINGS.repeated_call
    ping_pong: int = _DEFAULT_SETTINGS.ping_pong
    no_progress_minutes: float = _DEFAULT_SETTINGS.no_progress_minutes
    long_segment_minutes: float = _DEFAULT_SETTINGS.long_segment_minutes
    wake_idle: int = _DEFAULT_SETTINGS.wake_idle
    token_heavy: int = _DEFAULT_SETTINGS.token_heavy
    context_pressure: int = _DEFAULT_SETTINGS.context_pressure
    model_unavailable: int = _DEFAULT_SETTINGS.model_unavailable


def configured_thresholds() -> AnomalyThresholds:
    """Load effective anomaly thresholds from settings without requiring model credentials."""
    cfg = studio_anomaly_thresholds()
    return AnomalyThresholds(
        repeated_call=cfg.repeated_call,
        ping_pong=cfg.ping_pong,
        no_progress_minutes=cfg.no_progress_minutes,
        long_segment_minutes=cfg.long_segment_minutes,
        wake_idle=cfg.wake_idle,
        token_heavy=cfg.token_heavy,
        context_pressure=cfg.context_pressure,
        model_unavailable=cfg.model_unavailable,
    )


@dataclass(frozen=True, slots=True)
class DiskEvent:
    """Structured workspace disk threshold crossing emitted at segment close."""

    kind: str
    scope: str
    used_bytes: int
    limit_bytes: int
    top: tuple[dict[str, Any], ...] = ()
    incomplete: bool = False
    suggested_actions: tuple[str, ...] = ()
    free_bytes: int | None = None
    total_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class SegmentRecord:
    """Lightweight projection of a persisted ``agent_segment`` row."""

    segment_kind: str = ""
    exit: str = ""
    exit_code: str | None = None
    max_repeat_call: int = 0
    repeat_fingerprint: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    submitted_run_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SegmentContext:
    """Segment timing, outcomes, prior segments, subagents, and disk context for detection."""

    started_at: datetime | None = None
    now: datetime | None = None
    segment_kind: str = ""
    exit: str = ""
    exit_code: str | None = None
    submitted_run_ids: tuple[str, ...] = ()
    prior_segments: tuple[SegmentRecord, ...] = ()
    subagent_tokens: int = 0
    disk_events: tuple[DiskEvent, ...] = ()
    tool_failures: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Anomaly:
    """Single detected anomaly signal."""

    kind: str
    value: int | float | str
    threshold: int | float | str | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)


def utc_now() -> datetime:
    """Return current UTC timestamp (patchable in tests)."""
    return datetime.now(UTC)


def flags_for(anomalies: Sequence[Anomaly]) -> list[str]:
    """Convert anomaly hits to deduplicated flag names preserving order."""
    seen: list[str] = []
    for hit in anomalies:
        if hit.kind not in seen:
            seen.append(hit.kind)
    return seen


def merge_flags(existing: list[str], hits: Sequence[Anomaly]) -> list[str]:
    """Append newly detected flags to ``existing`` without duplicates."""
    for flag in flags_for(hits):
        if flag not in existing:
            existing.append(flag)
    return existing


def _parse_json_obj(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        loaded = json.loads(raw)
    except ValueError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


def _nonneg_int(val: object) -> int:
    if isinstance(val, bool):
        return 0
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def subagent_tokens_from_runs(rows: Sequence[Any]) -> int:
    """Sum subagent input+output tokens across runs, deduplicated by ``run_id``."""
    by_run: dict[str, int] = {}
    for idx, row in enumerate(rows):
        key = str(_row_get(row, "run_id") or f"__anon_{idx}")
        if key in by_run:
            continue
        meta = _parse_json_obj(_row_get(row, "metadata_json")) or {}
        usage = meta.get("usage")
        if not isinstance(usage, Mapping):
            by_run[key] = 0
            continue
        by_run[key] = _nonneg_int(usage.get("input_tokens")) + _nonneg_int(usage.get("output_tokens"))
    return sum(by_run.values())


def records_from_rows(
    rows: Sequence[Any], *, exclude_run_id: str | None = None
) -> tuple[SegmentRecord, ...]:
    """Build ``SegmentRecord`` objects from ``agent_segment`` database rows."""
    records: list[SegmentRecord] = []
    for row in rows:
        if exclude_run_id and _row_get(row, "run_id") == exclude_run_id:
            continue
        raw_subs = _row_get(row, "submitted_run_ids_json")
        try:
            subs = json.loads(raw_subs) if isinstance(raw_subs, str) else list(raw_subs or ())
        except ValueError:
            subs = []
        raw_exit_code = _row_get(row, "exit_code")
        records.append(
            SegmentRecord(
                segment_kind=str(_row_get(row, "segment_kind") or ""),
                exit=str(_row_get(row, "exit") or ""),
                exit_code=str(raw_exit_code) if raw_exit_code is not None else None,
                max_repeat_call=int(_row_get(row, "max_repeat_call") or 0),
                repeat_fingerprint=_row_get(row, "repeat_fingerprint"),
                input_tokens=int(_row_get(row, "input_tokens") or 0),
                output_tokens=int(_row_get(row, "output_tokens") or 0),
                submitted_run_ids=tuple(str(item) for item in subs),
            )
        )
    return tuple(records)


def merge_repeat_counts(base: Mapping[str, int] | None, delta: Mapping[str, int]) -> dict[str, int]:
    """Merge per-fingerprint call counts for B3 and goal repeat-call detection."""
    merged = {str(k): int(v) for k, v in (base or {}).items() if int(v) > 0}
    for fp, count in delta.items():
        if int(count) > 0:
            merged[str(fp)] = merged.get(str(fp), 0) + int(count)
    return merged


def _detect_repeated_call(counters: SegmentCounters, ctx: SegmentContext, th: AnomalyThresholds) -> Anomaly | None:
    if ctx.exit_code == ExitCode.ESCALATED or retry_ledger.active_escalation(ctx.tool_failures) is not None:
        return None
    prior: Counter[str] = Counter()
    for rec in ctx.prior_segments:
        if rec.exit_code == ExitCode.ESCALATED:
            continue
        if rec.repeat_fingerprint and rec.max_repeat_call > 0:
            prior[rec.repeat_fingerprint] += rec.max_repeat_call
    merged = merge_repeat_counts(prior, counters.repeat_counts())
    best = max(merged.values(), default=0)
    if best >= th.repeated_call:
        return Anomaly("repeated_call", value=best, threshold=th.repeated_call)
    return None


def _detect_ping_pong(counters: SegmentCounters, th: AnomalyThresholds) -> Anomaly | None:
    needed = 2 * th.ping_pong
    if needed <= 0 or len(counters.recent_fingerprints) < needed:
        return None
    tail = list(counters.recent_fingerprints)[-needed:]
    first, second = tail[0], tail[1]
    if first == second:
        return None
    if all(tail[i] == (first if i % 2 == 0 else second) for i in range(needed)):
        return Anomaly("ping_pong", value=th.ping_pong, threshold=th.ping_pong)
    return None


def _detect_timing(counters: SegmentCounters, ctx: SegmentContext, th: AnomalyThresholds) -> list[Anomaly]:
    hits: list[Anomaly] = []
    now = ctx.now or utc_now()
    anchor = counters.last_progress_at or ctx.started_at
    if anchor is not None:
        idle_min = (now - anchor).total_seconds() / 60.0
        if idle_min >= th.no_progress_minutes:
            hits.append(Anomaly("no_progress", value=round(idle_min, 2), threshold=th.no_progress_minutes))
    if ctx.started_at is not None:
        dur_min = (now - ctx.started_at).total_seconds() / 60.0
        if dur_min >= th.long_segment_minutes:
            hits.append(Anomaly("long_segment", value=round(dur_min, 2), threshold=th.long_segment_minutes))
    return hits


def _detect_wake_idle(ctx: SegmentContext, th: AnomalyThresholds) -> Anomaly | None:
    if ctx.segment_kind != SegmentKind.WAKE or not ctx.exit or ctx.submitted_run_ids:
        return None
    streak = 1
    for rec in reversed(ctx.prior_segments):
        if rec.segment_kind != SegmentKind.WAKE or rec.exit != ctx.exit or rec.submitted_run_ids:
            break
        streak += 1
    if streak >= th.wake_idle:
        return Anomaly("wake_idle", value=streak, threshold=th.wake_idle)
    return None


def _detect_token_heavy(counters: SegmentCounters, ctx: SegmentContext, th: AnomalyThresholds) -> Anomaly | None:
    prior_tokens = sum(rec.input_tokens + rec.output_tokens for rec in ctx.prior_segments)
    total = counters.input_tokens + counters.output_tokens + prior_tokens + ctx.subagent_tokens
    if total >= th.token_heavy:
        return Anomaly("token_heavy", value=total, threshold=th.token_heavy)
    return None


def _detect_context_pressure(counters: SegmentCounters, th: AnomalyThresholds) -> Anomaly | None:
    if counters.stage3_compactions >= th.context_pressure:
        return Anomaly("context_pressure", value=counters.stage3_compactions, threshold=th.context_pressure)
    return None


def _is_llm_error(exit_name: str, exit_code: str | None) -> bool:
    return exit_name == SegmentExit.ERROR and isinstance(exit_code, str) and exit_code.startswith(_LLM_EXIT_PREFIX)


def _detect_model_unavailable(ctx: SegmentContext, th: AnomalyThresholds) -> Anomaly | None:
    if not _is_llm_error(ctx.exit, ctx.exit_code):
        return None
    streak = 1
    for rec in reversed(ctx.prior_segments):
        if not _is_llm_error(rec.exit, rec.exit_code):
            break
        streak += 1
    if streak >= th.model_unavailable:
        return Anomaly("model_unavailable", value=streak, threshold=th.model_unavailable)
    return None


def _detect_step_limit(ctx: SegmentContext) -> Anomaly | None:
    if ctx.exit == SegmentExit.LIMIT and ctx.exit_code in _STEP_LIMIT_CODES:
        return Anomaly("step_limit", value=str(ctx.exit_code or "limit"))
    return None


def _detect_disk(ctx: SegmentContext) -> list[Anomaly]:
    hits: list[Anomaly] = []
    for ev in ctx.disk_events:
        if ev.kind not in _DISK_KINDS:
            continue
        facts: dict[str, Any] = {"scope": ev.scope, "used_bytes": ev.used_bytes, "limit_bytes": ev.limit_bytes}
        if ev.top:
            facts["top"] = list(ev.top)
        if ev.incomplete:
            facts["incomplete"] = True
        if ev.suggested_actions:
            facts["suggested_actions"] = list(ev.suggested_actions)
        if ev.free_bytes is not None:
            facts["free_bytes"] = ev.free_bytes
        if ev.total_bytes is not None:
            facts["total_bytes"] = ev.total_bytes
        value = ev.free_bytes if ev.kind == "disk_volume_low" and ev.free_bytes is not None else ev.used_bytes
        hits.append(Anomaly(ev.kind, value=value, threshold=ev.limit_bytes, facts=facts))
    return hits


def detect(
    counters: SegmentCounters,
    context: SegmentContext | None = None,
    thresholds: AnomalyThresholds | None = None,
) -> list[Anomaly]:
    """Evaluate all anomaly detectors without mutating counters or altering control flow."""
    ctx = context or SegmentContext()
    th = thresholds or AnomalyThresholds()
    candidates = [
        _detect_repeated_call(counters, ctx, th),
        _detect_ping_pong(counters, th),
        *_detect_timing(counters, ctx, th),
        _detect_wake_idle(ctx, th),
        _detect_token_heavy(counters, ctx, th),
        *_detect_disk(ctx),
        _detect_context_pressure(counters, th),
        _detect_model_unavailable(ctx, th),
        _detect_step_limit(ctx),
    ]
    return [hit for hit in candidates if hit is not None]


def _numeric_value(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    return float(val)


def _prompted_values(prev: Mapping[str, Any] | None) -> dict[str, Any]:
    if prev is None:
        return {}
    raw = prev.get("prompted")
    prompted: dict[str, Any] = (
        {str(kind): val for kind, val in raw.items() if isinstance(kind, str)}
        if isinstance(raw, Mapping) else {}
    )
    if isinstance(prev_kind := prev.get("kind"), str) and prev_kind not in prompted:
        prev_facts = prev.get("facts")
        prompted[prev_kind] = prev_facts.get("value") if isinstance(prev_facts, Mapping) else None
    return prompted


def _suppressed_repeat(hit: Anomaly, prev: Mapping[str, Any] | None) -> bool:
    """Suppress repeated alerts until severity doubles (or free bytes halve for low volume)."""
    prompted = _prompted_values(prev)
    if hit.kind not in prompted:
        return False
    prev_val = _numeric_value(prompted[hit.kind])
    cur_val = _numeric_value(hit.value)
    if prev_val is None or prev_val <= 0 or cur_val is None:
        return True
    if hit.kind == "disk_volume_low":
        return cur_val * 2.0 > prev_val
    return cur_val < 2.0 * prev_val


def build_attention(
    hit: Anomaly,
    *,
    attention_id: str | None = None,
    previous: Mapping[str, Any] | str | None = None,
) -> dict[str, Any] | None:
    """Build ``agent_request.attention_json`` payload, or ``None`` if suppressed."""
    if _suppressed_repeat(hit, _parse_json_obj(previous)):
        return None
    facts: dict[str, Any] = dict(hit.facts)
    facts.setdefault("value", hit.value)
    if hit.threshold is not None:
        facts.setdefault("threshold", hit.threshold)
    return {
        "id": attention_id or f"att-{uuid4().hex[:12]}",
        "source": "chat",
        "kind": hit.kind,
        "facts": facts,
        "actions": ["dismiss", "stop"],
    }


def next_attention(
    hits: Sequence[Anomaly],
    existing_attention_json: str | None = None,
) -> dict[str, Any] | None:
    """Return the first un-suppressed attention payload across ``hits``."""
    prev = _parse_json_obj(existing_attention_json)
    prompted = _prompted_values(prev)
    for hit in hits:
        payload = build_attention(hit, previous=prev)
        if payload is not None:
            prompted[hit.kind] = hit.value
            payload["prompted"] = prompted
            return payload
    return None


async def _load_request_history(
    db: Database, request_id: str, run_id: str, *, include_subagents: bool
) -> tuple[tuple[SegmentRecord, ...], int, str | None]:
    async with db.read() as conn:
        prior_rows = await agent_segments.for_request(conn, request_id)
        req = await agent_requests.get(conn, request_id)
        sub_tokens = 0
        if include_subagents:
            async with conn.execute(
                "SELECT run_id, metadata_json FROM runs WHERE request_id = ? AND kind = 'subagent'",
                (request_id,),
            ) as cur:
                sub_tokens = subagent_tokens_from_runs(await cur.fetchall())
    prior = records_from_rows(prior_rows, exclude_run_id=run_id)
    prev_attention = req["attention_json"] if req is not None else None
    return prior, sub_tokens, prev_attention


async def _evaluate_batch_impl(
    seg: Segment,
    *,
    now: datetime | None = None,
    thresholds: AnomalyThresholds | None = None,
    tool_failures: Mapping[str, Any] | None = None,
) -> list[Anomaly]:
    prior: tuple[SegmentRecord, ...] = ()
    prev_attention: str | None = None
    if seg.database is not None and seg.request_id:
        prior, _, prev_attention = await _load_request_history(
            seg.database, seg.request_id, seg.run_id, include_subagents=False
        )
    ctx = SegmentContext(
        started_at=seg.started_at,
        now=now or utc_now(),
        segment_kind=seg.kind,
        submitted_run_ids=tuple(seg.submitted_run_ids),
        prior_segments=prior,
        tool_failures=tool_failures,
    )
    hits = detect(seg.counters, ctx, thresholds=thresholds or configured_thresholds())
    merge_flags(seg.counters.anomaly_flags, hits)
    if (
        seg.database is not None
        and seg.request_id
        and (payload := next_attention(hits, prev_attention)) is not None
    ):
        async with seg.database.write() as tx:
            await agent_requests.set_attention(tx, seg.request_id, payload)
        thread_events.publish(seg.thread_id, "request")
    return hits


async def evaluate_batch(
    seg: Segment,
    *,
    now: datetime | None = None,
    thresholds: AnomalyThresholds | None = None,
    tool_failures: Mapping[str, Any] | None = None,
) -> list[Anomaly]:
    """Evaluate in-segment anomalies at the end of a ``tools_node`` batch (fail-open)."""
    try:
        return await _evaluate_batch_impl(
            seg, now=now, thresholds=thresholds, tool_failures=tool_failures
        )
    except Exception:  # noqa: BLE001 - anomaly detection is fail-open
        _log.exception("Anomaly detection failed during tool batch for run %s", seg.run_id)
        return []


async def _evaluate_segment_end_impl(
    db: Database,
    seg: Segment,
    outcome: SegmentOutcome,
    *,
    ended_at: datetime,
    disk_events: tuple[DiskEvent, ...] = (),
    thresholds: AnomalyThresholds | None = None,
) -> dict[str, Any] | None:
    prior, sub_tokens, prev_attention = await _load_request_history(
        db, seg.request_id, seg.run_id, include_subagents=bool(seg.request_id)
    )
    ctx = SegmentContext(
        started_at=seg.started_at,
        now=ended_at,
        segment_kind=seg.kind,
        exit=outcome.exit,
        exit_code=outcome.exit_code,
        submitted_run_ids=tuple(seg.submitted_run_ids),
        prior_segments=prior,
        subagent_tokens=sub_tokens,
        disk_events=disk_events,
    )
    hits = detect(seg.counters, ctx, thresholds=thresholds or configured_thresholds())
    merge_flags(seg.counters.anomaly_flags, hits)
    return next_attention(hits, prev_attention)


async def evaluate_segment_end(
    db: Database,
    seg: Segment,
    outcome: SegmentOutcome,
    *,
    ended_at: datetime,
    disk_events: tuple[DiskEvent, ...] = (),
    thresholds: AnomalyThresholds | None = None,
) -> dict[str, Any] | None:
    """Evaluate end-of-segment and cross-segment anomalies in ``request_scope._close`` (fail-open)."""
    try:
        return await _evaluate_segment_end_impl(
            db, seg, outcome, ended_at=ended_at, disk_events=disk_events, thresholds=thresholds
        )
    except Exception:  # noqa: BLE001 - anomaly detection must not block segment close
        _log.exception("Anomaly detection failed at segment end for run %s", seg.run_id)
        return None


def data_fingerprint(paths: Sequence[str | os.PathLike[str]]) -> str:
    """Hash sorted ``(realpath, size, mtime_ns)`` metadata across resolved input paths."""
    entries: list[list[Any]] = []
    for raw in paths:
        real = os.path.realpath(os.fspath(raw))
        try:
            st = os.stat(real)
        except OSError:
            entries.append([real, -1, -1])
        else:
            entries.append([real, int(st.st_size), int(st.st_mtime_ns)])
    entries.sort()
    payload = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_identity(
    tool: str,
    params: Mapping[str, Any] | str,
    input_paths: Sequence[str | os.PathLike[str]] = (),
) -> tuple[str, str, str]:
    """Build canonical run identity ``(tool, params_fingerprint, data_fingerprint)``."""
    params_fp = compute_params_fingerprint(dict(params)) if isinstance(params, Mapping) else str(params)
    return (str(tool), params_fp, data_fingerprint(input_paths))


async def node_input_paths(conn: Any, node_id: str) -> tuple[Path, ...]:
    """Load resolved filesystem paths from ``node_inputs`` joined with ``roots``."""
    async with conn.execute(
        """
        SELECT r.abs_path, ni.input_rel
        FROM node_inputs ni
        JOIN roots r ON r.root_id = ni.input_root_id
        WHERE ni.node_id = ?
        ORDER BY ni.ordinal
        """,
        (node_id,),
    ) as cur:
        rows = await cur.fetchall()
    return tuple(
        Path(str(row["abs_path"])) / str(row["input_rel"]) if row["input_rel"] else Path(str(row["abs_path"]))
        for row in rows
    )


def _fallback_run_identity(row: Mapping[str, Any]) -> tuple[tuple[str, str, str], ...]:
    try:
        plan = json.loads(str(row["plan_json"] or "{}"))
    except ValueError:
        plan = {}
    if not isinstance(plan, Mapping):
        plan = {}
    params_fp = str(row["plan_hash"]) if row["plan_hash"] else compute_params_fingerprint(dict(plan))
    raw_inputs = plan.get("inputs")
    input_paths = tuple(str(p) for p in raw_inputs) if isinstance(raw_inputs, Sequence) and not isinstance(
        raw_inputs, (str, bytes)
    ) else ()
    return (run_identity(str(row["kind"] or ""), params_fp, input_paths),)


async def run_identity_key(conn: Any, run_id: str) -> tuple[tuple[str, str, str], ...] | None:
    """Return canonical deduplication key across a run's non-dataset nodes, or None if missing."""
    async with conn.execute(
        "SELECT run_id, kind, job_group_id, plan_json, plan_hash FROM runs WHERE run_id = ?",
        (run_id,),
    ) as cur:
        run_row = await cur.fetchone()
    if run_row is None:
        return None
    async with conn.execute(
        """
        SELECT node_id, tool, params_fingerprint
        FROM nodes
        WHERE (run_id = ? OR (? IS NOT NULL AND job_group_id = ?))
          AND status != 'DATASET'
        ORDER BY submitted_at, node_id
        """,
        (run_id, run_row["job_group_id"], run_row["job_group_id"]),
    ) as cur:
        nodes = await cur.fetchall()
    if not nodes:
        return _fallback_run_identity(run_row)
    identities: list[tuple[str, str, str]] = []
    for node in nodes:
        paths = await node_input_paths(conn, str(node["node_id"]))
        tool_name = str(node["tool"] or run_row["kind"] or "")
        identities.append(run_identity(tool_name, str(node["params_fingerprint"]), paths))
    identities.sort()
    return tuple(identities)

