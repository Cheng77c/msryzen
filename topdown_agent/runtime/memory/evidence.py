"""Read-only verification and status evaluation for memory run evidence (L11)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import posixpath
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from topdown_agent.common.timeutil import utcnow
from topdown_agent.path_bounds import PathBoundsError, check_ident
from topdown_agent.repos._json import load_json
from topdown_agent.repos.threads import rel_under, root_join
from topdown_agent.runtime import run_io, state_db
from topdown_agent.runtime.experimentalist import config as sweep_config
from topdown_agent.runtime.experimentalist.runner_proc import derive_workspace_candidates, multi_anchor_scope
from topdown_agent.runtime.memory import store
from topdown_agent.service import beneath_io

EvidenceStatus = Literal["valid", "missing_run", "data_changed"]

_SWEEP_INPUT_KEYS = ("dataset_path", "mzml_path", "fasta_path", "feature_path")

_NODE_SQL = (
    "SELECT n.node_id, n.tool, n.status, n.metadata_json, "
    "t.workspace_root_id, wr.abs_path AS ws_abs "
    "FROM nodes n "
    "JOIN lineage_roots lr ON lr.root_id = n.root_id "
    "JOIN threads t ON t.thread_id = lr.thread_id "
    "JOIN roots wr ON wr.root_id = t.workspace_root_id "
    "WHERE n.node_id = ?"
)

_NODE_INPUTS_SQL = (
    "SELECT ni.input_rel, ir.kind AS root_kind, ir.abs_path AS root_abs "
    "FROM node_inputs ni "
    "LEFT JOIN roots ir ON ir.root_id = ni.input_root_id "
    "WHERE ni.node_id = ? "
    "ORDER BY ni.ordinal ASC"
)

_SWEEP_SQL = (
    "SELECT sr.run_id, sr.thread_id, sr.state, sr.config_json, "
    "sr.outputs_root_id, sr.outputs_rel, "
    "t.workspace_root_id, wr.abs_path AS ws_abs, "
    "out_r.abs_path AS outputs_root_abs "
    "FROM sweep_runs sr "
    "JOIN threads t ON t.thread_id = sr.thread_id "
    "JOIN roots wr ON wr.root_id = t.workspace_root_id "
    "LEFT JOIN roots out_r ON out_r.root_id = sr.outputs_root_id "
    "WHERE sr.run_id = ?"
)


@dataclass(frozen=True)
class _RawEvidence:
    kind: str
    run_id: str
    tool: str | None
    metric_id: str | None


def _bad_evidence(
    message: str,
    next_step: str = "Pass a completed run_id from the current workspace.",
) -> store.MemoryStoreError:
    return store.MemoryStoreError("MEMORY_BAD_EVIDENCE", message, next_step)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ws_identities(path: str | Path) -> set[str]:
    raw = str(path)
    return {os.path.abspath(raw), os.path.realpath(raw)}


def _workspace_matches(expected_ws: str | Path, row_ws_abs: Any) -> bool:
    if not isinstance(row_ws_abs, str) or not row_ws_abs.strip():
        return False
    return bool(_ws_identities(expected_ws) & _ws_identities(row_ws_abs))


def compute_input_fingerprint(entries: Sequence[tuple[str, Path]]) -> str | None:
    """Compute sha256[:16] of sorted (relative_name, size_bytes) tuples without mtime."""
    if not entries:
        return None
    seen: set[tuple[str, str]] = set()
    pairs: list[list[Any]] = []
    for rel_name, file_path in entries:
        key = (rel_name, str(file_path))
        if key in seen:
            continue
        seen.add(key)
        try:
            st = file_path.stat()
        except OSError:
            return None
        if not stat.S_ISREG(st.st_mode):
            return None
        pairs.append([rel_name, int(st.st_size)])
    if not pairs:
        return None
    pairs.sort(key=lambda item: (item[0], item[1]))
    canonical = json.dumps(pairs, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def _node_input_entries(input_rows: Sequence[Mapping[str, Any]], ws_abs: str) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for row in input_rows:
        rel = str(row["input_rel"] or "").strip()
        root_abs = str(row["root_abs"] or "").strip()
        if not rel or not root_abs:
            continue
        joined = root_join(root_abs, rel)
        if row["root_kind"] == "workspace":
            rel_name = posixpath.normpath(rel)
        else:
            ws_rel = rel_under(ws_abs, joined)
            rel_name = ws_rel if ws_rel is not None else Path(joined).name
        out.append((rel_name, Path(joined)))
    return out


def _sweep_input_entries(cfg: Mapping[str, Any], ws_abs: str) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    ws_path = Path(ws_abs)
    for key in _SWEEP_INPUT_KEYS:
        raw = cfg.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = Path(raw.strip())
        resolved = candidate if candidate.is_absolute() else ws_path / candidate
        ws_rel = rel_under(ws_abs, str(resolved))
        rel_name = ws_rel if ws_rel is not None else resolved.name
        out.append((rel_name, resolved))
    return out


def _read_sweep_results(
    outputs_root_abs: Any, outputs_rel: Any, *, workspace_root: Any = None,
) -> dict[str, Any] | None:
    if not isinstance(outputs_root_abs, str) or not isinstance(outputs_rel, str):
        return None
    ws_path = Path(str(workspace_root)) if workspace_root else None
    try:
        results_dir = Path(root_join(outputs_root_abs, outputs_rel))
        anchors = derive_workspace_candidates(ws_path, results_dir)
        with multi_anchor_scope(anchors):
            return run_io.read_json_beneath(results_dir, "results.json")
    except (OSError, ValueError, beneath_io.BeneathPathError):
        return None


def _extract_node_metric(
    meta: Mapping[str, Any],
    req_metric_id: str | None,
) -> tuple[str | None, int | float | None, dict[str, Any] | None]:
    analysis = meta.get("analysis")
    metrics = analysis.get("metrics") if isinstance(analysis, Mapping) else None
    valid_items = (
        [m for m in metrics if isinstance(m, Mapping) and isinstance(m.get("id"), str)]
        if isinstance(metrics, list)
        else []
    )
    if req_metric_id:
        chosen = next((m for m in valid_items if m["id"] == req_metric_id), None)
        if chosen is None:
            raise _bad_evidence(f"Unknown metric_id '{req_metric_id}' for workflow node.")
    elif valid_items:
        chosen = next((m for m in valid_items if isinstance(m.get("constraint"), Mapping)), valid_items[0])
    else:
        return None, None, None
    raw_val = chosen.get("value")
    val = raw_val if _is_number(raw_val) else None
    raw_con = chosen.get("constraint")
    con = dict(raw_con) if isinstance(raw_con, Mapping) else None
    return str(chosen["id"]), val, con


def _sweep_available_metrics(results: Mapping[str, Any] | None) -> dict[str, int | float]:
    available: dict[str, int | float] = {}
    if not isinstance(results, Mapping):
        return available
    best = results.get("best_metric_values")
    if isinstance(best, Mapping):
        for key, val in best.items():
            if _is_number(val):
                available[str(key)] = val
    final = results.get("final")
    if isinstance(final, Mapping) and _is_number(final.get("pfm")):
        available["proteoform_pass_count"] = final["pfm"]
    return available


def _extract_sweep_metric(
    cfg: Mapping[str, Any],
    results: Mapping[str, Any] | None,
    req_metric_id: str | None,
) -> tuple[str | None, int | float | None, dict[str, Any]]:
    verification = results.get("verification") if isinstance(results, Mapping) else None
    ver_map = verification if isinstance(verification, Mapping) else {}
    final = results.get("final") if isinstance(results, Mapping) else None
    final_map = final if isinstance(final, Mapping) else {}
    validation = str(ver_map.get("validation") or cfg.get("validation") or "none")
    decision = ver_map.get("decision") or final_map.get("decision")
    constraint: dict[str, Any] = {
        "fdr": 0.01,
        "level": "proteoform",
        "validation": validation,
        "decision": str(decision) if decision is not None else None,
    }
    available = _sweep_available_metrics(results)
    if req_metric_id:
        if req_metric_id not in available:
            raise _bad_evidence(f"Unknown metric_id '{req_metric_id}' for AutoSearch run.")
        return req_metric_id, available[req_metric_id], constraint
    if "proteoform_pass_count" in available:
        return "proteoform_pass_count", available["proteoform_pass_count"], constraint
    if available:
        first_id = next(iter(available))
        return first_id, available[first_id], constraint
    return None, None, constraint


def _parse_raw_ref(raw: store.EvidenceRef | Mapping[str, Any]) -> _RawEvidence:
    data = raw.to_dict() if isinstance(raw, store.EvidenceRef) else (dict(raw) if isinstance(raw, Mapping) else None)
    if data is None:
        raise _bad_evidence("Each evidence entry must be an object.")
    kind = data.get("kind")
    if kind not in store.VALID_EVIDENCE_KINDS:
        raise _bad_evidence(f"Unsupported evidence kind {kind!r}; expected 'workflow_node' or 'autosearch'.")
    try:
        run_id = check_ident(data.get("run_id"), "run_id")
    except PathBoundsError as exc:
        raise _bad_evidence(f"Invalid evidence run_id: {exc}") from exc
    tool = data.get("tool")
    if tool is not None and (not isinstance(tool, str) or not tool.strip()):
        raise _bad_evidence("Evidence 'tool' must be a non-empty string when provided.")
    metric_id = data.get("metric_id")
    if metric_id is not None and (not isinstance(metric_id, str) or not metric_id.strip()):
        raise _bad_evidence("Evidence 'metric_id' must be a non-empty string when provided.")
    metric_value = data.get("metric_value")
    if metric_value is not None and not _is_number(metric_value):
        raise _bad_evidence("Evidence 'metric_value' must be a finite number when provided.")
    constraint = data.get("constraint")
    if constraint is not None and not isinstance(constraint, Mapping):
        raise _bad_evidence("Evidence 'constraint' must be a JSON object or null.")
    return _RawEvidence(
        kind=kind,
        run_id=run_id,
        tool=tool.strip() if isinstance(tool, str) else None,
        metric_id=metric_id.strip() if isinstance(metric_id, str) else None,
    )


async def _validate_workflow_node(
    db: Any,
    ws_root: str | Path,
    parsed: _RawEvidence,
    now_iso: str,
) -> store.EvidenceRef:
    run_id = parsed.run_id
    async with db.execute(_NODE_SQL, (run_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        raise _bad_evidence(f"Workflow node '{run_id}' does not exist or has no workspace lineage.")
    if not _workspace_matches(ws_root, row["ws_abs"]):
        raise _bad_evidence(f"Workflow node '{run_id}' belongs to a different workspace.")
    if row["status"] != "COMPLETED":
        raise _bad_evidence(f"Workflow node '{run_id}' is not COMPLETED (status={row['status']}).")
    node_tool = row["tool"]
    if not isinstance(node_tool, str) or not node_tool.strip():
        raise _bad_evidence(f"Workflow node '{run_id}' has no tool recorded.")
    if parsed.tool is not None and parsed.tool != node_tool:
        raise _bad_evidence(f"Workflow node '{run_id}' ran tool '{node_tool}', not '{parsed.tool}'.")
    async with db.execute(_NODE_INPUTS_SQL, (run_id,)) as cur:
        input_rows = [dict(r) for r in await cur.fetchall()]
    entries = _node_input_entries(input_rows, str(row["ws_abs"]))
    fingerprint = await asyncio.to_thread(compute_input_fingerprint, entries)
    if entries and fingerprint is None:
        raise _bad_evidence(
            f"Input files for workflow node '{run_id}' are missing on disk and cannot be fingerprinted.",
            "Ensure the run's input files exist before attaching run evidence.",
        )
    meta = load_json(row["metadata_json"], {})
    metric_id, metric_value, constraint = _extract_node_metric(
        meta if isinstance(meta, Mapping) else {}, parsed.metric_id,
    )
    return store.EvidenceRef(
        kind="workflow_node",
        run_id=run_id,
        tool=node_tool,
        metric_id=metric_id,
        metric_value=metric_value,
        constraint=constraint,
        input_fingerprint=fingerprint,
        captured_at=now_iso,
    )


async def _validate_autosearch(
    db: Any,
    ws_root: str | Path,
    parsed: _RawEvidence,
    now_iso: str,
) -> store.EvidenceRef:
    run_id = parsed.run_id
    async with db.execute(_SWEEP_SQL, (run_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        raise _bad_evidence(f"AutoSearch run '{run_id}' does not exist or has no workspace thread.")
    if not _workspace_matches(ws_root, row["ws_abs"]):
        raise _bad_evidence(f"AutoSearch run '{run_id}' belongs to a different workspace.")
    if row["state"] != "COMPLETED":
        raise _bad_evidence(f"AutoSearch run '{run_id}' is not COMPLETED (state={row['state']}).")
    cfg = load_json(row["config_json"], {})
    cfg_map = cfg if isinstance(cfg, Mapping) else {}
    mode = sweep_config.infer_mode(dict(cfg_map))
    tuned_tools = sweep_config.TUNED_TOOLS.get(mode)
    if not tuned_tools:
        raise _bad_evidence(f"AutoSearch run '{run_id}' has unsupported mode '{mode}'.")
    tool = parsed.tool or tuned_tools[-1]
    if tool not in tuned_tools:
        raise _bad_evidence(f"AutoSearch run '{run_id}' (mode={mode}) does not match tool '{tool}'.")
    results = await asyncio.to_thread(
        _read_sweep_results, row["outputs_root_abs"], row["outputs_rel"],
        workspace_root=row["ws_abs"],
    )
    metric_id, metric_value, constraint = _extract_sweep_metric(cfg_map, results, parsed.metric_id)
    entries = _sweep_input_entries(cfg_map, str(row["ws_abs"]))
    fingerprint = await asyncio.to_thread(compute_input_fingerprint, entries)
    if entries and fingerprint is None:
        raise _bad_evidence(
            f"Input files for AutoSearch run '{run_id}' are missing on disk and cannot be fingerprinted.",
            "Ensure the run's input files exist before attaching run evidence.",
        )
    return store.EvidenceRef(
        kind="autosearch",
        run_id=run_id,
        tool=tool,
        metric_id=metric_id,
        metric_value=metric_value,
        constraint=constraint,
        input_fingerprint=fingerprint,
        captured_at=now_iso,
    )


async def validate_evidence(
    job_store: Any,
    workspace_root: str | Path | None,
    refs: Sequence[store.EvidenceRef | Mapping[str, Any]],
) -> tuple[store.EvidenceRef, ...]:
    """Verify run evidence against jobs.db and populate input_fingerprint and captured_at."""
    if not refs:
        return ()
    if len(refs) > store.MAX_EVIDENCE_REFS:
        raise _bad_evidence(f"At most {store.MAX_EVIDENCE_REFS} evidence references are allowed.")
    if not workspace_root:
        raise _bad_evidence("A selected workspace is required to attach run evidence.")
    if job_store is None:
        raise _bad_evidence("State database is unavailable to verify run evidence.")
    parsed_refs = [_parse_raw_ref(item) for item in refs]
    if hasattr(job_store, "initialize"):
        await job_store.initialize()
    now_iso = utcnow()
    validated: list[store.EvidenceRef] = []
    async with job_store.read() as db:
        for parsed in parsed_refs:
            if parsed.kind == "workflow_node":
                validated.append(await _validate_workflow_node(db, workspace_root, parsed, now_iso))
            else:
                validated.append(await _validate_autosearch(db, workspace_root, parsed, now_iso))
    return tuple(validated)


async def _check_one_ref_status(
    db: Any,
    ws_root: str | Path,
    ref: store.EvidenceRef,
) -> EvidenceStatus:
    if ref.kind == "workflow_node":
        async with db.execute(_NODE_SQL, (ref.run_id,)) as cur:
            row = await cur.fetchone()
        if row is None or not _workspace_matches(ws_root, row["ws_abs"]):
            return "missing_run"
        if ref.input_fingerprint is None:
            return "valid"
        async with db.execute(_NODE_INPUTS_SQL, (ref.run_id,)) as cur:
            input_rows = [dict(r) for r in await cur.fetchall()]
        entries = _node_input_entries(input_rows, str(row["ws_abs"]))
        current = await asyncio.to_thread(compute_input_fingerprint, entries)
        return "valid" if current == ref.input_fingerprint else "data_changed"
    if ref.kind == "autosearch":
        async with db.execute(_SWEEP_SQL, (ref.run_id,)) as cur:
            row = await cur.fetchone()
        if row is None or not _workspace_matches(ws_root, row["ws_abs"]):
            return "missing_run"
        if ref.input_fingerprint is None:
            return "valid"
        cfg = load_json(row["config_json"], {})
        entries = _sweep_input_entries(cfg if isinstance(cfg, Mapping) else {}, str(row["ws_abs"]))
        current = await asyncio.to_thread(compute_input_fingerprint, entries)
        return "valid" if current == ref.input_fingerprint else "data_changed"
    return "missing_run"


async def _status_for_refs(
    db: Any,
    ws_root: str | Path,
    refs: Sequence[store.EvidenceRef],
) -> EvidenceStatus:
    has_data_changed = False
    for ref in refs:
        one = await _check_one_ref_status(db, ws_root, ref)
        if one == "missing_run":
            return "missing_run"
        if one == "data_changed":
            has_data_changed = True
    return "data_changed" if has_data_changed else "valid"


async def check_evidence_status(
    job_store: Any,
    workspace_root: str | Path | None,
    refs: Sequence[store.EvidenceRef],
) -> EvidenceStatus:
    """Dynamically classify evidence status as valid, missing_run, or data_changed."""
    if not refs:
        return "valid"
    if job_store is None or not workspace_root:
        return "missing_run"
    if hasattr(job_store, "initialize"):
        await job_store.initialize()
    async with job_store.read() as db:
        return await _status_for_refs(db, workspace_root, refs)


async def statuses_for_entries(
    job_store: Any,
    workspace_root: str | Path | None,
    entries: Sequence[store.MemoryEntry],
) -> dict[tuple[str, str], EvidenceStatus]:
    """Compute evidence_status for every entry, avoiding DB access when none have evidence."""
    result: dict[tuple[str, str], EvidenceStatus] = {
        (e.scope, e.name): "valid" for e in entries if not e.evidence
    }
    with_evidence = [e for e in entries if e.evidence]
    if not with_evidence:
        return result
    if job_store is None or not workspace_root:
        return {**result, **{(e.scope, e.name): "missing_run" for e in with_evidence}}
    if hasattr(job_store, "initialize"):
        await job_store.initialize()
    async with job_store.read() as db:
        for entry in with_evidence:
            result[(entry.scope, entry.name)] = await _status_for_refs(db, workspace_root, entry.evidence)
    return result


async def invalid_names_for_workspace(
    workspace_root: str | Path,
    *,
    job_store: Any = None,
) -> frozenset[str]:
    """Return filenames of non-stale workspace memories whose evidence is no longer valid."""
    try:
        entries = await asyncio.to_thread(store.list_memories, "workspace", workspace_root)
    except store.MemoryStoreError:
        return frozenset()
    active_with_ev = [e for e in entries if not e.stale and e.evidence]
    if not active_with_ev:
        return frozenset()
    js = job_store if job_store is not None else state_db.get_job_store()
    statuses = await statuses_for_entries(js, workspace_root, active_with_ev)
    return frozenset(e.name for e in active_with_ev if statuses.get((e.scope, e.name), "valid") != "valid")


__all__ = [
    "EvidenceStatus",
    "check_evidence_status",
    "compute_input_fingerprint",
    "invalid_names_for_workspace",
    "statuses_for_entries",
    "validate_evidence",
]
