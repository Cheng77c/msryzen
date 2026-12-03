"""Read-only SQLite queries backing the `run_history` tool (L11 §4)."""
from __future__ import annotations

import asyncio
import os
import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from topdown_agent.analysis.run_features import extract_run_features
from topdown_agent.repos._json import load_json
from topdown_agent.repos.threads import rel_under, root_join
from topdown_agent.runtime.param_record import same as _same_param_value
from topdown_agent.service import registry

DEFAULT_LIMIT = 10
MAX_LIMIT = 10
_INPUT_BATCH_SIZE = 500


@dataclass(frozen=True)
class RunHistoryQuery:
    """Read-only filter and projection parameters for completed runs."""

    tool: str
    scope: Literal["workspace", "all"] = "workspace"
    workspace_root_id: str | None = None
    workspace_abs_path: str | None = None
    input_name: str | None = None
    instrument_class: str | None = None
    ptm_mode: str | None = None
    since: str | None = None
    params_full: bool = False
    limit: int = DEFAULT_LIMIT


def parse_since_iso(raw: str | None) -> datetime | None:
    """Parse an optional ISO-8601 filter string into UTC datetime."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    normalized = f"{text[:-1]}+00:00" if text.endswith("Z") else text
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _parse_iso_safe(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return parse_since_iso(raw)
    except ValueError:
        return None


def _workspace_candidates(ws_abs: str) -> tuple[list[str], str]:
    abs_path = os.path.abspath(ws_abs)
    real_path = os.path.realpath(ws_abs)
    return list(dict.fromkeys((abs_path, real_path))), abs_path


async def resolve_workspace_root(
    store: Any,
    *,
    thread_id: str | None,
    ws_abs: str | None,
) -> tuple[str | None, str | None]:
    """Resolve ``(workspace_root_id, abs_path)`` using ``roots`` and ``threads``."""
    if ws_abs is not None:
        cleaned = ws_abs.strip()
        if not cleaned:
            return None, None
        candidates, abs_path = await asyncio.to_thread(_workspace_candidates, cleaned)
        placeholders = ",".join("?" for _ in candidates)
        async with (
            store.read() as db,
            db.execute(
                f"SELECT root_id, abs_path FROM roots WHERE kind = 'workspace' AND abs_path IN ({placeholders})",
                candidates,
            ) as cur,
        ):
            row = await cur.fetchone()
        if row is not None:
            return row["root_id"], row["abs_path"]
        return None, abs_path
    if thread_id:
        async with (
            store.read() as db,
            db.execute(
                "SELECT t.workspace_root_id, r.abs_path "
                "FROM threads t JOIN roots r ON r.root_id = t.workspace_root_id "
                "WHERE t.thread_id = ?",
                (thread_id,),
            ) as cur,
        ):
            row = await cur.fetchone()
        if row is not None:
            return row["workspace_root_id"], row["abs_path"]
    return None, None


def _load_tool_param_defs(tool: str, ws_abs: str | None) -> Mapping[str, Any] | None:
    try:
        view = registry.view(ws_abs)
    except (OSError, RuntimeError, ValueError):
        return None
    spec = view.tools.get(tool) or view.disabled.get(tool)
    return getattr(spec, "param_defs", None) if spec is not None else None


def _normalize_default(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_normalize_default(v) for v in value]
    if isinstance(value, list):
        return [_normalize_default(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _normalize_default(v) for k, v in value.items()}
    return value


def _project_params(
    raw_params: Mapping[str, Any],
    param_defs: Mapping[str, Any] | None,
    *,
    params_full: bool,
) -> dict[str, Any]:
    if params_full or not param_defs:
        return dict(raw_params)
    projected: dict[str, Any] = {}
    for key, value in raw_params.items():
        pdef = param_defs.get(key)
        default = getattr(pdef, "default", None) if pdef is not None else None
        if pdef is not None and default is not None and _same_param_value(value, _normalize_default(default)):
            continue
        projected[key] = value
    return projected


def _format_run_ref(row: Mapping[str, Any]) -> dict[str, str | None]:
    node_id = str(row["node_id"])
    out_root_id = row["output_root_id"]
    out_rel = row["output_rel"]
    output_dir: str | None = None
    if out_root_id is not None and out_rel is not None:
        rel_clean = "." if out_rel == "." else posixpath.normpath(str(out_rel))
        if row["output_root_kind"] == "workspace" or out_root_id == row["workspace_root_id"]:
            output_dir = rel_clean
        elif row["output_root_abs"]:
            joined = root_join(str(row["output_root_abs"]), rel_clean)
            ws_rel = rel_under(str(row["ws_abs"]), joined)
            output_dir = ws_rel if ws_rel is not None else joined
    return {"node_id": node_id[:8], "output_dir": output_dir}


def _format_input_path(row: Mapping[str, Any], ws_abs: str) -> str | None:
    rel = str(row["input_rel"] or "").strip()
    if not rel:
        return None
    if row["root_kind"] == "workspace":
        return rel
    root_abs = str(row["root_abs"] or "")
    if root_abs:
        joined = root_join(root_abs, rel)
        ws_rel = rel_under(ws_abs, joined)
        if ws_rel is not None:
            return ws_rel
        return Path(root_abs).name if rel == "." else Path(rel).name
    return Path(rel).name


def _format_metrics(analysis: Any) -> list[dict[str, Any]]:
    if not isinstance(analysis, Mapping):
        return []
    raw_metrics = analysis.get("metrics") or []
    formatted: list[dict[str, Any]] = []
    for item in raw_metrics:
        if not isinstance(item, Mapping):
            continue
        entry = dict(item)
        if "constraint" not in entry:
            entry["constraint"] = None
        formatted.append(entry)
    return formatted


def _extract_tool_version(meta: Mapping[str, Any]) -> str | None:
    top_level = meta.get("tool_version")
    if isinstance(top_level, str) and top_level.strip():
        return top_level.strip()
    execution = meta.get("execution")
    obs = execution.get("observation") if isinstance(execution, Mapping) else None
    env = obs.get("env") if isinstance(obs, Mapping) else None
    nested = env.get("tool_version") if isinstance(env, Mapping) else None
    if isinstance(nested, str) and nested.strip():
        return nested.strip()
    return None


def _matches_filters(
    entry: Mapping[str, Any],
    raw_finished_at: str | None,
    query: RunHistoryQuery,
    since_dt: datetime | None,
) -> bool:
    if since_dt is not None:
        fin_dt = _parse_iso_safe(raw_finished_at)
        if fin_dt is None or fin_dt < since_dt:
            return False
    if query.input_name:
        needle = query.input_name.strip().lower()
        if needle and not any(needle in p.lower() for p in entry["inputs"]):
            return False
    features = entry["data_features"]
    if query.instrument_class:
        target_ic = query.instrument_class.strip().lower()
        actual_ic = str(features.get("instrument_class") or "").strip().lower()
        if actual_ic != target_ic:
            return False
    if query.ptm_mode:
        target_ptm = query.ptm_mode.strip().lower()
        actual_ptm = str(features.get("ptm_mode") or "").strip().lower()
        if actual_ptm != target_ptm:
            return False
    return True


def _build_entry(
    row: Mapping[str, Any],
    input_rows: Sequence[Mapping[str, Any]],
    query: RunHistoryQuery,
    param_defs: Mapping[str, Any] | None,
) -> dict[str, Any]:
    raw_params = load_json(row["params_json"], {})
    params_map = raw_params if isinstance(raw_params, Mapping) else {}
    raw_meta = load_json(row["metadata_json"], {})
    meta = raw_meta if isinstance(raw_meta, Mapping) else {}
    analysis = meta.get("analysis") if isinstance(meta.get("analysis"), Mapping) else None
    ws_abs = str(row["ws_abs"])
    inputs: list[str] = []
    for item in input_rows:
        formatted = _format_input_path(item, ws_abs)
        if formatted:
            inputs.append(formatted)
    entry: dict[str, Any] = {
        "run_ref": _format_run_ref(row),
        "finished_at": row["finished_at"],
        "status": row["status"],
        "duration_s": row["duration_seconds"],
        "inputs": inputs,
        "params": _project_params(params_map, param_defs, params_full=query.params_full),
        "metrics": _format_metrics(analysis),
        "data_features": extract_run_features(analysis),
    }
    if query.scope == "all":
        entry["workspace"] = Path(ws_abs).name or ws_abs
    tool_version = _extract_tool_version(meta)
    if tool_version is not None:
        entry["tool_version"] = tool_version
    return entry


async def _load_inputs_by_node(db: Any, node_ids: Sequence[str]) -> dict[str, list[dict[str, Any]]]:
    by_node: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(node_ids), _INPUT_BATCH_SIZE):
        batch = node_ids[start : start + _INPUT_BATCH_SIZE]
        placeholders = ",".join("?" for _ in batch)
        in_sql = (
            "SELECT ni.node_id, ni.input_rel, ir.kind AS root_kind, ir.abs_path AS root_abs "
            "FROM node_inputs ni "
            "LEFT JOIN roots ir ON ir.root_id = ni.input_root_id "
            f"WHERE ni.node_id IN ({placeholders}) "
            "ORDER BY ni.node_id, ni.ordinal ASC"
        )
        async with db.execute(in_sql, batch) as cur:
            for r in await cur.fetchall():
                by_node.setdefault(r["node_id"], []).append(dict(r))
    return by_node


async def _load_candidate_rows(
    store: Any,
    query: RunHistoryQuery,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    if query.scope == "workspace" and query.workspace_root_id is None:
        return [], {}
    where = ["n.tool = ?", "n.status = 'COMPLETED'"]
    args: list[Any] = [query.tool]
    if query.scope == "workspace":
        where.append("t.workspace_root_id = ?")
        args.append(query.workspace_root_id)
    sql = (
        "SELECT n.node_id, n.status, n.submitted_at, n.finished_at, n.duration_seconds, "
        "n.params_json, n.metadata_json, n.output_root_id, n.output_rel, "
        "t.workspace_root_id, wr.abs_path AS ws_abs, "
        "out_r.kind AS output_root_kind, out_r.abs_path AS output_root_abs "
        "FROM nodes n "
        "JOIN lineage_roots lr ON lr.root_id = n.root_id "
        "JOIN threads t ON t.thread_id = lr.thread_id "
        "JOIN roots wr ON wr.root_id = t.workspace_root_id "
        "LEFT JOIN roots out_r ON out_r.root_id = n.output_root_id "
        f"WHERE {' AND '.join(where)} "
        "ORDER BY n.finished_at DESC, n.submitted_at DESC, n.node_id DESC"
    )
    async with store.read() as db:
        async with db.execute(sql, args) as cur:
            nodes = [dict(r) for r in await cur.fetchall()]
        if not nodes:
            return [], {}
        by_node = await _load_inputs_by_node(db, [r["node_id"] for r in nodes])
    return nodes, by_node


async def query_run_history(store: Any, query: RunHistoryQuery) -> list[dict[str, Any]]:
    """Query completed runs ordered by ``finished_at`` descending (clamped to ``[1, MAX_LIMIT]``)."""
    effective_limit = max(1, min(int(query.limit), MAX_LIMIT))
    since_dt = parse_since_iso(query.since)
    nodes, inputs_by_node = await _load_candidate_rows(store, query)
    if not nodes:
        return []
    param_defs: Mapping[str, Any] | None = None
    if not query.params_full:
        ws_for_spec = query.workspace_abs_path or str(nodes[0]["ws_abs"])
        param_defs = await asyncio.to_thread(_load_tool_param_defs, query.tool, ws_for_spec)
    results: list[dict[str, Any]] = []
    for row in nodes:
        if len(results) >= effective_limit:
            break
        entry = _build_entry(row, inputs_by_node.get(row["node_id"], ()), query, param_defs)
        if not _matches_filters(entry, row["finished_at"], query, since_dt):
            continue
        results.append(entry)
    return results


__all__ = [
    "DEFAULT_LIMIT",
    "MAX_LIMIT",
    "RunHistoryQuery",
    "parse_since_iso",
    "query_run_history",
    "resolve_workspace_root",
]
