"""Lineage lookups and materialization on a caller's locked database handle."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from sqlite3 import Row
from typing import Any

from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.repos._json import dump_json, load_json
from topdown_agent.repos.threads import covering_keys, key_filter, root_join, root_paths
from topdown_agent.runtime import run_table
from topdown_agent.runtime.models import (
    TERMINAL_STATES,
    FrozenNodeError,
    InputSpec,
    InputType,
    NodeFact,
    NodeLineageError,
    NodeStatus,
    _utcnow,
    compute_params_fingerprint,
)

_OPEN_RUN_STATES = tuple(sorted(run_table.ACTIVE_STATES | run_table.RESUMABLE_STATES))


_NODE_COLUMNS = """
    SELECT node_id, root_id, job_group_id, parent_node_id, parent_version,
           parent_node_ids, parent_versions, position_x, position_y, tool, run_id,
           status, submitted_at, started_at, finished_at, params_json, params_fingerprint,
           output_root_id, output_rel, error_code, error_message, cancel_reason, exit_code,
           duration_seconds, warnings_json, metadata_json, log_rel, log_tail,
           frozen_at, agent_note, user_tags, latest_run_id
    FROM nodes
"""


_RECOVERABLE_STATES: tuple[NodeStatus, ...] = tuple(
    status for status in ("PENDING", "RUNNING", "CANCEL_REQUESTED") if status not in TERMINAL_STATES
)


async def thread_of_root(db: ReadConn | WriteTx, root_id: str) -> str:
    """Return the thread ID, raising NodeLineageError for an unknown root."""
    async with db.execute("SELECT thread_id FROM lineage_roots WHERE root_id = ?", (root_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        raise NodeLineageError(f"unknown lineage root: {root_id}")
    return str(row[0])


async def thread_of_node(db: ReadConn | WriteTx, node_id: str) -> str:
    """Return the owning thread ID, raising KeyError for an unknown node."""
    async with db.execute(
        "SELECT l.thread_id FROM nodes n JOIN lineage_roots l ON l.root_id = n.root_id "
        "WHERE n.node_id = ?", (node_id,),
    ) as cur:
        row = await cur.fetchone()
    if row is None:
        raise KeyError(f"unknown node_id: {node_id}")
    return str(row[0])


def abs_or_none(root_abs: str | None, rel: str | None) -> str | None:
    """Rebuild an absolute path when its root and relative path are present."""
    return root_join(root_abs, rel) if root_abs is not None and rel is not None else None


def _row_to_node(
    row: Mapping[str, Any],
    inputs: list[InputSpec],
) -> NodeFact:
    params = load_json(row["params_json"], default={})
    output_files = load_json(row.get("output_files_json"), default=[])
    node = NodeFact(
        node_id=str(row["node_id"]),
        root_id=str(row["root_id"]),
        parent_node_id=row["parent_node_id"],
        job_group_id=row["job_group_id"],
        tool=row["tool"] or None,
        run_id=row["run_id"],
        inputs=inputs,
        params=params,
        status=row["status"],
        submitted_at=row["submitted_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        duration_seconds=row["duration_seconds"],
        output_dir=row["output_dir"],
        output_files=list(output_files),
        log_file=row["log_file"],
        error_code=row["error_code"],
        error_message=row["error_message"],
        cancel_reason=row["cancel_reason"],
        exit_code=row["exit_code"],
        warnings=load_json(row["warnings_json"], default=[]),
        metadata=load_json(row["metadata_json"], default={}),
        log_tail=row["log_tail"],
        frozen_at=row["frozen_at"],
    )
    node.params_fingerprint = row.get("params_fingerprint") or compute_params_fingerprint(params)
    node.agent_note = row.get("agent_note")
    node.user_tags = load_json(row.get("user_tags"), default=[])
    pv = row.get("parent_version")
    node.parent_version = int(pv) if pv is not None else 1
    node.latest_run_id = row.get("latest_run_id")
    # Persisted parent arrays take precedence over NodeFact's derived values.
    raw_ids = row.get("parent_node_ids")
    if raw_ids is not None:
        loaded_ids = load_json(raw_ids, default=[])
        if loaded_ids:
            node.parent_node_ids = list(loaded_ids)
            node.parent_versions = list(
                load_json(row.get("parent_versions"), default=[])
            )
    px = row.get("position_x")
    py = row.get("position_y")
    node.position_x = float(px) if px is not None else None
    node.position_y = float(py) if py is not None else None
    return node


async def _select_nodes_locked(
    db: ReadConn | WriteTx,
    query: str,
    params: Sequence[Any] = (),
) -> list[NodeFact]:
    async with db.execute(query, tuple(params)) as cursor:
        rows = await cursor.fetchall()
    return await _build_nodes_locked(db, rows)


async def get_node(db: ReadConn | WriteTx, node_id: str) -> NodeFact | None:
    """Read a node fact and its file links using the supplied handle."""
    nodes = await _select_nodes_locked(
        db,
        f"{_NODE_COLUMNS} WHERE node_id = ?",
        (node_id,),
    )
    return nodes[0] if nodes else None


async def _build_nodes_locked(
    db: ReadConn | WriteTx,
    rows: Sequence[Mapping[str, Any]],
) -> list[NodeFact]:
    if not rows:
        return []
    node_ids = [str(row["node_id"]) for row in rows]
    inputs_by_node = await _fetch_inputs_by_node_locked(db, node_ids)
    outputs_by_node = await _fetch_outputs_by_node_locked(db, node_ids)
    roots = await root_paths(db, [row["output_root_id"] for row in rows])
    nodes: list[NodeFact] = []
    for row in rows:
        payload = dict(row)
        root_abs = roots.get(payload["output_root_id"]) if payload["output_root_id"] else None
        payload["output_dir"] = abs_or_none(root_abs, payload["output_rel"])
        payload["log_file"] = abs_or_none(root_abs, payload["log_rel"])
        payload["output_files_json"] = dump_json(outputs_by_node.get(str(row["node_id"]), []))
        nodes.append(_row_to_node(payload, inputs_by_node.get(str(row["node_id"]), [])))
    return nodes


async def _fetch_inputs_by_node_locked(
    db: ReadConn | WriteTx,
    node_ids: Sequence[str],
) -> dict[str, list[InputSpec]]:
    if not node_ids:
        return {}
    placeholders = ", ".join("?" for _ in node_ids)
    inputs_by_node: dict[str, list[InputSpec]] = {node_id: [] for node_id in node_ids}
    async with db.execute(
        f"""
        SELECT
            i.node_id, i.ordinal, i.role, i.name, r.abs_path, i.input_rel, i.format,
            i.source_node_id, i.source_output_name, i.is_required, i.staged_as
        FROM node_inputs i JOIN roots r ON r.root_id = i.input_root_id
        WHERE i.node_id IN ({placeholders})
        ORDER BY i.node_id, i.ordinal
        """,
        tuple(node_ids),
    ) as cursor:
        rows = await cursor.fetchall()
    for row in rows:
        inputs_by_node[str(row["node_id"])].append(
            InputSpec(
                path=root_join(row["abs_path"], row["input_rel"]),
                input_type=InputType(row["role"]),
                name=row["name"],
                source_node_id=row["source_node_id"],
                source_output_name=row["source_output_name"],
                format=row["format"],
                is_required=bool(row["is_required"]),
                staged_as=row["staged_as"],
            )
        )
    return inputs_by_node


async def _fetch_outputs_by_node_locked(
    db: ReadConn | WriteTx,
    node_ids: Sequence[str],
) -> dict[str, list[str]]:
    if not node_ids:
        return {}
    placeholders = ", ".join("?" for _ in node_ids)
    outputs_by_node: dict[str, list[str]] = {node_id: [] for node_id in node_ids}
    async with db.execute(
        f"""
        SELECT o.node_id, o.ordinal, r.abs_path, o.output_rel
        FROM node_outputs o JOIN roots r ON r.root_id = o.output_root_id
        WHERE o.node_id IN ({placeholders})
        ORDER BY o.node_id, o.ordinal
        """,
        tuple(node_ids),
    ) as cursor:
        rows = await cursor.fetchall()
    for row in rows:
        outputs_by_node[str(row["node_id"])].append(root_join(row["abs_path"], row["output_rel"]))
    return outputs_by_node


async def tab_of_group(db: ReadConn | WriteTx, job_group_id: str | None) -> str | None:
    """Read the tab attached to a run group, if one has been recorded."""
    if not job_group_id:
        return None
    async with db.execute(
            "SELECT tab_id FROM runs WHERE job_group_id = ? LIMIT 1", (job_group_id,)) as cur:
        row = await cur.fetchone()
    return str(row["tab_id"]) if row and row["tab_id"] else None


async def tab_of_node(db: ReadConn | WriteTx, node_id: str) -> str | None:
    """Return a node's tab, falling back to its run group."""
    async with db.execute(
            "SELECT job_group_id, json_extract(metadata_json, '$.tab_id') AS tab FROM nodes "
            "WHERE node_id = ?", (node_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return None
    return str(row["tab"]) if row["tab"] else await tab_of_group(db, row["job_group_id"])


async def ensure_mutable_node(
    db: ReadConn | WriteTx,
    node_id: str,
) -> None:
    """Reject a missing or frozen node before a caller updates it."""
    async with db.execute(
        "SELECT frozen_at FROM nodes WHERE node_id = ?",
        (node_id,),
    ) as cursor:
        row = await cursor.fetchone()
    if row is None:
        raise KeyError(f"unknown node_id: {node_id}")
    if row["frozen_at"] is not None:
        raise FrozenNodeError(f"node {node_id} is frozen since {row['frozen_at']}")


async def list_children(db: ReadConn, node_id: str) -> list[NodeFact]:
    """List children."""
    return await _select_nodes_locked(db,
        f"""
        {_NODE_COLUMNS}
        WHERE parent_node_id = ?
           OR EXISTS (
               SELECT 1 FROM json_each(COALESCE(nodes.parent_node_ids, '[]'))
               WHERE value = ?
           )
        ORDER BY submitted_at, node_id
        """,
        (node_id, node_id),
    )


async def list_ancestors(db: ReadConn, node_id: str) -> list[NodeFact]:
    """List ancestors."""
    chain: list[NodeFact] = []
    visited: set[str] = {node_id}
    current = await get_node(db, node_id)
    queue: list[str] = list(current.parent_node_ids if current else [])
    while queue:
        parent_id = queue.pop(0)
        if parent_id in visited:
            continue
        visited.add(parent_id)
        parent = await get_node(db, parent_id)
        if parent is None:
            continue
        chain.append(parent)
        queue.extend(parent.parent_node_ids)
    return list(reversed(chain))


async def list_recent_nodes(db: ReadConn) -> list[NodeFact]:
    """The 200 most recently submitted nodes (newest first) — not every node."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} ORDER BY submitted_at DESC LIMIT 200", (),
    )


async def list_thread_unfinished_nodes(db: ReadConn, thread_id: str) -> list[NodeFact]:
    """Every node of ``thread_id`` that is not at rest: pending, running or."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE status IN ('PENDING', 'RUNNING', 'CANCEL_REQUESTED') "
        "AND root_id IN "
        "(SELECT root_id FROM lineage_roots WHERE thread_id = ?) "
        "ORDER BY submitted_at, node_id",
        (thread_id,),
    )


async def list_nodes_by_root(db: ReadConn, root_id: str) -> list[NodeFact]:
    """List nodes by root."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE root_id = ? ORDER BY submitted_at, node_id",
        (root_id,),
    )


async def list_nodes_by_job_group(db: ReadConn, job_group_id: str) -> list[NodeFact]:
    """List nodes by job group."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE job_group_id = ? ORDER BY submitted_at, node_id",
        (job_group_id,),
    )


async def list_active_runs(
    db: ReadConn, thread_id: str, tool: str, params_fingerprint: str | None,
) -> list[NodeFact]:
    """Find pending and running nodes that match the supplied tool and fingerprint."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE tool = ? AND (? IS NULL OR params_fingerprint = ?) "
        "AND status IN ('PENDING', 'RUNNING') AND root_id IN "
        "(SELECT root_id FROM lineage_roots WHERE thread_id = ?) "
        "ORDER BY submitted_at, node_id",
        (tool, params_fingerprint, params_fingerprint, thread_id),
    )


async def list_completed_runs(
    db: ReadConn, thread_id: str, tool: str, params_fingerprint: str | None,
) -> list[NodeFact]:
    """A thread's completed runs of ``tool`` with these parameters (any, when."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE tool = ? AND (? IS NULL OR params_fingerprint = ?) "
        "AND status = 'COMPLETED' AND root_id IN "
        "(SELECT root_id FROM lineage_roots WHERE thread_id = ?) "
        "ORDER BY finished_at DESC, submitted_at DESC, node_id",
        (tool, params_fingerprint, params_fingerprint, thread_id),
    )


async def list_root_generations_by_thread(
    db: ReadConn, thread_id: str,
) -> list[tuple[str, str, int]]:
    """Return [(root_id, input path, tree_generation)] for a thread."""
    cursor = await db.execute(
        "SELECT l.root_id, r.abs_path, l.input_rel, l.tree_generation AS gen "
        "FROM lineage_roots l JOIN roots r ON r.root_id = l.input_root_id WHERE l.thread_id = ?",
        (thread_id,),
    )
    rows = await cursor.fetchall()
    return [(row["root_id"], root_join(row["abs_path"], row["input_rel"]), row["gen"])
            for row in rows]


async def count_nodes_by_thread(db: ReadConn, thread_id: str) -> int:
    """Return the total node count across all lineage roots of a thread."""
    cursor = await db.execute(
        "SELECT COUNT(*) AS cnt FROM nodes "
        "WHERE root_id IN (SELECT root_id FROM lineage_roots WHERE thread_id = ?)",
        (thread_id,),
    )
    row = await cursor.fetchone()
    return int(row["cnt"]) if row else 0


async def get_root_input_path(db: ReadConn, root_id: str) -> str | None:
    """Get the input path of the lineage root ``root_id``."""
    cursor = await db.execute(
        "SELECT r.abs_path, l.input_rel FROM lineage_roots l "
        "JOIN roots r ON r.root_id = l.input_root_id WHERE l.root_id = ?",
        (root_id,),
    )
    row = await cursor.fetchone()
    return root_join(row["abs_path"], row["input_rel"]) if row else None


async def list_non_terminal_nodes(db: ReadConn) -> list[NodeFact]:
    """List non terminal nodes."""
    placeholders = ", ".join("?" for _ in _RECOVERABLE_STATES)
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE status IN ({placeholders}) ORDER BY submitted_at, node_id",
        _RECOVERABLE_STATES,
    )


async def list_nodes_by_ids(db: ReadConn, node_ids: list[str]) -> list[NodeFact]:
    """List nodes by ids."""
    placeholders = ", ".join("?" for _ in node_ids)
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE node_id IN ({placeholders}) ORDER BY submitted_at, node_id",
        node_ids,
    )


async def list_toolpack_review_nodes(
    db: ReadConn, job_group_id: str, names: tuple[str, ...], count: int,
) -> list[NodeFact]:
    """The bounded workflow-node view used for completion-review evidence."""
    placeholders = ", ".join("?" for _ in names)
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE job_group_id = ? AND tool IN ({placeholders}) "
        "ORDER BY submitted_at, node_id LIMIT ?",
        (job_group_id, *names, count),
    )


async def get_dataset_node_by_path(
    db: ReadConn, file_path: str, thread_id: str | None, kind: str | None, reals: Mapping[str, str],
) -> list[NodeFact]:
    """Return the DATASET node for *file_path* scoped to *thread_id*."""
    kind_filter = ""
    kind_params: list[str] = []
    if kind is not None:
        kind_filter = " AND json_extract(metadata_json, '$.dataset_kind') = ?"
        kind_params = [kind]
    where, key_params = key_filter("input_root_id", "input_rel",
                                   await covering_keys(db, file_path, reals))
    nodes = await _select_nodes_locked(
        db,
        f"""
        {_NODE_COLUMNS}
        WHERE status = 'DATASET'
          AND root_id IN (
              SELECT root_id FROM lineage_roots WHERE thread_id = ? AND {where}
          )
          {kind_filter}
        LIMIT 1
        """,
        [thread_id, *key_params, *kind_params],
    )
    return nodes


async def get_node_by_output_dir(db: ReadConn, output_dir: str, reals: Mapping[str, str]) -> list[NodeFact]:
    """Get node by output dir."""
    where, params = key_filter("output_root_id", "output_rel", await covering_keys(db, output_dir, reals))
    nodes = await _select_nodes_locked(db, f"{_NODE_COLUMNS} WHERE {where} LIMIT 1", params)
    return nodes


async def get_root_by_input_path(db: ReadConn, input_path: str, reals: Mapping[str, str]) -> str | None:
    """Get root by input path."""
    where, params = key_filter("input_root_id", "input_rel", await covering_keys(db, input_path, reals))
    async with db.execute(f"SELECT root_id FROM lineage_roots WHERE {where} LIMIT 1", params) as cursor:
        row = await cursor.fetchone()
    return None if row is None else str(row["root_id"])


async def get_root_thread_row(db: ReadConn, root_id: str) -> Row | None:
    """The conversation a lineage root belongs to (None: unattributed or unknown)."""
    async with db.execute(
        "SELECT thread_id FROM lineage_roots WHERE root_id = ?", (root_id,),
    ) as cursor:
        row = await cursor.fetchone()
    return row


async def get_node_identity_row(db: ReadConn, node_id: str) -> Row | None:
    """A node's step identity; None for a node that has none (unknown)."""
    async with db.execute(
        "SELECT identity FROM nodes WHERE node_id = ?", (node_id,)
    ) as cur:
        row = await cur.fetchone()
    return row


async def thread_job_activity_rows(db: ReadConn) -> Iterable[Row]:
    """Every thread's tool runs in one query, for the sidebar's activity."""
    # SQLite takes the bare status from the row holding the single max().
    async with db.execute(
        "SELECT r.thread_id, "
        "SUM(CASE WHEN n.status IN ('PENDING', 'RUNNING', 'CANCEL_REQUESTED') "
        "THEN 1 ELSE 0 END), MAX(n.finished_at), n.status "
        "FROM nodes n JOIN lineage_roots r ON n.root_id = r.root_id "
        "WHERE n.tool IS NOT NULL AND r.thread_id IS NOT NULL "
        "GROUP BY r.thread_id",
    ) as cursor:
        rows = await cursor.fetchall()
    return rows


async def thread_has_active_jobs(db: ReadConn, thread_id: str, *, unresolved: bool) -> bool:
    """Whether any tool run of ``thread_id`` is still pending or running. ``unresolved``."""
    async with db.execute(
        "SELECT 1 FROM nodes WHERE tool IS NOT NULL "
        "AND status IN ('PENDING', 'RUNNING', 'CANCEL_REQUESTED') AND root_id IN "
        "(SELECT root_id FROM lineage_roots WHERE thread_id = ?) "
        "UNION ALL SELECT 1 FROM runs WHERE ? AND thread_id = ? AND state IN ("
        + ", ".join("?" * len(_OPEN_RUN_STATES)) + ") LIMIT 1",
        (thread_id, int(unresolved), thread_id, *_OPEN_RUN_STATES),
    ) as cursor:
        return await cursor.fetchone() is not None


async def list_latest_nodes_by_tab(db: ReadConn, *, thread_id: str, tab_id: str, panel: str) -> list[NodeFact]:
    """Return the newest execution node for each canvas workflow step."""
    return await _select_nodes_locked(db,
        f"""
        {_NODE_COLUMNS}
        WHERE node_id IN (
            SELECT node_id
            FROM (
                SELECT
                    n.node_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY json_extract(
                            n.metadata_json, '$.workflow_step_id'
                        )
                        ORDER BY n.submitted_at DESC, n.node_id DESC
                    ) AS row_number
                FROM nodes n
                JOIN lineage_roots r ON r.root_id = n.root_id
                WHERE r.thread_id = ?
                  AND json_extract(
                      n.metadata_json, '$.workflow_step_id'
                  ) IS NOT NULL
                  AND (
                      json_extract(n.metadata_json, '$.tab_id') = ?
                      OR n.job_group_id IN (
                          SELECT job_group_id
                          FROM runs
                          WHERE thread_id = ?
                            AND tab_id = ?
                            AND panel = ?
                      )
                  )
            ) ranked
            WHERE row_number = 1
        )
        ORDER BY submitted_at, node_id
        """,
        (thread_id, tab_id, thread_id, tab_id, panel),
    )


def tab_step_filter(thread_id: str, tab_id: str, panel: str, step_id: str, shards: bool) -> tuple[str, list]:
    """Build a bound filter for a tab step and, optionally, its shard keys."""
    key = "json_extract(n.metadata_json, '$.workflow_step_id')"
    match = f"{key} = ?"
    params = [thread_id, step_id]
    if shards:
        escaped = step_id.replace("!", "!!").replace("%", "!%").replace("_", "!_").replace("[", "![")
        match = f"({match} OR ({key} LIKE ? ESCAPE '!' AND substr({key}, 1, ?) = ?))"
        params.extend([escaped + "[%]", len(step_id) + 1, step_id + "["])
    where = f"""WHERE node_id IN (
        SELECT n.node_id FROM nodes n
        JOIN lineage_roots r ON r.root_id = n.root_id
        WHERE r.thread_id = ? AND {match}
        AND (json_extract(n.metadata_json, '$.tab_id') = ?
             OR n.job_group_id IN (
                 SELECT job_group_id FROM runs
                 WHERE thread_id = ? AND tab_id = ? AND panel = ?)))"""
    params.extend([tab_id, thread_id, tab_id, panel])
    return where, params


async def _page_boundary(db: ReadConn, cursor: str | None) -> tuple[int, list[str] | None]:
    boundary = None
    if cursor is not None:
        try:
            payload = json.loads(cursor)
            if (not isinstance(payload, list) or len(payload) != 5
                    or type(payload[0]) is not int or not 0 <= payload[0] <= 2**63 - 1
                    or not all(isinstance(v, str) for v in payload[1:])):
                raise ValueError("invalid cursor")
            snapshot, *boundary = payload
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid history cursor") from exc
    else:
        async with db.execute("SELECT coalesce(max(rowid), 0) FROM nodes") as cur:
            snapshot = (await cur.fetchone())[0]
    return snapshot, boundary


async def list_nodes_by_tab_step(
    db: ReadConn, query_filter: tuple[str, list], shards: bool, limit: int, offset: int, cursor: str | None,
) -> list[NodeFact] | tuple[list[NodeFact], int, str | None]:
    """Return exact-step history or page the matching shard histories against a row snapshot."""
    where, params = query_filter
    if not shards:
        return await _select_nodes_locked(db,
            f"{_NODE_COLUMNS} {where} ORDER BY submitted_at DESC, node_id DESC", params)
    # Fix membership and shard rank throughout the traversal.
    snapshot, boundary = await _page_boundary(db, cursor)
    cte = f"""WITH ranked AS (
        SELECT nodes.*,
            first_value(submitted_at) OVER per_key AS key_time,
            first_value(node_id) OVER per_key AS key_node
        FROM nodes {where} AND rowid <= ?
        WINDOW per_key AS (PARTITION BY json_extract(metadata_json, '$.workflow_step_id')
                           ORDER BY submitted_at DESC, node_id DESC)
    ) """
    page_params = [*params, snapshot]
    async with db.execute(cte + "SELECT count(*) FROM ranked", page_params) as cur:
        total = (await cur.fetchone())[0]
    # SQLite cannot bind offsets outside the signed 64-bit range.
    if cursor is None and offset > 2**63 - 1:
        return [], total, None
    seek = ""
    if boundary is not None:
        stamp, key_time, key_node, node_id = boundary
        seek = """WHERE submitted_at < ? OR (submitted_at = ? AND (
            (key_time, key_node) > (?, ?) OR
            ((key_time, key_node) = (?, ?) AND node_id < ?)))"""
        page_params.extend([stamp, stamp, key_time, key_node, key_time, key_node, node_id])
    query = cte + f"""SELECT * FROM ranked {seek}
        ORDER BY submitted_at DESC, key_time ASC, key_node ASC, node_id DESC
        LIMIT ? OFFSET ?"""
    page_params.extend([limit + 1, 0 if cursor is not None else offset])
    async with db.execute(query, page_params) as cur:
        rows = await cur.fetchall()
    more = len(rows) > limit
    rows = rows[:limit]
    next_cursor = None
    if more:
        last = rows[-1]
        next_cursor = json.dumps([snapshot, last['submitted_at'], last['key_time'],
                                  last['key_node'], last['node_id']], separators=(',', ':'))
    return await _build_nodes_locked(db, rows), total, next_cursor


async def list_roots_by_thread(
    db: ReadConn, thread_id: str, panel: str | None = None
) -> list[tuple[str, str]]:
    """Return all (root_id, input path) pairs for a thread, optionally filtered by panel."""
    if panel in ("top-down", "bottom-up"):
        membership = "NOT IN" if panel == "top-down" else "IN"
        bu_tools = (
            "philosopher-database", "msfragger-closed", "msbooster", "percolator",
            "percolator-to-pepxml", "peptideprophet", "iprophet", "proteinprophet",
            "ptmprophet", "ptmshepherd", "crystalc", "opair", "ionquant",
            "tmtintegrator", "diann", "diaumpire", "diatracer", "easypqp",
            "maxquant",
            "philosopher-report"
        )
        placeholders = ",".join("?" for _ in bu_tools)
        query = f"""
            SELECT DISTINCT r.root_id, x.abs_path, r.input_rel
            FROM lineage_roots r JOIN roots x ON x.root_id = r.input_root_id
            WHERE r.thread_id = ?
              AND r.root_id {membership} (
                  SELECT DISTINCT n.root_id
                  FROM nodes n
                  JOIN runs d ON n.job_group_id = d.job_group_id
                  WHERE d.thread_id = ? AND d.panel = 'bottom-up'

                  UNION

                  SELECT DISTINCT n.root_id
                  FROM nodes n
                  WHERE n.tool IN ({placeholders})
              )
        """
        params = (thread_id, thread_id, *bu_tools)
    else:
        query = ("SELECT r.root_id, x.abs_path, r.input_rel FROM lineage_roots r "
                 "JOIN roots x ON x.root_id = r.input_root_id WHERE r.thread_id = ?")
        params = (thread_id,)

    cursor = await db.execute(query, params)
    rows = await cursor.fetchall()
    return [(row["root_id"], root_join(row["abs_path"], row["input_rel"])) for row in rows]


def _detect_dataset_bundle(
    primary_path: str,
) -> tuple[str, list[str]] | None:
    """Recognize a dataset bundle from an msalign/feature or PBF/MS1FT pair."""
    p = Path(primary_path)
    lower = p.name.lower()
    if lower.endswith("_ms2.msalign"):
        feature = p.with_name(p.name[: -len(".msalign")] + ".feature")
        if feature.exists():
            return ("deconv_result", [str(feature)])
    elif lower.endswith(".pbf"):
        ms1ft = p.with_suffix(".ms1ft")
        if ms1ft.exists():
            return ("promex_result", [str(ms1ft)])
    return None


def dataset_details(
    file_path: str, kind: str | None, extra_paths: list[str] | None,
) -> tuple[str, str | None, list[str] | None]:
    """Determine the dataset kind, producing tool and any companion input files."""
    from topdown_agent.runtime.models import (
        DATASET_KIND_SPEC,
        infer_dataset_kind_from_path,
    )

    effective_kind = kind or infer_dataset_kind_from_path(file_path)
    # A caller that supplies a kind or explicit companion files has already chosen the bundle.
    if extra_paths is None and kind is None:
        detected = _detect_dataset_bundle(file_path)
        if detected is not None:
            effective_kind, extra_paths = detected
    spec = DATASET_KIND_SPEC.get(effective_kind)
    producing_tool = spec.producing_tool if spec else None

    return effective_kind, producing_tool, extra_paths


def build_dataset_node(
    node_id: str, file_path: str, effective_kind: str, producing_tool: str | None, extra_paths: list[str] | None,
) -> NodeFact:
    """Construct a frozen dataset fact once its lineage root has been registered."""
    now = _utcnow()
    output_files = [file_path] + list(extra_paths or [])
    metadata: dict[str, Any] = {
        "dataset_kind": effective_kind,
        "producing_tool": producing_tool,
    }
    return NodeFact(
        node_id=node_id,
        root_id=node_id,
        parent_node_id=None,
        job_group_id=None,
        tool=None,
        inputs=[],
        params={},
        status="DATASET",
        submitted_at=now,
        started_at=now,
        finished_at=now,
        output_dir=None,
        output_files=output_files,
        metadata=metadata,
        frozen_at=now,
    )


async def _same_tab_alias_ids(db: WriteTx, node_id: str) -> list[str]:
    # A reused result stays in other tabs, or if either tab is unknown.
    cursor = await db.execute(
        "SELECT node_id, job_group_id, json_extract(metadata_json, '$.tab_id') AS tab "
        "FROM nodes WHERE json_extract(metadata_json, '$.reused_from') = ?", (node_id,))
    aliases = await cursor.fetchall()
    if not aliases:
        return []
    here = await tab_of_node(db, node_id)
    children = []
    for r in aliases:
        there = r["tab"] or await tab_of_group(db, r["job_group_id"])
        if here and there and here == there:
            children.append(str(r["node_id"]))
    return children


async def descendant_order(db: WriteTx, node_id: str) -> list[str]:
    """Collect descendants and same-tab aliases breadth first for cascade deletion."""
    order: list[str] = []
    frontier: list[str] = [node_id]
    while frontier:
        current = frontier.pop(0)
        order.append(current)
        cursor = await db.execute(
            """
            SELECT node_id FROM nodes
            WHERE parent_node_id = ?
               OR EXISTS (
                   SELECT 1 FROM json_each(COALESCE(nodes.parent_node_ids, '[]'))
                   WHERE value = ?
               )
            """,
            (current, current),
        )
        children = [str(r["node_id"]) for r in await cursor.fetchall()]
        children.extend(await _same_tab_alias_ids(db, current))
        frontier.extend(children)

    return order


async def list_thread_nodes_of(db: ReadConn, node_id: str) -> list[NodeFact]:
    """List all nodes in the same thread as the given node, if it exists."""
    return await _select_nodes_locked(db,
        f"{_NODE_COLUMNS} WHERE root_id IN (SELECT root_id FROM lineage_roots WHERE thread_id = "
        "(SELECT l.thread_id FROM lineage_roots l JOIN nodes n ON n.root_id = l.root_id "
        "WHERE n.node_id = ?)) ORDER BY submitted_at, node_id",
        (node_id,),
    )
