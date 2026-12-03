"""Writes of lineage roots, nodes, and their input and output links."""
from __future__ import annotations

import os
import posixpath
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from topdown_agent.db.connection import WriteTx
from topdown_agent.repos import lineage_queries
from topdown_agent.repos._json import dump_json, load_json
from topdown_agent.repos.threads import locate, realpaths, rel_under, root_paths
from topdown_agent.runtime.models import (
    TERMINAL_STATES,
    FrozenNodeError,
    InputSpec,
    NodeFact,
    NodeLineageError,
    NodeRun,
    NodeStatus,
    _utcnow,
    compute_params_fingerprint,
)
from topdown_agent.service import ToolResult

# These marks describe products replaced by a successful run.
_INTEGRITY_CODES = frozenset({"INPUT_MODIFIED", "INPUT_UNCONFIRMED"})


async def _rel_in_root(db: WriteTx, root_id: str, path: str, reals: Mapping[str, str]) -> str:
    """``path`` relative to the root ``root_id`` (as given, else after realpath: ``reals``)."""
    root_abs = (await root_paths(db, [root_id]))[root_id]
    rel = rel_under(root_abs, os.path.normpath(path))
    if rel is None and os.path.normpath(path) in reals:
        rel = rel_under(root_abs, reals[os.path.normpath(path)])
    if rel is None:
        raise ValueError(f"{path} is not under the output root {root_abs}")
    return rel


async def output_location(
    db: WriteTx, thread_id: str, output_dir: str | None, log_file: str | None,
    reals: Mapping[str, str],
) -> tuple[str | None, str | None, str | None]:
    """``(output_root_id, output_rel, log_rel)``: the log is stored relative to the output root."""
    if output_dir:
        root_id, rel = await locate(db, thread_id, output_dir, reals)
        return root_id, rel, (await _rel_in_root(db, root_id, log_file, reals)) if log_file else None
    if log_file:
        root_id, rel = await locate(db, thread_id, log_file, reals)
        return root_id, posixpath.dirname(rel), rel
    return None, None, None


async def set_node_queued(db: WriteTx, node_id: str, queued: bool) -> None:
    """Set or clear ``metadata.queued`` (a PENDING step waiting for room on the host)."""
    async with db.execute(
        "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return
    meta = load_json(row["metadata_json"], {}) or {}
    if queued:
        meta["queued"] = True
    else:
        meta.pop("queued", None)
    await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                     (dump_json(meta), node_id))


def _merge_stale_reasons(meta: dict, additions: list[dict[str, Any]]) -> list[dict]:
    have = meta.get("stale_reasons")
    have = [r for r in have if isinstance(r, dict)] if isinstance(have, list) else []
    seen = {(r.get("code"), r.get("run_id")) for r in have}
    for r in additions:
        if (r.get("code"), r.get("run_id")) not in seen:
            have.append(r)
            seen.add((r.get("code"), r.get("run_id")))
    return have


async def mark_integrity(db: WriteTx, invalidated: dict[str, dict[str, Any]],
                         stale: dict[str, list[dict[str, Any]]]) -> None:
    """Record rewritten products and merge stale reasons by code and run."""
    for node_id in dict.fromkeys([*invalidated, *stale]):
        async with db.execute(
                "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,)) as cur:
            row = await cur.fetchone()
        if row is None:
            continue
        meta = load_json(row["metadata_json"], {}) or {}
        if node_id in invalidated:
            meta["invalidated"] = invalidated[node_id]
        if stale.get(node_id):
            meta["stale_reasons"] = _merge_stale_reasons(meta, stale[node_id])
        await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                         (dump_json(meta), node_id))


async def clear_integrity_marks(db: WriteTx, node_id: str, codes: frozenset[str]) -> None:
    """Drop the integrity reasons ``codes`` from a node's stale_reasons (its products were verified)."""
    async with db.execute(
            "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,)) as cur:
        row = await cur.fetchone()
    if row is None:
        return
    meta = load_json(row["metadata_json"], {}) or {}
    have = meta.get("stale_reasons")
    if not isinstance(have, list):
        return
    kept = [r for r in have if not (isinstance(r, dict) and r.get("code") in codes)]
    if kept == have:
        return
    if kept:
        meta["stale_reasons"] = kept
    else:
        del meta["stale_reasons"]
    await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                     (dump_json(meta), node_id))


async def set_reuse_drift_marks(db: WriteTx, marks: dict[str, list[dict] | None]) -> None:
    """Store or clear the drift reasons from the latest reuse of each node."""
    for node_id, reasons in marks.items():
        async with db.execute(
            "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,)) as cur:
            row = await cur.fetchone()
        if row is None:
            continue
        meta = load_json(row["metadata_json"], {}) or {}
        # P5-S2: the input-integrity reasons are not drift: replacing or clearing
        # the drift reasons leaves them (only a new completion clears them).
        have = meta.get("stale_reasons")
        kept = [r for r in have if isinstance(r, dict) and r.get("code") in _INTEGRITY_CODES] \
            if isinstance(have, list) else []
        reasons = list(reasons or []) + [r for r in kept if r not in (reasons or [])]
        if reasons:
            meta["stale_reasons"] = reasons
        elif "stale_reasons" in meta:
            del meta["stale_reasons"]
        else:
            continue
        await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                         (dump_json(meta), node_id))


async def update_node_cancel_requested(
    db: WriteTx,
    node_id: str,
    cancel_reason: str | None,
) -> None:
    """Update node cancel requested."""
    await lineage_queries.ensure_mutable_node(db, node_id)
    await db.execute(
        """
        UPDATE nodes
        SET status = ?, cancel_reason = ?
        WHERE node_id = ?
        """,
        ("CANCEL_REQUESTED", cancel_reason, node_id),
    )
    await bump_tree_generation_for_node(db, node_id)


async def update_agent_note(db: WriteTx, node_id: str, note: str) -> bool:
    """Update agent_note on a node. Works on frozen nodes too."""
    cursor = await db.execute(
        "UPDATE nodes SET agent_note = ? WHERE node_id = ?",
        (note, node_id),
    )
    if cursor.rowcount > 0:
        await bump_tree_generation_for_node(db, node_id)
    return cursor.rowcount > 0


async def update_user_tags(db: WriteTx, node_id: str, tags: list[str]) -> bool:
    """Update user_tags on a node. Works on frozen nodes too."""
    cursor = await db.execute(
        "UPDATE nodes SET user_tags = ? WHERE node_id = ?",
        (dump_json(tags), node_id),
    )
    return cursor.rowcount > 0


async def merge_node_metadata(db: WriteTx, updates: dict[str, dict]) -> None:
    """Merge keys into the metadata of nodes (``{node_id: {key: value}}``); nothing else of a."""
    for node_id, extra in updates.items():
        async with db.execute(
            "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,)) as cur:
            row = await cur.fetchone()
        if row is None:
            continue
        meta = load_json(row["metadata_json"], {}) or {}
        meta.update(extra)
        await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                         (dump_json(meta), node_id))


async def force_node_status(
    db: WriteTx,
    node_id: str,
    status: NodeStatus,
    run_id: str | None = None,
) -> None:
    """Override status regardless of frozen_at. Used by rerun + draft submit."""
    cursor = await db.execute(
        "SELECT node_id FROM nodes WHERE node_id = ?",
        (node_id,),
    )
    if await cursor.fetchone() is None:
        raise KeyError(f"unknown node_id: {node_id}")
    await db.execute(
        """
        UPDATE nodes
        SET status = ?,
            run_id = ?,
            started_at = NULL,
            finished_at = NULL,
            duration_seconds = NULL,
            error_code = NULL,
            error_message = NULL,
            cancel_reason = NULL,
            exit_code = NULL,
            log_tail = NULL,
            frozen_at = NULL
        WHERE node_id = ?
        """,
        (status, run_id, node_id),
    )
    await bump_tree_generation_for_node(db, node_id)


async def update_node_position(
    db: WriteTx, node_id: str, x: float | None, y: float | None,
) -> None:
    """Store the node's canvas coordinates."""
    cursor = await db.execute(
        "SELECT node_id FROM nodes WHERE node_id = ?",
        (node_id,),
    )
    if (await cursor.fetchone()) is None:
        raise KeyError(f"unknown node_id: {node_id}")
    await db.execute(
        "UPDATE nodes SET position_x = ?, position_y = ? WHERE node_id = ?",
        (x, y, node_id),
    )


async def ensure_lineage_root(
    db: WriteTx, root_id: str, root_input_path: str, thread_id: str | None, reals: Mapping[str, str],
) -> None:
    """Create the lineage root ``root_id`` of ``thread_id`` for the input at ``root_input_path``."""
    input_root, input_rel = await locate(db, thread_id, root_input_path, reals)
    await db.execute(
        "INSERT INTO lineage_roots (root_id, thread_id, input_root_id, input_rel, created_at) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT (root_id) DO NOTHING",
        (root_id, thread_id, input_root, input_rel, _utcnow()),
    )


async def update_node_running(
    db: WriteTx, node_id: str, run_id: str, started_at: str | None, log_file: str | None,
    reals: Mapping[str, str],
) -> None:
    """Update node running."""
    await lineage_queries.ensure_mutable_node(db, node_id)
    effective_started = started_at or _utcnow()
    # Set log_file optimistically when caller knows it (the
    # runner writes to a predictable <output_dir>/<tool>_stdout.log
    # path). This lets the Inspector's Logs tab start tailing
    # before the tool finishes; finalize_node overwrites with
    # the authoritative value anyway.
    if log_file is not None:
        out_root, out_rel, log_rel = await _log_location_locked(db, node_id, log_file, reals)
        await db.execute(
            """
            UPDATE nodes
            SET run_id = ?, status = ?, started_at = COALESCE(started_at, ?),
                output_root_id = ?, output_rel = ?, log_rel = ?
            WHERE node_id = ?
            """,
            (run_id, "RUNNING", effective_started, out_root, out_rel, log_rel, node_id),
        )
    elif started_at is None:
        await db.execute(
            """
            UPDATE nodes
            SET run_id = ?, status = ?, started_at = COALESCE(started_at, ?)
            WHERE node_id = ?
            """,
            (run_id, "RUNNING", effective_started, node_id),
        )
    else:
        await db.execute(
            """
            UPDATE nodes
            SET run_id = ?, status = ?, started_at = ?
            WHERE node_id = ?
            """,
            (run_id, "RUNNING", started_at, node_id),
        )
    await bump_tree_generation_for_node(db, node_id)


async def update_node_parents(
    db: WriteTx, node_id: str, parent_node_ids: list[str], parent_versions: list[int], ids_json: str, vers_json: str,
) -> None:
    """Rewrite a node's parent list."""
    cursor = await db.execute(
        "SELECT node_id FROM nodes WHERE node_id = ?",
        (node_id,),
    )
    if (await cursor.fetchone()) is None:
        raise KeyError(f"unknown node_id: {node_id}")
    await db.execute(
        "UPDATE nodes SET parent_node_ids = ?, parent_versions = ?,"
        " parent_node_id = ?, parent_version = ?"
        " WHERE node_id = ?",
        (
            ids_json,
            vers_json,
            parent_node_ids[0],
            parent_versions[0],
            node_id,
        ),
    )


async def update_draft_params(db: WriteTx, node_id: str, params_json: str, fingerprint: str) -> None:
    """Rewrite params for a DRAFT (or FAILED) node."""
    cursor = await db.execute(
        "SELECT status FROM nodes WHERE node_id = ?",
        (node_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        raise KeyError(f"unknown node_id: {node_id}")
    status = row["status"]
    if status not in ("DRAFT", "FAILED"):
        raise NodeLineageError(
            f"params editable only in DRAFT/FAILED, got: {status}"
        )
    await db.execute(
        """
        UPDATE nodes
        SET params_json = ?, params_fingerprint = ?
        WHERE node_id = ?
        """,
        (params_json, fingerprint, node_id),
    )
    await bump_tree_generation_for_node(db, node_id)


async def update_node_params(db: WriteTx, node_id: str, params_json: str, fingerprint: str) -> None:
    """Unconditionally rewrite params (used by rerun with new params)."""
    cursor = await db.execute(
        "SELECT node_id FROM nodes WHERE node_id = ?",
        (node_id,),
    )
    if await cursor.fetchone() is None:
        raise KeyError(f"unknown node_id: {node_id}")
    await db.execute(
        """
        UPDATE nodes
        SET params_json = ?, params_fingerprint = ?
        WHERE node_id = ?
        """,
        (params_json, fingerprint, node_id),
    )
    await bump_tree_generation_for_node(db, node_id)


async def _bump_tree_generation_locked(db: WriteTx, root_id: str) -> None:
    """Increment tree_generation for a lineage root (call inside transaction)."""
    await db.execute(
        "UPDATE lineage_roots SET tree_generation = COALESCE(tree_generation, 0) + 1 WHERE root_id = ?",
        (root_id,),
    )


async def bump_tree_generation_for_node(db: WriteTx, node_id: str) -> None:
    """Bump tree_generation for the root that owns *node_id*."""
    await db.execute(
        "UPDATE lineage_roots SET tree_generation = COALESCE(tree_generation, 0) + 1 "
        "WHERE root_id = (SELECT root_id FROM nodes WHERE node_id = ?)",
        (node_id,),
    )


async def _insert_inputs_locked(
    db: WriteTx,
    thread_id: str,
    node_id: str,
    inputs: Sequence[InputSpec],
    reals: Mapping[str, str],
) -> None:
    rows = []
    for ordinal, input_spec in enumerate(inputs):
        input_root, input_rel = await locate(db, thread_id, input_spec.path, reals)
        rows.append((
            node_id,
            ordinal,
            input_spec.input_type.value,
            input_spec.name,
            input_root,
            input_rel,
            input_spec.format,
            input_spec.source_node_id,
            input_spec.source_output_name,
            1 if input_spec.is_required else 0,
            input_spec.staged_as,
        ))
    await db.executemany(
        """
        INSERT INTO node_inputs (
            node_id, ordinal, role, name, input_root_id, input_rel, format,
            source_node_id, source_output_name, is_required, staged_as
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


async def _insert_outputs_locked(
    db: WriteTx, thread_id: str, node_id: str, files: Sequence[str],
    reals: Mapping[str, str],
) -> None:
    rows = []
    for ordinal, path in enumerate(files):
        root_id, rel = await locate(db, thread_id, path, reals)
        rows.append((node_id, ordinal, root_id, rel))
    await db.executemany(
        "INSERT INTO node_outputs (node_id, ordinal, output_root_id, output_rel, is_partial) "
        "VALUES (?, ?, ?, ?, 0)",
        rows,
    )


async def _log_location_locked(
    db: WriteTx, node_id: str, log_file: str, reals: Mapping[str, str],
) -> tuple[str | None, str | None, str | None]:
    """``(output_root_id, output_rel, log_rel)`` after recording ``log_file`` on a node."""
    async with db.execute(
        "SELECT output_root_id, output_rel FROM nodes WHERE node_id = ?", (node_id,),
    ) as cur:
        row = await cur.fetchone()
    if row is not None and row["output_root_id"] is not None:
        return row["output_root_id"], row["output_rel"], await _rel_in_root(
            db, row["output_root_id"], log_file, reals)
    return await output_location(db, await lineage_queries.thread_of_node(db, node_id), None, log_file, reals)


@dataclass(frozen=True)
class NodeInsert:
    """Encoded node columns and paths prepared before acquiring the write lock."""

    params_json: str
    warnings_json: str
    identity: Any
    metadata_json: str
    params_fingerprint: str
    reals: Mapping[str, str]


async def prepare_node_insert(node: NodeFact) -> NodeInsert:
    """Prepare the node's persisted payload and resolve paths before locking."""
    params_json = dump_json(node.params)
    warnings_json = dump_json(node.warnings)
    # The step identity (P2-M2) rides in on metadata["identity"] and is
    # kept in its own column, written with the node: a node another run
    # can already see always has it.
    identity = (node.metadata or {}).get("identity")
    metadata_json = dump_json(
        {k: v for k, v in node.metadata.items() if k != "identity"}
        if identity is not None else node.metadata)
    params_fingerprint = node.params_fingerprint or compute_params_fingerprint(node.params)
    reals = await realpaths([node.output_dir, node.log_file, *node.output_files,
                             *(i.path for i in node.inputs)])

    return NodeInsert(params_json, warnings_json, identity, metadata_json, params_fingerprint, reals)


_INSERT_NODE_SQL = """
INSERT INTO nodes (
    node_id,
    root_id,
    job_group_id,
    parent_node_id,
    parent_version,
    parent_node_ids,
    parent_versions,
    position_x,
    position_y,
    tool,
    run_id,
    status,
    submitted_at,
    started_at,
    finished_at,
    params_json,
    params_fingerprint,
    output_root_id,
    output_rel,
    error_code,
    error_message,
    cancel_reason,
    exit_code,
    duration_seconds,
    warnings_json,
    metadata_json,
    log_rel,
    log_tail,
    frozen_at,
    agent_note,
    user_tags,
    latest_run_id
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


async def insert_node(db: WriteTx, node: NodeFact, prepared: NodeInsert) -> None:
    """Write a node, its file links, and the root generation in the same transaction."""
    reals = prepared.reals
    thread_id = await lineage_queries.thread_of_root(db, node.root_id)
    out_root, out_rel, log_rel = await output_location(
        db, thread_id, node.output_dir, node.log_file, reals)
    await db.execute(
        _INSERT_NODE_SQL,
        (
            node.node_id,
            node.root_id,
            node.job_group_id,
            node.parent_node_id,
            node.parent_version,
            dump_json(node.parent_node_ids),
            dump_json(node.parent_versions),
            node.position_x,
            node.position_y,
            node.tool,
            node.run_id,
            node.status,
            node.submitted_at,
            node.started_at,
            node.finished_at,
            prepared.params_json,
            prepared.params_fingerprint,
            out_root,
            out_rel,
            node.error_code,
            node.error_message,
            node.cancel_reason,
            node.exit_code,
            node.duration_seconds,
            prepared.warnings_json,
            prepared.metadata_json,
            log_rel,
            node.log_tail,
            node.frozen_at,
            node.agent_note,
            dump_json(node.user_tags),
            node.latest_run_id,
        ),
    )
    if prepared.identity:
        await db.execute("UPDATE nodes SET identity = ? WHERE node_id = ?",
                         (dump_json(prepared.identity), node.node_id))
    await _insert_inputs_locked(db, thread_id, node.node_id, node.inputs, reals)
    # DATASET nodes declare their output files upfront (the
    # user-supplied file IS the output). For tool nodes,
    # output_files is populated later via finalize_node; here
    # it's usually empty and this loop is a no-op.
    await _insert_outputs_locked(db, thread_id, node.node_id, node.output_files, reals)
    await _bump_tree_generation_locked(db, node.root_id)


_RESULT_STATUS_TO_NODE_STATUS: dict[str, NodeStatus] = {
    "completed": "COMPLETED",
    "failed": "FAILED",
    "cancelled": "CANCELLED",
}


def _map_result_status(status: str) -> NodeStatus:
    terminal_status = _RESULT_STATUS_TO_NODE_STATUS.get(status)
    if terminal_status is None or terminal_status not in TERMINAL_STATES:
        raise ValueError(f"unsupported tool result status: {status}")
    return terminal_status


@dataclass(frozen=True)
class NodeFinalization:
    """Tool result and the values prepared before acquiring the write lock."""

    result: ToolResult
    terminal_status: NodeStatus
    frozen_at: str
    warnings_json: str
    reals: Mapping[str, str]


async def prepare_finalization(result: ToolResult) -> NodeFinalization:
    """Check the result status and prepare its timestamps and paths before locking."""
    terminal_status = _map_result_status(result.status)
    frozen_at = _utcnow()
    warnings_json = dump_json(list(result.warnings))
    reals = await realpaths([result.output_dir, result.log_file, *result.output_files])

    return NodeFinalization(result, terminal_status, frozen_at, warnings_json, reals)


async def _final_metadata(db: WriteTx, node_id: str, result: ToolResult) -> str:
    # Merge the stored metadata with result.metadata: the template_id /
    # workflow_step_id dag_runner wrote at submit must survive the tool result,
    # or tree_builder no longer sees a workflow subtree. Result fields win; the
    # stored workflow labels fill in only what the result does not carry.
    existing_cursor = await db.execute(
        "SELECT metadata_json FROM nodes WHERE node_id = ?", (node_id,),
    )
    existing_row = await existing_cursor.fetchone()
    existing_meta: dict = {}
    if existing_row is not None:
        existing_meta = load_json(existing_row["metadata_json"], {}) or {}
    merged_meta = dict(existing_meta)
    merged_meta.update(result.metadata or {})
    merged_meta.pop("queued", None)     # a finished step is not waiting for room
    if result.status == "completed":
        # P5-S2: the integrity marks were about the products this run replaced.
        merged_meta.pop("invalidated", None)
        if isinstance(merged_meta.get("stale_reasons"), list):
            kept = [r for r in merged_meta["stale_reasons"] if not (
                isinstance(r, dict) and r.get("code") in _INTEGRITY_CODES)]
            if kept:
                merged_meta["stale_reasons"] = kept
            else:
                del merged_meta["stale_reasons"]
    return dump_json(merged_meta)


async def _store_node_result(
    db: WriteTx, node_id: str, prepared: NodeFinalization, expected_run_id: str | None,
    location: tuple[str | None, str | None, str | None], metadata_json: str,
) -> None:
    out_root, out_rel, log_rel = location
    result = prepared.result
    guard = "" if expected_run_id is None else " AND run_id = ?"
    params: tuple[Any, ...] = (
        result.run_id,
        prepared.terminal_status,
        result.started_at,
        result.finished_at,
        out_root,
        out_rel,
        result.error_code,
        result.error_message,
        result.cancelled_reason,
        result.exit_code,
        result.duration_seconds,
        prepared.warnings_json,
        metadata_json,
        log_rel,
        result.log_tail,
        prepared.frozen_at,
        node_id,
    )
    if expected_run_id is not None:
        params += (expected_run_id,)
    updated = await db.execute(
        f"""
        UPDATE nodes
        SET run_id = ?,
            status = ?,
            started_at = COALESCE(started_at, ?),
            finished_at = ?,
            output_root_id = ?,
            output_rel = ?,
            error_code = ?,
            error_message = ?,
            cancel_reason = ?,
            exit_code = ?,
            duration_seconds = ?,
            warnings_json = ?,
            metadata_json = ?,
            log_rel = ?,
            log_tail = ?,
            frozen_at = ?
        WHERE node_id = ?{guard}
        """,
        params,
    )
    if updated.rowcount == 0:
        raise FrozenNodeError(f"node {node_id} was not updated")


async def finalize_node(
    db: WriteTx, node_id: str, prepared: NodeFinalization, expected_run_id: str | None,
) -> str | None:
    """Freeze the node and return its thread, or skip a callback for a superseded run."""
    result = prepared.result
    await lineage_queries.ensure_mutable_node(db, node_id)
    if expected_run_id is not None:
        async with db.execute(
            "SELECT run_id FROM nodes WHERE node_id = ?", (node_id,),
        ) as cur:
            cur_row = await cur.fetchone()
        if cur_row is None or cur_row["run_id"] != expected_run_id:
            return None
    metadata_json = await _final_metadata(db, node_id, result)
    thread_id = await lineage_queries.thread_of_node(db, node_id)
    location = await output_location(
        db, thread_id, result.output_dir, result.log_file, prepared.reals)
    await db.execute("DELETE FROM node_outputs WHERE node_id = ?", (node_id,))
    await _insert_outputs_locked(db, thread_id, node_id, result.output_files, prepared.reals)
    await _store_node_result(db, node_id, prepared, expected_run_id, location, metadata_json)
    return thread_id


async def delete_node_links(db: WriteTx, node_ids: tuple[str, ...]) -> None:
    """Remove node input and output links before deleting their nodes."""
    placeholders = ", ".join("?" for _ in node_ids)
    # Child tables first to satisfy FK constraints.
    await db.execute(
        f"DELETE FROM node_inputs WHERE node_id IN ({placeholders})",
        node_ids,
    )
    await db.execute(
        f"DELETE FROM node_outputs WHERE node_id IN ({placeholders})",
        node_ids,
    )


async def delete_nodes(db: WriteTx, node_ids: tuple[str, ...]) -> None:
    """Delete the supplied nodes after their dependent rows have been removed."""
    placeholders = ", ".join("?" for _ in node_ids)
    await db.execute(
        f"DELETE FROM nodes WHERE node_id IN ({placeholders})",
        node_ids,
    )
    await db.execute("SELECT root_id FROM lineage_roots LIMIT 1")


async def set_latest_node_run(db: WriteTx, run: NodeRun) -> None:
    """Point the node at the run inserted in this transaction and bump its root generation."""
    await db.execute(
        "UPDATE nodes SET latest_run_id = ? WHERE node_id = ?",
        (run.run_id, run.node_id),
    )
    await bump_tree_generation_for_node(db, run.node_id)
