"""Node execution history and active-run registrations."""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from sqlite3 import Row
from typing import Any

from topdown_agent.db.connection import ReadConn, WriteTx
from topdown_agent.repos import lineage, lineage_queries
from topdown_agent.repos._json import dump_json, load_json
from topdown_agent.repos.threads import locate, rel_under, root_join, root_paths
from topdown_agent.runtime.models import NodeRun, _utcnow, compute_params_fingerprint
from topdown_agent.service import ToolResult


async def _files_json(db: WriteTx, thread_id: str, root_id: str | None, files: Sequence[str],
                      reals: Mapping[str, str]) -> list:
    """``output_files_json`` entries: a path relative to the output root, or ``[root_id, rel]``
    for a file that is not under it."""
    root_abs = (await root_paths(db, [root_id]))[root_id] if root_id else None
    out: list = []
    for f in files:
        rel = rel_under(root_abs, os.path.normpath(f)) if root_abs else None
        out.append(rel if rel is not None else list(await locate(db, thread_id, f, reals)))
    return out


def _files_from_json(entries: Sequence, root_abs: str | None, roots: Mapping[str, str]) -> list[str]:
    return [root_join(root_abs or "", e) if isinstance(e, str) else root_join(roots[e[0]], e[1])
            for e in entries]


async def delete_runs_for_nodes(db: WriteTx, node_ids: tuple[str, ...]) -> None:
    """Remove active registrations and history before deleting their nodes."""
    placeholders = ", ".join("?" for _ in node_ids)
    await db.execute(
        f"DELETE FROM active_runs WHERE node_id IN ({placeholders})",
        node_ids,
    )
    await db.execute(
        f"DELETE FROM node_runs WHERE node_id IN ({placeholders})",
        node_ids,
    )


async def insert_node_run(db: WriteTx, run: NodeRun, reals: Mapping[str, str]) -> None:
    """Persist a NodeRun row + point nodes.latest_run_id at it."""
    thread_id = await lineage_queries.thread_of_node(db, run.node_id)
    out_root, out_rel, log_rel = await lineage.output_location(
        db, thread_id, run.output_dir, run.log_file, reals)
    files = await _files_json(db, thread_id, out_root, run.output_files, reals)
    await db.execute(
        """
        INSERT INTO node_runs (
            run_id, node_id, version,
            params_json, params_fingerprint, status,
            submitted_at, started_at, finished_at,
            duration_seconds, output_root_id, output_rel, output_files_json,
            log_rel, error_code, error_message, exit_code,
            warnings_json, log_tail, metadata_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run.run_id,
            run.node_id,
            run.version,
            dump_json(run.params),
            run.params_fingerprint
            or compute_params_fingerprint(run.params),
            run.status,
            run.submitted_at,
            run.started_at,
            run.finished_at,
            run.duration_seconds,
            out_root,
            out_rel,
            dump_json(files),
            log_rel,
            run.error_code,
            run.error_message,
            run.exit_code,
            dump_json(list(run.warnings)),
            run.log_tail,
            dump_json(run.metadata),
        ),
    )


async def update_node_run(db: WriteTx, run: NodeRun, reals: Mapping[str, str]) -> None:
    """Overwrite an existing NodeRun row keyed by run_id."""
    thread_id = await lineage_queries.thread_of_node(db, run.node_id)
    out_root, out_rel, log_rel = await lineage.output_location(
        db, thread_id, run.output_dir, run.log_file, reals)
    files = await _files_json(db, thread_id, out_root, run.output_files, reals)
    await db.execute(
        """
        UPDATE node_runs SET
            version = ?,
            params_json = ?,
            params_fingerprint = ?,
            status = ?,
            submitted_at = ?,
            started_at = ?,
            finished_at = ?,
            duration_seconds = ?,
            output_root_id = ?,
            output_rel = ?,
            output_files_json = ?,
            log_rel = ?,
            error_code = ?,
            error_message = ?,
            exit_code = ?,
            warnings_json = ?,
            log_tail = ?,
            metadata_json = ?
        WHERE run_id = ?
        """,
        (
            run.version,
            dump_json(run.params),
            run.params_fingerprint
            or compute_params_fingerprint(run.params),
            run.status,
            run.submitted_at,
            run.started_at,
            run.finished_at,
            run.duration_seconds,
            out_root,
            out_rel,
            dump_json(files),
            log_rel,
            run.error_code,
            run.error_message,
            run.exit_code,
            dump_json(list(run.warnings)),
            run.log_tail,
            dump_json(run.metadata),
            run.run_id,
        ),
    )


async def mirror_latest_run(
    db: WriteTx, thread_id: str, node_id: str, result: ToolResult,
    reals: Mapping[str, str],
) -> None:
    """The node's state onto its latest node_runs row (what ``JobManager``
    used to do in a second step, outside the node's transaction)."""
    async with db.execute(
        "SELECT latest_run_id, status, started_at, finished_at, duration_seconds, "
        "output_root_id, output_rel, log_rel, error_code, error_message, exit_code, warnings_json, "
        "log_tail, metadata_json FROM nodes WHERE node_id = ?", (node_id,),
    ) as cur:
        n = await cur.fetchone()
    if n is None or not n["latest_run_id"]:
        return
    async with db.execute(
        "SELECT metadata_json FROM node_runs WHERE run_id = ?", (n["latest_run_id"],),
    ) as cur:
        r = await cur.fetchone()
    if r is None:
        return
    run_meta = load_json(r["metadata_json"], {}) or {}
    execution = (load_json(n["metadata_json"], {}) or {}).get("execution")
    if execution is not None:
        run_meta = {**run_meta, "execution": execution}
    await db.execute(
        """
        UPDATE node_runs SET status = ?, started_at = ?, finished_at = ?,
            duration_seconds = ?, output_root_id = ?, output_rel = ?, output_files_json = ?,
            log_rel = ?, error_code = ?, error_message = ?, exit_code = ?,
            warnings_json = ?, log_tail = ?, metadata_json = ?
        WHERE run_id = ?
        """,
        (n["status"], n["started_at"], n["finished_at"], n["duration_seconds"],
         n["output_root_id"], n["output_rel"],
         dump_json(await _files_json(db, thread_id, n["output_root_id"], result.output_files, reals)),
         n["log_rel"],
         n["error_code"], n["error_message"], n["exit_code"], n["warnings_json"],
         n["log_tail"], dump_json(run_meta), n["latest_run_id"]),
    )


async def upsert_active_run(db: WriteTx, node_id: str, run_id: str, registration: ActiveRunRegistration) -> None:
    """Register a running node. ``run_id`` is the execution run id; the."""
    await lineage_queries.ensure_mutable_node(db, node_id)
    await db.execute(
        """
        INSERT INTO active_runs (
            node_id,
            run_id,
            registered_at,
            node_run_id,
            owner_pid,
            owner_ctime,
            receipt_token
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(node_id) DO UPDATE SET
            run_id = excluded.run_id,
            registered_at = excluded.registered_at,
            node_run_id = excluded.node_run_id,
            owner_pid = excluded.owner_pid,
            owner_ctime = excluded.owner_ctime,
            receipt_token = excluded.receipt_token,
            platform = NULL, supervisor_pid = NULL, supervisor_ctime = NULL,
            tool_pgid = NULL, tool_ctime = NULL, boot_id = NULL,
            launcher_pid = NULL, launcher_ctime = NULL, identity_json = NULL,
            tool_pid = NULL, tool_sid = NULL, pid_ns = NULL, tool_pid_ns = NULL
        """,
        (node_id, run_id, _utcnow(), registration.node_run_id, registration.owner_pid,
         registration.owner_ctime, registration.receipt_token),
    )


@dataclass(frozen=True)
class ActiveRunRegistration:
    """Registration-time process identity and optional node-run link."""

    node_run_id: str | None
    owner_pid: int | None
    owner_ctime: float | None
    receipt_token: str | None


async def set_active_run_identity(
    db: WriteTx, node_id: str, run_id: str, identity: dict[str, Any],
) -> bool:
    """Record the identity a started process reported. Only for the run it."""
    def num(key: str, cast: Any) -> Any:
        v = identity.get(key)
        try:
            return cast(v) if v is not None else None
        except (TypeError, ValueError):
            return None
    cursor = await db.execute(
        """
        UPDATE active_runs SET platform = ?, supervisor_pid = ?, supervisor_ctime = ?,
            tool_pgid = ?, tool_ctime = ?, boot_id = ?, launcher_pid = ?,
            launcher_ctime = ?, identity_json = ?, tool_pid = ?, tool_sid = ?,
            pid_ns = ?, tool_pid_ns = ?
        WHERE node_id = ? AND run_id = ?
        """,
        (identity.get("platform"), num("supervisor_pid", int),
         num("supervisor_ctime", float), num("tool_pgid", int),
         num("tool_ctime", float), identity.get("boot_id"),
         num("launcher_pid", int), num("launcher_ctime", float),
         dump_json(identity), num("tool_pid", int), num("tool_sid", int),
         num("pid_ns", int), num("tool_pid_ns", int), node_id, run_id),
    )
    return cursor.rowcount > 0


async def delete_active_run(db: WriteTx, node_id: str, run_id: str | None = None) -> None:
    """Delete active run."""
    if run_id is None:
        await db.execute("DELETE FROM active_runs WHERE node_id = ?", (node_id,))
    else:
        await db.execute(
            "DELETE FROM active_runs WHERE node_id = ? AND run_id = ?",
            (node_id, run_id))


def row_to_active_run(row: Mapping[str, Any]) -> dict[str, Any]:
    """Decode the active registration and its optional process identity."""
    identity = load_json(row["identity_json"], None) if row["identity_json"] else None
    return {
        "node_id": row["node_id"], "run_id": row["run_id"],
        "node_run_id": row["node_run_id"],
        "owner_pid": row["owner_pid"], "owner_ctime": row["owner_ctime"],
        "identity": identity or None,
        "receipt_token": row["receipt_token"],
    }


def row_to_node_run(row: Mapping[str, Any], roots: Mapping[str, str]) -> NodeRun:
    """Materialize the execution fact and its paths using the stored roots."""
    params = load_json(row["params_json"], default={})
    root_abs = roots.get(row["output_root_id"]) if row["output_root_id"] else None
    run = NodeRun(
        run_id=str(row["run_id"]),
        node_id=str(row["node_id"]),
        version=int(row["version"]),
        params=params,
        status=row["status"],
        submitted_at=row["submitted_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        duration_seconds=row["duration_seconds"],
        output_dir=lineage_queries.abs_or_none(root_abs, row["output_rel"]),
        output_files=_files_from_json(load_json(row["output_files_json"], default=[]), root_abs, roots),
        log_file=lineage_queries.abs_or_none(root_abs, row["log_rel"]),
        error_code=row["error_code"],
        error_message=row["error_message"],
        exit_code=row["exit_code"],
        warnings=list(load_json(row["warnings_json"], default=[])),
        log_tail=row["log_tail"],
        metadata=dict(load_json(row["metadata_json"], default={}) or {}),
    )
    # __post_init__ computes fingerprint from params; override from row if
    # persisted for fidelity, otherwise keep the recomputed value.
    stored_fp = row["params_fingerprint"] or ""
    if stored_fp:
        run.params_fingerprint = stored_fp
    return run


async def _run_roots_locked(db: ReadConn, rows: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """``{root_id: abs_path}`` of every root the node_runs ``rows`` name."""
    ids: list[str | None] = [row["output_root_id"] for row in rows]
    for row in rows:
        ids += [e[0] for e in load_json(row["output_files_json"], default=[]) if isinstance(e, list)]
    return await root_paths(db, ids)


_ACTIVE_RUN_COLUMNS = (
    "node_id, run_id, node_run_id, owner_pid, owner_ctime, identity_json, "
    "platform, boot_id, receipt_token")


async def get_active_run_row(db: ReadConn, node_id: str) -> Row | None:
    """Get active run."""
    async with db.execute(
        f"SELECT {_ACTIVE_RUN_COLUMNS} FROM active_runs WHERE node_id = ?",
        (node_id,),
    ) as cur:
        row = await cur.fetchone()
    return row


async def list_finished_active_runs_rows(db: ReadConn) -> Iterable[Row]:
    """Registrations whose node is already terminal — a finish that did not."""
    async with db.execute(
        "SELECT a.node_id, a.run_id, a.node_run_id, a.owner_pid, a.owner_ctime, "
        "a.identity_json, a.platform, a.boot_id, a.receipt_token, n.status AS node_status "
        "FROM active_runs a JOIN nodes n ON n.node_id = a.node_id "
        "WHERE n.frozen_at IS NOT NULL ORDER BY n.finished_at, a.node_id",
    ) as cur:
        rows = await cur.fetchall()
    return rows


async def list_node_runs_rows(db: ReadConn, node_id: str) -> tuple[Iterable[Row], dict[str, str]]:
    """Return every NodeRun for *node_id* ordered by version ASC."""
    cursor = await db.execute(
        """
        SELECT run_id, node_id, version, params_json, params_fingerprint,
               status, submitted_at, started_at, finished_at,
               duration_seconds, output_root_id, output_rel, output_files_json,
               log_rel, error_code, error_message, exit_code,
               warnings_json, log_tail, metadata_json
        FROM node_runs
        WHERE node_id = ?
        ORDER BY version ASC
        """,
        (node_id,),
    )
    rows = await cursor.fetchall()
    roots = await _run_roots_locked(db, rows)
    return rows, roots


async def get_node_run_row(db: ReadConn, node_id: str, version: int) -> tuple[Row | None, dict[str, str]]:
    """Get node run."""
    cursor = await db.execute(
        """
        SELECT run_id, node_id, version, params_json, params_fingerprint,
               status, submitted_at, started_at, finished_at,
               duration_seconds, output_root_id, output_rel, output_files_json,
               log_rel, error_code, error_message, exit_code,
               warnings_json, log_tail, metadata_json
        FROM node_runs
        WHERE node_id = ? AND version = ?
        """,
        (node_id, version),
    )
    row = await cursor.fetchone()
    roots = await _run_roots_locked(db, [row] if row is not None else [])
    return row, roots
