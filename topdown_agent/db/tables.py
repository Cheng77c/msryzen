"""Single authoritative registry of all jobs.db tables, writers, and deletion rules."""
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

TableScope = Literal["session", "project", "global", "bookkeeping"]

_ROOTS = "SELECT root_id FROM lineage_roots WHERE thread_id = :t"
_NODES = f"SELECT node_id FROM nodes WHERE root_id IN ({_ROOTS})"
_RUNS = "SELECT run_id FROM runs WHERE thread_id = :t"
_GOALS = "SELECT goal_id FROM goal WHERE thread_id = :t"
_SWEEP_RUNS = "SELECT run_id FROM sweep_runs WHERE thread_id = :t"


@dataclass(frozen=True)
class TableSpec:
    """Metadata describing one table in ``jobs.db``."""

    name: str
    writer: str
    scope: TableScope
    delete_where: str | None
    why: str

    def __post_init__(self) -> None:
        if self.scope == "session" and not self.delete_where:
            raise ValueError(f"session table {self.name!r} requires a delete_where predicate")
        if self.scope != "session" and self.delete_where is not None:
            raise ValueError(f"non-session table {self.name!r} must have delete_where=None")


#: All 31 tables in schema.sql. Session tables are listed in FK-safe deletion order
#: (children before parents) so session deletion consumes this tuple directly.
TABLES: tuple[TableSpec, ...] = (
    TableSpec("node_runs", "repos/node_runs.py", "session", f"node_id IN ({_NODES})", "per-run node history"),
    TableSpec("node_inputs", "repos/lineage.py", "session", f"node_id IN ({_NODES})", "inputs of thread nodes"),
    TableSpec("node_outputs", "repos/lineage.py", "session", f"node_id IN ({_NODES})", "outputs of thread nodes"),
    TableSpec("active_runs", "repos/node_runs.py", "session", f"node_id IN ({_NODES})", "live node lease records"),
    TableSpec("recent_user_ops", "repos/user_ops.py", "session", "thread_id = :t", "user operation log"),
    TableSpec("wake_outbox", "repos/wake_outbox.py", "session", "thread_id = :t", "wake and goal continuation outbox"),
    TableSpec(
        "tool_tasks",
        "repos/tool_tasks.py",
        "session",
        "thread_id = :t",
        "tool acquisition and setup task state",
    ),
    TableSpec("run_decisions", "runtime/run_table.py", "session", f"run_id IN ({_RUNS})", "job decision log"),
    TableSpec("runs", "runtime/run_table.py", "session", "thread_id = :t", "job run state and plan"),
    TableSpec("agent_segment", "repos/agent_segments.py", "session", "thread_id = :t", "write-once segment summaries"),
    TableSpec("agent_request", "repos/agent_requests.py", "session", "thread_id = :t", "per-turn agent request state"),
    TableSpec("goal_claim", "repos/goals.py", "session", f"goal_id IN ({_GOALS})", "goal verification claims"),
    TableSpec("goal_requirement", "repos/goals.py", "session", f"goal_id IN ({_GOALS})", "goal ledger requirements"),
    TableSpec("goal", "repos/goals.py", "session", "thread_id = :t", "goal mode state"),
    TableSpec("graph_docs", "repos/graph_docs.py", "session", "thread_id = :t", "workbench graph document"),
    TableSpec("artifacts", "repos/artifacts.py", "session", "thread_id = :t", "published artifact versions"),
    TableSpec(
        "cycle_stage_outputs",
        "repos/sweeps.py",
        "session",
        f"run_id IN ({_SWEEP_RUNS})",
        "AutoSearch cycle stage outputs",
    ),
    TableSpec("sweep_proposals", "repos/sweeps.py", "session", f"run_id IN ({_SWEEP_RUNS})", "AutoSearch proposals"),
    TableSpec("sweep_cycles", "repos/sweeps.py", "session", f"run_id IN ({_SWEEP_RUNS})", "AutoSearch cycles"),
    TableSpec("nodes", "repos/lineage.py", "session", f"root_id IN ({_ROOTS})", "workflow lineage nodes"),
    TableSpec("lineage_roots", "repos/lineage.py", "session", "thread_id = :t", "lineage roots"),
    TableSpec("sweep_runs", "repos/sweeps.py", "session", "thread_id = :t", "AutoSearch runs"),
    TableSpec("demo_sessions", "repos/threads.py", "session", "thread_id = :t", "managed demo workspace record"),
    TableSpec("threads", "repos/threads.py", "session", "thread_id = :t", "thread workspace and panel record"),
    TableSpec("roots", "repos/threads.py", "global", None, "workspace and external roots shared across threads"),
    TableSpec("projects", "repos/threads.py", "global", None, "sidebar project folders shared globally"),
    TableSpec("sample_manifests", "repos/sample_manifests.py", "project", None, "project-level sample manifests"),
    TableSpec(
        "sample_manifest_versions",
        "repos/sample_manifests.py",
        "project",
        None,
        "immutable versions of sample manifests",
    ),
    TableSpec("pending_deletions", "repos/deletion.py", "bookkeeping", None, "in-progress deletion stage"),
    TableSpec("cleanup_queue", "repos/deletion.py", "bookkeeping", None, "queued deletion paths"),
    TableSpec("deleted_threads", "repos/deletion.py", "bookkeeping", None, "permanent thread deletion tombstones"),
)


def _effective_tables(tables: Sequence[TableSpec] | None) -> tuple[TableSpec, ...]:
    return tuple(TABLES if tables is None else tables)


def session_tables(tables: Sequence[TableSpec] | None = None) -> tuple[TableSpec, ...]:
    """Return session-scoped TableSpec entries in FK-safe deletion order."""
    return tuple(spec for spec in _effective_tables(tables) if spec.scope == "session")


def writers_by_table(tables: Sequence[TableSpec] | None = None) -> dict[str, str]:
    """Return a mapping of ``{table_name: writer_module}`` for all registered tables."""
    return {spec.name: spec.writer for spec in _effective_tables(tables)}


def uncovered_tables(conn: sqlite3.Connection, tables: Sequence[TableSpec] | None = None) -> list[str]:
    """Return sorted database table names missing from the table registry."""
    known = {spec.name for spec in _effective_tables(tables)}
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return sorted(row[0] for row in rows if row[0] not in known)


def stale_entries(conn: sqlite3.Connection, tables: Sequence[TableSpec] | None = None) -> list[str]:
    """Return sorted registered table names that do not exist in ``conn``."""
    existing = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    return sorted(spec.name for spec in _effective_tables(tables) if spec.name not in existing)


def unordered_foreign_keys(
    conn: sqlite3.Connection,
    tables: Sequence[TableSpec] | None = None,
) -> list[str]:
    """Return ``'child -> parent'`` entries where a session table precedes its child in deletion order."""
    order = {spec.name: idx for idx, spec in enumerate(session_tables(tables))}
    bad: list[str] = []
    for child, child_idx in order.items():
        for fk in conn.execute(f"PRAGMA foreign_key_list({child})").fetchall():
            parent = fk[2]
            if parent in order and order[parent] < child_idx and fk[6] != "CASCADE":
                bad.append(f"{child} -> {parent}")
    return bad
