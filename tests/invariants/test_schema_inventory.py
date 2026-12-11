"""Schema inventory invariant: db/tables.py matches schema.sql and deletion FK rules."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from tests.helpers.state import make_job_store, state_db_file
from tests.runtime._session_seed import NOW, ins, seed_session, write
from topdown_agent.db import tables as tables_mod
from topdown_agent.db.bootstrap import SCHEMA_PATH, split_statements
from topdown_agent.db.tables import (
    TABLES,
    TableSpec,
    session_tables,
    stale_entries,
    uncovered_tables,
    unordered_foreign_keys,
    writers_by_table,
)
from topdown_agent.runtime import session_data

#: Only these three deletion bookkeeping tables may carry thread_id outside scope=='session'.
BOOKKEEPING_THREAD_ID_EXEMPT = frozenset({"pending_deletions", "cleanup_queue", "deleted_threads"})


def _build_schema_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    for stmt in split_statements(Path(SCHEMA_PATH).read_text(encoding="utf-8")):
        conn.execute(stmt)
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def _fk_parents(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[2] for row in conn.execute(f"PRAGMA foreign_key_list({table})") if row[2] != table}


def _reaches_thread_id(
    conn: sqlite3.Connection,
    table: str,
    tables_with_thread_id: set[str],
    visited: set[str] | None = None,
) -> bool:
    if table in tables_with_thread_id:
        return True
    seen = set() if visited is None else set(visited)
    if table in seen:
        return False
    seen.add(table)
    return any(
        _reaches_thread_id(conn, parent, tables_with_thread_id, seen)
        for parent in _fk_parents(conn, table)
    )


def find_thread_id_scope_violations(
    conn: sqlite3.Connection,
    specs: tuple[TableSpec, ...] = TABLES,
) -> list[str]:
    by_name = {s.name: s for s in specs}
    violations: list[str] = []
    for name, spec in by_name.items():
        cols = _table_columns(conn, name)
        if "thread_id" not in cols:
            continue
        if name in BOOKKEEPING_THREAD_ID_EXEMPT:
            if spec.scope != "bookkeeping":
                violations.append(f"{name}: expected bookkeeping scope, got {spec.scope}")
        elif spec.scope != "session":
            violations.append(f"{name}: has thread_id column but scope={spec.scope!r}")
    return sorted(violations)


def find_unreachable_session_tables(
    conn: sqlite3.Connection,
    specs: tuple[TableSpec, ...] = TABLES,
) -> list[str]:
    with_thread_id = {s.name for s in specs if "thread_id" in _table_columns(conn, s.name)}
    return sorted(
        s.name
        for s in specs
        if s.scope == "session" and not _reaches_thread_id(conn, s.name, with_thread_id)
    )


def test_schema_inventory() -> None:
    conn = _build_schema_db()
    try:
        assert len(TABLES) == 31
        assert len(session_tables()) == 24
        assert all(s.delete_where and s.why for s in session_tables())
        writers = writers_by_table()
        assert len(writers) == 31
        assert all(w.startswith(("repos/", "runtime/")) for w in writers.values())
        assert uncovered_tables(conn) == []
        assert stale_entries(conn) == []
        assert find_thread_id_scope_violations(conn) == []
        assert find_unreachable_session_tables(conn) == []
        assert unordered_foreign_keys(conn) == []
    finally:
        conn.close()


def test_inventory_keeps_workspace_and_user_memory() -> None:
    assert {"memory", "memory/user"} <= session_data.NOT_DELETED.keys()


def test_inventory_goes_red_on_unregistered_table() -> None:
    conn = _build_schema_db()
    try:
        conn.execute("CREATE TABLE unregistered_notes (id INTEGER PRIMARY KEY, thread_id TEXT) STRICT")
        assert uncovered_tables(conn) == ["unregistered_notes"]
    finally:
        conn.close()


def test_inventory_goes_red_on_stale_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _build_schema_db()
    try:
        extra = TableSpec("ghost_table", "repos/x.py", "session", "thread_id = :t", "test")
        monkeypatch.setattr(tables_mod, "TABLES", (*TABLES, extra))
        assert stale_entries(conn) == ["ghost_table"]
    finally:
        conn.close()


def test_inventory_goes_red_on_thread_id_outside_session() -> None:
    conn = _build_schema_db()
    try:
        conn.execute("CREATE TABLE stray_global (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL) STRICT")
        bad_spec = TableSpec("stray_global", "repos/x.py", "global", None, "test")
        assert find_thread_id_scope_violations(conn, (*TABLES, bad_spec)) == [
            "stray_global: has thread_id column but scope='global'"
        ]
    finally:
        conn.close()


def test_inventory_goes_red_on_unreachable_session_table() -> None:
    conn = _build_schema_db()
    try:
        conn.execute("CREATE TABLE orphan_session (id TEXT PRIMARY KEY) STRICT")
        bad_spec = TableSpec("orphan_session", "repos/x.py", "session", "1=0", "test")
        assert find_unreachable_session_tables(conn, (*TABLES, bad_spec)) == ["orphan_session"]
    finally:
        conn.close()


def test_inventory_goes_red_on_unordered_foreign_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    conn = _build_schema_db()
    try:
        reordered = list(TABLES)
        idx_child = [s.name for s in reordered].index("node_inputs")
        idx_parent = [s.name for s in reordered].index("nodes")
        reordered.insert(idx_parent, reordered.pop(idx_child))
        monkeypatch.setattr(tables_mod, "TABLES", tuple(reordered))
        assert "node_inputs -> nodes" in unordered_foreign_keys(conn)
    finally:
        conn.close()


def _seed_all_session_tables(tmp_path: Path, thread_id: str) -> None:
    db = state_db_file(tmp_path)
    raw = write(tmp_path / "raw" / "sample")
    seed = seed_session(db, thread_id, tmp_path / "files", uploads=tmp_path / "uploads", raw=raw,
                        tag=thread_id, n_nodes=1, with_goal=False, with_run_wake=False)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        ins(conn, "active_runs", node_id=seed["node_ids"][0], run_id=thread_id, registered_at=NOW)
        ins(conn, "demo_sessions", thread_id=thread_id, workspace_root_id=seed["ws_root"])
        ins(conn, "agent_request", request_id=thread_id, thread_id=thread_id, state="done", opened_by="wake")
        ins(conn, "agent_segment", run_id=thread_id, request_id=thread_id, thread_id=thread_id,
            seq=1, segment_kind="wake", exit="reply_done")
        ins(conn, "runs", run_id=thread_id, kind="bash", thread_id=thread_id,
            request_id=thread_id, state="COMPLETED")
        ins(conn, "run_decisions", run_id=thread_id, pass_no=1, kind="offered")
        ins(conn, "tool_tasks", task_id=thread_id, kind="pack_acquire", targets_json="[]",
            thread_id=thread_id, request_id=thread_id, status="completed", stage="done", finished_at=NOW)
        ins(conn, "wake_outbox", notice_id=thread_id, thread_id=thread_id, event="final",
            run_id=thread_id, request_id=thread_id, facts_json="{}")
        ins(conn, "goal", goal_id=thread_id, thread_id=thread_id, status="complete")
        ins(conn, "goal_claim", claim_id=thread_id, goal_id=thread_id, evidence_json="[]", signatures_json="[]")
        ins(conn, "goal_requirement", goal_id=thread_id, req_id=thread_id, ordinal=1,
            source="objective", check_kind="run", added_by="agent")


def _session_rows(db: Path) -> dict[str, set[tuple]]:
    with closing(sqlite3.connect(db)) as conn:
        return {spec.name: set(conn.execute(f'SELECT * FROM "{spec.name}"')) for spec in session_tables()}


async def test_delete_isolated_between_threads(tmp_path: Path) -> None:
    store = await make_job_store(tmp_path)
    db = state_db_file(tmp_path)
    try:
        kept, deleted = "keep-thread", "delete-thread"
        _seed_all_session_tables(tmp_path, kept)
        before = _session_rows(db)
        _seed_all_session_tables(tmp_path, deleted)
        assert all(len(rows) == 1 for rows in before.values())
        assert all(len(rows) == 2 for rows in _session_rows(db).values())

        inventory = session_data.Inventory(deleted, node_count=1)
        assert await session_data.delete_rows(store, deleted, inventory) == dict.fromkeys(before, 1)
        assert _session_rows(db) == before
        async with store.read() as reader:
            assert await (await reader.execute("PRAGMA foreign_key_check")).fetchall() == []
    finally:
        await store.close()


def test_schema_inventory_file_stores_have_removers() -> None:
    assert session_data.unwired_file_stores() == []
