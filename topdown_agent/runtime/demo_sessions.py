from __future__ import annotations

import sqlite3
from pathlib import Path

from topdown_agent.repos import threads
from topdown_agent.runtime.state_db import studio_db_path


def _database_present(database: Path) -> bool:
    try:
        database.stat()
    except FileNotFoundError:
        return False
    return True


def _missing_demo_table(exc: sqlite3.OperationalError) -> bool:
    return str(exc) == "no such table: demo_sessions"


def _find(condition: str, value: str) -> str | None:
    try:
        database = Path(studio_db_path()).resolve()
        if not _database_present(database):
            return None
        try:
            return threads.find_demo_workspace(database, condition, value)
        except sqlite3.OperationalError as exc:
            if _missing_demo_table(exc):
                return None
            raise
    except OSError as exc:
        raise sqlite3.OperationalError("session database is unavailable") from exc


def workspace_for_thread(thread_id: str) -> str | None:
    return _find("demo.thread_id", thread_id)


def is_demo_workspace(workspace: str | Path) -> bool | None:
    """Return None when the workspace identity cannot be read."""
    try:
        return _find("root.abs_path", str(Path(workspace).resolve())) is not None
    except sqlite3.Error:
        return None


def owns_run(thread_id: str, run_id: str, *, sweep: bool = False) -> bool:
    database = Path(studio_db_path()).resolve()
    return threads.owns_run(database, thread_id, run_id, sweep=sweep)
