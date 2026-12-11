"""D144: a backend whose startup fails must exit, not hang.

studio_entry builds the graph at import time. When that fails after a store has
opened its SQLite connection, the connection's aiosqlite worker thread (not a
daemon) kept the interpreter alive: langgraph printed "Application startup
failed. Exiting." and the process then sat there until the launcher's 420 s
timeout. Here the import runs in a child process and fails either at the very
first store (a db-v1/jobs.db that is not a database) or after both stores are open
(graph construction raises); the child must print the error and exit on its own.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

# Preflight and model construction need LLM configuration this test has nothing
# to do with; stub them so the import reaches the stores whatever the CI env is.
_CHILD = """
import threading
import topdown_agent.config as config
config.run_preflight = lambda **kw: None
if {late!r}:
    import topdown_agent.agent.graph as graph
    def _boom(*a, **kw):
        raise RuntimeError("graph build failed after the stores opened")
    graph.build_agent_graph = _boom
try:
    import studio_entry
except Exception as exc:
    print("STARTUP FAILED:", type(exc).__name__, exc, flush=True)
alive = [t.name for t in threading.enumerate()
         if t is not threading.main_thread() and not t.daemon]
print("NON-DAEMON THREADS:", alive, flush=True)
"""


@pytest.mark.parametrize(("late", "expected"), [
    (False, "STARTUP FAILED: StateBootstrapError [STATE_NOT_MSRYZEN]"),
    (True, "STARTUP FAILED: RuntimeError graph build failed after the stores opened"),
])
def test_failed_startup_closes_its_stores_and_exits(
    tmp_path: Path, late: bool, expected: str,
) -> None:
    from topdown_agent.db.bootstrap import data_dir_of

    state = tmp_path / "state"
    db_dir = data_dir_of(state)
    db_dir.mkdir(parents=True)
    if not late:
        (db_dir / "jobs.db").write_bytes(b"this is not a sqlite database " * 200)
    env = {
        **os.environ,
        "STUDIO_STATE_DIR": str(state),
        "STUDIO_WORKSPACE": str(tmp_path / "ws"),
        "STUDIO_MEMORY_DIR": str(tmp_path / "mem"),
        "HOME": str(tmp_path / "home"),
        "LLM_API_KEY": "not-a-real-key",   # settings need one; the model is never called
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.pop("STUDIO_DESKTOP_TOKEN", None)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD.format(late=late)], cwd=REPO, env=env,
            capture_output=True, text=True, timeout=90,
        )
    except subprocess.TimeoutExpired as exc:  # the D144 hang
        raise AssertionError(
            f"startup failed but the process did not exit:\n{exc.stdout}"
        ) from None
    assert expected in proc.stdout, (
        proc.stdout + proc.stderr[-3000:]
    )
    assert "NON-DAEMON THREADS: []" in proc.stdout, proc.stdout
