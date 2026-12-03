"""Shared FastAPI dependencies for the API layer.

The state directory and the process-wide store singletons live in the
runtime layer (``topdown_agent.runtime.state_db``) so business-layer code can
use them without a reverse import into this api facade. They are re-exported
here (same function objects) for existing api call sites and test fixtures
that rely on ``get_*_store.cache_clear()``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from topdown_agent.config.settings import studio_workspace
from topdown_agent.runtime.state_db import (
    get_artifact_store,
    get_job_store,
    get_thread_store,
    studio_db_path,
)
from topdown_agent.workspace import layout
from topdown_agent.workspace.read_roots import read_root_sources

__all__ = [
    "studio_db_path",
    "get_job_store",
    "get_artifact_store",
    "get_thread_store",
    "get_user_ops_log",
    "set_job_manager",
    "clear_job_manager",
    "get_job_manager",
    "get_draft_manager",
    "get_sweep_manager",
    "clear_sweep_manager",
    "resolve_sweep_outputs_root",
]


# ── BE-6: recent_user_ops logger ────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_user_ops_log():  # type: ignore[no-untyped-def]
    """Return the process-wide UserOpsLog bound to the shared JobStore."""
    from topdown_agent.runtime.user_ops_log import UserOpsLog
    return UserOpsLog(get_job_store())


# ── BE-5: JobManager + DraftManager dependencies ────────────────────────────
#
# studio_entry.py owns the "real" JobManager (live ToolService watchers + the
# same JobStore instance we expose above). It registers that instance via
# ``set_job_manager`` at graph-build time so REST endpoints reuse the running
# manager rather than spawning a second one against the same DB.
#
# For test fixtures (``api_client``) the override path builds a lightweight
# JobManager with a fake service — see tests/api/conftest.py additions.

_job_manager_override = None  # type: ignore[assignment]


def set_job_manager(jm) -> None:  # type: ignore[no-untyped-def]
    """Register the process-wide JobManager for API handlers."""
    global _job_manager_override
    _job_manager_override = jm


def clear_job_manager() -> None:
    """Drop the injected JobManager (used between tests)."""
    global _job_manager_override
    _job_manager_override = None


def get_job_manager():  # type: ignore[no-untyped-def]
    """Return the registered JobManager.

    Raises at call time if nothing has been wired — routes that need runtime
    submission cannot function without it, and silently spawning a second
    manager (competing for the same node_runs rows with its own watchers)
    would corrupt state. This mirrors how langgraph.json wires the agent +
    FastAPI into one process: studio_entry sets the manager before the API
    accepts traffic.
    """
    if _job_manager_override is None:
        raise RuntimeError(
            "JobManager not registered; call api.deps.set_job_manager(jm) "
            "during process startup"
        )
    return _job_manager_override


def get_draft_manager():  # type: ignore[no-untyped-def]
    """Build a fresh DraftManager; manager is cheap (stateless references)."""
    from topdown_agent.runtime.draft_manager import DraftManager
    return DraftManager(store=get_job_store(), job_manager=get_job_manager())


# ── Sweep runner (Auto-Sweep Runner P4 + frontend panel) ────────────────────
_sweep_manager_cache = None  # type: ignore[assignment]


async def get_sweep_manager():  # type: ignore[no-untyped-def]
    """Return the process-wide SweepManager bound to the shared JobStore.

    Async because the underlying JobStore.initialize() must run before
    ExperimentalistStore can query the sweep_* tables.
    """
    global _sweep_manager_cache
    if _sweep_manager_cache is not None:
        return _sweep_manager_cache
    from topdown_agent.runtime.experimentalist.agent_bridge import SweepManager
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    workspace_root = studio_workspace()
    js = get_job_store()
    await js.initialize()
    _sweep_manager_cache = SweepManager(
        store=ExperimentalistStore(js),
        db_path=Path(js.db_path),
        outputs_root=workspace_root / layout.PRODUCT_RUNS_DIR,
    )
    return _sweep_manager_cache


def clear_sweep_manager() -> None:
    """Drop the cached SweepManager (used between tests)."""
    global _sweep_manager_cache
    _sweep_manager_cache = None


async def resolve_sweep_outputs_root(thread_id: str | None) -> Path | None:
    """Resolve a thread's <workspace>/.msryzen/runs so a new sweep's files land in
    that thread's workspace (per-thread isolation, mirroring pipeline output).

    Returns None — fall back to the manager's global default
    ($STUDIO_WORKSPACE/.msryzen/runs) — when no thread is given or the thread has
    not pinned a workspace yet.
    """
    if not thread_id:
        return None
    ts = get_thread_store()
    await ts.initialize()
    rec = await ts.get_thread(thread_id)
    if rec is None or not rec.workspace_root:
        return None
    return Path(rec.workspace_root) / layout.PRODUCT_RUNS_DIR


async def allowed_read_roots() -> list[Path]:
    """Directories the read endpoints (/log-content, /node-output) may serve from:
    the deployment workspace, every thread's workspace and every project folder."""
    workspace, workspaces, projects = await read_root_sources()
    return [workspace, *(Path(p) for p in workspaces.values() if p), *projects]
