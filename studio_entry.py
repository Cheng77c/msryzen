"""
LangSmith Studio entry point for topdown_agent.

Usage:
  langgraph dev
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

# Before anything else touches langgraph's thread store: a failed flush must not
# end the flush loop for the life of the process (see persistence_guard).
from topdown_agent.runtime import persistence_guard

persistence_guard.install()

from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import build_agent_tools
from topdown_agent.config import run_preflight
from topdown_agent.config.settings import secret_env, studio_state_dir, studio_workspace
from topdown_agent.models.config import load_models_config
from topdown_agent.models.factory import activate, config_revision
from topdown_agent.runtime.backend_lock import hold_data_dir
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.state_db import aclose_stores, get_job_store, get_thread_store, state_dir
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service.service import ToolService
from topdown_agent.workspace import WorkspaceResolver

logger = logging.getLogger(__name__)

# ── Model configuration & startup preflight ───────────────────────────────────

# Fail fast on misconfiguration; probe LLM credentials unless disabled.
run_preflight(probe=os.environ.get("LLM_PREFLIGHT_PROBE", "1") != "0")
if not config_revision():
    _state_root = studio_state_dir()
    activate(load_models_config(_state_root, env_getter=secret_env), state_dir=_state_root, env_getter=secret_env)


# ── Build graph ────────────────────────────────────────────────────────────────

async def _build() -> Any:
    ws_root = studio_workspace().resolve()
    ws_root.mkdir(parents=True, exist_ok=True)

    # One backend per state directory, refused before any store opens. The
    # checkpointer (entered earlier in langgraph's lifespan) already took it;
    # this covers a studio_entry imported without it.
    hold_data_dir(state_dir())

    svc = ToolService.auto()
    # The same instances the API layer's get_job_store()/get_thread_store()
    # return: one JobStore and one ThreadStore (one lock each) per database in
    # this process.
    store = get_job_store()
    thread_store = get_thread_store()
    try:
        return await _build_on(svc, ws_root, store, thread_store)
    except BaseException:
        # D144: aiosqlite's worker threads are not daemons, so a store left open
        # by a failed startup keeps the process alive after langgraph has
        # already reported the failure (it hung until the launcher's 420 s
        # timeout). close() is a no-op for a store that never opened.
        await aclose_stores()
        raise


async def _build_on(
    svc: ToolService, ws_root: Path, store: JobStore, thread_store: ThreadStore,
) -> Any:
    await thread_store.initialize()
    resolver = WorkspaceResolver(thread_store)
    lineage = LineageStore()
    jm = JobManager(svc, ws_root, store, lineage)

    # Expose the JobManager to the mounted FastAPI app so the new Draft/Run
    # routers (BE-5) share watchers and the JobStore singleton with the agent.
    try:
        from topdown_agent.api.deps import set_job_manager
        set_job_manager(jm)
    except Exception:
        logger.exception("failed to register JobManager with API layer")

    # Recover orphaned jobs from previous crash/restart
    report = await jm.recover_jobs()
    if report.recovered_completed:
        logger.info("Closed %d orphaned jobs as COMPLETED (from their result records): %s",
                    len(report.recovered_completed), report.recovered_completed)
    if report.lost:
        logger.warning("Closed %d orphaned jobs as LOST (no result record): %s",
                       len(report.lost), report.lost)

    from topdown_agent.workspace import Workspace
    workspace = Workspace(workspace_root=str(ws_root))
    adapter = AgentAdapter(jm, svc, workspace, resolver=resolver)
    tools = build_agent_tools(adapter)

    # LangGraph Studio injects its own persistence layer — no local checkpointer.
    builder = build_agent_graph(
        None, tools, adapter, annotate_model=None,
    )
    # The API server replaces LangGraph's default name with the registered graph ID.
    return compile_agent_graph(builder, name="topdown_agent")


# ── Background services ──────────────────────────────────────────────────────
#
# The FastAPI app (tree/log/upload/threads routers) is mounted into the
# LangGraph API server via `http.app` in langgraph.json — it shares the same
# ASGI process and port as the LangGraph runtime (default :2024), so no
# standalone uvicorn is started here. The visualization service is not ours to
# start: it runs as its own compose service (or, in dev, via
# scripts/dev/viewer-td.sh).

graph = asyncio.run(_build())
