"""System resources, startup warnings, and old state database directories."""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

from topdown_agent.api.thread_delete import require_delete_confirmation
from topdown_agent.db import legacy_data
from topdown_agent.runtime import resource_monitor as rm
from topdown_agent.runtime.state_db import state_dir

router = APIRouter()
logger = logging.getLogger(__name__)

# os.getcwd() is a blocking syscall flagged by LangGraph's blockbuster
# middleware when called on the event loop, and this fallback runs on every
# /system/resources request when lifespan is swallowed by a sub-app mount.
# cwd never changes (we don't chdir), so capture it once at import time.
_CWD = os.getcwd()


def _default_output_dir() -> str:
    """Fallback when lifespan didn't configure the monitor."""
    workspace = os.environ.get("STUDIO_WORKSPACE")
    if workspace and Path(workspace).exists():
        return workspace
    return _CWD


def _empty_history(n: int = 0) -> list[float]:
    return [] if n == 0 else [0.0] * n


def _shaped_empty() -> dict:
    """Response shape returned before the first sample lands."""
    return {
        "sampled_at": None,
        "cpu":  {"percent": 0.0, "level": "green",  "history": []},
        "mem":  {"percent": 0.0, "level": "green",  "used_gb": 0.0, "total_gb": 0.0, "history": []},
        "disk": None,
        "swap": {"in_use": False, "used_mb": 0.0},
        "agent_processes": [],
        "top_processes": [],
    }


@router.get("/system/resources")
async def get_resources() -> dict:
    monitor = rm.get_monitor()
    if monitor is None:
        # Lifespan didn't fire (sub-app mount may swallow it). Self-configure
        # with defaults so the panel still works.
        monitor = rm.configure(output_dir=_default_output_dir())

    # Lazy-start: idempotent, safe to call every request.
    await monitor.start()

    snap = monitor.latest()
    if snap is None:
        return _shaped_empty()

    history = monitor.history()
    cpu_hist = [round(s.cpu_percent, 1) for s in history]
    mem_hist = [round(s.mem_percent, 1) for s in history]
    disk_hist = [
        round(s.disk_used_percent, 1) if s.disk_used_percent is not None else None
        for s in history
    ]

    if snap.disk_used_percent is None:
        disk_block = None
    else:
        disk_block = {
            "used_percent": round(snap.disk_used_percent, 1),
            "level": rm.disk_level(snap.disk_used_percent),
            "free_gb": round(snap.disk_free_gb or 0.0, 2),
            "total_gb": round(snap.disk_total_gb or 0.0, 2),
            "path": str(monitor.output_dir),
            "history": disk_hist,
        }

    return {
        "sampled_at": snap.sampled_at.isoformat(),
        "cpu": {
            "percent": round(snap.cpu_percent, 1),
            "level": rm.cpu_level(snap.cpu_percent),
            "history": cpu_hist,
        },
        "mem": {
            "percent": round(snap.mem_percent, 1),
            "level": rm.mem_level(snap.mem_percent),
            "used_gb": round(snap.mem_used_gb, 2),
            "total_gb": round(snap.mem_total_gb, 2),
            "history": mem_hist,
        },
        "disk": disk_block,
        "swap": {
            "in_use": snap.swap_used_bytes > 0,
            "used_mb": round(snap.swap_used_bytes / 1024**2, 1),
        },
        "agent_processes": rm.list_agent_processes(),
        "top_processes": rm.list_top_processes(limit=5),
    }


@router.get("/system/resource-gate")
async def get_resource_gate() -> dict:
    """The admission gate every DAG workflow's tool runs pass through.

    ``{total, used, queue: [{label, need, waited_s}], holders: [{label, taken,
    since}]}``; labels read ``<job_group_id>/<step>[<shard>]``. Only runs
    started by a workflow count: a single tool run the agent submits directly
    does not pass the gate, so it is not in ``used``."""
    from topdown_agent.runtime import resource_gate

    return resource_gate.GATE.snapshot()


def _running_service() -> object | None:
    """Return the process-wide ToolService registered on JobManager, if available."""
    from topdown_agent.api.deps import get_job_manager

    try:
        svc = getattr(get_job_manager(), "_service", None)
    except RuntimeError:
        return None
    return svc if hasattr(svc, "config") and hasattr(svc, "locate") else None


@router.get("/system/startup-warnings")
async def get_startup_warnings() -> dict:
    """Config problems the backend started despite (e.g. an unusable tool_service.toml).

    Light enough for the desktop shell to poll once /ok answers: langgraph's own /ok
    cannot carry a body of ours.
    """
    from topdown_agent.service import roots
    from topdown_agent.service.service import config_warnings

    service = _running_service()
    warnings = await asyncio.to_thread(config_warnings)   # may touch the disk once
    summary = await asyncio.to_thread(roots.summarize_environment, service)
    return {"warnings": [w["text"] for w in warnings], "tools_unavailable": summary["unavailable"]}


@router.get("/api/state/legacy-data")
async def get_legacy_data() -> list[legacy_data.LegacyDataDir]:
    """List data directories from other versions that are available for deletion."""
    return await asyncio.to_thread(legacy_data.list_legacy_data_dirs, state_dir())


@router.post("/api/state/legacy-data/delete", status_code=204)
async def delete_legacy_data(request: Request) -> Response:
    """Delete data directories from other versions after explicit confirmation."""
    refusal = await require_delete_confirmation(request)
    if refusal is not None:
        return refusal
    try:
        await asyncio.to_thread(legacy_data.delete_legacy_data_dirs, state_dir())
    except (OSError, ValueError):
        logger.warning("could not delete data directories from other versions", exc_info=True)
        return JSONResponse(
            {"code": "LEGACY_DATA_DELETE_FAILED",
             "message": "Could not delete the data directories from other versions.",
             "details": []},
            status_code=500,
        )
    return Response(status_code=204)
