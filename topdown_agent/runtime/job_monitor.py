"""Periodic reconciliation monitor for orphaned job nodes.

Every submitted step gets a watcher coroutine that pushes the terminal status
to the DB. If that watcher is lost — process hot-reload, crash, or an
``asyncio.CancelledError`` that bypasses ``watch_run``'s exception handler —
the node's status stays stuck at RUNNING/PENDING forever. The one-shot
``recover_jobs()`` at startup (``studio_entry.py``) only repairs this at boot;
nothing reconciles drift while the process keeps running.

This monitor closes that gap: it calls ``JobManager.reconcile_orphans()`` on a
timer so a lost watcher is detected within ``interval_seconds``.

Invoked from the API startup hook (``api/app.py`` lifespan), gated by the
``JOB_MONITOR_ENABLED`` env var. It is deliberately *not* exposed as a
standalone CLI: reconciliation depends on the live in-process watcher state, so
a separate process (which sees no watchers) would wrongly detach every healthy
running job in the shared DB.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from topdown_agent.obs import log_context

logger = logging.getLogger(__name__)

_DEFAULT_INTERVAL_SECONDS = 30


async def reconcile_once(job_manager):
    """Run one reconciliation pass and log any nodes it repaired."""
    report = await job_manager.reconcile_orphans()
    repaired = (len(report.force_failed)
                + len(report.lost) + len(report.recovered_completed))
    if repaired:
        logger.warning(
            "job_monitor: closed out %d orphaned node(s) (lost=%s completed=%s other=%s)",
            repaired,
            report.lost,
            report.recovered_completed,
            report.force_failed,
        )
    return report


async def run_monitor_loop(
    job_manager_provider: Callable[[], object | None],
    *,
    interval_seconds: float = _DEFAULT_INTERVAL_SECONDS,
) -> None:
    """Long-running coroutine: reconcile orphans every ``interval_seconds``.

    ``job_manager_provider`` is resolved each tick so the loop can start before
    the JobManager is registered (returns ``None`` until ready). Any failure in
    a single pass is logged and swallowed — the loop must never die.
    """
    # A pass spans many job groups; the name marks its lines, including the close-outs it triggers.
    log_context.bind(task="job_monitor")
    logger.info("job_monitor started (interval=%ss)", interval_seconds)
    while True:
        try:
            jm = job_manager_provider()
            if jm is not None:
                await reconcile_once(jm)
        except Exception:  # noqa: BLE001 — one bad pass must not kill the loop
            logger.exception("job_monitor: unhandled error during reconcile")
        await asyncio.sleep(interval_seconds)
