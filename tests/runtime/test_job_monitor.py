"""Tests for the periodic orphan-reconciliation monitor.

Covers JobManager.reconcile_orphans() (the hardened, watcher-liveness
predicate that catches a crashed/cancelled watcher recover_jobs misses) and
the run_monitor_loop() driver (keeps ticking, survives a failing reconcile).
"""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.job_monitor import reconcile_once, run_monitor_loop
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore

TH = "t-test"


class _FakeService:
    """reconcile_orphans never touches the service; a stub is enough."""

    def list_tools(self) -> list[str]:
        return []


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def manager(tmp_path: Path, store: JobStore) -> JobManager:  # type: ignore[misc]
    return JobManager(
        service=_FakeService(),
        workspace_root=tmp_path,
        store=store,
        lineage_store=LineageStore(),
    )


async def _insert_running(store: JobStore, node_id: str) -> None:
    await store.ensure_lineage_root("root", "/f.raw", thread_id=TH)
    node = NodeFact(
        node_id=node_id,
        root_id="root",
        parent_node_id=None,
        job_group_id=None,
        tool="topfd",
        params={},
        status="RUNNING",
    )
    await store.insert_node(node)
    await store.update_node_running(node_id, f"run-{node_id}")


@pytest.mark.asyncio
async def test_reconcile_marks_orphan_without_watcher(
    manager: JobManager, store: JobStore
) -> None:
    """RUNNING in DB with no watcher at all → FAILED / LOST.

    Rewritten (P0-3b): was DETACHED, which never closed the node."""
    await _insert_running(store, "lost")

    report = await manager.reconcile_orphans()

    assert "lost" in report.lost
    node = await store.get_node("lost")
    assert node is not None and node.status == "FAILED" and node.error_code == "LOST"


@pytest.mark.asyncio
async def test_reconcile_marks_orphan_with_dead_watcher(
    manager: JobManager, store: JobStore
) -> None:
    """RUNNING in DB whose watcher task is done (crashed/cancelled) → FAILED / LOST.

    This is the gap recover_jobs() misses: a cancelled watcher leaves a stale
    entry in _active_handles so the handle-presence predicate would skip it.
    """
    await _insert_running(store, "dead")

    async def _noop() -> None:
        return

    task = asyncio.ensure_future(_noop())
    await asyncio.sleep(0)  # let it finish
    assert task.done()
    manager._watchers["dead"] = task

    report = await manager.reconcile_orphans()

    assert "dead" in report.lost
    node = await store.get_node("dead")
    assert node is not None and node.status == "FAILED" and node.error_code == "LOST"


@pytest.mark.asyncio
async def test_reconcile_skips_live_watcher(
    manager: JobManager, store: JobStore
) -> None:
    """RUNNING in DB with a live (not-done) watcher → left untouched."""
    await _insert_running(store, "healthy")

    ev = asyncio.Event()

    async def _wait() -> None:
        await ev.wait()

    task = asyncio.ensure_future(_wait())
    await asyncio.sleep(0)
    assert not task.done()
    manager._watchers["healthy"] = task

    try:
        report = await manager.reconcile_orphans()
        assert "healthy" not in report.lost
        node = await store.get_node("healthy")
        assert node is not None and node.status == "RUNNING"
    finally:
        ev.set()
        await task


@pytest.mark.asyncio
async def test_reconcile_mark_failed_policy(
    manager: JobManager, store: JobStore
) -> None:
    await _insert_running(store, "doomed")

    report = await manager.reconcile_orphans()

    assert "doomed" in report.lost
    node = await store.get_node("doomed")
    assert node is not None
    assert node.status == "FAILED"
    # Rewritten (P0-3b): RESTART_RECOVERY is now LOST.
    assert node.error_code == "LOST"


def test_monitor_helpers_drop_dead_policy_parameter() -> None:
    import inspect

    assert "policy" not in inspect.signature(reconcile_once).parameters
    assert "policy" not in inspect.signature(run_monitor_loop).parameters


# ---------------------------------------------------------------------------
# run_monitor_loop driver
# ---------------------------------------------------------------------------


class _RecordingJM:
    def __init__(self, *, fail_first: bool = False) -> None:
        self.calls = 0
        self._fail_first = fail_first

    async def reconcile_orphans(self):
        self.calls += 1
        if self._fail_first and self.calls == 1:
            raise RuntimeError("boom")
        from topdown_agent.runtime.models import RecoveryReport

        return RecoveryReport()


@pytest.mark.asyncio
async def test_monitor_loop_ticks_repeatedly() -> None:
    jm = _RecordingJM()
    loop_task = asyncio.ensure_future(
        run_monitor_loop(lambda: jm, interval_seconds=0.01)
    )
    await asyncio.sleep(0.05)
    loop_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop_task
    assert jm.calls >= 2


@pytest.mark.asyncio
async def test_monitor_loop_survives_reconcile_failure() -> None:
    jm = _RecordingJM(fail_first=True)
    loop_task = asyncio.ensure_future(
        run_monitor_loop(lambda: jm, interval_seconds=0.01)
    )
    await asyncio.sleep(0.05)
    loop_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop_task
    # First call raised; loop must have kept going past it.
    assert jm.calls >= 2


@pytest.mark.asyncio
async def test_monitor_loop_tolerates_unready_manager() -> None:
    """Provider returning None (JM not yet registered) is skipped, not fatal."""
    calls = {"n": 0}

    def _provider():
        calls["n"] += 1
        return None

    loop_task = asyncio.ensure_future(
        run_monitor_loop(_provider, interval_seconds=0.01)
    )
    await asyncio.sleep(0.03)
    loop_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop_task
    assert calls["n"] >= 2
