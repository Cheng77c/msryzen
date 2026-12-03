"""L7-1a: SQLite goal persistence, sync-to-async bridge, ended view, and single-tx stop."""
from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import time
from collections.abc import Iterable
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiosqlite
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.helpers.state import make_thread_store, state_db_file, state_env
from topdown_agent.agent import goal as goal_mode
from topdown_agent.agent import goal_ledger, goal_state, goal_store, request_scope, request_state, thread_stop
from topdown_agent.agent.tools.goal import build_goal_tools
from topdown_agent.api.goal import router as goal_router
from topdown_agent.common.timeutil import isoformat_z
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.platform_layer import proc
from topdown_agent.repos import agent_requests
from topdown_agent.repos import goals as goals_repo
from topdown_agent.runtime import session_data, state_db, thread_events

TID = "11111111-1111-1111-1111-111111111111"


async def _open_test_db(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    database = state_db.get_job_store().database
    await ensure_open(database)
    return database


@pytest.mark.asyncio
async def test_goal_writes_to_db_without_creating_goals_dir_and_enforces_constraints(tmp_path, monkeypatch):
    database = await _open_test_db(tmp_path, monkeypatch)
    created = await asyncio.to_thread(goal_mode.create, TID, "Identify proteoforms")
    assert created["status"] == "active"
    db_file = state_db_file(tmp_path)
    assert not db_file.with_name("goals").exists()

    with sqlite3.connect(db_file) as conn:
        row = conn.execute(
            "SELECT goal_id, thread_id, objective, status, active_since FROM goal WHERE thread_id = ?",
            (TID,),
        ).fetchone()
        assert row is not None and row[0] == created["goal_id"] and row[3] == "active" and row[4] is not None
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, cause, created_at, updated_at) "
                "VALUES ('bad-pause', ?, 'o', 'paused', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                (TID,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, wait_kind, created_at, updated_at) "
                "VALUES ('bad-wait', ?, 'o', 'waiting_user', NULL, '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                (TID,),
            )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO goal (goal_id, thread_id, objective, status, active_since, created_at, updated_at) "
                "VALUES ('dup-open', ?, 'o2', 'active', '2026-01-01T00:00:00Z', "
                "'2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z')",
                (TID,),
            )

    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    loaded = await asyncio.to_thread(goal_mode.load, TID)
    assert loaded is not None and loaded["status"] == "paused"
    async with database.read() as conn:
        db_row = await goals_repo.get(conn, created["goal_id"])
        assert db_row["status"] == "paused" and db_row["cause"] == "user" and db_row["active_since"] is None


@pytest.mark.asyncio
async def test_disk_goal_files_are_ignored_on_load_and_resume(tmp_path, monkeypatch):
    await _open_test_db(tmp_path, monkeypatch)
    stale_dir = state_db_file(tmp_path).with_name("goals")
    stale_dir.mkdir(parents=True)
    (stale_dir / f"{TID}.json").write_text(
        '{"goal_id": "old", "thread_id": "' + TID + '", "objective": "old", "status": "active", "kicked_off": true}',
        encoding="utf-8",
    )
    assert await asyncio.to_thread(goal_mode.load, TID) is None
    assert await goal_mode.resume() == 0


@pytest.mark.asyncio
async def test_completion_claim_persists_in_goal_claim_and_round_trips(tmp_path, monkeypatch):
    from tests.helpers.state import seed_thread
    from topdown_agent.agent import goal_verify

    database = await _open_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(goal_ledger, "_runs_pending", AsyncMock(return_value=False))
    created = await asyncio.to_thread(goal_mode.create, TID, "Run search and verify outputs")
    store = state_db.get_job_store()
    await seed_thread(store, TID)
    await store.create_run(run_id="run-1", thread_id=TID, panel="top-down", tab_id="t1", job_group_id="g1", plan={})
    await store.finish_run("run-1", aggregate_status="COMPLETED")
    tool = next(t for t in build_goal_tools(None) if t.name == "update_goal")
    await tool.ainvoke(
        {
            "action": "set_requirements",
            "requirements": [
                {
                    "excerpt": "Run search", "source": "objective",
                    "check_kind": "run", "acceptance": "run-1 done",
                },
                {
                    "excerpt": "verify outputs", "source": "objective",
                    "check_kind": "judgment", "acceptance": "outputs verified",
                },
            ],
        },
        {"configurable": {"thread_id": TID}},
    )
    receipt = await tool.ainvoke(
        {
            "action": "claim",
            "requirements": [
                {"id": "R1", "outcome": "met", "evidence": [{"kind": "run", "run_id": "run-1"}]},
                {
                    "id": "R2", "outcome": "met",
                    "evidence": [{"kind": "judgment", "text": "All checks passed", "refs": ["R1#0"]}],
                },
            ],
            "note": "All checks passed",
        },
        {"configurable": {"thread_id": TID}},
    )
    assert '"ok": true' in receipt

    loaded = await asyncio.to_thread(goal_mode.load, TID)
    claim_id = loaded["completion_claim"]["id"]
    async with database.read() as conn:
        pending = await goals_repo.pending_claim(conn, created["goal_id"])
        assert pending is not None and pending["claim_id"] == claim_id and pending["state"] == "pending"
        raw_goal = await goals_repo.get(conn, created["goal_id"])
        assert "completion_claim" not in raw_goal["controller_json"]

    # Subsequent controller_json updates must not rewrite or drop the pending claim row via legacy sync.
    await asyncio.to_thread(goal_mode.update, TID, lambda g: g.__setitem__("turns", 1))
    async with database.read() as conn:
        assert await goals_repo.pending_claim(conn, created["goal_id"]) is not None

    res = await goal_verify.verify_and_apply_pending_claim(database, goal_id=created["goal_id"], workspace=tmp_path)
    assert res is not None and res.claim_state == "needs_user" and res.proposed_label == "complete"
    async with database.read() as conn:
        assert await goals_repo.pending_claim(conn, created["goal_id"]) is None
        history = await goals_repo.claims_for_goal(conn, created["goal_id"])
        assert len(history) == 1 and history[0]["state"] == "needs_user"


@pytest.mark.asyncio
async def test_sync_bridge_reads_ro_and_dispatches_writes_to_main_loop(tmp_path, monkeypatch):
    database = await _open_test_db(tmp_path, monkeypatch)
    loop = asyncio.get_running_loop()
    proc.register_main_loop(loop)
    try:
        caller_threads: list[int] = []
        real_save = goals_repo.save

        async def tracked_save(*args, **kwargs):
            caller_threads.append(threading.get_ident())
            return await real_save(*args, **kwargs)

        monkeypatch.setattr(goals_repo, "save", tracked_save)
        await asyncio.to_thread(goal_mode.create, TID, "Bridge objective")
        main_tid = threading.get_ident()
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
        assert caller_threads == [main_tid]

        async with database.write() as _tx:
            # While the main loop holds write(), read-only URI loads without touching main loop or deadlocking.
            loaded = await asyncio.to_thread(goal_mode.load, TID)
            assert loaded is not None and loaded["status"] == "paused"

        with pytest.raises(RuntimeError, match="main event loop|to_thread"):
            goal_mode.set_status(TID, "active")
    finally:
        proc.unregister_main_loop(loop)


@pytest.mark.asyncio
async def test_ended_goal_hides_from_load_but_visible_on_get(tmp_path, monkeypatch):
    database = await _open_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    created = await asyncio.to_thread(goal_mode.create, TID, "Finish work")
    async with database.write() as tx:
        await goals_repo.save(
            tx, created["goal_id"], created["rev"],
            {"status": "ended", "cause": None, "wait_kind": None, "active_since": None},
        )
    assert await asyncio.to_thread(goal_mode.load, TID) is None
    assert await asyncio.to_thread(goal_mode.is_active, TID) is False

    app = FastAPI()
    app.include_router(goal_router)
    resp = await asyncio.to_thread(lambda: TestClient(app).get(f"/threads/{TID}/goal"))
    assert resp.status_code == 200
    assert resp.json()["goal"]["status"] == "ended"
    assert "goal_id" not in resp.json()["goal"]

    new_goal = await asyncio.to_thread(goal_mode.create, TID, "Second goal")
    assert new_goal["goal_id"] != created["goal_id"] and new_goal["status"] == "active"


@pytest.mark.asyncio
async def test_stop_by_user_commits_or_rolls_back_in_single_transaction_and_cancels(tmp_path, monkeypatch):
    database = await _open_test_db(tmp_path, monkeypatch)
    created = await asyncio.to_thread(goal_mode.create, TID, "Long task")
    async with database.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-1", "thread_id": TID, "state": "working",
            "opened_by": "user", "user_message_id": "msg-1",
        })
    monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))

    # Mid-transaction failure must roll back BOTH agent_request and goal while still calling cancel_active.
    async def boom_save(*args, **kwargs):
        raise RuntimeError("mid-tx boom")

    with monkeypatch.context() as m:
        m.setattr(goals_repo, "save", boom_save)
        with thread_stop.run_scope(TID):
            ev = thread_stop._current_event.get()
            assert ev is not None and not ev.is_set()
            signalled = await thread_stop.stop_by_user(TID)
            assert signalled == 1 and ev.is_set()
    async with database.read() as conn:
        req = await agent_requests.get(conn, "req-1")
        goal_row = await goals_repo.get(conn, created["goal_id"])
    assert req["state"] == "working" and req["stopped_at"] is None
    assert goal_row["status"] == "active" and goal_row["cause"] is None

    await thread_stop.stop_by_user(TID)
    async with database.read() as conn:
        req = await agent_requests.get(conn, "req-1")
        goal_row = await goals_repo.get(conn, created["goal_id"])
    assert req["state"] == "stopped" and req["stopped_at"] is not None
    assert goal_row["status"] == "paused" and goal_row["cause"] == "stop"


@pytest.mark.asyncio
async def test_gwake_stop_workarounds_removed_and_blocked_by_stop_simplified(tmp_path, monkeypatch):
    database = await _open_test_db(tmp_path, monkeypatch)
    assert not hasattr(goal_mode, "_stopped_request_marker")
    assert not hasattr(goal_mode, "_replaces_stopped_request")
    assert not hasattr(request_state, "can_resume_goal")
    assert not hasattr(request_scope, "_replaces_stopped_request")
    assert not hasattr(goal_mode, "blocked_by_stop")
    assert not hasattr(goal_mode, "_supervise")
    assert not hasattr(request_state.OpenSegment, "resumed_at")

    async with database.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-stop", "thread_id": TID, "state": "stopped",
            "opened_by": "user", "user_message_id": "msg-stop", "stopped_at": isoformat_z(),
        })
    created = await asyncio.to_thread(goal_mode.create, TID, "Resume after stop")
    assert "resumed_at" not in created and "replaces_stopped" not in created
    paused = await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    assert "resumed_at" not in paused and paused["status"] == "paused"


@pytest.mark.asyncio
async def test_goal_writes_publish_event_on_commit_only(tmp_path, monkeypatch):
    await _open_test_db(tmp_path, monkeypatch)
    published: list[tuple[str, str]] = []
    monkeypatch.setattr(thread_events, "publish", lambda tid, topic: published.append((tid, topic)) or 1)

    await asyncio.to_thread(goal_mode.create, TID, "Publish test")
    await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    await asyncio.to_thread(goal_mode.update, TID, lambda _g: False)
    await asyncio.to_thread(goal_mode.delete, TID)
    assert published == [(TID, "goal"), (TID, "goal"), (TID, "goal")]

    published.clear()
    await asyncio.to_thread(goal_mode.create, TID, "Rollback test")
    published.clear()
    monkeypatch.setattr(goals_repo, "save", AsyncMock(side_effect=RuntimeError("db failure")))
    with pytest.raises(RuntimeError, match="db failure"):
        await asyncio.to_thread(goal_mode.set_status, TID, "paused", "user")
    assert published == []


def test_session_data_excludes_legacy_goals_file_store():
    assert all(fs.name != "goals" for fs in session_data.FILE_STORES)
    assert "agent/goal.py" not in session_data.STATE_DIR_USERS


@pytest.mark.asyncio
@pytest.mark.parametrize("closed_status", ["ended", "complete"])
async def test_open_goal_not_shadowed_by_older_closed_row_under_frozen_clock(
    tmp_path, monkeypatch, closed_status,
):
    database = await _open_test_db(tmp_path, monkeypatch)
    monkeypatch.setattr(goals_repo, "utcnow", lambda: "2027-01-15T08:00:00.000000Z")
    monkeypatch.setattr(goal_store, "utcnow", lambda: "2027-01-15T08:00:00.000000Z")
    monkeypatch.setattr(goal_mode, "available", lambda: False)
    monkeypatch.setattr(thread_stop, "session_exists", AsyncMock(return_value=True))

    monkeypatch.setattr(goal_store.uuid, "uuid4", lambda: SimpleNamespace(hex="f" * 32))
    first = await asyncio.to_thread(goal_mode.create, TID, "Old goal")
    async with database.write() as tx:
        await goals_repo.save(
            tx, first["goal_id"], first["rev"],
            {"status": closed_status, "cause": None, "wait_kind": None, "active_since": None},
        )
        await agent_requests.insert(tx, {
            "request_id": "req-shadow", "thread_id": TID, "state": "working",
            "opened_by": "user", "user_message_id": "msg-shadow",
        })

    monkeypatch.setattr(goal_store.uuid, "uuid4", lambda: SimpleNamespace(hex="0" * 32))
    second = await asyncio.to_thread(goal_mode.create, TID, "New active goal")
    assert second["goal_id"] == "0" * 32

    loaded = await asyncio.to_thread(goal_mode.load, TID)
    assert loaded is not None and loaded["goal_id"] == "0" * 32 and loaded["status"] == "active"

    latest = await asyncio.to_thread(goal_mode.load_latest, TID)
    assert latest is not None and latest["goal_id"] == "0" * 32 and latest["status"] == "active"

    pending = await asyncio.to_thread(goal_store.load_pending)
    assert [g["goal_id"] for g in pending] == ["0" * 32]

    updated = await asyncio.to_thread(goal_mode.update, TID, lambda g: g.__setitem__("turns", 4))
    assert updated is not None and updated["goal_id"] == "0" * 32 and updated["turns"] == 4

    await thread_stop.stop_by_user(TID)
    after_stop = await asyncio.to_thread(goal_mode.load, TID)
    assert after_stop is not None and after_stop["goal_id"] == "0" * 32
    assert after_stop["status"] == "paused"
    async with database.read() as conn:
        row = await goals_repo.get(conn, "0" * 32)
        assert row is not None and row["status"] == "paused" and row["cause"] == "stop"


_DRAIN_STEP_TIMEOUT_S = 5.0
_QUIESCE_TIMEOUT_S = 10.0


async def _cancel_and_gather(tasks: Iterable[asyncio.Task[object]], *, timeout: float = _DRAIN_STEP_TIMEOUT_S) -> None:
    items = list(tasks)
    for task in items:
        task.cancel()
    if not items:
        return
    try:
        await asyncio.wait_for(asyncio.gather(*items, return_exceptions=True), timeout=timeout)
    except TimeoutError as exc:
        raise TimeoutError(f"_cancel_and_gather timed out after {timeout}s waiting for {len(items)} task(s)") from exc


async def _wait_tasks_settle(loop: asyncio.AbstractEventLoop, *, cancel_first: bool) -> None:
    me = asyncio.current_task()
    for _ in range(5):
        others = [t for t in asyncio.all_tasks(loop) if t is not me and not t.done()]
        if not others:
            return
        # Avoid cancelling shielded aiosqlite rollbacks mid-flight so the worker never posts to a closed loop.
        if cancel_first and not any(t.cancelling() for t in others):
            await _cancel_and_gather(others)
            cancel_first = False
            continue
        _, stuck = await asyncio.wait(others, timeout=1.0)
        await _cancel_and_gather(stuck)


class _LoopThread:
    """Background event-loop thread that settles tasks and closes state_db on its own loop."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.stopped = threading.Event()
        self.drain_error: BaseException | None = None
        ready = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(ready,), daemon=True)
        self.thread.start()
        assert ready.wait(timeout=5.0)

    def _run(self, ready: threading.Event) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.call_soon(ready.set)
        try:
            self.loop.run_forever()
        finally:
            self.stopped.set()
            try:
                self.loop.run_until_complete(self._drain(cancel_first=True))
            except (TimeoutError, RuntimeError, OSError, sqlite3.Error) as exc:
                self.drain_error = exc
            finally:
                self.loop.close()

    async def _drain(self, *, cancel_first: bool) -> None:
        await _wait_tasks_settle(self.loop, cancel_first=cancel_first)
        try:
            await asyncio.wait_for(state_db.aclose_stores(), timeout=_DRAIN_STEP_TIMEOUT_S)
        except TimeoutError as exc:
            raise TimeoutError(
                f"_drain timed out after {_DRAIN_STEP_TIMEOUT_S}s in state_db.aclose_stores()"
            ) from exc

    def _run_quiesce(self) -> None:
        coro = self._drain(cancel_first=False)
        try:
            fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        except RuntimeError:
            coro.close()
            return
        deadline = time.monotonic() + _QUIESCE_TIMEOUT_S
        while not self.stopped.wait(timeout=0.05):
            if fut.done():
                fut.result()
                return
            if time.monotonic() >= deadline:
                fut.cancel()
                raise TimeoutError(f"_run_quiesce timed out after {_QUIESCE_TIMEOUT_S}s waiting for loop teardown")

    def stop(self, *, wait_tasks: bool = False) -> None:
        try:
            if wait_tasks and not self.stopped.is_set() and self.loop.is_running():
                self._run_quiesce()
        finally:
            if not self.stopped.is_set() and self.loop.is_running():
                with contextlib.suppress(RuntimeError):
                    self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=_QUIESCE_TIMEOUT_S + 2.0)
        if self.drain_error is not None:
            raise self.drain_error
        assert not self.thread.is_alive(), "loop thread did not stop before teardown"


def _run_in_daemon(fn, *, timeout: float = 5.0):
    box: list[tuple[bool, object]] = []

    def _target() -> None:
        try:
            box.append((True, fn()))
        except BaseException as exc:  # noqa: BLE001 — test helper captures worker exception
            box.append((False, exc))

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    worker.join(timeout=timeout)
    assert not worker.is_alive(), "worker thread hung past timeout"
    assert len(box) == 1
    ok, val = box[0]
    if not ok:
        assert isinstance(val, BaseException)
        raise val
    return val


def test_sync_bridge_rejects_sync_write_from_secondary_event_loop(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    runner = _LoopThread()
    proc.register_main_loop(runner.loop)
    try:
        async def _call_in_secondary_loop() -> None:
            goal_mode.create(TID, "Inside secondary loop")

        with pytest.raises(RuntimeError, match="event loop|to_thread"):
            _run_in_daemon(lambda: asyncio.run(_call_in_secondary_loop()))
    finally:
        proc.unregister_main_loop(runner.loop)
        runner.stop()


def test_sync_bridge_runs_database_lookup_on_main_loop(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    runner = _LoopThread()
    proc.register_main_loop(runner.loop)
    try:
        db_threads: list[int] = []
        real_database = goal_store._database

        def _tracked_database():
            db_threads.append(threading.get_ident())
            return real_database()

        monkeypatch.setattr(goal_store, "_database", _tracked_database)
        created = _run_in_daemon(lambda: goal_mode.create(TID, "Db lookup on main loop"))
        assert created is not None and db_threads == [runner.thread.ident]
    finally:
        proc.unregister_main_loop(runner.loop)
        runner.stop(wait_tasks=True)
    assert state_db._database is None


def test_sync_bridge_aborts_when_main_loop_stops_mid_write(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    runner = _LoopThread()
    proc.register_main_loop(runner.loop)
    try:
        async def _stalled_stop(*_args, **_kwargs):
            runner.loop.stop()
            await asyncio.Future()

        monkeypatch.setattr(goals_repo, "create", _stalled_stop)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError):
            _run_in_daemon(
                lambda: goal_mode.create("22222222-2222-2222-2222-222222222222", "Mid-stop"),
                timeout=5.0,
            )
        assert time.monotonic() - t0 < 2.5
    finally:
        proc.unregister_main_loop(runner.loop)
        runner.stop()
    assert state_db._database is None


@pytest.mark.timeout(120, method="thread")
def test_sync_bridge_times_out_when_main_loop_stalls(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    runner = _LoopThread()
    proc.register_main_loop(runner.loop)
    monkeypatch.setattr(goal_store, "SYNC_WRITE_TIMEOUT_S", 0.15)
    hang_entered = threading.Event()
    hang_cancelled = threading.Event()
    try:
        async def _hang(*_args, **_kwargs):
            hang_entered.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                hang_cancelled.set()
                raise

        monkeypatch.setattr(goals_repo, "create", _hang)
        with pytest.raises(TimeoutError):
            _run_in_daemon(
                lambda: goal_mode.create("33333333-3333-3333-3333-333333333333", "Hung write"),
                timeout=5.0,
            )
    finally:
        proc.unregister_main_loop(runner.loop)
        runner.stop(wait_tasks=True)
    assert state_db._database is None
    if hang_entered.is_set():
        assert hang_cancelled.is_set()


def test_sync_bridge_timeout_teardown_waits_for_aiosqlite_rollback_before_closing_loop(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    rollback_done = threading.Event()

    async def _delayed_rollback(self):
        fut = asyncio.get_running_loop().create_future()
        gate = threading.Event()
        timer = threading.Timer(0.05, gate.set)
        timer.daemon = True
        timer.start()

        def _run_rb():
            gate.wait(timeout=2.0)
            try:
                return self._conn.rollback()
            finally:
                rollback_done.set()

        self._tx.put_nowait((fut, _run_rb))
        return await fut

    monkeypatch.setattr(aiosqlite.Connection, "rollback", _delayed_rollback)
    runner = _LoopThread()
    proc.register_main_loop(runner.loop)
    monkeypatch.setattr(goal_store, "SYNC_WRITE_TIMEOUT_S", 0.15)
    hang_entered = threading.Event()
    try:
        async def _preopen() -> None:
            db = await goal_store._resolve_main_db(goal_store.db_path())
            await ensure_open(db)

        asyncio.run_coroutine_threadsafe(_preopen(), runner.loop).result(timeout=5.0)

        async def _hang(*_args, **_kwargs):
            hang_entered.set()
            await asyncio.Future()

        monkeypatch.setattr(goals_repo, "create", _hang)
        with pytest.raises(TimeoutError):
            _run_in_daemon(
                lambda: goal_mode.create("44444444-4444-4444-4444-444444444444", "Rollback race"),
                timeout=5.0,
            )
    finally:
        proc.unregister_main_loop(runner.loop)
        runner.stop(wait_tasks=True)
    assert state_db._database is None
    if hang_entered.is_set():
        assert rollback_done.is_set()


def test_sync_bridge_raises_after_registered_loop_closed_without_direct_fallback(tmp_path, monkeypatch):
    state_env(monkeypatch, tmp_path)
    calls: list[str] = []
    monkeypatch.setattr(goal_store, "Database", lambda *a, **k: calls.append("Database"))
    monkeypatch.setattr(goal_store, "_exec_transient", lambda *a, **k: calls.append("exec_transient"))
    monkeypatch.setattr(goal_store.asyncio, "run", lambda *a, **k: calls.append("asyncio.run"))

    closed_main = asyncio.new_event_loop()
    closed_main.close()
    proc.register_main_loop(closed_main)
    try:
        with pytest.raises(RuntimeError):
            goal_mode.create(TID, "Write after main loop closed")
        assert calls == []
    finally:
        proc.unregister_main_loop(closed_main)

    stopped_main = asyncio.new_event_loop()
    proc.register_main_loop(stopped_main)
    try:
        with pytest.raises(RuntimeError):
            goal_mode.create(TID, "Write while main loop stopped")
        assert calls == []
    finally:
        proc.unregister_main_loop(stopped_main)
        stopped_main.close()

    closed_test = asyncio.new_event_loop()
    closed_test.close()
    goal_store.register_loop(closed_test)
    try:
        with pytest.raises(RuntimeError):
            goal_mode.create(TID, "Write after test loop closed")
        assert calls == []
    finally:
        goal_store.unregister_loop(closed_test)


@pytest.mark.asyncio
async def test_create_replaces_closed_goal_without_legacy_inflight_or_wrapup_lock(tmp_path, monkeypatch):
    await _open_test_db(tmp_path, monkeypatch)
    await asyncio.to_thread(goal_mode.create, TID, "Completing goal")
    await asyncio.to_thread(goal_mode.set_status, TID, "complete", "done")
    assert "inflight" not in goal_state.CONTROLLER_OPTIONAL_KEYS
    assert "wrapup" not in goal_state.CONTROLLER_OPTIONAL_KEYS
    next_goal = await asyncio.to_thread(goal_mode.create, TID, "Clean replacement")
    assert next_goal["status"] == "active"


@pytest.mark.asyncio
async def test_ro_reads_and_is_demo_support_relative_state_dir(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir()
    threads = await make_thread_store(tmp_path)
    try:
        await threads.set_workspace(TID, str(tmp_path))
        await threads.mark_demo(TID, str(tmp_path))
    finally:
        await threads.close()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STUDIO_STATE_DIR", "state")
    created = await asyncio.to_thread(goal_mode.create, TID, "Relative state dir")
    assert created["status"] == "active"

    assert await asyncio.to_thread(goal_mode.is_demo, TID) is True
    loaded = await asyncio.to_thread(goal_mode.load, TID)
    assert loaded is not None and loaded["goal_id"] == created["goal_id"]
    latest = await asyncio.to_thread(goal_mode.load_latest, TID)
    assert latest is not None and latest["goal_id"] == created["goal_id"]
    assert [g["goal_id"] for g in await asyncio.to_thread(goal_store.load_pending)] == [created["goal_id"]]


@pytest.mark.asyncio
async def test_sync_bridge_write_works_inside_blockbuster_ctx_with_cold_shared_db(tmp_path, monkeypatch):
    from blockbuster import blockbuster_ctx

    state_env(monkeypatch, tmp_path)
    await state_db.aclose_stores()
    with blockbuster_ctx():
        created = await asyncio.to_thread(goal_mode.create, TID, "Blockbuster write")
        updated = await asyncio.to_thread(goal_mode.update, TID, lambda g: g.__setitem__("turns", 2))
    assert created["status"] == "active"
    assert updated is not None and updated["turns"] == 2
