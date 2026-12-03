"""Contract and attack tests for /thread-activity v2, /thread-events, and /activity-version."""
from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import socket
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from tests.api.conftest import _close_stores
from tests.helpers.state import state_env
from topdown_agent.agent import request_state
from topdown_agent.api import deps, thread_activity
from topdown_agent.common.timeutil import utcnow
from topdown_agent.db.bootstrap import ensure_open
from topdown_agent.repos import agent_requests, agent_segments, goals, wake_outbox
from topdown_agent.runtime import run_table, state_db, thread_events


@pytest.fixture
def activity_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """TestClient with isolated state DB and tool detection disabled."""
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    for getter in (
        deps.get_job_store,
        deps.get_artifact_store,
        deps.get_thread_store,
        deps.get_user_ops_log,
    ):
        getter.cache_clear()
    deps.clear_sweep_manager()

    from topdown_agent.api.app import app

    with TestClient(app) as client:
        yield client
    asyncio.run(_close_stores())


async def _seed_request(
    thread_id: str,
    request_id: str,
    *,
    state: str = "working",
    current_run_id: str | None = None,
    current_kind: str | None = None,
    current_started: str | None = None,
    last_exit: str | None = None,
    last_exit_code: str | None = None,
    stopped_at: str | None = None,
) -> None:
    db = state_db.get_job_store().database
    await ensure_open(db)
    async with db.write() as tx:
        await agent_requests.insert(tx, {
            "request_id": request_id, "thread_id": thread_id, "opened_by": "user",
            "user_message_id": f"msg-{request_id}", "state": state, "current_run_id": current_run_id,
            "current_segment_kind": current_kind, "current_segment_started_at": current_started,
            "last_exit": last_exit, "last_exit_code": last_exit_code, "stopped_at": stopped_at,
        })


async def _seed_segment(
    run_id: str,
    request_id: str,
    thread_id: str,
    *,
    kind: str = "user",
    exit_value: str = "reply_done",
    exit_code: str | None = None,
    started_at: str = "2026-11-23T01:00:00.000000Z",
    ended_at: str = "2026-11-23T01:00:05.000000Z",
) -> None:
    db = state_db.get_job_store().database
    await ensure_open(db)
    async with db.write() as tx:
        ok = await agent_segments.insert(tx, {
            "run_id": run_id, "request_id": request_id, "thread_id": thread_id,
            "segment_kind": kind, "segment_mode": "continue", "started_at": started_at,
            "ended_at": ended_at, "duration_ms": 5000, "exit": exit_value,
            "exit_code": exit_code, "app_version": "test",
        })
        assert ok


async def _seed_job_run(
    run_id: str,
    thread_id: str,
    *,
    kind: str = "bash",
    state: str = "RUNNING",
    request_id: str | None = None,
    notify: int = 1,
    error_code: str | None = None,
    submitted_at: str = "2026-11-23T01:00:00.000000Z",
    started_at: str | None = None,
    backgrounded_at: str | None = None,
    finished_at: str | None = None,
    metadata: dict[str, Any] | None = None,
    job_group_id: str | None = None,
) -> None:
    db = state_db.get_job_store().database
    await ensure_open(db)
    panel = "top-down" if kind == "workflow" else None
    gid = job_group_id or (f"grp-{run_id}" if kind == "workflow" else None)
    async with db.write() as tx:
        await tx.execute(
            "INSERT INTO runs (run_id, kind, thread_id, request_id, notify, job_group_id, panel, state, "
            "submitted_at, started_at, backgrounded_at, finished_at, error_code, metadata_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, kind, thread_id, request_id, notify, gid, panel, state,
                submitted_at, started_at, backgrounded_at, finished_at, error_code, json.dumps(metadata or {}),
            ),
        )


_REQUEST_STATE_CASES: list[tuple[str | None, str]] = [
    ("working", "running"),
    ("waiting_approval", "waiting_approval"),
    ("waiting_background", "waiting_background"),
    ("done", "ended"),
    ("stopped", "ended"),
    ("error", "ended"),
    ("waiting_user", "ended"),
    ("superseded", "ended"),
    (None, "ended"),
]

_SEGMENT_CAUSE_CASES: list[tuple[str | None, str | None, str | None]] = [
    ("reply_done", None, "model"),
    ("reply_done", "USER_HOOK_BLOCKED", "platform"),
    ("waiting_background", None, "model"),
    ("waiting_approval", None, "platform"),
    ("waiting_user", "ESCALATED", "platform"),
    ("limit", "STEP_BUDGET", "platform"),
    ("stopped", "USER_STOP", "user"),
    ("error", "LLM_RATE_LIMIT", "platform"),
    ("noop", "HISTORY_ONLY", "platform"),
    (None, None, None),
]


@pytest.mark.parametrize(("raw_state", "expected"), _REQUEST_STATE_CASES)
def test_request_state_mapping_covers_every_l1_state(raw_state: str | None, expected: str) -> None:
    covered = {s for s, _ in _REQUEST_STATE_CASES if s is not None}
    assert covered == {m.value for m in request_state.RequestState}
    assert thread_activity.map_request_state(raw_state) == expected


@pytest.mark.parametrize(("exit_value", "exit_code", "expected"), _SEGMENT_CAUSE_CASES)
def test_derive_segment_cause_matches_l1_table(
    exit_value: str | None, exit_code: str | None, expected: str | None,
) -> None:
    covered = {ev for ev, _, _ in _SEGMENT_CAUSE_CASES if ev is not None}
    assert {m.value for m in request_state.SegmentExit} <= covered
    assert thread_activity.derive_segment_cause(exit_value, exit_code) == expected


def test_thread_activity_without_thread_id_returns_version_and_null_focus(activity_client: TestClient) -> None:
    ver = thread_events.publish("t-any", "request")
    resp = activity_client.get("/thread-activity")
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] >= ver
    assert isinstance(body["now"], str) and body["now"].endswith("Z")
    assert body["threads"] == {}
    assert body["focus"] is None


def test_focus_for_thread_without_request_defaults_to_ended(activity_client: TestClient) -> None:
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-empty"})
    assert resp.status_code == 200
    focus = resp.json()["focus"]
    assert focus == {
        "thread_id": "t-empty",
        "state": "ended",
        "request_id": None,
        "segment": None,
        "active_run": None,
        "wake": {"pending": False, "job_ids": []},
        "jobs": [],
        "goal": None,
        "attention": None,
    }


def test_focus_in_progress_segment_uses_current_columns_and_next_seq(activity_client: TestClient) -> None:
    started = "2026-11-23T02:00:00.000000Z"
    assert activity_client.portal is not None
    activity_client.portal.call(
        lambda: _seed_request(
            "t-live",
            "req-live",
            state="working",
            current_run_id="lg-run-2",
            current_kind="wake",
            current_started=started,
        )
    )
    activity_client.portal.call(lambda: _seed_segment("lg-run-1", "req-live", "t-live", kind="user"))
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-live"})
    assert resp.status_code == 200
    focus = resp.json()["focus"]
    assert focus["state"] == "running"
    assert focus["request_id"] == "req-live"
    assert focus["active_run"] == {"run_id": "lg-run-2", "kind": "wake", "started_at": started}
    assert focus["segment"] == {
        "seq": 2,
        "run_id": "lg-run-2",
        "kind": "wake",
        "started_at": started,
        "ended_at": None,
        "exit": None,
        "exit_code": None,
        "cause": None,
    }
    assert focus["goal"] is None
    assert focus["attention"] is None


@pytest.mark.parametrize(
    ("req_state", "expected_state", "exit_value", "exit_code", "expected_cause"),
    [
        ("waiting_approval", "waiting_approval", "waiting_approval", None, "platform"),
        ("waiting_background", "waiting_background", "waiting_background", None, "model"),
        ("done", "ended", "reply_done", None, "model"),
        ("done", "ended", "reply_done", "USER_HOOK_BLOCKED", "platform"),
        ("stopped", "ended", "stopped", "USER_STOP", "user"),
        ("error", "ended", "error", "LLM_TIMEOUT", "platform"),
        ("waiting_user", "ended", "limit", "STEP_BUDGET", "platform"),
    ],
)
def test_focus_ended_segment_reads_latest_segment_and_derives_cause(
    activity_client: TestClient,
    req_state: str,
    expected_state: str,
    exit_value: str,
    exit_code: str | None,
    expected_cause: str,
) -> None:
    assert activity_client.portal is not None
    stopped_at = "2026-11-23T01:00:05.000000Z" if req_state == "stopped" else None

    async def _seed() -> None:
        await _seed_request(
            "t-seg",
            "req-seg",
            state=req_state,
            last_exit=exit_value,
            last_exit_code=exit_code,
            stopped_at=stopped_at,
        )
        await _seed_segment("run-1", "req-seg", "t-seg", kind="user", exit_value="waiting_background")
        await _seed_segment(
            "run-2",
            "req-seg",
            "t-seg",
            kind="wake",
            exit_value=exit_value,
            exit_code=exit_code,
        )

    activity_client.portal.call(_seed)
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-seg"})
    assert resp.status_code == 200
    focus = resp.json()["focus"]
    assert focus["state"] == expected_state
    assert focus["active_run"] is None
    assert focus["segment"] == {
        "seq": 2,
        "run_id": "run-2",
        "kind": "wake",
        "started_at": "2026-11-23T01:00:00.000000Z",
        "ended_at": "2026-11-23T01:00:05.000000Z",
        "exit": exit_value,
        "exit_code": exit_code,
        "cause": expected_cause,
    }


def test_focus_is_unaffected_by_since_delta_attack_a3(
    activity_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_threads(_request: Any, _graph_id: str) -> dict[str, dict[str, Any]]:
        return {"t-a3": {"status": "idle", "updated_at": "2026-10-01T00:00:00.000000Z"}}

    monkeypatch.setattr(thread_activity, "_langgraph_threads", _fake_threads)
    assert activity_client.portal is not None
    activity_client.portal.call(
        lambda: _seed_request("t-a3", "req-a3", state="done", last_exit="reply_done")
    )
    activity_client.portal.call(lambda: _seed_segment("run-a3", "req-a3", "t-a3"))

    resp = activity_client.get(
        "/thread-activity",
        params={"since": "2026-11-01T00:00:00Z", "thread_id": "t-a3"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "t-a3" not in body["threads"]
    assert body["focus"]["thread_id"] == "t-a3"
    assert body["focus"]["request_id"] == "req-a3"
    assert body["focus"]["done_at"] == "2026-10-01T00:00:00.000000Z"


def test_focus_wake_reads_undelivered_outbox_rows_including_backoff(activity_client: TestClient) -> None:
    assert activity_client.portal is not None

    async def _seed() -> None:
        db = state_db.get_job_store().database
        await _seed_request("t-wake", "req-wake", state="waiting_background")
        await _seed_job_run("job-w1", "t-wake", state="COMPLETED", request_id="req-wake")
        async with db.write() as tx:
            await wake_outbox.enqueue(
                tx,
                notice_id="job-w1-a1-final",
                thread_id="t-wake",
                event="final",
                request_id="req-wake",
                run_id="job-w1",
            )
            await wake_outbox.retry(tx, "job-w1-a1-final", base_delay_seconds=300, max_delay_seconds=300)

    activity_client.portal.call(_seed)
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-wake"})
    assert resp.status_code == 200
    assert resp.json()["focus"]["wake"] == {"pending": True, "job_ids": ["job-w1"]}


def test_list_thread_jobs_filters_scopes_limits_and_sanitizes_labels(activity_client: TestClient) -> None:
    assert activity_client.portal is not None

    async def _seed() -> None:
        await _seed_request("t-jobs", "req-old", state="superseded")
        await _seed_request("t-jobs", "req-cur", state="waiting_background")
        await _seed_job_run(
            "old-active",
            "t-jobs",
            kind="autosearch",
            state="INTERRUPTED",
            request_id="req-old",
            notify=0,
            error_code="BACKEND_SHUTDOWN",
            submitted_at="2026-11-23T00:00:01.000000Z",
            metadata={"name": "AutoSearch Sweep"},
        )
        await _seed_job_run(
            "old-final-excluded",
            "t-jobs",
            kind="bash",
            state="COMPLETED",
            request_id="req-old",
            submitted_at="2026-11-23T00:00:02.000000Z",
        )
        await _seed_job_run(
            "cur-leaky",
            "t-jobs",
            kind="conversion",
            state="RUNNING",
            request_id="req-cur",
            submitted_at="2026-11-23T00:00:03.000000Z",
            started_at="2026-11-23T00:00:04.000000Z",
            backgrounded_at="2026-11-23T00:02:04.000000Z",
            metadata={"name": "/secret/MARKER/file.raw", "output_dir": "/secret/MARKER/out"},
        )
        await _seed_job_run(
            "cur-sub",
            "t-jobs",
            kind="subagent",
            state="COMPLETED",
            request_id="req-cur",
            submitted_at="2026-11-23T00:00:05.000000Z",
            finished_at="2026-11-23T00:03:00.000000Z",
            metadata={"label": "toppic-toolpack"},
        )
        for idx in range(20):
            await _seed_job_run(
                f"cur-extra-{idx:02d}",
                "t-jobs",
                kind="workflow",
                state="FAILED",
                request_id="req-cur",
                submitted_at=f"2026-11-23T00:01:{idx:02d}.000000Z",
                finished_at=f"2026-11-23T00:02:{idx:02d}.000000Z",
            )

    activity_client.portal.call(_seed)
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-jobs"})
    assert resp.status_code == 200
    jobs = resp.json()["focus"]["jobs"]
    assert len(jobs) == 20
    ids = [j["id"] for j in jobs]
    assert "old-final-excluded" not in ids
    assert {"old-active", "cur-leaky", "cur-sub"} <= set(ids)
    assert all("finished_at" not in j for j in jobs)
    by_id = {j["id"]: j for j in jobs}
    assert by_id["old-active"]["will_wake"] is False
    assert by_id["old-active"]["request_id"] == "req-old"
    assert by_id["old-active"]["ended_at"] is None
    assert by_id["old-active"]["label"] == "AutoSearch Sweep"
    assert "output_dir" not in by_id["cur-leaky"]
    assert "MARKER" not in by_id["cur-leaky"]["label"]
    assert by_id["cur-leaky"]["request_id"] == "req-cur"
    assert by_id["cur-leaky"]["backgrounded_at"] == "2026-11-23T00:02:04.000000Z"
    assert by_id["cur-leaky"]["ended_at"] is None
    assert by_id["cur-sub"]["ended_at"] == "2026-11-23T00:03:00.000000Z"
    assert by_id["cur-sub"]["request_id"] == "req-cur"


def test_list_thread_jobs_accepts_all_kinds_and_states(activity_client: TestClient) -> None:
    assert activity_client.portal is not None

    async def _seed_and_read() -> list[dict[str, Any]]:
        await _seed_request("t-all", "req-all", state="waiting_background")
        pairs = [
            ("j1", "workflow", "QUEUED"),
            ("j2", "bash", "RUNNING"),
            ("j3", "conversion", "CANCEL_REQUESTED"),
            ("j4", "autosearch", "NEEDS_DECISION"),
            ("j5", "subagent", "INTERRUPTED"),
            ("j6", "bash", "COMPLETED"),
            ("j7", "conversion", "FAILED"),
            ("j8", "subagent", "CANCELLED"),
        ]
        for idx, (rid, kind, st) in enumerate(pairs):
            await _seed_job_run(
                rid,
                "t-all",
                kind=kind,
                state=st,
                request_id="req-all",
                submitted_at=f"2026-11-23T00:00:{idx:02d}.000000Z",
            )
        db = state_db.get_job_store().database
        async with db.read() as conn:
            return await run_table.list_thread_jobs(conn, "t-all", request_id="req-all")

    jobs = activity_client.portal.call(_seed_and_read)
    assert all("finished_at" not in j and "ended_at" in j for j in jobs)
    assert {(j["id"], j["kind"], j["state"], j["request_id"]) for j in jobs} == {
        ("j1", "workflow", "QUEUED", "req-all"),
        ("j2", "bash", "RUNNING", "req-all"),
        ("j3", "conversion", "CANCEL_REQUESTED", "req-all"),
        ("j4", "autosearch", "NEEDS_DECISION", "req-all"),
        ("j5", "subagent", "INTERRUPTED", "req-all"),
        ("j6", "bash", "COMPLETED", "req-all"),
        ("j7", "conversion", "FAILED", "req-all"),
        ("j8", "subagent", "CANCELLED", "req-all"),
    }


def test_activity_version_reads_counter_without_database_access(
    activity_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _no_db() -> Any:
        raise AssertionError("/activity-version must not touch the database")

    with monkeypatch.context() as mp:
        mp.setattr(state_db, "get_job_store", _no_db)
        mp.setattr(deps, "get_job_store", _no_db)
        before = activity_client.get("/activity-version")
        assert before.status_code == 200
        v1 = before.json()["version"]
        assert isinstance(before.json()["now"], str)
        v2 = thread_events.publish("t-counter", "wake")
        after = activity_client.get("/activity-version")
        assert after.status_code == 200
        assert after.json()["version"] == v2 > v1


@pytest.mark.parametrize("path", ["/thread-activity", "/thread-events"])
def test_bad_identifiers_rejected_with_400(activity_client: TestClient, path: str) -> None:
    resp = activity_client.get(path, params={"graph_id": "../bad"})
    assert resp.status_code == 400
    if path == "/thread-activity":
        resp_tid = activity_client.get(path, params={"thread_id": "../bad"})
        assert resp_tid.status_code == 400


async def _run_sse_server(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    return server, task, f"http://127.0.0.1:{port}"


async def _next_sse_data(lines: Any, max_lines: int = 10) -> dict[str, Any] | None:
    for _ in range(max_lines):
        line = await asyncio.wait_for(anext(lines), timeout=1.0)
        if line.startswith("data: "):
            return json.loads(line[6:])
    return None


async def _wait_for_heartbeat(lines: Any) -> bool:
    for _ in range(10):
        line = await asyncio.wait_for(anext(lines), timeout=1.0)
        if line == "event: heartbeat":
            data_line = await asyncio.wait_for(anext(lines), timeout=1.0)
            return data_line == "data: {}"
    return False


async def _consume_until_gap(lines: Any, start_ver: int) -> bool:
    last_ver = start_ver
    for _ in range(270):
        line = await asyncio.wait_for(anext(lines), timeout=1.0)
        if not line.startswith("data: "):
            continue
        item = json.loads(line[6:])
        assert item["version"] > last_ver
        last_ver = item["version"]
        if item.get("gap") is True:
            return True
    return False


async def test_sse_stream_sends_initial_version_events_heartbeat_and_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    api_events = importlib.import_module("topdown_agent.api.thread_events")
    monkeypatch.setattr(api_events, "HEARTBEAT_INTERVAL_SECONDS", 0.05)

    from topdown_agent.api.app import app

    server, task, base_url = await _run_sse_server(app)
    try:
        async with (
            httpx.AsyncClient(base_url=base_url, trust_env=False) as client,
            client.stream("GET", "/thread-events?graph_id=agent") as resp,
        ):
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers.get("cache-control") == "no-cache"
            assert resp.headers.get("x-accel-buffering") == "no"
            lines = resp.aiter_lines()

            init_payload = await _next_sse_data(lines, max_lines=1)
            assert init_payload is not None and isinstance(init_payload["version"], int)

            # Named heartbeat event arrives while bus is idle (Attack A7).
            assert await _wait_for_heartbeat(lines)

            # Published event arrives promptly with exact fields.
            published_ver = thread_events.publish("t-sse", "wake")
            ev_payload = await _next_sse_data(lines)
            assert ev_payload == {"version": published_ver, "thread_id": "t-sse", "topic": "wake"}

            # Overflowing the 256-item subscriber queue marks gap=True (Attack A9).
            for i in range(260):
                thread_events.publish(f"t-gap-{i}", "jobs")
            assert await _consume_until_gap(lines, published_ver)
    finally:
        server.should_exit = True
        await task
        await _close_stores()


async def _seed_a8_state(db: Any) -> None:
    async with db.write() as tx:
        await agent_requests.insert(
            tx,
            {
                "request_id": "req-a8",
                "thread_id": "t-a8",
                "opened_by": "user",
                "user_message_id": "msg-a8",
                "state": "working",
            },
        )
        await run_table.insert_run(
            tx,
            run_id="run-a8",
            job_group_id="grp-a8",
            thread_id="t-a8",
            panel="top-down",
            tab_id="tab-1",
            plan={},
            request_id="req-a8",
        )
        await wake_outbox.enqueue(
            tx,
            notice_id="run-a8-a1-final",
            thread_id="t-a8",
            event="final",
            request_id="req-a8",
            run_id="run-a8",
        )


def _abort_transition(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("abort before commit")


async def test_no_event_emitted_when_exception_precedes_commit_attack_a8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "state" / "a8.db"
    from topdown_agent.agent import wake_delivery
    from topdown_agent.db.bootstrap import open_state
    from topdown_agent.runtime.store import JobStore

    async with await open_state(db_path.parent) as db:
        store = JobStore(db)
        await _seed_a8_state(db)
        async with contextlib.aclosing(thread_events.subscribe()) as sub:
            with monkeypatch.context() as mp, pytest.raises(RuntimeError, match="abort before commit"):
                mp.setattr(run_table, "apply_transition", _abort_transition)
                await store.transition_run(run_id="run-a8", to="RUNNING")
            with monkeypatch.context() as mp, pytest.raises(RuntimeError, match="abort before commit"):
                mp.setattr(wake_outbox, "mark_delivered", _abort_transition)
                await wake_delivery._mark_delivered_and_publish(db, "run-a8-a1-final", "t-a8", "run")

            with pytest.raises(TimeoutError):
                await asyncio.wait_for(anext(sub), timeout=0.05)

            assert await store.transition_run(run_id="run-a8", to="RUNNING")
            ev = await asyncio.wait_for(anext(sub), timeout=1.0)
            assert ev.thread_id == "t-a8"
            assert ev.topic == "jobs"
            row = await store.get_run(run_id="run-a8")
            assert row is not None and row["state"] == "RUNNING"


def test_t5_mutation_catches_broken_state_or_cause_mapping() -> None:
    # Verify mapping constants do not collapse distinct terminal causes or active states.
    assert thread_activity.map_request_state(request_state.RequestState.WORKING) == "running"
    assert thread_activity.map_request_state(request_state.RequestState.DONE) == "ended"
    assert thread_activity.derive_segment_cause("stopped", "USER_STOP") == "user"
    assert thread_activity.derive_segment_cause("reply_done", "USER_HOOK_BLOCKED") == "platform"


def test_focus_includes_jobs_last_and_autosearch_last(
    activity_client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_threads(_request: Any, _graph_id: str) -> dict[str, dict[str, Any]]:
        return {"t-last": {"status": "idle", "updated_at": "2026-11-23T01:00:00.000000Z"}}

    class _FakeSweepManager:
        async def thread_activity(self) -> dict[str, dict[str, Any]]:
            return {"t-last": {"last_state": "COMPLETED", "finished_at": "2026-11-23T02:00:00.000000Z"}}

    async def _fake_sweep_manager() -> _FakeSweepManager:
        return _FakeSweepManager()

    monkeypatch.setattr(thread_activity, "_langgraph_threads", _fake_threads)
    monkeypatch.setattr(thread_activity, "get_sweep_manager", _fake_sweep_manager)
    assert activity_client.portal is not None

    async def _seed() -> None:
        from tests.helpers.state import seed_thread
        from topdown_agent.runtime.models import NodeFact

        store = deps.get_job_store()
        await store.initialize()
        ws = await seed_thread(store, "t-last")
        await _seed_request("t-last", "req-last", state="done", last_exit="reply_done")
        await store.ensure_lineage_root("r-last", str(ws / "a.raw"), thread_id="t-last")
        await store.insert_node(
            NodeFact(
                node_id="n-last",
                root_id="r-last",
                parent_node_id=None,
                job_group_id=None,
                tool="topfd",
                params={},
                status="FAILED",
                inputs=[],
            )
        )
        async with store.transaction() as db:
            await db.execute(
                "UPDATE nodes SET finished_at = ? WHERE node_id = 'n-last'",
                ("2026-11-23T01:30:00.000000Z",),
            )

    activity_client.portal.call(_seed)
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-last"})
    assert resp.status_code == 200
    focus = resp.json()["focus"]
    assert focus["jobs_last"] == "FAILED"
    assert focus["autosearch_last"] == "COMPLETED"
    assert focus["done_at"] == "2026-11-23T02:00:00.000000Z"


async def _wait_for_subscriber_count(expected: int) -> None:
    for _ in range(100):
        if len(thread_events._subscribers) == expected:
            return
        await asyncio.sleep(0.01)
    assert len(thread_events._subscribers) == expected


def _sse_stream_tasks() -> list[asyncio.Task[Any]]:
    return [t for t in asyncio.all_tasks() if not t.done() and "_event_stream" in repr(t.get_coro())]


async def test_sse_max_subscribers_returns_503_and_disconnect_releases_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert thread_events.MAX_SUBSCRIBERS == 64
    monkeypatch.setattr(thread_events, "MAX_SUBSCRIBERS", 2)
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    base_subs = len(thread_events._subscribers)
    assert _sse_stream_tasks() == []

    from topdown_agent.api.app import app

    server, task, base_url = await _run_sse_server(app)
    try:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
            async with (
                client.stream("GET", "/thread-events") as s1,
                client.stream("GET", "/thread-events") as s2,
            ):
                assert s1.status_code == 200 and s2.status_code == 200
                assert await _next_sse_data(s1.aiter_lines(), max_lines=1) is not None
                assert await _next_sse_data(s2.aiter_lines(), max_lines=1) is not None
                assert len(thread_events._subscribers) == base_subs + 2

                over = await client.get("/thread-events")
                assert over.status_code == 503
                assert int(over.headers["retry-after"]) >= 1
                assert len(thread_events._subscribers) == base_subs + 2

            await _wait_for_subscriber_count(base_subs)
            assert _sse_stream_tasks() == []
            async with client.stream("GET", "/thread-events") as s3:
                assert s3.status_code == 200
                assert await _next_sse_data(s3.aiter_lines(), max_lines=1) is not None
        await _wait_for_subscriber_count(base_subs)
        assert _sse_stream_tasks() == []
    finally:
        server.should_exit = True
        await task
        await _close_stores()


async def _collect_sse_events(lines: Any, count: int) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    while len(collected) < count:
        ev = await _next_sse_data(lines, max_lines=20)
        assert ev is not None
        collected.append(ev)
    return collected


async def test_slow_sse_consumer_emits_gap_without_blocking_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")

    from topdown_agent.api.app import app

    server, task, base_url = await _run_sse_server(app)
    try:
        async with (
            contextlib.aclosing(thread_events.subscribe()) as slow_sub,
            httpx.AsyncClient(base_url=base_url, trust_env=False) as client,
            client.stream("GET", "/thread-events") as fast_resp,
        ):
            lines = fast_resp.aiter_lines()
            assert await _next_sse_data(lines, max_lines=1) is not None

            published: list[int] = []
            for _ in range(2):
                batch = [thread_events.publish(f"t-slow-{i % 4}", "jobs") for i in range(150)]
                published.extend(batch)
                got = await asyncio.wait_for(_collect_sse_events(lines, 150), timeout=2.0)
                assert [item["version"] for item in got] == batch
                assert all(not item.get("gap") for item in got)

            slow_events = [await asyncio.wait_for(anext(slow_sub), timeout=1.0) for _ in range(256)]
            assert [ev.version for ev in slow_events] == published[-256:]
            assert slow_events[0].gap is True
            assert all(not ev.gap for ev in slow_events[1:])
    finally:
        server.should_exit = True
        await task
        await _close_stores()


async def test_sse_and_version_endpoints_require_desktop_token_401(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setenv("STUDIO_DESKTOP_TOKEN", "secret-desktop-token")
    base_subs = len(thread_events._subscribers)

    from topdown_agent.api.app import app

    server, task, base_url = await _run_sse_server(app)
    try:
        async with httpx.AsyncClient(base_url=base_url, trust_env=False) as client:
            for path in ("/thread-events", "/activity-version"):
                assert (await client.get(path)).status_code == 401
                assert (await client.get(path, headers={"X-Topdown-Token": "wrong"})).status_code == 401
            assert len(thread_events._subscribers) == base_subs

            authed_ver = await client.get("/activity-version", headers={"X-Topdown-Token": "secret-desktop-token"})
            assert authed_ver.status_code == 200
            async with client.stream(
                "GET", "/thread-events", headers={"X-Topdown-Token": "secret-desktop-token"},
            ) as sse_resp:
                assert sse_resp.status_code == 200
                assert await _next_sse_data(sse_resp.aiter_lines(), max_lines=1) is not None
    finally:
        server.should_exit = True
        await task
        await _close_stores()


async def _run_a8_request_checks(scope: Any, sub: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from uuid import UUID

    bad_id = "00000000-0000-0000-0000-00000000a801"
    with monkeypatch.context() as mp, pytest.raises(RuntimeError, match="abort before commit"):
        mp.setattr(agent_requests, "transition", _abort_transition)
        await scope.on_chain_start(
            None,
            {"messages": [{"role": "user", "content": "hi", "id": "m-a8-bad"}]},
            run_id=UUID(bad_id),
            parent_run_id=None,
            metadata={"thread_id": "t-req-a8"},
            name="agent",
        )
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(sub), timeout=0.05)

    ok_id = "00000000-0000-0000-0000-00000000a802"
    await scope.on_chain_start(
        None,
        {"messages": [{"role": "user", "content": "hi", "id": "m-a8-ok"}]},
        run_id=UUID(ok_id),
        parent_run_id=None,
        metadata={"thread_id": "t-req-a8"},
        name="agent",
    )
    ev = await asyncio.wait_for(anext(sub), timeout=1.0)
    assert (ev.thread_id, ev.topic) == ("t-req-a8", "request")
    with monkeypatch.context() as mp, pytest.raises(RuntimeError, match="abort before commit"):
        mp.setattr(agent_requests, "transition", _abort_transition)
        await scope.on_chain_end(None, run_id=UUID(ok_id), parent_run_id=None)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(anext(sub), timeout=0.05)


async def test_agent_request_no_event_when_exception_precedes_commit_attack_a8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent.request_scope import RequestScope, segments
    from topdown_agent.db.bootstrap import open_state

    state_env(monkeypatch, tmp_path).mkdir(parents=True, exist_ok=True)
    async with await open_state(tmp_path / "state") as db, contextlib.aclosing(thread_events.subscribe()) as sub:
        scope = RequestScope("agent", db)
        try:
            await _run_a8_request_checks(scope, sub, monkeypatch)
        finally:
            seg = segments.find("00000000-0000-0000-0000-00000000a802")
            if seg is not None:
                segments.remove(seg)


def test_focus_goal_reflects_latest_status_and_rev(activity_client: TestClient) -> None:
    assert activity_client.portal is not None
    thread_id = "t-goal-focus"

    async def _seed_initial() -> None:
        db = state_db.get_job_store().database
        await ensure_open(db)
        async with db.write() as tx:
            await goals.create(
                tx,
                {
                    "goal_id": "goal-1",
                    "thread_id": thread_id,
                    "objective": "Compare runs",
                    "status": "active",
                    "active_since": utcnow(),
                },
            )

    activity_client.portal.call(_seed_initial)
    first = activity_client.get("/thread-activity", params={"thread_id": thread_id})
    assert first.status_code == 200
    assert first.json()["focus"]["goal"] == {"status": "active", "version": "0"}

    async def _pause_then_end(status_update: dict[str, str | None], expect_rev: int) -> None:
        db = state_db.get_job_store().database
        async with db.write() as tx:
            row = await goals.save(tx, "goal-1", expect_rev, status_update)
            assert row is not None

    activity_client.portal.call(
        lambda: _pause_then_end({"status": "paused", "cause": "user", "active_since": None}, 0),
    )
    paused = activity_client.get("/thread-activity", params={"thread_id": thread_id})
    assert paused.json()["focus"]["goal"] == {"status": "paused", "version": "1"}

    activity_client.portal.call(
        lambda: _pause_then_end({"status": "ended", "cause": None, "active_since": None}, 1),
    )
    ended = activity_client.get("/thread-activity", params={"thread_id": thread_id})
    assert ended.json()["focus"]["goal"] == {"status": "ended", "version": "2"}

    async def _create_second_active() -> None:
        db = state_db.get_job_store().database
        async with db.write() as tx:
            await goals.create(
                tx,
                {
                    "goal_id": "goal-2",
                    "thread_id": thread_id,
                    "objective": "Follow-up goal",
                    "status": "active",
                    "active_since": utcnow(),
                },
            )

    activity_client.portal.call(_create_second_active)
    reopened = activity_client.get("/thread-activity", params={"thread_id": thread_id})
    assert reopened.json()["focus"]["goal"] == {"status": "active", "version": "0"}


def test_focus_attention_exposes_payload_and_strips_internal_prompted(activity_client: TestClient) -> None:
    from topdown_agent.agent import anomaly, request_scope
    from topdown_agent.obs.segment_row import SegmentCounters, SegmentOutcome

    assert activity_client.portal is not None
    t0 = datetime(2026, 11, 23, 10, 0, tzinfo=UTC)

    async def _seed_eval() -> None:
        await _seed_request("t-att", "req-att-1", state="working")
        db, counters = state_db.get_job_store().database, SegmentCounters()
        for _ in range(4):
            counters.add_tool_receipt("read_file", {"file_path": "/ws/a.tsv"}, ok=True, error_code=None, failed=False)
        seg = request_scope.Segment(
            "t-att", "run-att", request_state.SegmentKind.USER, "continue",
            request_id="req-att-1", started_at=t0, counters=counters, database=db,
        )
        await anomaly.evaluate_batch(seg, now=t0)

    async def _next_req() -> None:
        ev = request_state.SegmentEnded(SegmentOutcome(request_state.SegmentExit.REPLY_DONE), "2026-11-23T10:01:00Z")
        async with state_db.get_job_store().database.write() as tx:
            req = await agent_requests.get(tx, "req-att-1")
            assert req is not None
            await agent_requests.transition(tx, "req-att-1", ev, expect_rev=req["rev"])
        await _seed_request("t-att", "req-att-2", state="working")

    activity_client.portal.call(_seed_eval)
    att = activity_client.get("/thread-activity", params={"thread_id": "t-att"}).json()["focus"]["attention"]
    assert att is not None and att["source"] == "chat" and att["kind"] == "repeated_call"
    assert att["facts"] == {"value": 4, "threshold": 4} and att["actions"] == ["dismiss", "stop"]
    assert "prompted" not in att
    activity_client.portal.call(_next_req)
    assert activity_client.get("/thread-activity", params={"thread_id": "t-att"}).json()["focus"]["attention"] is None


@pytest.mark.parametrize("raw_attention", [
    None, "", "   ", "{not-json", "null", "[]", '"text"', "{}",
    '{"prompted": {"repeated_call": 4}}', '{"id": "", "kind": "repeated_call"}', '{"id": "att-x", "kind": ""}',
])
def test_focus_attention_returns_none_for_empty_or_invalid_json(
    activity_client: TestClient, monkeypatch: pytest.MonkeyPatch, raw_attention: str | None,
) -> None:
    async def _fake_latest(_conn: Any, thread_id: str) -> dict[str, Any]:
        return {
            "request_id": "req-bad-att", "thread_id": thread_id, "state": "working",
            "current_run_id": None, "current_segment_kind": None, "current_segment_started_at": None,
            "attention_json": raw_attention,
        }

    monkeypatch.setattr(agent_requests, "latest", _fake_latest)
    resp = activity_client.get("/thread-activity", params={"thread_id": "t-bad-att"})
    assert resp.status_code == 200 and resp.json()["focus"]["attention"] is None
