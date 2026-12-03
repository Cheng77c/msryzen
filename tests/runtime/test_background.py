"""L3-S4b tests: background wrapper, bash takeover, B1-B8 attacks, S4 acceptances, and E1/E3/E5."""
from __future__ import annotations

import asyncio
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import psutil
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.tools import bash_ops
from topdown_agent.config import settings
from topdown_agent.runtime import job_manager, run_table, task_lifecycle
from topdown_agent.runtime.background import BackgroundReceipt, Finished, ToolCtx, WaitPolicy, run_or_background
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import sandbox
from topdown_agent.workspace import layout

requires_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


class FakeJob:
    """Controllable fake Job matching L2 6.5 interface."""

    def __init__(
        self, job_id: str = "job-1", *, kind: str = "workflow", log_path: str = ".msryzen/runs/job-1/output.log",
        delay_s: float = 0.0, result: object = "ok", fail: BaseException | None = None,
    ) -> None:
        self.id, self.kind, self.log_path = job_id, kind, log_path
        self._delay_s, self._result, self._fail = delay_s, result, fail
        self._release = asyncio.Event()
        self.adopted, self.cancelled, self.progress_calls = False, False, 0

    def release(self) -> None: self._release.set()

    async def done(self) -> object:
        if self._delay_s > 0:
            try:
                await asyncio.wait_for(self._release.wait(), timeout=self._delay_s)
            except TimeoutError:
                pass
        else:
            await self._release.wait()
        if self.cancelled:
            return {"status": "cancelled"}
        if self._fail is not None:
            raise self._fail
        return self._result

    def progress(self) -> dict[str, object]:
        self.progress_calls += 1
        return {"fraction": 0.5, "message": f"tick-{self.progress_calls}", "updated_at": "2026-01-01T00:00:00Z"}

    async def cancel(self) -> None: self.cancelled = True; self._release.set()
    async def adopt(self) -> None: self.adopted = True


@pytest.fixture(autouse=True)
def _isolate_state_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STUDIO_STATE_DIR", str(tmp_path / "_isolated_state"))


@pytest_asyncio.fixture
async def bg_store(tmp_path: Path):
    st = await make_job_store(tmp_path)
    try:
        yield st
    finally:
        await st.close()


async def _seed_request(store, thread_id: str, request_id: str, state: str = "working") -> None:
    await seed_thread(store, thread_id)
    now = "2026-01-01T00:00:00.000000Z"
    async with store.transaction() as db:
        await db.execute(
            "INSERT INTO agent_request (request_id,thread_id,opened_by,user_message_id,state,created_at,updated_at)"
            " VALUES (?, ?, 'user', ?, ?, ?, ?)",
            (request_id, thread_id, f"msg-{request_id}", state, now, now),
        )


def _ctx(thread_id: str = "th-bg", request_id: str = "req-bg", tc: str = "tc-1") -> ToolCtx:
    return ToolCtx(thread_id=thread_id, request_id=request_id, segment_id="seg-1", tool_call_id=tc)


async def _wait_run_state(store, run_id: str, states: set[str], timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if (row := await store.get_run(run_id=run_id)) is not None and row["state"] in states:
            return row
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not enter {states}")


async def _outbox_rows(store, thread_id: str) -> list[dict]:
    sql = "SELECT * FROM wake_outbox WHERE thread_id = ? ORDER BY created_at"
    async with store.read() as db, db.execute(sql, (thread_id,)) as cur:
        return [dict(r) for r in await cur.fetchall()]


def _token_pids(token: str, *, children_only: bool = False) -> list[int]:
    it = psutil.Process().children(recursive=True) if children_only else psutil.process_iter(["pid", "cmdline"])
    pids: list[int] = []
    for proc in it:
        try:
            cmd = " ".join(proc.cmdline() if children_only else (proc.info.get("cmdline") or ()))
            if token in cmd and proc.status() != psutil.STATUS_ZOMBIE:
                pids.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return pids


async def _wait_token_gone(token: str, timeout: float = 3.0) -> list[int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _token_pids(token):
        await asyncio.sleep(0.02)
    return _token_pids(token)


async def _wait_file(path: Path, timeout: float = 5.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and (txt := path.read_text(encoding="utf-8")):
            return txt
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {path}")


def _cleanup_tokens(*tokens: str) -> None:
    for pid in [p for tok in tokens for p in _token_pids(tok)]:
        try:
            os.kill(pid, signal.SIGKILL)
        except (psutil.NoSuchProcess, ProcessLookupError, PermissionError):
            pass


def _sleep_ready_cmd(ready: Path, tok: str, use_sys: bool = False) -> str:
    py = sys.executable if use_sys else "python3"
    return (f"{py} -c 'import os,pathlib,time; "
            f"pathlib.Path({json.dumps(str(ready))}).write_text(str(os.getpid())); time.sleep(60)' {tok}")


async def _prep_sandbox_ws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store=None, tid: str | None = None,
    rid: str | None = None, profile: str = "sandbox",
) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("STUDIO_SANDBOX_PROFILE", profile)
    if store is not None:
        monkeypatch.setattr("topdown_agent.runtime.state_db.get_job_store", lambda: store)
        if tid and rid:
            await _seed_request(store, tid, rid)
    return ws


def _jm(ws: Path, store):
    return job_manager.JobManager(SimpleNamespace(), ws, store, LineageStore())


def _result_json(ws: Path, run_id: str) -> dict:
    return json.loads((layout.run_dir(ws, run_id) / "result.json").read_text("utf-8"))


def _make_bash_tool(ws: Path):
    adapter = SimpleNamespace(_workspace_root=str(ws), get_workspace_for_thread=AsyncMock(return_value=None))
    return bash_ops.build_bash_tools(adapter)[0]


async def _run_bash(
    ws: Path, cmd: str, store, *, tid: str, rid: str, tc: str, mode: str = "background_now", thresh: float = 30.0,
) -> Finished | BackgroundReceipt:
    return await run_or_background(
        lambda: bash_ops.start_bash_job(cmd, workspace=str(ws), thread_id=tid or None, store=store),
        WaitPolicy(mode=mode, threshold_s=thresh), ctx=_ctx(tid, rid, tc), store=store, wake_available=lambda: True,
    )


async def _run_fake(
    job: FakeJob, *, store=None, tid: str = "th-bg", rid: str = "req-bg", tc: str = "tc-1",
    mode: str = "auto", thresh: float = 0.05, exec_to: float | None = None, wake: bool = True,
) -> Finished | BackgroundReceipt:
    return await run_or_background(
        lambda: asyncio.sleep(0, result=job), WaitPolicy(mode=mode, threshold_s=thresh, exec_timeout_s=exec_to),
        ctx=_ctx(tid, rid, tc), store=store, wake_available=lambda: wake,
    )


def test_wait_policy_defaults_verify_cap_and_layout_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("STUDIO_BACKGROUND_THRESHOLD_S", raising=False)
    monkeypatch.delenv("STUDIO_BACKGROUND_BASH_MAX_CONCURRENT", raising=False)
    assert settings.background_threshold_s() == 120.0 and settings.background_bash_max_concurrent() == 8
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "3.5")
    monkeypatch.setenv("STUDIO_BACKGROUND_BASH_MAX_CONCURRENT", "4")
    assert WaitPolicy().threshold_s == 3.5 and settings.background_bash_max_concurrent() == 4
    assert WaitPolicy(mode="verify_wait", threshold_s=600).threshold_s == 600
    with pytest.raises(ValueError):
        WaitPolicy(mode="verify_wait", threshold_s=601)
    assert layout.run_dir(tmp_path, "bash-abc") == tmp_path / ".msryzen/runs/bash-abc"


@pytest.mark.asyncio
async def test_s4_1_long_job_backgrounds_then_wakes_and_writes_outbox(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-bg")
    job, kicks = FakeJob("run-long-1", kind="bash", delay_s=0.45, result="final-ok"), []
    unreg = run_table.register_outbox_kick(kicks.append)
    try:
        res = await _run_fake(job, store=bg_store, thresh=0.1)
        assert isinstance(res, BackgroundReceipt) and res.ok is True and res.status == "background"
        assert res.job_ref == {"id": "run-long-1", "kind": "bash"} and res.log == ".msryzen/runs/job-1/output.log"
        assert res.wake is True and res.backgrounded_at and job.adopted is True and job.cancelled is False
        active_row = await bg_store.get_run(run_id="run-long-1")
        assert active_row is not None and active_row["state"] == run_table.RUNNING and active_row["notify"] == 1
        assert active_row["backgrounded_at"] == res.backgrounded_at
        assert (await _wait_run_state(bg_store, "run-long-1", {run_table.COMPLETED}))["finished_at"] is not None
        outbox = await _outbox_rows(bg_store, "th-bg")
        assert len(outbox) == 1 and outbox[0]["event"] == "final"
        assert json.loads(outbox[0]["facts_json"])["job_kind"] == "bash" and "th-bg" in kicks
    finally:
        unreg()


@pytest.mark.asyncio
async def test_s4_2_fast_job_finishes_foreground_with_no_background_run(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-fast")
    job = FakeJob("run-fast-1", kind="bash", delay_s=0.03, result="fast-ok")
    res = await _run_fake(job, store=bg_store, rid="req-fast", tc="tc-fast", thresh=1.0)
    assert isinstance(res, Finished) and res.value == "fast-ok" and job.adopted is False
    assert await bg_store.get_run(run_id="run-fast-1") is None


@pytest.mark.asyncio
async def test_s4_3_background_now_returns_receipt_immediately(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-now")
    job, t0 = FakeJob("run-now-1", kind="conversion", delay_s=5.0), time.monotonic()
    res = await _run_fake(job, store=bg_store, rid="req-now", tc="tc-now", mode="background_now", thresh=30.0)
    assert time.monotonic() - t0 < 0.5 and isinstance(res, BackgroundReceipt)
    assert res.job_ref == {"id": "run-now-1", "kind": "conversion"} and job.adopted is True
    job.release()
    await _wait_run_state(bg_store, "run-now-1", {run_table.COMPLETED})


@pytest.mark.asyncio
async def test_s4_5_exec_timeout_before_and_after_threshold(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-to")
    fg_job = FakeJob("run-fg-to", kind="bash", delay_s=5.0)
    res_fg = await _run_fake(fg_job, store=bg_store, rid="req-to", tc="tc-fg-to", thresh=2.0, exec_to=0.12)
    assert isinstance(res_fg, Finished) and fg_job.cancelled is True and fg_job.adopted is False
    row_fg = await bg_store.get_run(run_id="run-fg-to")
    assert row_fg is not None and row_fg["state"] == run_table.FAILED and row_fg["error_code"] == "EXEC_TIMEOUT"
    assert row_fg["backgrounded_at"] is None
    res_bg = await _run_fake(FakeJob("run-bg-to", kind="bash", delay_s=5.0), store=bg_store,
                             rid="req-to", tc="tc-bg-to", thresh=0.05, exec_to=0.2)
    assert isinstance(res_bg, BackgroundReceipt)
    row_bg = await _wait_run_state(bg_store, "run-bg-to", {run_table.FAILED})
    assert row_bg["error_code"] == "EXEC_TIMEOUT" and row_bg["backgrounded_at"] == res_bg.backgrounded_at


@pytest.mark.asyncio
async def test_s4_9_a13_duplicate_tool_call_id_creates_single_run_seq_and_concurrent(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-idem")
    starts, c_starts, started_jobs = 0, 0, []

    async def _start() -> FakeJob:
        nonlocal starts
        starts += 1
        return FakeJob(f"run-idem-{starts}", kind="bash", delay_s=0.4)

    policy = WaitPolicy(mode="auto", threshold_s=0.05)
    ctx_s, ctx_c = _ctx(request_id="req-idem", tc="tc-dup-seq"), _ctx(request_id="req-idem", tc="tc-dup-conc")
    r1 = await run_or_background(_start, policy, ctx=ctx_s, store=bg_store, wake_available=lambda: True)
    r2 = await run_or_background(_start, policy, ctx=ctx_s, store=bg_store, wake_available=lambda: True)
    assert isinstance(r1, BackgroundReceipt) and isinstance(r2, BackgroundReceipt)
    assert r1.job_ref["id"] == r2.job_ref["id"] and starts == 1

    async def _slow_start() -> FakeJob:
        nonlocal c_starts
        c_starts += 1
        await asyncio.sleep(0.03)
        started_jobs.append(j := FakeJob(f"run-conc-{c_starts}", kind="bash", delay_s=0.4))
        return j

    c1, c2 = await asyncio.gather(
        run_or_background(_slow_start, policy, ctx=ctx_c, store=bg_store, wake_available=lambda: True),
        run_or_background(_slow_start, policy, ctx=ctx_c, store=bg_store, wake_available=lambda: True),
    )
    assert isinstance(c1, BackgroundReceipt) and isinstance(c2, BackgroundReceipt)
    assert c1.job_ref["id"] == c2.job_ref["id"] and sum(1 for j in started_jobs if not j.cancelled) == 1
    async with bg_store.read() as db, db.execute(
        "SELECT COUNT(*) FROM runs WHERE idempotency_key = ?", ("tc:tc-dup-conc",),
    ) as cur:
        assert (await cur.fetchone())[0] == 1
    [j.release() for j in started_jobs]
    await _wait_run_state(bg_store, r1.job_ref["id"], {run_table.COMPLETED})
    await _wait_run_state(bg_store, c1.job_ref["id"], {run_table.COMPLETED})


@pytest.mark.asyncio
async def test_foreground_progress_emits_tool_progress_events_and_b8(monkeypatch: pytest.MonkeyPatch) -> None:
    import topdown_agent.runtime.background as bg_mod

    monkeypatch.setattr(bg_mod, "_PROGRESS_INTERVAL_S", 0.04)
    job, events = FakeJob("run-prog", kind="workflow", delay_s=0.22, result="done-b8"), []
    res = await run_or_background(
        lambda: asyncio.sleep(0, result=job), WaitPolicy(mode="auto", threshold_s=2.0),
        ctx=_ctx(tc="tc-prog"), store=None,
        emit=lambda ev, **data: events.append((ev, data)), wake_available=lambda: False,
    )
    assert isinstance(res, Finished) and res.value == "done-b8" and len(events) >= 2
    assert all(ev == "tool_progress" and data["tool_call_id"] == "tc-prog" for ev, data in events)


@pytest.mark.asyncio
async def test_attack_b1_pump_drains_before_adopt_and_contiguous_across_handoff(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    script = ("python3 -c 'import sys, time\nfor i in range(1, 41):\n    print(f\"SEQ:{i:03d}\", flush=True)\n"
              "    if i == 20: time.sleep(0.35)'")
    job = await bash_ops.start_bash_job(script, workspace=str(ws), thread_id=None)
    assert getattr(job, "_pump_task", None) is not None
    res = await run_or_background(
        lambda: asyncio.sleep(0, result=job), WaitPolicy(mode="auto", threshold_s=0.15),
        ctx=_ctx(thread_id="", request_id="", tc=""), store=None, wake_available=lambda: False,
    )
    assert isinstance(res, BackgroundReceipt)
    await job.done()
    lines = [ln for ln in (ws / res.log).read_text(encoding="utf-8").splitlines() if ln.startswith("SEQ:")]
    assert lines == [f"SEQ:{i:03d}" for i in range(1, 41)]


@requires_bwrap
@pytest.mark.asyncio
async def test_attack_b2_b3_mount_release_in_finally_and_demo_contextvar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch)
    observed: dict[str, object] = {"released": False, "demo_inside_release": None}
    orig_release = bash_ops.release_mount_points

    def _spy_release(mp) -> None:
        observed.update(released=True, demo_inside_release=sandbox.DEMO_CONFINED_EXECUTION.get())
        orig_release(mp)

    monkeypatch.setattr(bash_ops, "release_mount_points", _spy_release)
    plan = sandbox.demo_writable_mount_plan(str(ws), None)
    tok = sandbox.DEMO_CONFINED_EXECUTION.set(plan)
    try:
        res = await run_or_background(
            lambda: bash_ops.start_bash_job("sleep 0.35 && echo b2ok", workspace=str(ws), thread_id=None),
            WaitPolicy(mode="auto", threshold_s=0.05), ctx=_ctx(thread_id="", request_id="", tc=""),
            store=None, wake_available=lambda: False,
        )
        assert isinstance(res, BackgroundReceipt) and observed["released"] is False
        deadline, result_file = time.monotonic() + 5.0, Path(ws / res.log).parent / "result.json"
        while time.monotonic() < deadline and not result_file.is_file():
            await asyncio.sleep(0.03)
        assert result_file.is_file() and observed["released"] is True and observed["demo_inside_release"] == plan
    finally:
        sandbox.DEMO_CONFINED_EXECUTION.reset(tok)


@pytest.mark.asyncio
async def test_attack_b4_bash_concurrency_cap_falls_back_foreground(
    bg_store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_request(bg_store, "th-bg", "req-b4")
    monkeypatch.setenv("STUDIO_BACKGROUND_BASH_MAX_CONCURRENT", "2")
    held = [FakeJob(f"bash-cap-{i}", kind="bash", delay_s=5.0) for i in range(2)]
    for idx, j in enumerate(held):
        rec = await _run_fake(j, store=bg_store, rid="req-b4", tc=f"tc-b4-{idx}", mode="background_now", thresh=1.0)
        assert isinstance(rec, BackgroundReceipt)
    third = FakeJob("bash-cap-3", kind="bash", delay_s=0.25, result="third-fg-ok")
    res = await _run_fake(third, store=bg_store, rid="req-b4", tc="tc-b4-3", thresh=0.05)
    assert isinstance(res, Finished) and third.adopted is False
    assert res.note and "concurrency limit" in res.note.lower() and "concurrency limit" in str(res.value).lower()
    [j.release() for j in held]
    for idx in range(2):
        await _wait_run_state(bg_store, f"bash-cap-{idx}", {run_table.COMPLETED})


@pytest.mark.asyncio
async def test_attack_b6_b7_wake_true_and_false_messages(bg_store) -> None:
    await _seed_request(bg_store, "th-bg", "req-wake")
    j_on, j_off = FakeJob("run-w-on", kind="bash", delay_s=1.0), FakeJob("run-w-off", kind="bash", delay_s=1.0)
    r_on = await _run_fake(j_on, store=bg_store, rid="req-wake", tc="tc-w-on", mode="background_now", thresh=1.0)
    assert isinstance(r_on, BackgroundReceipt) and r_on.wake is True
    assert "end this turn" in r_on.message.lower() and "automatically" in r_on.message.lower()
    r_off = await _run_fake(
        j_off, store=bg_store, rid="req-wake", tc="tc-w-off", mode="background_now", thresh=1.0, wake=False,
    )
    assert isinstance(r_off, BackgroundReceipt) and r_off.wake is False
    assert "nothing will start you again" in r_off.message.lower()
    j_on.release()
    j_off.release()
    await _wait_run_state(bg_store, "run-w-on", {run_table.COMPLETED})
    await _wait_run_state(bg_store, "run-w-off", {run_table.COMPLETED})


@pytest.mark.asyncio
async def test_job_manager_non_workflow_orphan_recovery(bg_store, tmp_path: Path) -> None:
    await _seed_request(bg_store, "th-bg", "req-jm")
    opts = {"state": run_table.RUNNING, "notify": 1, "backgrounded_at": "2026-01-01T00:00:01Z"}
    await bg_store.create_job_run(run_id="bash-dead-1", kind="bash", thread_id="th-bg",
                                  request_id="req-jm", options=opts)
    await bg_store.create_job_run(run_id="bash-dead-cancel", kind="bash", thread_id="th-bg",
                                  request_id="req-jm", options={"state": run_table.RUNNING, "notify": 1})
    await bg_store.transition_run(run_id="bash-dead-cancel", to=run_table.CANCEL_REQUESTED)
    async with bg_store.transaction() as db:
        await db.execute("UPDATE runs SET owner_pid = 999999999, owner_ctime = 1.0 WHERE thread_id = 'th-bg'")
    done = await _jm(tmp_path, bg_store).recover_tab_runs()
    assert set(done) >= {"bash-dead-1", "bash-dead-cancel"}
    r1, r2 = await bg_store.get_run(run_id="bash-dead-1"), await bg_store.get_run(run_id="bash-dead-cancel")
    assert r1 is not None and r1["state"] == run_table.INTERRUPTED and r1["error_code"] == run_table.BACKEND_CRASH
    assert r2 is not None and r2["state"] == run_table.CANCELLED


@pytest.mark.asyncio
async def test_wake_delivery_skips_workflow_enrichment_for_non_workflow(
    bg_store, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.agent import run_wake, wake_delivery
    from topdown_agent.repos import wake_outbox

    await _seed_request(bg_store, "th-bg", "req-wd")
    opts = {"state": run_table.RUNNING, "notify": 1, "backgrounded_at": "2026-01-01T00:00:01Z"}
    await bg_store.create_job_run(run_id="bash-wd-1", kind="bash", thread_id="th-bg", request_id="req-wd", options=opts)
    await bg_store.finish_run("bash-wd-1", aggregate_status="COMPLETED")
    enrich_calls: list[dict] = []

    async def _spy_enrich(facts, *_args, **_kw):
        enrich_calls.append(dict(facts))
        return facts

    monkeypatch.setattr(run_wake, "_enrich_workflow_facts", _spy_enrich)
    monkeypatch.setattr(run_wake, "has_waiting_approval", AsyncMock(return_value=False))
    fake_sdk = SimpleNamespace(
        runs=SimpleNamespace(list=AsyncMock(return_value=[]), create=AsyncMock()),
        threads=SimpleNamespace(get_state=AsyncMock(return_value={"values": {"messages": []}}),
                                get=AsyncMock(return_value={"metadata": {}}), update_state=AsyncMock()),
    )
    facts = json.dumps({"kind": "bash", "job_kind": "bash", "job_id": "bash-wd-1", "state": "COMPLETED"})
    async with bg_store.transaction() as db:
        await wake_outbox.enqueue(db, notice_id="n-bash-wd", thread_id="th-bg", event="final",
                                  request_id="req-wd", run_id="bash-wd-1", facts_json=facts)
    assert await wake_delivery.deliver_pending(bg_store.database, client=fake_sdk, get_store=lambda: bg_store,
                                               thread_id="th-bg")
    assert enrich_calls == []


@requires_bwrap
@pytest.mark.asyncio
async def test_e1_background_ampersand_in_bwrap_pidns_dies_on_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "30")
    token = f"E1_TOK_{uuid.uuid4().hex}"
    out = await _make_bash_tool(ws).ainvoke(
        {"commands": f"python3 -c 'import time; time.sleep(60)' {token} & echo BG:$!"},
        config={"configurable": {"thread_id": ""}},
    )
    assert "BG:" in out and _token_pids(token, children_only=True) == []


@requires_bwrap
@pytest.mark.asyncio
async def test_e2_e6_real_bwrap_survives_threshold_contiguous_log_and_cleans_mounts(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-e2", "req-e2")
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.8")
    raw = await _make_bash_tool(ws).ainvoke(
        {"commands": "for i in $(seq 1 20); do echo LINE:$i; sleep 0.1; done"},
        config={"configurable": {"thread_id": "th-e2", "request_id": "req-e2", "tool_call_id": "tc-e2"}},
    )
    receipt = json.loads(raw)
    assert receipt["status"] == "background"
    run_id = receipt["job_ref"]["id"]
    row = await _wait_run_state(bg_store, run_id, {run_table.COMPLETED}, timeout=10.0)
    assert row["backgrounded_at"] == receipt["backgrounded_at"]
    lines = [ln for ln in (ws / receipt["log"]).read_text(encoding="utf-8").splitlines() if ln.startswith("LINE:")]
    assert lines == [f"LINE:{i}" for i in range(1, 21)]
    res_json = json.loads((layout.run_dir(ws, run_id) / "result.json").read_text(encoding="utf-8"))
    assert res_json["status"] == "COMPLETED" and res_json["exit_code"] == 0
    assert res_json["resource_limit_exceeded"] is False
    assert sorted(n for n in os.listdir(ws) if n not in {".tmp", ".msryzen"}) == []


@requires_bwrap
@pytest.mark.asyncio
async def test_e3_die_with_parent_binds_forking_thread(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.2")
    tok, holder = f"E3_TOK_{uuid.uuid4().hex}", []
    argv = sandbox.build_bwrap_argv(
        bwrap=sandbox.check_sandbox(), command=f"python3 -c 'import time; time.sleep(30)' {tok}",
        allow_write=[str(ws)], deny_read=sandbox.default_deny_read(), deny_write=(), cwd=str(ws),
        unshare_pid=True, fresh_proc=sandbox.fresh_proc_mountable(sandbox.check_sandbox()), allow_network=False,
    )
    th = threading.Thread(target=lambda: (
        holder.append(subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)), time.sleep(0.5)))
    th.start()
    th.join(timeout=5.0)
    proc_thread = holder[0]
    try:
        deadline = time.monotonic() + 3.0
        while proc_thread.poll() is None and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert proc_thread.poll() is not None
    finally:
        if proc_thread.poll() is None:
            proc_thread.kill()
            proc_thread.wait(timeout=5)
    job = await bash_ops.start_bash_job("sleep 0.6 && echo alive", workspace=str(ws), thread_id=None)
    assert asyncio.get_running_loop() is not None and inspect.iscoroutinefunction(job.done)
    res = await run_or_background(lambda: asyncio.sleep(0, result=job), WaitPolicy(mode="auto", threshold_s=0.15),
                                  ctx=_ctx("", "", ""), store=None, wake_available=lambda: False)
    assert isinstance(res, BackgroundReceipt)
    out = json.loads(await job.done())
    assert out["status"] == "COMPLETED" and out["exit_code"] == 0 and "alive" in (ws / res.log).read_text("utf-8")


@requires_bwrap
@pytest.mark.asyncio
async def test_e5_cpu_limit_sigxcpu_fails_as_resource_limit_not_exec_timeout(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-e5", "req-e5")
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.2")
    monkeypatch.setattr(bash_ops, "_BASH_LIMITS_DEFAULT", {**bash_ops._BASH_LIMITS_DEFAULT, "cpu_seconds": 3})
    receipt = json.loads(await _make_bash_tool(ws).ainvoke(
        {"commands": "python3 -c 'while True: pass'"},
        config={"configurable": {"thread_id": "th-e5", "request_id": "req-e5", "tool_call_id": "tc-e5"}}))
    assert receipt["status"] == "background"
    row = await _wait_run_state(bg_store, run_id := receipt["job_ref"]["id"], {run_table.FAILED}, timeout=20.0)
    assert row["error_code"] == "RESOURCE_LIMIT_EXCEEDED" and "EXEC_TIMEOUT" not in str(row["error_code"])
    res_json = _result_json(ws, run_id)
    assert res_json["resource_limit_exceeded"] is True and res_json["exit_code"] in (152, -24)


@pytest.mark.asyncio
async def test_p0_1_cancel_request_jobs_kills_proc_group_and_stays_cancelled(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p01", "req-p01", profile="desktop")
    tok, ready = f"P01_GRP_{uuid.uuid4().hex}", ws / "ready.pid"
    cmd = (f"{sys.executable} -c 'import os,pathlib,time; "
           f"pathlib.Path({json.dumps(str(ready))}).write_text(str(os.getpid())); time.sleep(60)' {tok} & wait")
    try:
        rec = await _run_bash(ws, cmd, bg_store, tid="th-p01", rid="req-p01", tc="tc-p01-grp")
        assert isinstance(rec, BackgroundReceipt)
        await _wait_file(ready)
        assert _token_pids(tok)
        assert await _jm(ws, bg_store).cancel_request_jobs("req-p01", "user") >= 1 and await _wait_token_gone(tok) == []
        row = await _wait_run_state(bg_store, rec.job_ref["id"], set(run_table.FINAL_STATES))
        assert row["state"] == run_table.CANCELLED and _result_json(ws, rec.job_ref["id"])["status"] == "CANCELLED"
    finally:
        _cleanup_tokens(tok)


@pytest.mark.asyncio
async def test_p0_1_direct_cancel_and_cancel_vs_exit0_never_overwrite_completed(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p01b", "req-p01b", profile="desktop")
    tok, ready, go = f"P01_DIR_{uuid.uuid4().hex}", ws / "d.pid", ws / "go.flag"
    try:
        job = await bash_ops.start_bash_job(_sleep_ready_cmd(ready, tok, use_sys=True), workspace=str(ws),
                                            thread_id="th-p01b", store=bg_store)
        await _wait_file(ready)
        await job.adopt()
        await job.cancel()
        assert await _wait_token_gone(tok) == []
        direct_res = json.loads(await job.done())
        assert direct_res["status"] == "CANCELLED" and direct_res["error_code"] is None
        wait_cmd = (f"{sys.executable} -c 'import pathlib,time\n"
                    f"while not pathlib.Path({json.dumps(str(go))}).exists(): time.sleep(0.01)'")
        rec = await _run_bash(ws, wait_cmd, bg_store, tid="th-p01b", rid="req-p01b", tc="tc-p01-race")
        assert isinstance(rec, BackgroundReceipt)
        async with bg_store.transaction() as db:
            await run_table.cancel_request_jobs(db, "req-p01b", "user")
        go.write_text("1")
        row = await _wait_run_state(bg_store, rec.job_ref["id"], set(run_table.FINAL_STATES))
        assert row["state"] == run_table.CANCELLED
    finally:
        _cleanup_tokens(tok)


_E4_BACKEND = """
import asyncio, os, pathlib, signal, sys
from types import SimpleNamespace
from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent.tools import bash_ops
from topdown_agent.runtime import job_manager, run_table, task_lifecycle
from topdown_agent.runtime.background import ToolCtx, WaitPolicy, run_or_background
from topdown_agent.runtime.lineage import LineageStore
async def main(tmp_str, ws_str, tok):
    os.environ["STUDIO_SANDBOX_PROFILE"] = "sandbox"
    state_env(SimpleNamespace(setenv=os.environ.__setitem__), pathlib.Path(tmp_str))
    task_lifecycle.GRACE_SECONDS, task_lifecycle.CANCEL_SECONDS = 0.2, 1.5
    store = await make_job_store(pathlib.Path(tmp_str))
    await seed_thread(store, "th-e4")
    async with store.transaction() as db:
        await db.execute("INSERT INTO agent_request (request_id,thread_id,opened_by,user_message_id,state,"
                         "created_at,updated_at) VALUES ('req-e4','th-e4','user','m-e4','working',"
                         "'2026-01-01T00:00:00Z','2026-01-01T00:00:00Z')")
    jm, stop = job_manager.JobManager(SimpleNamespace(), pathlib.Path(ws_str), store, LineageStore()), asyncio.Event()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stop.set)
    cmd = (f"python3 -c 'import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text(sys.argv[2]); "
           f"time.sleep(60)' ready {tok}")
    rec = await run_or_background(
        lambda: bash_ops.start_bash_job(cmd, workspace=ws_str, thread_id="th-e4", store=store),
        WaitPolicy(mode="background_now", threshold_s=30.0), ctx=ToolCtx("th-e4", "req-e4", "seg", "tc-e4"),
        store=store)
    print(f"READY:{rec.job_ref['id']}", flush=True)
    await stop.wait()
    task_lifecycle.begin_shutdown()
    await jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
    ok = await task_lifecycle.drain()
    await store.close()
    print(f"DRAINED:{ok}", flush=True)
    raise SystemExit(0 if ok else 1)
asyncio.run(main(*sys.argv[1:4]))
"""


@requires_bwrap
@pytest.mark.asyncio
async def test_p0_2_cancel_fg_and_shutdown_after_adopt_clean_procs_and_mounts(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store)
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 0.2)
    monkeypatch.setattr(task_lifecycle, "CANCEL_SECONDS", 1.5)
    tok_fg, tok_ad = f"P02_FG_{uuid.uuid4().hex}", f"P02_AD_{uuid.uuid4().hex}"
    try:
        fg_task = asyncio.create_task(_run_bash(
            ws, _sleep_ready_cmd(fg_ready := ws / "fg.ready", tok_fg), None, tid="", rid="", tc="", mode="auto"))
        await _wait_file(fg_ready)
        fg_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await fg_task
        assert await _wait_token_gone(tok_fg) == [] and sandbox._leases == {}

        await _seed_request(bg_store, "th-p02", "req-p02")
        orig_create = bg_store.create_job_run

        async def _stop_after_adopt(*a, **kw):
            task_lifecycle.begin_shutdown()
            return await orig_create(*a, **kw)

        monkeypatch.setattr(bg_store, "create_job_run", _stop_after_adopt)
        with pytest.raises(run_table.BackendStopping):
            await _run_bash(ws, _sleep_ready_cmd(ws / "ad.ready", tok_ad), bg_store, tid="th-p02",
                            rid="req-p02", tc="tc-p02-ad")
        assert await _wait_token_gone(tok_ad) == [] and sandbox._leases == {} and await task_lifecycle.drain() is True
    finally:
        task_lifecycle._stopping_loop = None
        _cleanup_tokens(tok_fg, tok_ad)


@requires_bwrap
@pytest.mark.asyncio
async def test_p0_2_interrupt_owned_and_drain_clean_up_live_bash(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-d1", "req-d1")
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 0.2)
    monkeypatch.setattr(task_lifecycle, "CANCEL_SECONDS", 1.5)
    tok1, tok2 = f"P02_D1_{uuid.uuid4().hex}", f"P02_D2_{uuid.uuid4().hex}"
    try:
        rec = await _run_bash(ws, _sleep_ready_cmd(r1 := ws / "d1.ready", tok1), bg_store,
                              tid="th-d1", rid="req-d1", tc="tc-d1")
        assert isinstance(rec, BackgroundReceipt)
        await _wait_file(r1)
        task_lifecycle.begin_shutdown()
        await _jm(ws, bg_store).interrupt_owned(run_table.BACKEND_SHUTDOWN)
        assert await task_lifecycle.drain() is True and await _wait_token_gone(tok1) == [] and sandbox._leases == {}
        row = await bg_store.get_run(run_id=rec.job_ref["id"])
        assert row is not None and row["state"] == run_table.INTERRUPTED
        assert row["error_code"] == run_table.BACKEND_SHUTDOWN and len(await _outbox_rows(bg_store, "th-d1")) >= 1

        task_lifecycle._stopping_loop = None
        job = await bash_ops.start_bash_job(_sleep_ready_cmd(r2 := ws / "d2.ready", tok2), workspace=str(ws))
        await job.adopt()
        await _wait_file(r2)
        t0 = time.monotonic()
        task_lifecycle.begin_shutdown()
        assert await task_lifecycle.drain() is True and time.monotonic() - t0 < 2.5
        assert await _wait_token_gone(tok2) == [] and sandbox._leases == {}
        assert json.loads(await job.done())["status"] == run_table.INTERRUPTED
    finally:
        task_lifecycle._stopping_loop = None
        _cleanup_tokens(tok1, tok2)


async def _verify_e4_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, sig: int) -> None:
    from tests.helpers.state import state_env

    sub, tok, repo = tmp_path / kind, f"E4_{kind}_{uuid.uuid4().hex}", Path(__file__).resolve().parents[2]
    (ws := sub / "ws").mkdir(parents=True, exist_ok=True)
    env = {**{k: v for k, v in os.environ.items() if k != "STUDIO_STATE_DIR"}, "PYTHONPATH": str(repo)}
    proc = subprocess.Popen([sys.executable, "-c", _E4_BACKEND, str(sub), str(ws), tok], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env, start_new_session=True, cwd=str(repo))
    try:
        assert proc.stdout is not None
        assert (line := await asyncio.to_thread(proc.stdout.readline)).startswith("READY:"), (
            line, proc.kill() or await asyncio.to_thread(proc.communicate, timeout=5))
        run_id = line.strip().split(":", 1)[1]
        await _wait_file(ws / "ready")
        assert _token_pids(tok)
        os.kill(proc.pid, sig)
        out_tail, err_tail = await asyncio.to_thread(proc.communicate, timeout=10)
        assert await _wait_token_gone(tok, timeout=5.0) == []
        assert kind != "term" or (proc.returncode == 0 and "DRAINED:True" in out_tail), (out_tail, err_tail)
        state_env(monkeypatch, sub)
        st = await make_job_store(sub)
        try:
            if kind == "kill":
                await _jm(ws, st).recover_tab_runs()
            row = await st.get_run(run_id=run_id)
            want_err = run_table.BACKEND_SHUTDOWN if kind == "term" else run_table.BACKEND_CRASH
            assert row is not None and (row["state"], row["error_code"]) == (run_table.INTERRUPTED, want_err)
            assert len(await _outbox_rows(st, "th-e4")) >= 1
        finally:
            await st.close()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        _cleanup_tokens(tok)


@requires_bwrap
@pytest.mark.asyncio
async def test_e4_real_backend_sigterm_and_sigkill_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    await _verify_e4_case(tmp_path, monkeypatch, "term", signal.SIGTERM)
    await _verify_e4_case(tmp_path, monkeypatch, "kill", signal.SIGKILL)


@pytest.mark.asyncio
async def test_p0_3_finish_during_handoff_preserves_failure_and_never_wakes(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.runtime.background as bg_mod

    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p03", "req-p03", profile="desktop")
    go = ws / "go.flag"
    cmd = (f"{sys.executable} -c 'import pathlib,sys,time\n"
           f"while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
           f"print(\"fail-marker\"); sys.exit(1)' {json.dumps(str(go))}")
    holder, orig_start, orig_count = [], bash_ops.start_bash_job, bg_mod._count_active_bash

    async def _cap_job():
        holder.append(j := await orig_start(cmd, workspace=str(ws), thread_id="th-p03", store=bg_store))
        return j

    async def _finish_before_adopt(*a, **kw):
        go.write_text("1")
        await holder[0].done()
        return await orig_count(*a, **kw)

    monkeypatch.setattr(bg_mod, "_count_active_bash", _finish_before_adopt)
    res = await run_or_background(_cap_job, WaitPolicy(mode="auto", threshold_s=0.05),
                                  ctx=_ctx("th-p03", "req-p03", "tc-p03"), store=bg_store, wake_available=lambda: True)
    assert isinstance(res, Finished) and "fail-marker" in str(res.value) and "exit code 1" in str(res.value)
    assert await bg_store.get_run(run_id=res.run_id) is None and await _outbox_rows(bg_store, "th-p03") == []


@requires_bwrap
@pytest.mark.asyncio
async def test_p0_4_sandbox_symlink_escape_on_log_and_run_dir_blocked(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "outside"
    out_dir.mkdir()
    outside_log, outside_run = out_dir / "pwned.log", out_dir / "escaped_run"
    outside_log.write_text("clean\n", encoding="utf-8")
    outside_run.mkdir()
    wait_go = "import glob, os, pathlib, sys, time\nwhile not pathlib.Path('go').exists(): time.sleep(0.01)\n"
    swap_file = wait_go + (
        "for p in glob.glob('.msryzen/runs/*/output.log'): os.unlink(p); os.symlink(sys.argv[1], p)\n"
        "pathlib.Path('swapped').write_text('1'); print('ESCAPED_A', flush=True); time.sleep(0.2)\n"
    )
    swap_dir = wait_go + (
        "for d in glob.glob('.msryzen/runs/bash-*'): os.rename(d, d + '.bak'); os.symlink(sys.argv[1], d)\n"
        "pathlib.Path('swapped').write_text('1'); print('ESCAPED_B', flush=True); time.sleep(0.2)\n"
    )
    for tag, script, target in (("a", swap_file, outside_log), ("b", swap_dir, outside_run)):
        ws = await _prep_sandbox_ws(tmp_path / tag, monkeypatch, bg_store, f"th-p04{tag}", f"req-p04{tag}")
        (ws / "swap.py").write_text(script, encoding="utf-8")
        rec = await _run_bash(ws, f"python3 swap.py {json.dumps(str(target))}", bg_store,
                              tid=f"th-p04{tag}", rid=f"req-p04{tag}", tc=f"tc-p04{tag}", mode="auto", thresh=0.08)
        assert isinstance(rec, BackgroundReceipt)
        (ws / "go").write_text("1", encoding="utf-8")
        await _wait_run_state(bg_store, rec.job_ref["id"], set(run_table.FINAL_STATES))
        assert (ws / "swapped").is_file()
    assert outside_log.read_text(encoding="utf-8") == "clean\n" and sandbox._leases == {}
    assert not (outside_run / "output.log").exists() and not (outside_run / "result.json").exists()


async def _run_p05_flood(
    bg_store, ws_root: Path, monkeypatch: pytest.MonkeyPatch, tag: str, cap_bytes: int, tok: str,
) -> None:
    ws = await _prep_sandbox_ws(ws_root, monkeypatch, bg_store, f"th-p05-{tag}", f"req-p05-{tag}")
    (ws / "flood.py").write_text(
        "import pathlib, sys, time\nwhile not pathlib.Path('go').exists(): time.sleep(0.01)\n"
        "line = sys.argv[1] + '_' + ('X' * 200)\nwhile True: print(line, flush=True)\n", encoding="utf-8")
    rec = await _run_bash(ws, f"python3 flood.py {tok}", bg_store,
                          tid=f"th-p05-{tag}", rid=f"req-p05-{tag}", tc=f"tc-p05-{tag}")
    assert isinstance(rec, BackgroundReceipt)
    (ws / "go").write_text("1", encoding="utf-8")
    row = await _wait_run_state(bg_store, rec.job_ref["id"], set(run_table.FINAL_STATES), timeout=10.0)
    assert row["state"] == run_table.FAILED and row["error_code"] == "RESOURCE_LIMIT_EXCEEDED"
    assert await _wait_token_gone(tok) == [] and sandbox._leases == {} and (ws / rec.log).stat().st_size <= cap_bytes
    res = _result_json(ws, rec.job_ref["id"])
    assert (res["status"], res["error_code"], res["resource_limit_exceeded"]) == (
        "FAILED", "RESOURCE_LIMIT_EXCEEDED", True)


@requires_bwrap
@pytest.mark.asyncio
async def test_p0_5_background_log_limit_kills_runaway_process(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    toks = [f"P05_cap_{uuid.uuid4().hex}", f"P05_fsize_{uuid.uuid4().hex}"]
    try:
        with monkeypatch.context() as mp:
            mp.setattr(bash_ops, "MAX_CAPTURE_BYTES", 16 * 1024)
            await _run_p05_flood(bg_store, tmp_path / "cap", mp, "cap", 16 * 1024, toks[0])
        with monkeypatch.context() as mp:
            mp.setattr(bash_ops, "_BASH_LIMITS_DEFAULT",
                       {**bash_ops._BASH_LIMITS_DEFAULT, "fsize_gb": 8192 / (1024 ** 3), "cpu_seconds": 60})
            await _run_p05_flood(bg_store, tmp_path / "fsize", mp, "fsize", 8192, toks[1])
    finally:
        _cleanup_tokens(*toks)


async def _verify_two_level_caps(bg_store, monkeypatch: pytest.MonkeyPatch) -> None:
    import topdown_agent.runtime.background as bg_mod

    assert bg_mod.THREAD_MAX_CONCURRENT_BASH == 16 and bg_mod.GLOBAL_MAX_CONCURRENT_BASH == 32
    for tid, rid, st in (("th-lvl", "req-lt1", "done"), ("th-lvl", "req-lt2", "working"),
                         ("th-lvl2", "req-lg1", "working"), ("th-lvl3", "req-lg2", "working")):
        await _seed_request(bg_store, tid, rid, state=st)
    monkeypatch.setattr(bg_mod, "THREAD_MAX_CONCURRENT_BASH", 3)
    monkeypatch.setattr(bg_mod, "GLOBAL_MAX_CONCURRENT_BASH", 4)
    held: list[FakeJob] = []
    for idx, (tid, rid) in enumerate((("th-lvl", "req-lt1"), ("th-lvl", "req-lt1"), ("th-lvl", "req-lt2"))):
        held.append(j := FakeJob(f"lvl-th-{idx}", kind="bash", delay_s=5.0))
        rec = await _run_fake(j, store=bg_store, tid=tid, rid=rid, tc=f"tc-lth-{idx}", mode="background_now")
        assert isinstance(rec, BackgroundReceipt)
    assert isinstance(await _run_fake(FakeJob("lvl-th-hit", kind="bash", delay_s=0.1), store=bg_store,
                                      tid="th-lvl", rid="req-lt2", tc="tc-lth-hit"), Finished)
    held.append(jg := FakeJob("lvl-gl-ok", kind="bash", delay_s=5.0))
    assert isinstance(await _run_fake(jg, store=bg_store, tid="th-lvl2", rid="req-lg1", tc="tc-lgl-ok",
                                      mode="background_now"), BackgroundReceipt)
    assert isinstance(await _run_fake(FakeJob("lvl-gl-hit", kind="bash", delay_s=0.1), store=bg_store,
                                      tid="th-lvl3", rid="req-lg2", tc="tc-lgl-hit"), Finished)
    for j in held:
        j.release()
        await _wait_run_state(bg_store, j.id, {run_table.COMPLETED})


@pytest.mark.asyncio
async def test_p1_1_concurrent_cap_race_two_level_limits_and_idem_lock_cleanup(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.runtime.background as bg_mod

    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p11", "req-p11", profile="desktop")
    monkeypatch.setenv("STUDIO_BACKGROUND_BASH_MAX_CONCURRENT", "2")
    go, spawned, start_gate, decided_ev = ws / "go.flag", 0, asyncio.Event(), asyncio.Event()
    fb_hits, done_cnt, toks = 0, 0, [f"P11_{i}_{uuid.uuid4().hex}" for i in range(4)]
    cmd_tpl = (f"{sys.executable} -c 'import pathlib,sys,time\n"
               f"while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)' {json.dumps(str(go))}")

    def _bump(is_fb: bool = False) -> None:
        nonlocal fb_hits, done_cnt
        fb_hits, done_cnt = fb_hits + int(is_fb), done_cnt + int(not is_fb)
        if done_cnt + fb_hits >= 4:
            decided_ev.set()

    async def _start_barrier(idx: int):
        nonlocal spawned
        job = await bash_ops.start_bash_job(f"{cmd_tpl} {toks[idx]}", workspace=str(ws),
                                            thread_id="th-p11", store=bg_store)
        spawned += 1
        if spawned == 4:
            start_gate.set()
        await start_gate.wait()
        return job

    try:
        tasks = [asyncio.create_task(run_or_background(
            lambda i=i: _start_barrier(i), WaitPolicy(mode="background_now", threshold_s=30.0),
            ctx=_ctx("th-p11", "req-p11", f"tc-p11-{i}"), store=bg_store, wake_available=lambda: True,
            emit=lambda _ev, **d: _bump(True) if "concurrency limit" in str(d.get("message", "")).lower() else None,
        )) for i in range(4)]
        [t.add_done_callback(lambda _t: _bump(False)) for t in tasks]
        await asyncio.wait_for(decided_ev.wait(), timeout=5.0)
        go.write_text("1", encoding="utf-8")
        results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=5.0)
        assert sum(isinstance(r, BackgroundReceipt) for r in results) == 2
        assert sum(isinstance(r, Finished) and "concurrency limit" in str(r.note).lower() for r in results) == 2
        for r in results:
            if isinstance(r, BackgroundReceipt):
                await _wait_run_state(bg_store, r.job_ref["id"], set(run_table.FINAL_STATES))
        assert bg_mod._IDEM_LOCKS == {}
    finally:
        _cleanup_tokens(*toks)
    await _verify_two_level_caps(bg_store, monkeypatch)


@pytest.mark.asyncio
async def test_p1_2_no_wake_claim_when_store_none_or_unnotified(bg_store) -> None:
    j_none = FakeJob("run-p12-none", kind="bash", delay_s=0.5)
    rec_none = await _run_fake(j_none, store=None, tid="", rid="", tc="", mode="background_now", wake=True)
    assert isinstance(rec_none, BackgroundReceipt) and rec_none.wake is False
    assert "nothing will start you again" in rec_none.message.lower() and rec_none.next["action"] == "check_log"
    j_none.release()
    await j_none.done()
    await _seed_request(bg_store, "th-p12", "req-p12")
    opts = {"idempotency_key": "tc:tc-p12-off", "state": run_table.RUNNING, "notify": 0,
            "backgrounded_at": "2026-01-01T00:00:00Z"}
    await bg_store.create_job_run(run_id="bash-p12-nonotify", kind="bash", thread_id="th-p12",
                                  request_id="req-p12", options=opts)
    rec_off = await _run_fake(FakeJob("unused", kind="bash"), store=bg_store, tid="th-p12", rid="req-p12",
                              tc="tc-p12-off", mode="background_now", wake=True)
    assert isinstance(rec_off, BackgroundReceipt) and rec_off.wake is False

@requires_bwrap
@pytest.mark.asyncio
async def test_p1_3_cancel_request_jobs_racing_background_handoff(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p13", "req-p13")
    tok, ready, orig_create = f"P13_RACE_{uuid.uuid4().hex}", ws / "p13.ready", bg_store.create_job_run

    async def _cancel_during_handoff(*a, **kw):
        await _jm(ws, bg_store).cancel_request_jobs("req-p13", "user")
        return await orig_create(*a, **kw)

    monkeypatch.setattr(bg_store, "create_job_run", _cancel_during_handoff)
    try:
        rec = await _run_bash(ws, _sleep_ready_cmd(ready, tok), bg_store, tid="th-p13", rid="req-p13", tc="tc-p13")
        assert isinstance(rec, BackgroundReceipt) and await _wait_token_gone(tok) == [] and sandbox._leases == {}
        row = await _wait_run_state(bg_store, rec.job_ref["id"], set(run_table.FINAL_STATES))
        assert row["state"] == run_table.CANCELLED
    finally:
        _cleanup_tokens(tok)

@requires_bwrap
@pytest.mark.asyncio
async def test_p2_threshold_above_120_and_background_timeout_total_limit(
    bg_store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import topdown_agent.runtime.background as bg_mod

    ws = await _prep_sandbox_ws(tmp_path, monkeypatch, bg_store, "th-p2", "req-p2")
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "300")
    seen_policies, orig_run = [], bg_mod.run_or_background

    async def _spy_run(start, policy, **kw):
        seen_policies.append(policy)
        return await orig_run(start, policy, **kw)

    monkeypatch.setattr(bg_mod, "run_or_background", _spy_run)
    tool = _make_bash_tool(ws)
    assert "p2ok" in await tool.ainvoke({"commands": "echo p2ok"}, config={"configurable": {"thread_id": ""}})
    assert "p2ok" in await tool.ainvoke({"commands": "echo p2ok", "max_runtime_s": 5},
                                        config={"configurable": {"thread_id": ""}})
    assert seen_policies[0].threshold_s == 300.0 and seen_policies[0].exec_timeout_s is None
    assert seen_policies[1].exec_timeout_s == 5.0
    rec = await orig_run(
        lambda: bash_ops.start_bash_job("sleep 10", workspace=str(ws), thread_id="th-p2", store=bg_store),
        WaitPolicy(mode="auto", threshold_s=0.6, exec_timeout_s=1.1),
        ctx=_ctx("th-p2", "req-p2", "tc-p2-bg"), store=bg_store, wake_available=lambda: True,
    )
    assert isinstance(rec, BackgroundReceipt)
    row = await _wait_run_state(bg_store, rec.job_ref["id"], {run_table.FAILED}, timeout=5.0)
    res_json = _result_json(ws, rec.job_ref["id"])
    assert "1s" in str(res_json["error_message"]) and "0s" not in str(res_json["error_message"])
    assert "1s" in str(row["error_message"])
