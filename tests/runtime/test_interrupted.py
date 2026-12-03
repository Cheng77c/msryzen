"""L3-S1: a stop or a crash of the backend records INTERRUPTED, never CANCELLED (L3 §2.2–2.4).

One case per attack of L3 §2.7 (A1–A4, A6, A8–A10; A5 belongs to the wake outbox, A11 to S2)
and the S1 acceptance of L3 §10: ① the transition table, ② a stop in the middle of a two-step
workflow, ③ a SIGKILLed backend and its restart, ④ a user's cancel, ⑤ submissions refused
while the backend stops.

CONSTRAINTS §5: a signal goes only to a process this test started and recorded; before
anything is sent its pid is checked against ``/proc/<pid>/cmdline``.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiosqlite
import httpx
import psutil
import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread, state_db_file, state_env
from tests.runtime._real_backend import PY, RealService, real_input
from topdown_agent.db.bootstrap import SCHEMA_PATH, split_statements
from topdown_agent.runtime import run_table, task_lifecycle
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.tab_summary import recovered_tab_verdict
from topdown_agent.service import stepplan
from topdown_agent.service.specs import OutputDecl, ToolSpec

REPO = Path(__file__).resolve().parents[2]
STARTED = time.time()
TH = "th-stop"
TAB = "tab-stop"


# ── the state machine (acceptance ①) ──────────────────────────────────────────────────────

async def _mem_db() -> aiosqlite.Connection:
    db = await aiosqlite.connect(":memory:")
    db.row_factory = aiosqlite.Row
    for stmt in split_statements(SCHEMA_PATH.read_text(encoding="utf-8")):
        await db.execute(stmt)
    await db.commit()
    return db


async def _insert(db, run_id: str, *, state: str = "QUEUED", tab: str | None = "tab",
                  owner: tuple[int, float | None] | None = None) -> None:
    await run_table.insert_run(db, run_id=run_id, job_group_id=f"g-{run_id}", thread_id="t",
                               panel="bottom-up", tab_id=tab, plan={})
    if state != "QUEUED":
        await db.execute("UPDATE runs SET state = ? WHERE run_id = ?", (state, run_id))
    if owner is not None:
        await db.execute("UPDATE runs SET owner_pid = ?, owner_ctime = ? WHERE run_id = ?",
                         (*owner, run_id))


async def _row(db, run_id: str) -> dict:
    async with db.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)) as cur:
        return dict(await cur.fetchone())


@pytest.mark.asyncio
@pytest.mark.parametrize("frm,to,legal", [
    ("QUEUED", "INTERRUPTED", True),
    ("RUNNING", "INTERRUPTED", True),
    ("INTERRUPTED", "RUNNING", True),
    ("INTERRUPTED", "CANCELLED", True),
    ("INTERRUPTED", "FAILED", True),
    ("INTERRUPTED", "COMPLETED", False),
    ("INTERRUPTED", "QUEUED", False),
    ("INTERRUPTED", "NEEDS_DECISION", False),
    ("INTERRUPTED", "CANCEL_REQUESTED", False),
    ("CANCEL_REQUESTED", "INTERRUPTED", False),
    ("NEEDS_DECISION", "INTERRUPTED", False),
    ("COMPLETED", "INTERRUPTED", False),
    ("FAILED", "INTERRUPTED", False),
    ("CANCELLED", "INTERRUPTED", False),
])
async def test_interrupted_transitions(frm: str, to: str, legal: bool) -> None:
    db = await _mem_db()
    await _insert(db, "r", state=frm)
    if legal:
        assert await run_table.apply_transition(db, "r", to) is True
        assert (await _row(db, "r"))["state"] == to
    else:
        with pytest.raises(run_table.IllegalRunTransition):
            await run_table.apply_transition(db, "r", to)
        assert (await _row(db, "r"))["state"] == frm
    await db.close()


@pytest.mark.asyncio
async def test_interrupted_has_an_end_time_and_a_resume_clears_it_as_a_new_attempt() -> None:
    db = await _mem_db()
    await _insert(db, "r", state="RUNNING")
    await run_table.apply_transition(db, "r", "INTERRUPTED", error_code="BACKEND_SHUTDOWN")
    row = await _row(db, "r")
    assert row["finished_at"] and row["error_code"] == "BACKEND_SHUTDOWN" and row["attempt"] == 1
    await run_table.apply_transition(db, "r", "RUNNING")
    row = await _row(db, "r")
    assert row["finished_at"] is None and row["attempt"] == 2
    await db.close()


@pytest.mark.asyncio
async def test_an_interrupted_run_holds_no_tab_lock() -> None:
    """L3 §2.2: nothing executes an interrupted run; the user can start another on the tab."""
    db = await _mem_db()
    await _insert(db, "r1", state="INTERRUPTED")
    await _insert(db, "r2")                       # no RunActive
    with pytest.raises(run_table.RunActive):
        await _insert(db, "r3")
    await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("summary", ["COMPLETED", "CANCELLED", "FAILED", "SUBMIT_FAILED"])
async def test_a4_finish_with_summary_never_rewrites_interrupted(summary: str) -> None:
    """A4: the runner reporting after the stop leaves the run INTERRUPTED."""
    db = await _mem_db()
    await _insert(db, "r", state="RUNNING")
    await run_table.apply_transition(db, "r", "INTERRUPTED", error_code="BACKEND_SHUTDOWN")
    assert await run_table.finish_with_summary(db, "r", summary) is False
    row = await _row(db, "r")
    assert (row["state"], row["error_code"]) == ("INTERRUPTED", "BACKEND_SHUTDOWN")
    await db.close()


# ── step 1 of the stop: interrupt_owned (A9, A10) ──────────────────────────────────────────

ME = (os.getpid(), psutil.Process().create_time())


@pytest.mark.asyncio
@pytest.mark.parametrize("before,after", [
    ("QUEUED", "INTERRUPTED"),
    ("RUNNING", "INTERRUPTED"),
    ("CANCEL_REQUESTED", "CANCELLED"),     # the user's intent comes first
    ("NEEDS_DECISION", "NEEDS_DECISION"),  # A9: nothing executes it, it waits as it is
    ("COMPLETED", "COMPLETED"),
])
async def test_interrupt_owned_by_state(before: str, after: str) -> None:
    db = await _mem_db()
    await _insert(db, "r", state=before, owner=ME)
    moved = await run_table.interrupt_owned(db, *ME, "BACKEND_SHUTDOWN")
    row = await _row(db, "r")
    assert row["state"] == after
    assert moved == (["r"] if before != after else [])
    if after == "INTERRUPTED":
        assert row["error_code"] == "BACKEND_SHUTDOWN"
    await db.close()


@pytest.mark.asyncio
async def test_a10_another_backends_runs_are_left_alone() -> None:
    """A10: only this process's own runs, the pid's earlier holder's included in nothing."""
    db = await _mem_db()
    other = psutil.Process(os.getppid())
    await _insert(db, "theirs", state="RUNNING", owner=(other.pid, other.create_time()))
    await _insert(db, "reused-pid", state="RUNNING", tab="t2", owner=(ME[0], ME[1] - 3600))
    await _insert(db, "mine", state="RUNNING", tab="t3", owner=ME)
    assert await run_table.interrupt_owned(db, *ME, "BACKEND_SHUTDOWN") == ["mine"]
    assert (await _row(db, "theirs"))["state"] == "RUNNING"
    assert (await _row(db, "reused-pid"))["state"] == "RUNNING"
    await db.close()


# ── the verdict of a run nothing executes (L3 §2.3) ────────────────────────────────────────

def _manifest(*steps: tuple[str, str]) -> dict:
    return {"steps": [{"step_id": f"s{i}", "node_id": nid, "status": st}
                      for i, (nid, st) in enumerate(steps)]}


@pytest.mark.parametrize("nodes,want", [
    ({"a": ("COMPLETED", None), "b": ("FAILED", "NON_ZERO_EXIT")}, "FAILED"),
    ({"a": ("FAILED", "LOST"), "b": ("FAILED", "NON_ZERO_EXIT")}, "FAILED"),
    ({"a": ("COMPLETED", None), "b": ("CANCELLED", None)}, "CANCELLED"),
    ({"a": ("COMPLETED", None), "b": ("COMPLETED", None)}, "COMPLETED"),
    ({"a": ("COMPLETED", None), "b": ("FAILED", "LOST")}, "INTERRUPTED"),
    ({"a": ("COMPLETED", None), "b": ("FAILED", "INTERRUPTED")}, "INTERRUPTED"),
])
def test_the_ownerless_verdict(nodes: dict, want: str) -> None:
    manifest = _manifest(*((nid, "RUNNING") for nid in nodes))
    assert recovered_tab_verdict(manifest, nodes)[0] == want
    assert recovered_tab_verdict(None, nodes)[0] == want


def test_a_step_the_run_never_reached_is_an_interruption_not_a_failure() -> None:
    manifest = {"steps": [{"step_id": "s0", "node_id": "a", "status": "RUNNING"},
                          {"step_id": "s1", "status": "PENDING"}]}
    status, steps = recovered_tab_verdict(manifest, {"a": ("COMPLETED", None)})
    assert status == "INTERRUPTED" and [s["status"] for s in steps] == ["COMPLETED", "SKIPPED"]


# ── a two-step workflow with real tool processes ───────────────────────────────────────────

def _spec() -> ToolSpec:
    def build(params, inputs, out):
        pidfile = Path(out) / "step.pid"
        if (Path(out).parent / "QUICK").exists():        # a step that ends by itself after 1 s
            return stepplan.StepPlan((stepplan.run([PY, "-c",
                f"import time; time.sleep(1); open({str(Path(out) / 'r.out')!r},'w').write('x')"]),))
        return stepplan.StepPlan((stepplan.run([PY, "-c",
            f"import os,time; open({str(pidfile)!r},'w').write(str(os.getpid())); time.sleep(300)"]),))
    return ToolSpec(
        name="toppic", default_binary=PY, version="0", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=("*.out",), build_command=build,
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
        outputs=(OutputDecl("*.out", required=True),))


class _Service(RealService):
    def __init__(self) -> None:
        self._spec = _spec()


def _ours(pid: int, marker: str = "time.sleep(300)") -> bool:
    """A process this test started: above 1, outside our group and session, created after the
    test module was loaded, and running what this test runs (``/proc/<pid>/cmdline``)."""
    try:
        p = psutil.Process(pid)
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        return (pid > 1 and pid != os.getpid() and os.getpgid(pid) != os.getpgrp()
                and os.getsid(pid) != os.getsid(0) and p.create_time() >= STARTED - 1
                and marker in cmdline)
    except (OSError, psutil.NoSuchProcess):
        return False


def _kill_left_over(pidfile: Path) -> None:
    """A step's tool a failing case left running: ended, after the check that it is ours."""
    try:
        pid = int(pidfile.read_text())
    except (OSError, ValueError):
        return
    if not _gone(pid) and _ours(pid):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


async def _until(pred, what: str, timeout: float = 30.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        if await pred() if asyncio.iscoroutinefunction(pred) else pred():
            return
        await asyncio.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


@pytest_asyncio.fixture
async def env(tmp_path: Path, monkeypatch):
    """The production chain AgentAdapter -> JobManager -> RunHandle -> run_tool_process, real
    child processes; ``dag_runner.submit_workflow`` is a stand-in running the plan's steps one
    after another (as the runner does)."""
    from topdown_agent.agent import run_wake
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.api.deps import clear_job_manager, set_job_manager
    from topdown_agent.runtime import state_db
    from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("TOPDOWN_TOOL_DETECT", "0")
    monkeypatch.setattr(run_wake, "available", lambda: False)
    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 0.2)
    store = await make_job_store(tmp_path)
    await seed_thread(store, TH)
    jm = JobManager(_Service(), tmp_path, store, LineageStore())
    set_job_manager(jm)
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")
    template = MagicMock()
    template.steps, template.edges = [], []
    monkeypatch.setattr("topdown_agent.templates.loader.validate",
                        lambda dag_dict, origin="user", specs=None: template)
    out_root = tmp_path / "out"
    out_root.mkdir()
    monkeypatch.setattr(adapter, "_alloc_output_dir", AsyncMock(return_value=str(out_root)))
    ctl: dict = {"submitted": [], "dirs": []}

    async def runner(job_manager, *, job_group_id, output_root, **kw):
        runs = []
        for i in range(2):
            ctl["submitted"].append(i)
            out = Path(output_root) / f"step-{i}"
            out.mkdir(parents=True, exist_ok=True)
            ctl["dirs"].append(out)
            ref = await job_manager.submit_step(
                tool="toppic", input_specs=[real_input(Path(output_root).parent / "in")],
                output_dir=str(out), params={}, job_group_id=job_group_id,
                thread_id=kw.get("thread_id"), metadata={"workflow_step_id": f"s{i}"})
            node = await job_manager._await_node(ref.node_id)
            runs.append(StepRun(f"s{i}", "toppic", ref.node_id, node.status, str(out),
                                error_code=node.error_code))
            if node.status != "COMPLETED":
                break
        failed = next((r.step_id for r in runs if r.status != "COMPLETED"), None)
        return WorkflowRef(job_group_id=job_group_id, template_id="t", output_dir=str(output_root),
                           head_node_id=None, tail_node_id=None, steps=runs, failed_at=failed)

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", runner)
    try:
        yield SimpleNamespace(jm=jm, store=store, adapter=adapter, ctl=ctl, tmp=tmp_path)
    finally:
        for d in ctl["dirs"]:
            _kill_left_over(d / "step.pid")
        tasks = list(adapter._pipeline_tasks.values())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        clear_job_manager()
        await store.close()
        await state_db.aclose_stores()


async def _start(env):
    return await env.adapter.submit_dag_oneshot(
        steps=[{"step_id": "s0", "tool": "msconvert"}, {"step_id": "s1", "tool": "msconvert"}],
        edges=[], raw_paths=[], fasta_path=None, overrides=None, idempotency_key=None, thread_id=TH,
        panel="bottom-up", tab_id=TAB)


async def _step_pid(env, idx: int) -> int:
    def written() -> bool:
        return (len(env.ctl["dirs"]) > idx and (env.ctl["dirs"][idx] / "step.pid").exists()
                and (env.ctl["dirs"][idx] / "step.pid").read_text() != "")
    await _until(written, f"step {idx}'s process to start")
    pid = int((env.ctl["dirs"][idx] / "step.pid").read_text())
    assert _ours(pid)
    return pid


async def _states(store, group: str) -> tuple[dict, list[tuple[str, str | None]]]:
    run = await store.get_run(job_group_id=group)
    nodes = await store.list_nodes_by_job_group(group)
    return run, [(n.status, n.error_code) for n in nodes]


@pytest.mark.asyncio
async def test_a_stop_mid_step_one_records_interrupted_and_nothing_cancelled(env) -> None:
    """Acceptance ②: the lifespan closes while step 1 of 2 runs."""
    from topdown_agent.api.app import app

    async with app.router.lifespan_context(app):
        pre_ref, task = await _start(env)
        group = pre_ref["job_group_id"]
        pid = await _step_pid(env, 0)
    # the lifespan has drained: the tool was stopped, its result recorded
    await _until(lambda: _gone(pid), "the step's process to end")
    run, nodes = await _states(env.store, group)
    assert (run["state"], run["error_code"]) == ("INTERRUPTED", "BACKEND_SHUTDOWN"), run
    assert nodes == [("FAILED", "INTERRUPTED")], nodes
    assert env.ctl["submitted"] == [0], "step 2 must never start"
    async with env.store.read() as db:
        async with db.execute("SELECT count(*) AS n FROM runs WHERE state = 'CANCELLED'") as cur:
            assert (await cur.fetchone())["n"] == 0
        async with db.execute("SELECT count(*) AS n FROM nodes WHERE status = 'CANCELLED'") as cur:
            assert (await cur.fetchone())["n"] == 0
    assert task.done()


@pytest.mark.asyncio
async def test_a1_our_lifespan_unwinds_before_langgraphs(env) -> None:
    """A1: LangGraph cancels its runs when its own lifespan ends; ours, entered after it, ends
    first, so the stop is declared before any of our tasks can be cancelled by LangGraph."""
    from langgraph_api.timing import combine_lifespans

    from topdown_agent.api.app import app

    seen: list[bool] = []

    @contextlib.asynccontextmanager
    async def langgraph_base(_app):
        yield
        seen.append(task_lifecycle.shutting_down())

    async with combine_lifespans(langgraph_base, app.router.lifespan_context)(app):
        assert not task_lifecycle.shutting_down()
    assert seen == [True]


@pytest.mark.asyncio
async def test_user_cancel_is_still_cancelled(env) -> None:
    """Acceptance ④: with no stop under way, a cancel is the user's: CANCELLED."""
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    pid = await _step_pid(env, 0)
    assert await env.jm.cancel_group(group, reason="user") is not None
    await _until(lambda: _gone(pid), "the step's process to end")

    async def ended() -> bool:
        return (await env.store.get_run(job_group_id=group))["state"] == "CANCELLED"
    await _until(ended, "the run's end")
    _run, nodes = await _states(env.store, group)
    assert [s for s, _ in nodes] == ["CANCELLED"], nodes
    with contextlib.suppress(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_a2_create_run_is_refused_while_stopping(env) -> None:
    """A2 / acceptance ⑤: a run recorded after step 1 of the stop would have nobody to close it."""
    task_lifecycle.begin_shutdown()
    with pytest.raises(run_table.BackendStopping) as ei:
        await env.store.create_run(run_id="late", thread_id=TH, panel="bottom-up", tab_id=TAB,
                                   job_group_id="g-late", plan={"steps": []})
    assert ei.value.code == "BACKEND_STOPPING"
    assert await env.store.get_run(run_id="late") is None


@pytest.mark.asyncio
async def test_a_submission_while_stopping_is_503_backend_stopping(env, monkeypatch) -> None:
    """Acceptance ⑤ at the REST door."""
    from topdown_agent.api import dag as dag_api
    from topdown_agent.api.app import app

    monkeypatch.setattr(dag_api, "_get_adapter", lambda: env.adapter)
    task_lifecycle.begin_shutdown()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        resp = await c.post("/dag/submit", json={
            "steps": [{"step_id": "s0", "tool": "msconvert"}], "edges": [], "raw_paths": [],
            "thread_id": TH, "panel": "bottom-up", "tab_id": TAB})
    assert resp.status_code == 503, resp.text
    assert resp.json()["error_code"] == "BACKEND_STOPPING"
    async with env.store.read() as db, db.execute("SELECT count(*) AS n FROM runs") as cur:
        assert (await cur.fetchone())["n"] == 0


@pytest.mark.asyncio
async def test_a_second_pass_cancelled_by_the_stop_books_nothing(env, monkeypatch) -> None:
    """The third cancel branch (the second pass of a decision, ``_launch_second_pass``)."""
    await env.store.create_run(run_id="r2", thread_id=TH, panel="bottom-up", tab_id=TAB,
                               job_group_id="g2", plan={"steps": []})
    await env.store.transition_run(run_id="r2", to="RUNNING")
    booked: list[str] = []
    monkeypatch.setattr(env.adapter, "_book_run_end",
                        AsyncMock(side_effect=lambda run_id, status, *a, **k: booked.append(status)))
    started = asyncio.Event()

    async def runner(*a, **kw):
        started.set()
        await asyncio.sleep(300)

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", runner)
    graph = SimpleNamespace(template=None, abs_raws=[], abs_fasta=None, reused={},
                            view=SimpleNamespace(tools={}), ws_root=None, samples=None)
    env.adapter._launch_second_pass(
        {"run_id": "r2", "job_group_id": "g2", "thread_id": TH, "tab_id": TAB}, {},
        {"output_dir": str(env.tmp / "out")}, graph, seed=None, out={"pass": 2})
    await asyncio.wait_for(started.wait(), 10)
    task_lifecycle.begin_shutdown()
    await env.jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
    task = env.adapter._pipeline_tasks["g2"]
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert booked == []
    run = await env.store.get_run(run_id="r2")
    assert run["state"] == "INTERRUPTED"


# ── A3: the runner's short grace ───────────────────────────────────────────────────────────

def _stubborn_spec() -> ToolSpec:
    """A tool that ignores SIGTERM: only SIGKILL after the grace ends it."""
    def build(params, inputs, out):
        pidfile = Path(out) / "step.pid"
        return stepplan.StepPlan((stepplan.run([PY, "-c",
            "import os,signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"open({str(pidfile)!r},'w').write(str(os.getpid())); time.sleep(300)"]),))
    return ToolSpec(
        name="toppic", default_binary=PY, version="0", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=("*.out",), build_command=build,
        hooks={"parse_progress": lambda *a: None, "validate_inputs": lambda i, p: None},
        outputs=(OutputDecl("*.out", required=True),))


@pytest.mark.asyncio
async def test_a3_a_stopping_runner_reports_within_the_short_grace(tmp_path: Path) -> None:
    """A3: the tool's own grace is 30 s; the stop does not wait for it: the runner reports
    FAILED / INTERRUPTED within ``SHUTDOWN_STOP_SECONDS``, well inside the drain."""
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.runner import run_tool_process

    out = tmp_path / "node"
    out.mkdir()
    task = asyncio.create_task(run_tool_process(
        _stubborn_spec(), (real_input(tmp_path / "in"),), out,
        {"binary_path": PY, "run_id": "r"}, ToolServiceConfig(kill_grace_seconds=30.0),
        cancel_requested=asyncio.Event()))
    pidfile = out / "step.pid"
    pid = None
    try:
        await _until(lambda: pidfile.exists() and pidfile.read_text() != "", "the tool to start")
        pid = int(pidfile.read_text())
        assert _ours(pid, "SIG_IGN")
        task_lifecycle.begin_shutdown()
        t0 = time.monotonic()
        task.cancel()
        result = await task
        took = time.monotonic() - t0
        assert (result.status, result.error_code) == ("failed", "INTERRUPTED"), result
        assert took < task_lifecycle.SHUTDOWN_STOP_SECONDS + 1.5, took
    finally:
        if pid is not None and not _gone(pid) and _ours(pid, "SIG_IGN"):
            os.kill(pid, signal.SIGKILL)


# ── acceptance ③: a backend SIGKILLed under a running workflow, then restarted ─────────────

_CRASHING_BACKEND = r'''
import asyncio, sys
from pathlib import Path
from tests.runtime._real_backend import RealService, real_input
from topdown_agent.db.bootstrap import open_state
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore

async def main(state, ws, out):
    db = await open_state(Path(state))
    store = JobStore(db)
    await ThreadStore(db).set_workspace("t-crash", ws)
    await store.create_run(run_id="run-crash", thread_id="t-crash", panel="bottom-up",
                           tab_id="tab", job_group_id="g-crash",
                           plan={"steps": [{"step_id": "s0", "tool": "toppic"}], "edges": []})
    await store.transition_run(run_id="run-crash", to="RUNNING")
    jm = JobManager(RealService("outputs_then_sleep"), Path(ws), store, LineageStore())
    ref = await jm.submit_step(tool="toppic", input_specs=[real_input(Path(ws) / "in")],
                               output_dir=out, params={}, thread_id="t-crash",
                               job_group_id="g-crash", metadata={"workflow_step_id": "s0"})
    print(ref.node_id, flush=True)
    await asyncio.sleep(600)

asyncio.run(main(*sys.argv[1:4]))  # crashing-backend-for-test_interrupted
'''


@pytest.mark.asyncio
async def test_a_sigkilled_backend_restarts_into_interrupted_backend_crash(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    out = tmp_path / "out" / "s0"
    state = state_db_file(tmp_path).parents[1]
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    env.pop("STUDIO_STATE_DIR", None)
    backend = subprocess.Popen([sys.executable, "-c", _CRASHING_BACKEND, str(state), str(ws), str(out)],
                               stdout=subprocess.PIPE, text=True, env=env, start_new_session=True,
                               cwd=str(REPO))
    tool_pid = None
    try:
        assert backend.stdout is not None
        node_id = backend.stdout.readline().strip()
        assert node_id, "the test backend did not submit"
        await _until(lambda: (out / "step1.pid").exists() and (out / "step1.pid").read_text() != "",
                     "the tool to run")
        tool_pid = int((out / "step1.pid").read_text())
        assert _ours(backend.pid, "crashing-backend-for-test_interrupted")
        os.kill(backend.pid, signal.SIGKILL)
        backend.wait()
        await _until(lambda: _gone(tool_pid), "the supervisor to end the tool with its backend")

        store = await make_job_store(tmp_path)
        try:
            await JobManager(RealService("outputs_then_sleep"), tmp_path, store,
                             LineageStore()).recover_jobs()
            run, nodes = await _states(store, "g-crash")
        finally:
            await store.close()
        assert (run["state"], run["error_code"]) == ("INTERRUPTED", "BACKEND_CRASH"), run
        assert nodes == [("FAILED", "LOST")], nodes
    finally:
        if backend.poll() is None and _ours(backend.pid, "crashing-backend-for-test_interrupted"):
            backend.kill()
            backend.wait()
        if tool_pid and not _gone(tool_pid) and _ours(tool_pid):
            os.kill(tool_pid, signal.SIGKILL)


# ── A6 / A6′: the goal's completion claim and its wait ─────────────────────────────────────

class _Langgraph:
    """The worker's client: no run of the thread in flight, no interrupt."""

    def __init__(self) -> None:
        self.runs = SimpleNamespace(list=AsyncMock(return_value=[]))
        self.threads = SimpleNamespace(get_state=AsyncMock(return_value={"tasks": []}))


@pytest.mark.asyncio
async def test_interrupted_job_blocks_claim_but_not_wait(tmp_path: Path, monkeypatch) -> None:
    from topdown_agent.agent import goal as goal_mode
    from topdown_agent.agent.tools.goal import build_goal_tools
    from topdown_agent.runtime import state_db

    store = await make_job_store(tmp_path)
    monkeypatch.setattr(state_db, "get_job_store", lambda: store)
    try:
        await seed_thread(store, TH)
        await store.create_run(run_id="r-ev", thread_id=TH, panel="bottom-up", tab_id=TAB,
                               job_group_id="g-ev", plan={"steps": []})
        await store.finish_run("r-ev", aggregate_status="COMPLETED")
        await store.create_run(run_id="r", thread_id=TH, panel="bottom-up", tab_id=TAB,
                               job_group_id="g", plan={"steps": []})
        await store.transition_run(run_id="r", to="RUNNING")
        await store.transition_run(run_id="r", to="INTERRUPTED", error_code="BACKEND_SHUTDOWN")
        assert await store.thread_has_active_jobs(TH) is False
        assert await store.thread_has_active_jobs(TH, unresolved=True) is True
        await asyncio.to_thread(goal_mode.create, TH, "compare results")
        tool = next(t for t in build_goal_tools(None) if t.name == "update_goal")
        await tool.ainvoke(
            {
                "action": "set_requirements",
                "requirements": [{
                    "excerpt": "compare results", "source": "objective",
                    "check_kind": "judgment", "acceptance": "results compared",
                }],
            },
            {"configurable": {"thread_id": TH}},
        )
        receipt = json.loads(await tool.ainvoke(
            {
                "action": "claim",
                "requirements": [{
                    "id": "R1", "outcome": "met",
                    "evidence": [
                        {"kind": "run", "run_id": "r-ev"},
                        {"kind": "judgment", "text": "compared", "refs": ["R1#0"]},
                    ],
                }],
                "note": "report ready",
            },
            {"configurable": {"thread_id": TH}},
        ))
        assert receipt["error_code"] == "GOAL_RUNS_PENDING", receipt
        assert goal_mode.load(TH)["status"] == "active"
    finally:
        await store.close()


# ── A8 (back end): the run state reaches the canvas as a word, not as "unknown" ────────────

def test_a8_the_canvas_projection_names_interrupted() -> None:
    from topdown_agent.service import dag_status

    body = dag_status.project({}, {"state": "INTERRUPTED", "rev": 1}, None, closed=False,
                              plan={}, excluded=set(), excluded_steps=set())
    assert body["tab_state"] == "interrupted" and "raw" not in body


# ── D-122: the stop's windows ──────────────────────────────────────────────────────────────

async def _run_row(store, group: str) -> dict:
    async with store.read() as db, db.execute(
            "SELECT state, error_code, attempt FROM runs WHERE job_group_id = ?", (group,)) as cur:
        return dict(await cur.fetchone())


@pytest.mark.asyncio
async def test_a_stop_between_the_record_and_the_runner_starts_nothing(env, monkeypatch) -> None:
    """A2: the stop lands after create_run and before the runner moves the run to RUNNING:
    the interrupted run is no resume, nothing starts and it stays INTERRUPTED, attempt 1."""
    real = env.store.create_run

    async def then_stop(**kw):
        await real(**kw)
        task_lifecycle.begin_shutdown()
        await env.jm.interrupt_owned(run_table.BACKEND_SHUTDOWN)
    monkeypatch.setattr(env.store, "create_run", then_stop)
    pre_ref, task = await _start(env)
    with contextlib.suppress(BaseException):
        await asyncio.wait_for(task, 10)
    assert await _run_row(env.store, pre_ref["job_group_id"]) == {
        "state": "INTERRUPTED", "error_code": "BACKEND_SHUTDOWN", "attempt": 1}
    assert env.ctl["submitted"] == [], "nothing may start after the stop"


@pytest.mark.asyncio
async def test_a_step_after_the_stop_is_refused(env, monkeypatch) -> None:
    """T-5 of acceptance 2: step 1 ends by itself inside the drain's grace; the step after it
    is not submitted (submit_step refuses while the backend stops)."""
    from topdown_agent.api.app import app

    monkeypatch.setattr(task_lifecycle, "GRACE_SECONDS", 8.0)
    (env.tmp / "out" / "QUICK").write_text("")
    async with app.router.lifespan_context(app):
        pre_ref, _task = await _start(env)
        await _until(lambda: len(env.ctl["dirs"]) >= 1, "step 1 to be submitted")
    run, nodes = await _states(env.store, pre_ref["job_group_id"])
    assert (run["state"], run["error_code"]) == ("INTERRUPTED", "BACKEND_SHUTDOWN"), run
    assert nodes == [("COMPLETED", None)], nodes


@pytest.mark.asyncio
async def test_a_submit_cut_by_the_stop_books_its_version_row_like_its_node(tmp_path: Path) -> None:
    """A9: the node is FAILED/INTERRUPTED, and so is its node_runs row (not CANCELLED)."""
    class _StopDuringSubmit(_Service):
        async def submit(self, *a, **kw):
            task_lifecycle.begin_shutdown()
            raise asyncio.CancelledError()

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH)
        jm = JobManager(_StopDuringSubmit(), tmp_path, store, LineageStore())
        with pytest.raises(asyncio.CancelledError):
            await jm.submit_step(tool="toppic", input_specs=[real_input(tmp_path / "in")],
                                 output_dir=str(tmp_path / "o"), params={}, thread_id=TH)
        async with store.read() as db, db.execute(
                "SELECT n.status, n.error_code, r.status AS run_status FROM nodes n "
                "JOIN node_runs r ON r.node_id = n.node_id") as cur:
            rows = [dict(r) for r in await cur.fetchall()]
    finally:
        await store.close()
    assert rows == [{"status": "FAILED", "error_code": "INTERRUPTED", "run_status": "FAILED"}], rows


def test_a_run_whose_every_step_was_excluded_is_completed() -> None:
    """§2.3 with decisions: excluded entries are no failure, and nothing else is left."""
    manifest = {"steps": [{"step_id": "s0", "node_id": "a", "status": "FAILED", "excluded": True}]}
    assert recovered_tab_verdict(manifest, {"a": ("FAILED", "NON_ZERO_EXIT")})[0] == "COMPLETED"


@pytest.mark.asyncio
async def test_a_resume_clears_the_interruption_code() -> None:
    db = await _mem_db()
    await _insert(db, "r", state="RUNNING")
    await run_table.apply_transition(db, "r", "INTERRUPTED", error_code="BACKEND_SHUTDOWN")
    await run_table.apply_transition(db, "r", "RUNNING")
    assert (await _row(db, "r"))["error_code"] is None
    await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["QUEUED", "NEEDS_DECISION", "INTERRUPTED"])
async def test_a_run_without_nodes_is_unresolved_in_every_open_state(tmp_path: Path, state: str) -> None:
    """A6': in flight with no node yet, waiting for a decision, or interrupted: no completion over it."""
    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, TH)
        await store.create_run(run_id="r", thread_id=TH, panel="bottom-up", tab_id=TAB,
                               job_group_id="g", plan={"steps": []})
        async with store.transaction() as db:       # test set-up: the state as such
            await db.execute("UPDATE runs SET state = ? WHERE run_id = 'r'", (state,))
        assert await store.thread_has_active_jobs(TH, unresolved=True) is True
    finally:
        await store.close()
