"""P0-6a T9/T10 and the JobManager-level pieces (task tables, recovery lock).

T10 uses REAL child processes through the production chain
JobManager -> RunHandle -> run_tool_process. CONSTRAINTS §5: a signal is only ever
sent by the code under test to a process this test started; before anything is
asserted about a pid it is checked to be above 1, outside our process group and
session, created after the test began, and the sleeper this test launched. The
test itself sends no signal except, in ``finally``, to such a verified sleeper
left over by a failing run.
"""
from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import psutil
import pytest
import pytest_asyncio

from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.service import stepplan
from topdown_agent.service.specs import OutputDecl, ToolSpec

from tests.runtime._real_backend import PY, RealService, real_input
from tests.helpers.state import make_job_store, seed_thread, state_env

STARTED = time.time()


def _spec() -> ToolSpec:
    def build(params, inputs, out):
        out = Path(out)
        # (params are filtered through param_defs; the step kind rides on the dir name)
        if out.name.startswith("fail"):
            return stepplan.StepPlan((stepplan.run([PY, "-c", "import sys; sys.exit(3)"]),))
        pidfile = out / "step.pid"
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


def _assert_ours(pid: int) -> None:
    assert pid > 1 and pid != os.getpid()
    assert os.getpgid(pid) != os.getpgrp() and os.getsid(pid) != os.getsid(0)
    p = psutil.Process(pid)
    assert p.create_time() >= STARTED - 1, "created before this test: not ours"
    assert "time.sleep(300)" in " ".join(p.cmdline()), p.cmdline()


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
async def env(tmp_path: Path, monkeypatch):  # type: ignore[no-untyped-def]
    from topdown_agent.agent.adapter import AgentAdapter
    from topdown_agent.api.deps import clear_job_manager, set_job_manager
    from topdown_agent.runtime.dag_runner import StepRun, WorkflowRef

    state_env(monkeypatch, tmp_path)          # the REST handlers' own stores open the same state
    await seed_thread(store := await make_job_store(tmp_path), "th-cancel")
    jm = JobManager(_Service(), tmp_path, store, LineageStore())
    set_job_manager(jm)
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)    # the product asks ToolService.locate
    adapter = AgentAdapter(jm, svc, tmp_path / "ws")

    template = MagicMock()
    template.steps, template.edges = [], []
    monkeypatch.setattr("topdown_agent.templates.loader.validate",
                        lambda dag_dict, origin="user", specs=None: template)
    thread_store = MagicMock()
    thread_store.initialize = AsyncMock(return_value=None)
    monkeypatch.setattr("topdown_agent.runtime.state_db.get_thread_store", lambda: thread_store)
    out_root = tmp_path / "out"
    out_root.mkdir()
    adapter._alloc_output_dir = AsyncMock(return_value=str(out_root))  # type: ignore[method-assign]

    ctl: dict = {"plan": ["sleep"], "submitted": [], "pids": [], "dirs": []}

    async def runner(job_manager, *, job_group_id, output_root, **kw):
        """Stands in for dag_runner.submit_workflow: the steps of ``ctl['plan']`` one
        after another through the real JobManager, then a WorkflowRef."""
        runs = []
        for i, kind in enumerate(ctl["plan"]):
            ctl["submitted"].append(kind)
            if kind == "wait":                       # no node: a step waiting for a slot
                await asyncio.sleep(300)
            out = Path(output_root) / f"{kind}-{i}"
            out.mkdir(parents=True, exist_ok=True)
            ctl["dirs"].append(out)
            ref = await job_manager.submit_step(
                tool="toppic",
                input_specs=[real_input(Path(output_root).parent / "in")],
                output_dir=str(out), params={"mode": kind}, job_group_id=job_group_id,
                thread_id=kw.get("thread_id"), metadata={"workflow_step_id": f"s{i}"})
            node = await job_manager._await_node(ref.node_id)
            runs.append(StepRun(f"s{i}", "toppic", ref.node_id, node.status, str(out)))
            if node.status == "CANCELLED":           # dag_runner stops at a cancelled step
                break
        failed = next((r.step_id for r in runs if r.status != "COMPLETED"), None)
        return WorkflowRef(job_group_id=job_group_id, template_id="t", output_dir=str(output_root),
                           head_node_id=None, tail_node_id=None, steps=runs, failed_at=failed)

    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", runner)

    from topdown_agent.api.app import app
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    try:
        yield {"jm": jm, "store": store, "adapter": adapter, "ctl": ctl, "client": client,
               "tmp": tmp_path, "AgentAdapter": AgentAdapter}
    finally:
        for d in ctl["dirs"]:                         # a failing run must not leave a sleeper
            try:
                pid = int((d / "step.pid").read_text())
                if not _gone(pid):
                    _assert_ours(pid)
                    psutil.Process(pid).kill()
            except (OSError, ValueError, psutil.NoSuchProcess):
                pass
        await client.aclose()
        tasks = list(adapter._pipeline_tasks.values())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        clear_job_manager()
        await store.close()
        # the REST handlers opened the process-wide stores; close them with the test
        from topdown_agent.api.deps import get_job_store, get_thread_store, get_user_ops_log
        for getter in (get_job_store, get_thread_store):
            if getter.cache_info().currsize:
                await getter().close()
            getter.cache_clear()
        get_user_ops_log.cache_clear()          # it holds the store just closed


async def _start(env, key=None):
    pre_ref, task = await env["adapter"].submit_dag_oneshot(
        steps=[{"step_id": "s0", "tool": "msconvert"}], edges=[], raw_paths=[], fasta_path=None,
        overrides=None, idempotency_key=key, thread_id="th-cancel", panel="bottom-up",
        tab_id="tab-cancel")
    return pre_ref, task


async def _node_running(env, group: str, n: int) -> list:
    async def many():
        nodes = await env["store"].list_nodes_by_job_group(group)
        return len([x for x in nodes if x.status == "RUNNING"]) >= n
    await _until(many, f"{n} running node(s)")
    return await env["store"].list_nodes_by_job_group(group)


async def _tab_run(env):
    runs = await env["store"].list_tab_runs(
        thread_id="th-cancel", panel="bottom-up", tab_id="tab-cancel")
    return runs[0]


async def _await_pid(env, idx: int) -> int:
    pidfile = lambda: env["ctl"]["dirs"][idx] / "step.pid"  # noqa: E731

    async def written():
        return len(env["ctl"]["dirs"]) > idx and pidfile().exists() and pidfile().read_text() != ""
    await _until(written, "the step's process to start")
    pid = int(pidfile().read_text())
    _assert_ours(pid)
    return pid


@pytest.mark.asyncio
async def test_t10_rest_cancel_ends_the_running_step_and_the_queued_ones(env) -> None:
    env["ctl"]["plan"] = ["sleep", "sleep"]       # the 2nd is queued behind the 1st
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    pid = await _await_pid(env, 0)

    resp = await env["client"].post(f"/dag/runs/{group}/cancel")

    assert resp.status_code == 200, resp.text
    assert resp.json()["ok"] is True
    await _until(lambda: _gone(pid), "the real child process to end")
    assert env["ctl"]["submitted"] == ["sleep"], "the queued step must never be submitted"
    nodes = await env["store"].list_nodes_by_job_group(group)
    assert [n.status for n in nodes] == ["CANCELLED"]
    assert task.done()

    async def finished():
        return (await _tab_run(env))["finished_at"] is not None
    await _until(finished, "the run's summary")
    assert (await _tab_run(env))["aggregate_status"] == "CANCELLED"


@pytest.mark.asyncio
async def test_t10b_a_step_that_failed_first_keeps_the_run_failed(env) -> None:
    env["ctl"]["plan"] = ["fail", "sleep"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    pid = await _await_pid(env, 1)

    resp = await env["client"].post(f"/dag/runs/{group}/cancel")

    assert resp.status_code == 200, resp.text
    await _until(lambda: _gone(pid), "the real child process to end")
    nodes = await env["store"].list_nodes_by_job_group(group)
    assert sorted(n.status for n in nodes) == ["CANCELLED", "FAILED"]

    async def finished():
        return (await _tab_run(env))["finished_at"] is not None
    await _until(finished, "the run's summary")
    assert (await _tab_run(env))["aggregate_status"] == "FAILED"   # not rewritten to CANCELLED


@pytest.mark.asyncio
async def test_t10c_a_step_still_waiting_for_a_slot_is_stopped_with_the_task(env) -> None:
    """A step queued at the resource gate has no node, so cancelling nodes alone
    would leave it to start later: the task has to be stopped too."""
    env["ctl"]["plan"] = ["fail", "wait", "sleep"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]

    async def waiting():
        return "wait" in env["ctl"]["submitted"]
    await _until(waiting, "the runner to be waiting for a slot")

    resp = await env["client"].post(f"/dag/runs/{group}/cancel")

    assert resp.status_code == 200 and resp.json()["task_cancelled"] is True, resp.text
    assert task.done() and env["ctl"]["submitted"] == ["fail", "wait"]   # "sleep" never began

    async def finished():
        return (await _tab_run(env))["finished_at"] is not None
    await _until(finished, "the run's summary")
    assert (await _tab_run(env))["aggregate_status"] == "FAILED"


@pytest.mark.asyncio
async def test_a_run_started_by_one_adapter_is_cancellable_from_another(env) -> None:
    """REST and the agent each build their own adapter: the table is not theirs."""
    env["ctl"]["plan"] = ["sleep"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]
    pid = await _await_pid(env, 0)

    other = env["AgentAdapter"](env["jm"], env["adapter"]._svc, env["tmp"] / "ws2")
    assert group in other._pipeline_tasks
    assert await other.cancel(group) is True

    await _until(lambda: _gone(pid), "the real child process to end")
    nodes = await env["store"].list_nodes_by_job_group(group)
    assert [n.status for n in nodes] == ["CANCELLED"]


@pytest.mark.asyncio
async def test_cancel_of_an_unknown_run_is_404(env) -> None:
    resp = await env["client"].post("/dag/runs/no-such-group/cancel")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_a_live_runner_task_keeps_recover_tab_runs_off_its_run(env) -> None:
    """Between two steps every node of a live run is finished (here: one step
    failed, the runner waits for a slot before the next); recovery must not sum
    that run up as 'interrupted by a restart'."""
    env["ctl"]["plan"] = ["fail", "wait"]
    pre_ref, task = await _start(env)
    group = pre_ref["job_group_id"]

    async def settled():
        nodes = await env["store"].list_nodes_by_job_group(group)
        return len(nodes) == 1 and nodes[0].status == "FAILED" and "wait" in env["ctl"]["submitted"]
    await _until(settled, "the failed step and the runner's wait")

    assert not task.done()
    assert await env["jm"].recover_tab_runs() == []
    assert (await _tab_run(env))["finished_at"] is None
    task.cancel()


def test_the_recovery_lock_survives_contention_in_a_temporary_loop(tmp_path: Path) -> None:
    """P0-3b VERIFY 'review 3': a plain asyncio.Lock that contended in the loader's
    temporary loop raised 'bound to a different event loop' in the serving loop."""
    async def build() -> JobManager:
        store = await make_job_store(tmp_path)
        jm = JobManager(_Service(), tmp_path, store, LineageStore())

        async def holder():
            async with jm._recovery_lock:
                await asyncio.sleep(0.05)

        await asyncio.gather(holder(), holder())          # contend
        return jm

    jm = asyncio.run(build())

    async def serve() -> None:
        async def holder():
            async with jm._recovery_lock:
                await asyncio.sleep(0.02)
        await asyncio.gather(holder(), holder())           # contend again, new loop
        await jm.job_store.close()

    asyncio.run(serve())
