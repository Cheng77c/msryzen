"""P0-6a fix round 1, DEC-043 s2 and s3: whole-run cancel, shield, fan-out.

No real processes and no signals: the "process" is an asyncio task behind a
handle (so nothing here can hit a pid). The real-process cancel stays in
test_group_cancel_and_tables.py (CONSTRAINTS s5 guards live there).
"""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult

TH = "t-test"


class _Proc:
    """A handle whose 'process' stops ``stop_delay`` s after cancel(). A cancel
    aimed at whoever awaits wait() is absorbed — uncancel, return a cancelled
    result — exactly what service/runner.py:1629-1635 does."""

    def __init__(self, run_id: str, tool: str, out: str, stop_delay: float,
                 natural: float | None = None) -> None:
        self._natural = natural
        self.run_id, self.log_file, self._tool, self._out = run_id, None, tool, out
        self._stop, self._delay = asyncio.Event(), stop_delay
        self.cancel_calls = 0
        self._task = asyncio.create_task(self._run())

    def _res(self, status: str) -> ToolResult:
        now = _utcnow()
        return ToolResult(tool=self._tool, run_id=self.run_id, status=status, output_dir=self._out,
                          output_files=(), params_used={}, exit_code=None, started_at=now,
                          finished_at=now, duration_seconds=0.0)

    async def _run(self) -> ToolResult:
        try:
            if self._natural is not None:             # a run that simply finishes
                try:
                    await asyncio.wait_for(self._stop.wait(), self._natural)
                except asyncio.TimeoutError:
                    return self._res("completed")
            else:
                await self._stop.wait()
            await asyncio.sleep(self._delay)
            return self._res("cancelled")
        except asyncio.CancelledError:
            t = asyncio.current_task()
            while t.cancelling():
                t.uncancel()
            return self._res("cancelled")

    async def wait(self, timeout=None) -> ToolResult:
        return await self._task

    def cancel(self) -> bool:
        self.cancel_calls += 1
        if self._task.done():
            return False
        self._stop.set()
        return True

    def get_progress(self):
        return None

    @property
    def stopped(self) -> bool:
        return self._task.done()


class _Svc:
    def __init__(self, stop_delay: float | list[float] = 0.0, natural: dict | None = None) -> None:
        self.delay, self.procs, self.calls, self.natural = stop_delay, [], [], natural or {}

    async def submit(self, tool, specs, output_dir, params=None, **kw):
        self.calls.append((tool, output_dir, dict(params or {})))
        n = len(self.procs)
        delay = self.delay[n] if isinstance(self.delay, list) else self.delay
        p = _Proc(f"run-{n}", tool, output_dir, delay, self.natural.get(n))
        self.procs.append(p)
        return p

    def list_tools(self):
        return []

    def locate(self, spec):
        return "/bin/true", None


@pytest_asyncio.fixture
async def store(tmp_path: Path):
    s = await make_job_store(tmp_path)
    await seed_thread(s, TH)
    yield s
    await s.close()


async def _drain(jm: JobManager, svc: _Svc, *tasks: asyncio.Task) -> None:
    for t in tasks:
        t.cancel()
    for p in svc.procs:
        p.cancel()
    await asyncio.gather(*tasks, *(p._task for p in svc.procs), return_exceptions=True)
    await asyncio.gather(*list(jm._watchers.values()), return_exceptions=True)


# ── DEC-043 s2: what the shield in _await_node buys (E7) ─────────────────────


async def _three_steps(tmp_path: Path, store: JobStore, *, unshielded: bool = False):
    svc = _Svc(stop_delay=1.0)                        # a step needs 1 s to stop
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    if unshielded:                                    # the pre-P0-6a _await_node
        async def plain_await(node_id):
            async with jm._lock:
                task = jm._watchers.get(node_id)
            if task is not None:
                await task
            return await jm._store.get_node(node_id)
        jm._await_node = plain_await                  # type: ignore[method-assign]
    group = "jg-shield"

    async def runner():
        for name in ("A", "B", "C"):
            out = tmp_path / name
            out.mkdir()
            ref = await jm.submit_step(
                tool="toppic", input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="m")],
                output_dir=str(out), params={"step": name}, job_group_id=group, thread_id=TH)
            await jm._await_node(ref.node_id)

    task = asyncio.create_task(runner())
    jm.pipeline_tables.tasks[group] = task
    while not svc.calls:
        await asyncio.sleep(0.01)
    await jm.cancel_group(group, grace=0.2)           # shorter than the 1 s the step needs
    await asyncio.sleep(1.5)                          # whatever keeps going shows itself
    started = [c[2]["step"] for c in svc.calls]
    state = "cancelled" if task.cancelled() else ("done" if task.done() else "running")
    await _drain(jm, svc, task)
    return started, state


@pytest.mark.asyncio
async def test_e7_with_the_shield_a_cancelled_run_starts_nothing_more(
        tmp_path, store, monkeypatch) -> None:
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no signal in this test"))
    monkeypatch.setattr(os, "killpg", lambda *a: pytest.fail("no signal in this test"))
    started, state = await _three_steps(tmp_path, store, unshielded=False)
    assert started == ["A"] and state == "cancelled"


@pytest.mark.asyncio
async def test_e7_cancelling_whoever_awaits_a_node_does_not_cancel_its_watcher(
        tmp_path, store) -> None:
    """The shield itself. A run awaits its node through `_await_node`; cancelling
    that run (cancel_group) must leave the node's watcher alone: the watcher is
    what books the node's final state, and a cancel sent through it is swallowed
    by the run's own cancel handling (service/runner.py:1629-1635 uncancels and
    returns), so the runner would carry on with its next step. Without the shield
    the watcher is cancelled along with the waiter."""
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    release = asyncio.Event()

    async def watcher_body():
        await release.wait()
    watcher = asyncio.create_task(watcher_body())
    jm._watchers["n1"] = watcher
    waiter = asyncio.create_task(jm._await_node("n1"))
    await asyncio.sleep(0.05)

    waiter.cancel()
    await asyncio.gather(waiter, return_exceptions=True)

    assert waiter.cancelled()
    assert not watcher.done(), "cancelling the waiter cancelled the node's watcher"
    release.set()
    await watcher


# ── DEC-043 s3: fan-out cancelled midway, through the real dag_runner ────────


@dataclass
class _Step:
    step_id: str
    tool: str
    params: dict = field(default_factory=dict)
    inputs: tuple = ()
    map_over: str | None = None


@dataclass
class _Template:
    id: str
    steps: list
    edges: list


async def _fanout(tmp_path: Path, store: JobStore, monkeypatch, *, stop_delay=0.0,
                  cpus=4, running=1, natural=None, files="abc"):
    gate = resource_gate.ResourceGate(cpus=cpus, poll_seconds=0.01)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _Svc(stop_delay, natural)
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    template = _Template("t-fan", [_Step("umpire", "diaumpire", params={"threads": 4})], [])
    group = "jg-fan"
    # 3 shards, each taking every share of the host: one runs, two queue at the gate
    task = asyncio.create_task(submit_workflow(
        jm, template=template, raw_files=[f"/data/{k}.mzML" for k in files], fasta_path=None,
        output_root=tmp_path, job_group_id=group, thread_id=TH))
    jm.pipeline_tables.tasks[group] = task
    for _ in range(300):
        if len(svc.calls) >= running:
            break
        await asyncio.sleep(0.01)
    return jm, svc, gate, group, task


@pytest.mark.asyncio
async def test_e3b_shards_queued_at_the_gate_are_not_started_after_the_cancel(
        tmp_path, store, monkeypatch) -> None:
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no signal in this test"))
    monkeypatch.setattr(os, "killpg", lambda *a: pytest.fail("no signal in this test"))
    # Shard a runs alone and finishes; b and c then run side by side (room for two)
    # and d queues at the gate. b stops at once on cancel, c takes 0.5 s: d is
    # admitted the moment b goes — while the cancel is still waiting for c.
    jm, svc, gate, group, task = await _fanout(
        tmp_path, store, monkeypatch, stop_delay=[0.0, 0.0, 0.5, 0.0], natural={0: 0.05},
        cpus=8, running=3, files="abcd")
    assert len(svc.calls) == 3

    out = await jm.cancel_group(group, grace=5)
    await asyncio.sleep(0.3)

    assert out["found"] is True
    assert len(svc.calls) == 3, f"a shard started after the cancel: {svc.calls}"
    nodes = await store.list_nodes_by_job_group(group)
    # P2-M1 (N25): the shard waiting at the gate is a node too (PENDING, queued) and ends
    # CANCELLED without ever having been started (svc.calls is still 3).
    assert sorted(n.status for n in nodes) == ["CANCELLED", "CANCELLED", "CANCELLED", "COMPLETED"], \
        [n.status for n in nodes]
    assert not jm._active_handles and all(p.stopped for p in svc.procs)
    assert gate.used == 0
    await _drain(jm, svc, task)


@pytest.mark.asyncio
async def test_e3_a_cancel_between_the_handle_and_its_registration_leaves_nothing_running(
        tmp_path, store, monkeypatch) -> None:
    """The window in submit_step after service.submit returned a handle and before
    it is registered: the cancel used to skip the cleanup (it only caught
    Exception), leaving a started run nobody watches."""
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no signal in this test"))
    monkeypatch.setattr(os, "killpg", lambda *a: pytest.fail("no signal in this test"))
    real = store.update_node_running

    async def slow(node_id, run_id, *a, **k):         # widen the window
        await asyncio.sleep(0.6)
        return await real(node_id, run_id, *a, **k)
    store.update_node_running = slow                  # type: ignore[method-assign]

    jm, svc, gate, group, task = await _fanout(tmp_path, store, monkeypatch)
    out = await jm.cancel_group(group, grace=5)

    assert len(svc.calls) == 1 and svc.procs[0].cancel_calls >= 1
    assert svc.procs[0].stopped, "the started run was left running"
    nodes = await store.list_nodes_by_job_group(group)
    assert [n.status for n in nodes] == ["CANCELLED"], [n.status for n in nodes]
    assert gate.used == 0 and not jm._active_handles
    await _drain(jm, svc, task)


@pytest.mark.asyncio
async def test_a_group_being_cancelled_refuses_new_steps(tmp_path, store) -> None:
    """The 'cancelling' mark: nothing may start under a group while it is set."""
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    jm._cancelling.add("jg-x")
    with pytest.raises(asyncio.CancelledError):
        await jm.submit_step(
            tool="toppic", input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="m")],
            output_dir=str(tmp_path / "o"), params={}, job_group_id="jg-x", thread_id=TH)
    assert svc.calls == []
