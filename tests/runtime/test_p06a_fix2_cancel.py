"""P0-6a fix round 2 (DEC-043 follow-up): cancelling mark lifetime, a failing
bookkeeping write during a cancel, and what run.json says after a whole-run
cancel. No real processes, no signals (fake handles)."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.runtime.test_p06a_fix1_cancel import TH, _drain, _Step, _Svc, _Template, store  # noqa: F401 -- fixtures by name
from topdown_agent.runtime import resource_gate
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import InputSpec, InputType


def _no_signals(monkeypatch) -> None:
    monkeypatch.setattr(os, "kill", lambda *a: pytest.fail("no signal in this test"))
    monkeypatch.setattr(os, "killpg", lambda *a: pytest.fail("no signal in this test"))


@pytest.mark.asyncio
async def test_the_cancelling_mark_stays_until_the_runner_has_ended(tmp_path, store, monkeypatch) -> None:
    """A runner that outlives cancel_group's deadline (it swallows the cancel for a
    while, as a run waiting at the resource gate can) must still be refused every
    new step: the mark used to go the moment cancel_group returned."""
    _no_signals(monkeypatch)
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    group = "jg-slow"
    go_on = asyncio.Event()
    outcome: list[str] = []

    async def stubborn_runner() -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass                                       # swallowed: keeps going
        await go_on.wait()
        try:
            await jm.submit_step(
                tool="toppic", input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="m")],
                output_dir=str(tmp_path / "o"), params={"step": "B"}, job_group_id=group, thread_id=TH)
            outcome.append("started")
        except asyncio.CancelledError:
            outcome.append("refused")

    task = asyncio.create_task(stubborn_runner())
    jm.pipeline_tables.tasks[group] = task
    await asyncio.sleep(0.05)

    out = await jm.cancel_group(group, grace=0.1)       # returns while the runner lives
    assert out["found"] and not task.done()
    assert group in jm._cancelling, "the mark went while the runner was still alive"

    go_on.set()
    await asyncio.wait({task}, timeout=2)
    assert outcome == ["refused"] and svc.calls == []
    await asyncio.sleep(0)
    assert group not in jm._cancelling, "the mark must go when the runner has ended"


@pytest.mark.asyncio
async def test_a_failing_bookkeeping_write_does_not_turn_a_cancel_into_another_error(
        tmp_path, store) -> None:
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    real_insert = store.insert_node_run

    async def mark_while_preparing(run):                # the cancel lands after the entry check
        await real_insert(run)
        jm._cancelling.add("jg-x")
    store.insert_node_run = mark_while_preparing        # type: ignore[method-assign]

    async def boom(*a, **k):
        raise RuntimeError("database is locked")
    store.finalize_node = boom                          # type: ignore[method-assign]
    (tmp_path / "o").mkdir()
    with pytest.raises(asyncio.CancelledError):
        await jm.submit_step(
            tool="toppic", input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="m")],
            output_dir=str(tmp_path / "o"), params={}, job_group_id="jg-x", thread_id=TH)
    assert svc.calls == []


async def _linear(tmp_path, store, monkeypatch, n_steps=2, stage="running"):
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=8, poll_seconds=0.01))
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    steps = [_Step(f"s{i + 1}", "diaumpire", params={"threads": 2}) for i in range(n_steps)]
    edges = [SimpleNamespace(src=f"s{i + 1}", dst=f"s{i + 2}") for i in range(n_steps - 1)]
    group = "jg-lin"
    task = asyncio.create_task(submit_workflow(
        jm, template=_Template("t-lin", steps, edges), raw_files=["/data/a.mzML"], fasta_path=None,
        output_root=tmp_path, job_group_id=group, thread_id=TH))
    jm.pipeline_tables.tasks[group] = task
    while not svc.calls:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)
    return jm, svc, group, task


@pytest.mark.asyncio
async def test_run_json_after_a_whole_run_cancel_settles_the_steps(tmp_path, store, monkeypatch) -> None:
    """G1-8: the step that was running stayed PENDING with no node and the run had no
    finished_at, while the agent is told to read this file."""
    _no_signals(monkeypatch)
    jm, svc, group, task = await _linear(tmp_path, store, monkeypatch)

    out = await jm.cancel_group(group, grace=5)
    await asyncio.sleep(0.3)

    manifest = json.loads(next(tmp_path.glob("t-lin__*/.run/run.json")).read_text())
    by_id = {s["step_id"]: s for s in manifest["steps"]}
    node = (await store.list_nodes_by_job_group(group))[0]
    assert out["found"] and node.status == "CANCELLED"
    assert by_id["s1"]["status"] == "CANCELLED" and by_id["s1"]["node_id"] == node.node_id
    assert by_id["s2"]["status"] == "SKIPPED"          # never started
    assert manifest["finished_at"], "the run has no end time"
    assert manifest.get("interrupted") == "cancelled"
    await _drain(jm, svc, task)


# ── shield vs. mark under gate contention (reviewer's E8) ────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("unshielded", [False, True], ids=["shield", "no_shield"])
async def test_e8_a_step_queued_at_the_gate_past_the_deadline_never_starts(
        tmp_path, store, monkeypatch, unshielded) -> None:
    """A is running; another run holds the gate for 2 s; B needs the gate. The cancel
    returns after 0.3 s (the deadline) with B still queued. B must not start when the
    gate frees. Before this round the mark went with cancel_group's return, so with
    the shield removed B started; the mark now stays until the runner has ended, and
    the shield keeps the cancel from being swallowed in the first place."""
    _no_signals(monkeypatch)
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.01)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    if unshielded:
        async def plain(node_id):
            async with jm._lock:
                t = jm._watchers.get(node_id)
            if t is not None:
                await t
            return await jm._store.get_node(node_id)
        jm._await_node = plain                          # type: ignore[method-assign]
    group = "jg-x"
    started = lambda: [c[2]["step"] for c in svc.calls]  # noqa: E731

    async def step(name: str, shares: int):
        taken = await gate.acquire(shares, label=name)
        try:
            ref = await jm.submit_step(
                tool="toppic", input_specs=[InputSpec(path="/x", input_type=InputType.PRIMARY, name="m")],
                output_dir=str(tmp_path / name), params={"step": name}, job_group_id=group, thread_id=TH)
            return await jm._await_node(ref.node_id)
        finally:
            gate.release(taken, label=name)

    async def runner_x():
        (tmp_path / "A").mkdir()
        (tmp_path / "B").mkdir()
        await step("A", 2)
        await step("B", 3)

    async def other_run_y():
        taken = await gate.acquire(2, label="Y")
        await asyncio.sleep(2.0)
        gate.release(taken, label="Y")

    x = asyncio.create_task(runner_x())
    jm.pipeline_tables.tasks[group] = x
    while "A" not in started():
        await asyncio.sleep(0.01)
    y = asyncio.create_task(other_run_y())
    await asyncio.sleep(0.05)
    await jm.cancel_group(group, grace=0.3)
    await asyncio.sleep(2.5)

    assert started() == ["A"], f"a step started after the cancel: {started()}"
    await _drain(jm, svc, x, y)


# ── S2 item 7: run.json of a cancelled run, steps terminal with finished_at ──


def _manifest(tmp_path: Path, pattern: str) -> dict:
    return json.loads(next(tmp_path.glob(pattern)).read_text())


@pytest.mark.asyncio
async def test_s2_every_step_has_a_terminal_state_and_finished_at_after_a_cancel(
        tmp_path, store, monkeypatch) -> None:
    _no_signals(monkeypatch)
    jm, svc, group, task = await _linear(tmp_path, store, monkeypatch)
    await jm.cancel_group(group, grace=5)
    await asyncio.sleep(0.3)
    manifest = _manifest(tmp_path, "t-lin__*/.run/run.json")
    for s in manifest["steps"]:
        assert s["status"] in ("CANCELLED", "SKIPPED", "COMPLETED", "FAILED"), s
        assert s.get("finished_at"), s
    await _drain(jm, svc, task)


@pytest.mark.asyncio
async def test_s2_e16_a_run_cancelled_while_queued_is_settled(
        tmp_path, store, monkeypatch) -> None:
    """The first step waits at the resource gate: run.json used to stay PENDING for good
    with no end time. Since P2-M1 (N25) the waiting step is a PENDING node with ``queued``;
    the cancel ends it CANCELLED and the step after it is SKIPPED."""
    _no_signals(monkeypatch)
    gate = resource_gate.ResourceGate(cpus=4, poll_seconds=0.01)
    monkeypatch.setattr(resource_gate, "GATE", gate)
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    hold = await gate.acquire(4, label="other-run")      # the whole machine is busy
    group = "jg-q"
    steps = [_Step("s1", "diaumpire", params={"threads": 2}), _Step("s2", "diaumpire", params={"threads": 2})]
    task = asyncio.create_task(submit_workflow(
        jm, template=_Template("t-q", steps, [SimpleNamespace(src="s1", dst="s2")]),
        raw_files=["/data/a.mzML"], fasta_path=None, output_root=tmp_path, job_group_id=group, thread_id=TH))
    jm.pipeline_tables.tasks[group] = task
    await asyncio.sleep(0.2)
    queued = await store.list_nodes_by_job_group(group)
    assert svc.calls == [] and [(n.status, n.metadata.get("queued")) for n in queued] == [("PENDING", True)]

    out = await jm.cancel_group(group, grace=2)
    await asyncio.sleep(0.2)
    gate.release(hold, label="other-run")

    manifest = _manifest(tmp_path, "t-q__*/.run/run.json")
    assert out["found"]
    assert [s["status"] for s in manifest["steps"]] == ["CANCELLED", "SKIPPED"], manifest
    assert [n.status for n in await store.list_nodes_by_job_group(group)] == ["CANCELLED"]
    assert all(s.get("finished_at") for s in manifest["steps"])
    assert manifest["finished_at"] and manifest.get("interrupted") == "cancelled"
    await _drain(jm, svc, task)


@pytest.mark.asyncio
async def test_s2_shards_that_never_started_are_listed_as_skipped(
        tmp_path, store, monkeypatch) -> None:
    _no_signals(monkeypatch)
    monkeypatch.setattr(resource_gate, "GATE", resource_gate.ResourceGate(cpus=2, poll_seconds=0.01))
    svc = _Svc()
    jm = JobManager(service=svc, workspace_root=tmp_path, store=store, lineage_store=LineageStore())
    group = "jg-sh"
    task = asyncio.create_task(submit_workflow(
        jm, template=_Template("t-sh", [_Step("conv", "msconvert", params={})], []),
        raw_files=[f"/data/{n}.raw" for n in "abc"], fasta_path=None,
        output_root=tmp_path, job_group_id=group, thread_id=TH))
    jm.pipeline_tables.tasks[group] = task
    while not svc.calls:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.1)
    assert len(svc.calls) < 3, "the gate let every shard start; the test needs one left waiting"

    await jm.cancel_group(group, grace=5)
    await asyncio.sleep(0.3)
    manifest = _manifest(tmp_path, "t-sh__*/.run/run.json")
    by_id = {s["step_id"]: s for s in manifest["steps"]}
    assert sorted(by_id) == ["conv[a]", "conv[b]", "conv[c]"], sorted(by_id)
    started = len(svc.calls)
    assert sum(1 for s in by_id.values() if s["status"] == "SKIPPED") == 3 - started
    assert all(s["status"] != "PENDING" and s.get("finished_at") for s in by_id.values())
    await _drain(jm, svc, task)
