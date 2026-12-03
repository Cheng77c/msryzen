"""Tests for the L2-8 segment-1 long-tool interface contract."""
from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from tests.helpers.state import make_job_store, seed_thread, state_env
from topdown_agent.agent import run_wake, tool_registry
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import bash_ops
from topdown_agent.agent.tools import python_kernel as pk_tool
from topdown_agent.agent.tools import run_workflow as rw
from topdown_agent.agent.tools.bash_ops import BashSchema, build_bash_tools
from topdown_agent.runtime import background as bg
from topdown_agent.runtime import run_table
from topdown_agent.runtime.dag_runner import WorkflowRef
from topdown_agent.runtime.job_manager import JobManager
from topdown_agent.runtime.lineage import LineageStore
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service import kernel_host
from topdown_agent.service.sandbox import HUMAN_APPROVED_EXECUTION
from topdown_agent.workspace import layout

requires_bwrap = pytest.mark.skipif(shutil.which("bwrap") is None, reason="bubblewrap not installed")


@pytest.mark.parametrize(
    ("lookup", "expected"),
    [
        (("tool", "bash"), "auto"),
        (("op", "run_workflow.start"), "auto"),
        (("op", "convert_library.start"), "auto"),
        (("tool", "start_autosearch"), "always"),
        (("op", "control_autosearch.resume"), "always"),
        (("tool", "python_kernel"), "never"),
        (("tool", "terminal"), "never"),
        (("op", "run_workflow.cancel"), "never"),
        (("op", "convert_library.status"), "never"),
        (("op", "control_autosearch.pause"), "never"),
    ],
)
def test_tool_and_op_background_policies(lookup: tuple[str, str], expected: str) -> None:
    kind, key = lookup
    assert tool_registry.ToolPolicy().background == "never"
    source = tool_registry.TOOL_POLICY if kind == "tool" else tool_registry.OP_POLICY
    assert key in source, f"Missing policy entry: {key}"
    assert source[key].background == expected


def test_bash_schema_uses_max_runtime_and_run_in_background() -> None:
    fields = BashSchema.model_fields
    assert "timeout_s" not in fields
    assert "max_runtime_s" in fields and fields["max_runtime_s"].default is None
    assert "run_in_background" in fields and fields["run_in_background"].default is False
    assert "run_in_background" in bash_ops._SANDBOX_JOBS
    assert "timeout_s" not in bash_ops._SANDBOX_JOBS

    parsed = BashSchema(commands="echo hi")
    assert parsed.max_runtime_s is None and parsed.run_in_background is False
    with pytest.raises(ValidationError):
        BashSchema(commands="echo hi", max_runtime_s=0)


@requires_bwrap
@pytest.mark.asyncio
async def test_bash_run_in_background_and_max_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    await seed_thread(store, "t-bash-bg", ws)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    seen_policies: list[bg.WaitPolicy] = []
    orig_run = bg.run_or_background

    async def _spy_run(start, policy, **kw):
        seen_policies.append(policy)
        return await orig_run(start, policy, **kw)

    monkeypatch.setattr(bg, "run_or_background", _spy_run)
    jm = JobManager(SimpleNamespace(), ws, store, LineageStore())
    adapter = AgentAdapter(jm, SimpleNamespace(), ws)
    tool = build_bash_tools(adapter)[0]
    cfg = {"configurable": {"thread_id": "t-bash-bg", "tool_call_id": "tc-bash-1"}}
    token = HUMAN_APPROVED_EXECUTION.set(True)
    try:
        fast = await tool.ainvoke({"commands": "echo ok"}, cfg)
        assert "echo ok" not in fast and "ok" in fast
        assert seen_policies[-1].mode == "auto" and seen_policies[-1].exec_timeout_s is None

        rec_raw = await tool.ainvoke(
            {"commands": "sleep 0.2 && echo done", "run_in_background": True, "max_runtime_s": 5},
            {"configurable": {"thread_id": "t-bash-bg", "tool_call_id": "tc-bash-2"}},
        )
        rec = json.loads(rec_raw)
        assert rec["ok"] is True and rec["status"] == "background", rec
        assert rec["job_ref"]["kind"] == "bash" and rec["wake"] is True
        assert rec["next"]["action"] == "end_turn"
        assert seen_policies[-1].mode == "background_now" and seen_policies[-1].exec_timeout_s == 5.0

        for _ in range(100):
            row = await store.get_run(run_id=rec["job_ref"]["id"])
            if row and row["state"] in run_table.FINAL_STATES:
                break
            await asyncio.sleep(0.05)
        assert row is not None and row["state"] == run_table.COMPLETED

        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.2")
        monkeypatch.setattr(run_wake, "available", lambda: False)
        nowake_raw = await tool.ainvoke(
            {"commands": "sleep 1"},
            {"configurable": {"thread_id": "t-bash-bg", "tool_call_id": "tc-bash-3"}},
        )
        nowake = json.loads(nowake_raw)
        assert nowake["status"] == "background" and nowake["wake"] is False
        assert nowake["next"]["action"] == "check_log"

        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "5")
        killed = json.loads(await tool.ainvoke(
            {"commands": "sleep 10", "max_runtime_s": 1},
            {"configurable": {"thread_id": "t-bash-bg", "tool_call_id": "tc-bash-4"}},
        ))
        assert killed["ok"] is False and killed["error_code"] == "TIMEOUT"

        bg_killed_raw = await tool.ainvoke(
            {"commands": "sleep 10", "run_in_background": True, "max_runtime_s": 1},
            {"configurable": {"thread_id": "t-bash-bg", "tool_call_id": "tc-bash-5"}},
        )
        bg_killed = json.loads(bg_killed_raw)
        assert bg_killed["status"] == "background"
        for _ in range(100):
            krow = await store.get_run(run_id=bg_killed["job_ref"]["id"])
            if krow and krow["state"] in run_table.FINAL_STATES:
                break
            await asyncio.sleep(0.05)
        assert krow is not None and krow["state"] == run_table.FAILED
        assert krow["error_code"] == "EXEC_TIMEOUT"
    finally:
        HUMAN_APPROVED_EXECUTION.reset(token)
        await store.close()


def test_python_kernel_schema_rejects_above_600_and_guides_long_tools() -> None:
    assert kernel_host.DEFAULT_EXEC_TIMEOUT_S == 120
    assert kernel_host.MAX_EXEC_TIMEOUT_S == 600
    desc = pk_tool.PythonKernelSchema.model_fields["timeout_s"].description or ""
    assert "600" in desc and "bash" in desc and "run_workflow" in desc

    with pytest.raises(ValidationError):
        pk_tool.PythonKernelSchema(action="exec", code="1", timeout_s=601)
    with pytest.raises(ValidationError):
        pk_tool.PythonKernelSchema(action="exec", code="1", timeout_s=0)


@pytest.mark.asyncio
async def test_python_kernel_tool_rejects_timeout_above_600_without_killing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_kernel = SimpleNamespace(
        execute=AsyncMock(return_value=kernel_host.ExecResult(ok=True, value="42")),
        reset=AsyncMock(),
    )
    monkeypatch.setattr(kernel_host, "get_kernel", AsyncMock(return_value=fake_kernel))
    ws = tmp_path / "ws"
    ws.mkdir()
    adapter = SimpleNamespace(
        _workspace_root=ws,
        get_workspace_for_thread=AsyncMock(return_value=SimpleNamespace(root=ws)),
    )
    tool = pk_tool.build_python_kernel_tools(adapter)[0]
    cfg = {"configurable": {"thread_id": "t-pk"}}

    with pytest.raises(ValidationError):
        await tool.ainvoke({"action": "exec", "code": "1+1", "timeout_s": 601}, cfg)

    direct = json.loads(await tool.coroutine(action="exec", code="1+1", timeout_s=601, config=cfg))
    assert direct["ok"] is False and direct["error_code"] == "INVALID_ARGUMENT"
    assert fake_kernel.execute.await_count == 0

    valid = await tool.ainvoke({"action": "exec", "code": "42", "timeout_s": 600}, cfg)
    assert "42" in valid
    fake_kernel.execute.assert_awaited_once_with("42", timeout_s=600)


class _DummySvc:
    def list_tools(self):
        return []

    def locate(self, spec):
        return "/bin/true", None


async def _make_rw_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    await seed_thread(store, "t-rw-bg", ws)
    await store.ensure_lineage_root("rt-1", str(ws / "sample.raw"), thread_id="t-rw-bg")
    jm = JobManager(service=_DummySvc(), workspace_root=ws, store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, _DummySvc(), ws)
    from topdown_agent.repos import agent_requests
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": "t-rw-bg", "request_id": "req-1", "state": "working",
            "opened_by": "user", "user_message_id": "u-rw",
        })
    tools = {t.name: t for t in (rw.build_run_workflow_tools(adapter) + _edit_tools(adapter))}
    cfg = {"configurable": {"thread_id": "t-rw-bg", "request_id": "req-1", "tool_call_id": "tc-1"}}
    edit_env = json.loads(await tools["edit_workflow"].ainvoke(
        {"ops": [{"op": "add_step", "step_id": "convert", "tool": "msconvert"}]}, cfg,
    ))
    return store, adapter, tools["run_workflow"], edit_env["data"]["tab_id"], ws


def _edit_tools(adapter: AgentAdapter):
    from topdown_agent.agent.tools.edit_workflow import build_edit_workflow_tools
    return build_edit_workflow_tools(adapter)


@pytest.mark.asyncio
async def test_run_workflow_uses_background_threshold_and_flat_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(rw, "GRACE_SECONDS")
    store, adapter, tool, tab_id, ws = await _make_rw_env(tmp_path, monkeypatch)
    gate = asyncio.Event()
    submit_count = 0

    async def _submit(**kw):
        nonlocal submit_count
        submit_count += 1
        grp = f"grp-rw-{submit_count}"
        rid = f"run-rw-{submit_count}"
        await store.create_run(
            run_id=rid, thread_id=kw["thread_id"], panel=kw["panel"], tab_id=kw["tab_id"],
            job_group_id=grp, plan={}, idempotency_key=kw.get("idempotency_key"),
            request_id=kw.get("request_id"),
        )
        await store.transition_run(run_id=rid, to=run_table.RUNNING)
        await store.insert_node(NodeFact(
            node_id=f"nd-{submit_count}", root_id="rt-1", parent_node_id=None,
            job_group_id=grp, tool="msconvert", params={}, status="RUNNING",
        ))

        async def _done():
            await gate.wait()
            await store.finish_run(rid, aggregate_status=run_table.COMPLETED)
            return WorkflowRef(grp, "tpl", str(ws / "runs"), None, None)

        return ({"job_group_id": grp, "node_id": f"nd-{submit_count}", "root_id": "rt-1",
                 "output_dir": str(ws / "runs")}, asyncio.create_task(_done()))

    monkeypatch.setattr(adapter, "submit_dag_oneshot", _submit)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    raw = ws / "sample.raw"
    raw.write_text("x", encoding="utf-8")
    try:
        cfg = {"configurable": {"thread_id": "t-rw-bg", "request_id": "req-1", "tool_call_id": "tc-dup"}}
        rec = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "datasets": [str(raw)]}, cfg,
        ))
        assert rec["ok"] is True and rec["status"] == "background", rec
        assert "kind" not in rec and "data" not in rec
        assert rec["job_ref"] == {"id": "run-rw-1", "kind": "workflow"}
        assert rec["wake"] is True and rec["next"]["action"] == "end_turn"

        replay = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "datasets": [str(raw)]}, cfg,
        ))
        assert replay["job_ref"]["id"] == "run-rw-1" and submit_count == 1
        await store.finish_run("run-rw-1", aggregate_status=run_table.CANCELLED)

        monkeypatch.setattr(run_wake, "available", lambda: False)
        nowake = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "datasets": [str(raw)]},
            {"configurable": {"thread_id": "t-rw-bg", "request_id": "req-1", "tool_call_id": "tc-nowake"}},
        ))
        assert nowake["status"] == "background" and nowake["wake"] is False, nowake
        assert nowake["next"]["action"] == "check_log"
        await store.finish_run("run-rw-2", aggregate_status=run_table.CANCELLED)

        async def _finish_soon():
            await asyncio.sleep(0.06)
            gate.set()

        waker = asyncio.create_task(_finish_soon())
        monkeypatch.setattr(rw, "WAIT_SECONDS", 1.0)
        waited = json.loads(await tool.ainvoke(
            {"action": "start", "tab_id": tab_id, "datasets": [str(raw)], "wait": True},
            {"configurable": {"thread_id": "t-rw-bg", "request_id": "req-1", "tool_call_id": "tc-wait"}},
        ))
        await waker
        assert waited["kind"] == "run_result" and waited["status"] == "COMPLETED"
    finally:
        gate.set()
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["needs_decision", "already_terminal", "autosearch"])
async def test_monitor_background_skips_settle_when_externally_managed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    settle_calls: list[tuple[str, str]] = []

    async def _spy_settle(st, job_id, *, state, error_code, reason):
        settle_calls.append((job_id, state))

    monkeypatch.setattr(bg, "_settle_terminal", _spy_settle)
    try:
        await seed_thread(store, "th-mon")
        run_id = f"run-mon-{case}"
        if case == "autosearch":
            job_kind, val = "autosearch", {"status": "COMPLETED"}
        elif case == "needs_decision":
            await store.create_run(
                run_id=run_id, thread_id="th-mon", panel="bottom-up", tab_id="t1",
                job_group_id="grp-dec", plan={},
            )
            await store.transition_run(run_id=run_id, to=run_table.RUNNING)
            await store.enter_decision(run_id, {"reason": "partial_failure"})
            job_kind, val = "workflow", {"kind": "run_result", "status": "NEEDS_DECISION"}
        else:
            await store.create_run(
                run_id=run_id, thread_id="th-mon", panel="bottom-up", tab_id="t1",
                job_group_id="grp-fin", plan={},
            )
            await store.transition_run(run_id=run_id, to=run_table.RUNNING)
            await store.finish_run(run_id, aggregate_status=run_table.FAILED, error_code="STEP_ERR", reason="boom")
            job_kind, val = "workflow", {"kind": "run_result", "status": "COMPLETED"}
        job = SimpleNamespace(
            id=run_id, kind=job_kind, log_path="run.log",
            done=lambda: asyncio.sleep(0, result=val), progress=lambda: None,
            cancel=lambda: None, adopt=lambda: True,
        )
        await bg._monitor_background(asyncio.create_task(job.done()), job, store, None)
        assert settle_calls == []
    finally:
        await store.close()


async def _make_conv_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from tests.agent.test_run_wake import _Client
    from tests.service.test_transition_streaming import source_table
    from topdown_agent.agent import wake_delivery
    from topdown_agent.agent.tools import library
    from topdown_agent.repos import agent_requests

    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    client = _Client()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    await seed_thread(store, "t-conv-bg", ws)
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": "t-conv-bg", "request_id": "req-conv-1", "state": "working",
            "opened_by": "user", "user_message_id": "u-conv",
        })
    gate = tmp_path / "conv.gate"
    script = tmp_path / "gated_conv.py"
    script.write_text(
        f"import os, sys, time\n"
        f"sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})\n"
        f"while not os.path.exists({str(gate)!r}):\n    time.sleep(0.02)\n"
        f"from topdown_agent.service import library_conversion as c\nc.main()\n",
        encoding="utf-8",
    )
    orig_spawn = library.proc.spawn
    monkeypatch.setattr(
        library.proc, "spawn",
        lambda kind, argv, **kw: orig_spawn(kind, [sys.executable, str(script), *argv[3:]], **kw),
    )
    src = source_table(ws)
    jm = JobManager(service=_DummySvc(), workspace_root=ws, store=store, lineage_store=LineageStore())
    adapter = AgentAdapter(jm, _DummySvc(), ws)
    tool = library.build_library_tools(adapter)[0]
    return store, adapter, library, tool, src, gate


async def _wait_conv_state(store, run_id: str, timeout: float = 20.0) -> dict | None:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        cur = await store.get_run(run_id=run_id)
        if cur and cur["state"] in run_table.FINAL_STATES:
            return cur
        await asyncio.sleep(0.03)
    return await store.get_run(run_id=run_id)


async def _drain_conv_jobs(adapter, gate: Path) -> None:
    gate.touch()
    for t in list(getattr(adapter, "_library_conversion_jobs", {}).values()):
        if not t.done():
            t.cancel()
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(t, timeout=2.0)


@pytest.mark.asyncio
async def test_convert_library_uses_run_or_background_and_flat_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, adapter, library_mod, tool, src, gate = await _make_conv_env(tmp_path, monkeypatch)
    seen_policies: list[bg.WaitPolicy] = []
    orig_run = bg.run_or_background

    async def _spy_run(start, policy, **kw):
        seen_policies.append(policy)
        return await orig_run(start, policy, **kw)

    monkeypatch.setattr(bg, "run_or_background", _spy_run)
    try:
        gate.touch()
        fast = json.loads(await asyncio.wait_for(tool.ainvoke(
            {"action": "start", "source_path": str(src), "output_path": "fast.tsv"},
            {"configurable": {"thread_id": "t-conv-bg", "request_id": "req-conv-1", "tool_call_id": "tc-f"}},
        ), timeout=20.0))
        assert fast["status"] == "converted" and seen_policies[-1].mode == "auto"

        gate.unlink()
        monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.04")
        slow = json.loads(await asyncio.wait_for(tool.ainvoke(
            {"action": "start", "source_path": str(src), "output_path": "slow.tsv"},
            {"configurable": {"thread_id": "t-conv-bg", "request_id": "req-conv-1", "tool_call_id": "tc-s"}},
        ), timeout=10.0))
        assert slow["ok"] is True and slow["status"] == "background"
        assert "kind" not in slow and "data" not in slow
        assert slow["job_ref"]["kind"] == "conversion" and slow["wake"] is True
        assert slow["next"]["action"] == "end_turn"
        row = await store.get_run(run_id=slow["job_ref"]["id"])
        assert row is not None and row["kind"] == "conversion" and row["request_id"] == "req-conv-1"
        assert row["notify"] == 1
        gate.touch()
        cur = await _wait_conv_state(store, slow["job_ref"]["id"])
        assert cur is not None and cur["state"] == run_table.COMPLETED

        monkeypatch.setattr(library_mod, "MAX_WAIT_S", 20.0)
        waited = json.loads(await asyncio.wait_for(tool.ainvoke(
            {"action": "start", "source_path": str(src), "output_path": "wait.tsv", "wait": True},
            {"configurable": {"thread_id": "t-conv-bg", "request_id": "req-conv-1", "tool_call_id": "tc-w"}},
        ), timeout=20.0))
        assert waited["status"] == "converted" and seen_policies[-1].mode == "verify_wait"
        assert seen_policies[-1].verify_cap_s == 600.0
    finally:
        await _drain_conv_jobs(adapter, gate)
        await run_wake.shutdown()
        await store.close()


async def _make_as_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from topdown_agent.agent.tools.sweep import build_sweep_tools
    from topdown_agent.repos import agent_requests
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge
    from topdown_agent.runtime.experimentalist.store import ExperimentalistStore

    state_env(monkeypatch, tmp_path)
    store = await make_job_store(tmp_path)
    ws = tmp_path / "ws"
    ws.mkdir()
    await seed_thread(store, "t-as-flat", ws)
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "thread_id": "t-as-flat", "request_id": "req-as-1", "state": "working",
            "opened_by": "user", "user_message_id": "u-as",
        })
    (ws / "ref.fasta").write_text(">p\nM\n", encoding="utf-8")
    (ws / "s.mzML").write_text("mz", encoding="utf-8")
    exp_store = ExperimentalistStore(store)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    seen_modes: list[str] = []
    orig_bg = bg.run_or_background

    async def _spy_bg(start, policy, **kw):
        seen_modes.append(policy.mode)
        return await orig_bg(start, policy, **kw)

    async def _fake_start(self, **kw):
        rid = kw.get("run_id") or "as-flat-1"
        out = ws / layout.PRODUCT_RUNS_DIR / rid
        out.mkdir(parents=True, exist_ok=True)
        await exp_store.insert_run(rid, "{}", state="CREATED", thread_id=kw["thread_id"], outputs_dir=str(out))
        return SimpleNamespace(
            run_id=rid, pid=4321, outputs_dir=out, log_path=out / "runner.log", config_path=out / "c.yaml",
        )

    async def _fake_resume(self, rid, **kw):
        out = ws / layout.PRODUCT_RUNS_DIR / rid
        cur = await exp_store.get_run(rid)
        await exp_store.update_run_state(rid, "RUNNING", expected_state=cur["state"])
        return SimpleNamespace(
            run_id=rid, pid=4322, outputs_dir=out, log_path=out / "runner.log", config_path=out / "c.yaml",
        )

    monkeypatch.setattr(bg, "run_or_background", _spy_bg)
    monkeypatch.setattr(bridge.SweepManager, "start_run", _fake_start)
    monkeypatch.setattr(bridge.SweepManager, "resume", _fake_resume)
    jm = JobManager(service=_DummySvc(), workspace_root=ws, store=store, lineage_store=LineageStore())
    tools = {t.name: t for t in build_sweep_tools(AgentAdapter(jm, _DummySvc(), ws))}
    return store, exp_store, tools, seen_modes


@pytest.mark.asyncio
async def test_start_and_resume_autosearch_return_flat_background_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import ToolMessage

    from topdown_agent.agent.tool_result import Outcome, outcome

    store, exp_store, tools, seen_modes = await _make_as_env(tmp_path, monkeypatch)
    try:
        cfg = {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-as-1"}}
        started_raw = await asyncio.wait_for(tools["start_autosearch"].ainvoke(
            {"fasta_path": "ref.fasta", "mzml_path": "s.mzML", "run_id": "as-flat-1"}, cfg,
        ), timeout=10.0)
        started = json.loads(started_raw)
        assert started["ok"] is True and started["status"] == "background"
        assert "kind" not in started and "data" not in started
        assert started["job_ref"] == {"id": "as-flat-1", "kind": "autosearch"} and started["wake"] is True
        assert seen_modes[-1] == "background_now"
        msg = ToolMessage(name="start_autosearch", content=started_raw, tool_call_id="tc")
        assert outcome(msg) is Outcome.BACKGROUND
        row = await store.get_run(run_id="as-flat-1")
        assert row is not None and row["notify"] == 1 and row["request_id"] == "req-as-1"

        await exp_store.update_run_state("as-flat-1", "PAUSED", expected_state="CREATED")
        resumed = json.loads(await asyncio.wait_for(tools["control_autosearch"].ainvoke(
            {"run_id": "as-flat-1", "action": "resume"},
            {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-as-2"}},
        ), timeout=10.0))
        assert resumed["status"] == "background" and "data" not in resumed and "kind" not in resumed
        assert resumed["job_ref"] == {"id": "as-flat-1", "kind": "autosearch"}
        msgs = [
            {"type": "tool", "name": "inspect_autosearch", "content": json.dumps({
                "ok": True, "kind": "autosearch_report", "data": {
                    "run_id": "as-flat-1", "state": "INTERRUPTED", "finished_at": "2026-11-23T00:00:00Z",
                    "finalized": True, "results": {"stop_reason": "x"},
                },
            })},
            {"type": "ai", "content": "as-flat-1 interrupted", "tool_calls": []},
            {"type": "tool", "name": "control_autosearch", "content": json.dumps(resumed)},
        ]
        assert run_wake._autosearch_already_reported(msgs, "as-flat-1", "2026-11-23T00:00:00Z") is False
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_autosearch_no_wake_does_not_promise_auto_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, exp_store, tools, _ = await _make_as_env(tmp_path, monkeypatch)
    monkeypatch.setattr(run_wake, "available", lambda: False)
    try:
        started = json.loads(await asyncio.wait_for(tools["start_autosearch"].ainvoke(
            {"fasta_path": "ref.fasta", "mzml_path": "s.mzML", "run_id": "as-no-wake"},
            {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-nw-1"}},
        ), timeout=10.0))
        assert started["wake"] is False
        assert started["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-no-wake/runner.log"
        assert started["next"]["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-no-wake/runner.log"
        assert "自动唤醒" not in started["message"] and "无需轮询" not in started["message"]
        assert "Nothing will start you again" in started["message"]

        await exp_store.update_run_state("as-no-wake", "PAUSED", expected_state="CREATED")
        resumed = json.loads(await asyncio.wait_for(tools["control_autosearch"].ainvoke(
            {"run_id": "as-no-wake", "action": "resume"},
            {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-nw-2"}},
        ), timeout=10.0))
        assert resumed["wake"] is False
        assert resumed["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-no-wake/runner.log"
        assert "自动唤醒" not in resumed["message"] and "无需轮询" not in resumed["message"]
        assert "Nothing will start you again" in resumed["message"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_resume_completed_autosearch_bg_targets_new_attempt_row_without_touching_terminal_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.repos import agent_requests, wake_outbox

    store, exp_store, tools, _ = await _make_as_env(tmp_path, monkeypatch)
    try:
        ws = tmp_path / "ws"
        await asyncio.wait_for(tools["start_autosearch"].ainvoke(
            {"fasta_path": "ref.fasta", "mzml_path": "s.mzML", "run_id": "as-term-res"},
            {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-tr-1"}},
        ), timeout=10.0)
        (ws / layout.PRODUCT_RUNS_DIR / "as-term-res" / "results.json").write_text(
            json.dumps({"stop_reason": "cycle_cap_hit"}), encoding="utf-8",
        )
        await exp_store.update_run_state("as-term-res", "COMPLETED", finished_at=True, expected_state="CREATED")
        async with store.transaction() as tx:
            await wake_outbox.mark_delivered(tx, "as-term-res-a1-final", "run")
            req1 = await agent_requests.get(tx, "req-as-1")
            await agent_requests.compare_and_swap(tx, "req-as-1", {"state": "done"}, expect_rev=req1["rev"])
            await agent_requests.insert(tx, {
                "thread_id": "t-as-flat", "request_id": "req-as-2", "state": "working",
                "opened_by": "user", "user_message_id": "u-as-2",
            })
        term_before = await store.get_run(run_id="as-term-res")
        assert term_before is not None and term_before["state"] == run_table.COMPLETED

        resumed = json.loads(await asyncio.wait_for(tools["control_autosearch"].ainvoke(
            {"run_id": "as-term-res", "action": "resume"},
            {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-2", "tool_call_id": "tc-tr-2"}},
        ), timeout=10.0))
        assert resumed["job_ref"] == {"id": "as-term-res:a2", "kind": "autosearch"}
        assert resumed["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-term-res/runner.log"
        term_after = await store.get_run(run_id="as-term-res")
        assert term_after is not None and term_after["state"] == run_table.COMPLETED
        assert term_after["rev"] == term_before["rev"] and term_after["request_id"] == "req-as-1"
        assert term_after["backgrounded_at"] == term_before["backgrounded_at"]
        async with store.read() as conn:
            assert await wake_outbox.pending(conn, thread_id="t-as-flat") == []
        a2 = await store.get_run(run_id="as-term-res:a2")
        assert a2 is not None and a2["state"] == run_table.RUNNING and a2["attempt"] == 2
        assert a2["request_id"] == "req-as-2" and a2["backgrounded_at"] == resumed["backgrounded_at"]
    finally:
        await run_wake.shutdown()
        await store.close()


@pytest.mark.asyncio
async def test_autosearch_start_and_resume_replay_on_duplicate_tool_call_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from topdown_agent.runtime.experimentalist import agent_bridge as bridge

    store, exp_store, tools, _ = await _make_as_env(tmp_path, monkeypatch)
    orig_start, orig_resume = bridge.SweepManager.start_run, bridge.SweepManager.resume
    counts = {"start": 0, "resume": 0}

    async def _counted_start(self, **kw):
        counts["start"] += 1
        return await orig_start(self, **kw)

    async def _counted_resume(self, rid, **kw):
        counts["resume"] += 1
        return await orig_resume(self, rid, **kw)

    monkeypatch.setattr(bridge.SweepManager, "start_run", _counted_start)
    monkeypatch.setattr(bridge.SweepManager, "resume", _counted_resume)
    try:
        start_cfg = {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-id-s"}}
        args = {"fasta_path": "ref.fasta", "mzml_path": "s.mzML", "run_id": "as-idem"}
        r1 = json.loads(await asyncio.wait_for(tools["start_autosearch"].ainvoke(args, start_cfg), timeout=10.0))
        r2 = json.loads(await asyncio.wait_for(tools["start_autosearch"].ainvoke(args, start_cfg), timeout=10.0))
        assert counts["start"] == 1
        assert r2["status"] == "background" and r2["job_ref"] == r1["job_ref"]
        assert r2["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-idem/runner.log"
        row = await store.get_run(run_id="as-idem")
        assert row is not None and row["idempotency_key"] == "tc:tc-id-s"

        await exp_store.update_run_state("as-idem", "COMPLETED", finished_at=True, expected_state="CREATED")
        res_cfg = {"configurable": {"thread_id": "t-as-flat", "request_id": "req-as-1", "tool_call_id": "tc-id-r"}}
        res_args = {"run_id": "as-idem", "action": "resume"}
        rr1 = json.loads(await asyncio.wait_for(tools["control_autosearch"].ainvoke(res_args, res_cfg), timeout=10.0))
        rr2 = json.loads(await asyncio.wait_for(tools["control_autosearch"].ainvoke(res_args, res_cfg), timeout=10.0))
        assert counts["resume"] == 1
        assert rr2["status"] == "background" and rr2["job_ref"] == rr1["job_ref"]
        assert rr2["log"] == f"{layout.PRODUCT_RUNS_DIR}/as-idem/runner.log"
    finally:
        await run_wake.shutdown()
        await store.close()
