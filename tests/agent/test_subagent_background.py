"""Part (e) tests: subagent background handover, runs metadata/usage, segment ids, wake parity, and S8."""
from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool

from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import anomaly, bash_rules, request_scope, run_wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import bash_ops, task_integrate, task_subagent_job, toolpack
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import auto_resume, background, run_table, state_db, supervision
from topdown_agent.runtime.thread_store import ThreadStore
from topdown_agent.service import sandbox


class _GatedModel:
    """Fake chat model returning scripted messages, optionally waiting on an event first."""

    def __init__(self, responses: list[AIMessage], *, gate: asyncio.Event | None = None) -> None:
        self._responses = list(responses)
        self._gate = gate
        self.idx = 0

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        if self._gate is not None and self.idx == 0:
            await self._gate.wait()
        if self.idx >= len(self._responses):
            raise RuntimeError(f"unexpected model call #{self.idx + 1}")
        resp = self._responses[self.idx]
        self.idx += 1
        return resp


class _WakeClient:
    """Minimal SDK client stand-in capturing hidden wake turns."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []

    class _Runs:
        def __init__(self, parent: _WakeClient) -> None:
            self._p = parent

        async def list(self, thread_id: str, limit: int = 10) -> list[dict[str, Any]]:
            return []

        async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
            self._p.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
            return {"run_id": f"wake-{len(self._p.created)}", "status": "success"}

    class _Threads:
        def __init__(self, parent: _WakeClient) -> None:
            self._p = parent

        async def get(self, thread_id: str) -> dict[str, Any]:
            return {"metadata": {}}

        async def get_state(self, thread_id: str) -> dict[str, Any]:
            return {"values": {"messages": self._p.messages}, "tasks": []}

        async def update_state(self, thread_id: str, values: dict[str, Any]) -> None:
            self._p.messages.extend(values.get("messages") or [])

    @property
    def runs(self) -> _Runs:
        return self._Runs(self)

    @property
    def threads(self) -> _Threads:
        return self._Threads(self)


def _noop(name: str) -> BaseTool:
    return StructuredTool.from_function(lambda **kw: "ok", name=name, description=name)


def _make_check_siblings(ws: Path) -> list[BaseTool]:
    def _check_fn(path: str, action: str = "check", replace: bool = False) -> str:
        draft = ws / ".msryzen" / "toolpacks" / "demo-tool"
        draft.mkdir(parents=True, exist_ok=True)
        (draft / "toolpack.yaml").write_text("name: demo-tool\nversion: 1.0.0\n", encoding="utf-8")
        return json.dumps({
            "ok": True,
            "kind": "toolpack_checked",
            "message": "checked",
            "data": {
                "name": "demo-tool",
                "static": {"warnings": []},
                "availability": {"available": True, "verified": True, "reasons": []},
                "runtime": {"ran": True, "ok": True},
                "startup": {"ran": True, "ok": True, "exit_code": 0, "output_tail": "", "warnings": []},
                "example": {"present": True, "ran": True, "ok": True, "records": 3, "warnings": []},
                "trial": {"matched": False, "draft_digest": "sha256:abc"},
                "ready_to_register": True,
                "missing": [],
            },
        })

    return [
        _noop("bash"),
        _noop("read_file"),
        _noop("write_file"),
        _noop("edit_file"),
        _noop("find_tools"),
        StructuredTool.from_function(_check_fn, name="register_toolpack", description="check toolpack"),
    ]


def _ready_ai(in_tok: int = 100, out_tok: int = 25, status: str = "ready_to_register") -> AIMessage:
    args = {
        "status": status, "note": "Check and smoke passed.", "questions": [],
        "parent_actions": [{"kind": "register", "detail": "ready"}], "exposed_params": [],
    }
    return AIMessage(
        content="",
        usage_metadata={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        tool_calls=[{"id": "s1", "name": "submit_result", "args": args}],
    )


def _needs_user_ai(in_tok: int = 100, out_tok: int = 25) -> AIMessage:
    return _ready_ai(in_tok, out_tok, status="needs_user")


def _check_ai(in_tok: int = 50, out_tok: int = 10) -> AIMessage:
    return AIMessage(
        content="",
        usage_metadata={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        tool_calls=[{
            "id": "c1",
            "name": "register_toolpack",
            "args": {"path": ".msryzen/toolpacks/demo-tool", "action": "check"},
        }],
    )


async def _wait_run(store: Any, run_id: str, states: set[str], timeout: float = 5.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        row = await store.get_run(run_id=run_id)
        if row is not None and row["state"] in states:
            return row
        await asyncio.sleep(0.02)
    raise AssertionError(f"run {run_id} did not reach {states}")


@pytest_asyncio.fixture
async def iso_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated state DB store and clean up wake/background state on teardown."""
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(task_mod, "_summary_model", lambda: asyncio.sleep(0, result=_ready_ai()))
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    store = state_db.get_job_store()
    await seed_thread(store, "th-sub")
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-sub", "thread_id": "th-sub", "opened_by": "user",
            "user_message_id": "msg-sub", "state": "working",
        })
    try:
        yield store
    finally:
        await run_wake.shutdown()
        await state_db.aclose_stores()
        state_db.get_job_store.cache_clear()


def _wire_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any, model: Any):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(task_mod, "_bound_model", lambda subtools: model)
    adapter = AgentAdapter(MagicMock(), None, ws)
    adapter._jm = SimpleNamespace(_store=store)
    tools = task_mod.build_task_tools(adapter, _make_check_siblings(ws))
    return ws, tools[0]


@pytest.mark.asyncio
async def test_foreground_subagent_creates_run_writes_result_usage_and_segment_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Foreground integrate_tool records runs row, result.json, token usage, and Segment.subagent_task_ids."""
    model = _GatedModel([_check_ai(40, 12), _ready_ai(110, 35)])
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, model)
    seg = request_scope.Segment(
        thread_id="th-sub", request_id="req-sub", kind=request_scope.SegmentKind.USER,
        mode="continue", run_id="seg-fg-1",
    )
    request_scope.segments.register(seg)
    try:
        cfg = {
            "configurable": {
                "thread_id": "th-sub", "request_id": "req-sub",
                "run_id": "seg-fg-1", "segment_id": "seg-fg-1", "tool_call_id": "tc-fg-1",
            },
        }
        raw = await task_tool.ainvoke(
            {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        )
        parsed = json.loads(raw)
        assert parsed.get("ok") is True and parsed.get("kind") == "subagent_result", parsed
        assert parsed["data"]["status"] == "ready_to_register"
        outcome = await request_scope._resolve_outcome(seg, None)
    finally:
        request_scope.segments.remove(seg)

    async with iso_store.read() as db, db.execute(
        "SELECT run_id, kind, tab_id, state, notify, backgrounded_at, metadata_json FROM runs WHERE thread_id = ?",
        ("th-sub",),
    ) as cur:
        rows = [dict(r) for r in await cur.fetchall()]
    assert len(rows) == 1
    row = rows[0]
    run_id = row["run_id"]
    assert (row["kind"], row["tab_id"], row["state"], row["notify"]) == ("subagent", None, "COMPLETED", 0)
    assert row["backgrounded_at"] is None
    meta = json.loads(row["metadata_json"])
    assert meta["tool_name"] == "demo-tool"
    assert meta["workspace_root"] == str(ws.resolve())
    assert meta["usage"] == {"input_tokens": 150, "output_tokens": 47}
    assert meta["result_path"] == f".msryzen/runs/{run_id}/result.json"
    assert json.loads((ws / meta["result_path"]).read_text("utf-8")) == parsed
    assert run_id in outcome.subagent_task_ids
    assert anomaly.subagent_tokens_from_runs(rows) == 197


@pytest.mark.asyncio
async def test_slow_subagent_hands_over_to_background_and_wakes_with_identical_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Subagent crossing threshold returns BackgroundReceipt and wakes with exact foreground envelope fields."""
    gate = asyncio.Event()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.05")
    model = _GatedModel([_check_ai(30, 8), _ready_ai(70, 22)], gate=gate)
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, model)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    client = _WakeClient()

    cfg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-bg-1"}}
    raw_receipt = await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ),
        timeout=1.5,
    )
    receipt = json.loads(raw_receipt)
    assert receipt["ok"] is True and receipt["status"] == "background"
    assert receipt["job_ref"]["kind"] == "subagent"
    run_id = receipt["job_ref"]["id"]
    assert receipt["log"] == f".msryzen/runs/{run_id}/output.log"
    assert receipt["wake"] is True

    mid = await iso_store.get_run(run_id=run_id)
    assert mid is not None and mid["state"] == "RUNNING" and mid["notify"] == 1
    assert mid["backgrounded_at"] is not None

    gate.set()
    done_row = await _wait_run(iso_store, run_id, {"COMPLETED"})
    meta = await iso_store.get_run_metadata(run_id)
    assert meta is not None and meta["usage"] == {"input_tokens": 100, "output_tokens": 30}
    disk_env = json.loads((ws / meta["result_path"]).read_text("utf-8"))
    for key in (
        "status", "pack_path", "check", "smoke", "questions",
        "parent_actions", "exposed_params", "note", "rounds", "stopped_by",
    ):
        assert key in disk_env["data"]

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not client.created:
        await wake_delivery.deliver_pending(iso_store.database, client=client)
        await asyncio.sleep(0.02)
    assert len(client.created) == 1
    wake_msg = client.created[0]["input"]["messages"][0]["content"]
    _, _, body = wake_msg.partition("\n")
    assert json.loads(body) == disk_env
    assert done_row["state"] == "COMPLETED"


def test_subagent_policy_defaults_to_120s_threshold_and_1800s_exec_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """WaitPolicy for integrate_tool defaults to 120s foreground threshold and 1800s exec timeout."""
    from topdown_agent.agent.tools import task_subagent_job

    monkeypatch.delenv("STUDIO_BACKGROUND_THRESHOLD_S", raising=False)
    prof = task_integrate.PROFILES["integrate_tool"]
    policy = task_subagent_job.build_wait_policy(prof)
    assert policy.mode == "auto"
    assert policy.threshold_s == 120.0
    assert policy.exec_timeout_s == 1800.0


@pytest.mark.asyncio
async def test_background_subagent_cancel_and_exec_timeout_settle_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Explicit cancel and exec_timeout transition background subagent runs and persist result.json."""
    gate_cancel = asyncio.Event()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _GatedModel([_ready_ai()], gate=gate_cancel))
    rec_cancel = json.loads(await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-c1"}},
        ),
        timeout=1.5,
    ))
    cid = rec_cancel["job_ref"]["id"]
    await background.cancel_runs([cid])
    c_row = await _wait_run(iso_store, cid, {"CANCELLED"})
    c_meta = await iso_store.get_run_metadata(cid)
    assert c_row["error_code"] == "CANCELLED"
    assert c_meta is not None and (ws / c_meta["result_path"]).is_file()

    gate_to = asyncio.Event()
    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=30, wall_clock_s=0.12, max_checks=6, max_summary_chars=4000,
    )
    monkeypatch.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai()], gate=gate_to))
    rec_to = json.loads(await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-t1"}},
        ),
        timeout=1.5,
    ))
    tid = rec_to["job_ref"]["id"]
    t_row = await _wait_run(iso_store, tid, {"FAILED"})
    assert t_row["error_code"] == "EXEC_TIMEOUT"
    t_meta = await iso_store.get_run_metadata(tid)
    assert t_meta is not None and (ws / t_meta["result_path"]).is_file()


@pytest.mark.asyncio
async def test_s8_backend_shutdown_marks_subagent_interrupted_without_auto_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """S8: backend restart marks active subagent INTERRUPTED, does not auto-resume, keeps draft, enqueues wake."""
    gate = asyncio.Event()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _GatedModel([_ready_ai()], gate=gate))
    draft = ws / ".msryzen" / "toolpacks" / "demo-tool"
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "toolpack.yaml").write_text("name: demo-tool\nversion: 1.0.0\n", encoding="utf-8")

    rec = json.loads(await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-s8"}},
        ),
        timeout=1.5,
    ))
    run_id = rec["job_ref"]["id"]
    pid, ctime = supervision.self_owner()
    async with iso_store.transaction() as tx:
        await run_table.interrupt_owned(tx, pid, ctime, run_table.BACKEND_SHUTDOWN)
    await background.cancel_runs([run_id], shutdown=True)

    row = await _wait_run(iso_store, run_id, {"INTERRUPTED"})
    assert row["error_code"] == run_table.BACKEND_SHUTDOWN
    async with iso_store.read() as db, db.execute(
        "SELECT event FROM wake_outbox WHERE run_id = ?", (run_id,),
    ) as cur:
        events = [r["event"] for r in await cur.fetchall()]
    assert "interrupted" in events
    resumed = await auto_resume.resume_startup(SimpleNamespace(_store=iso_store, pipeline_tables={}))
    assert run_id not in resumed
    assert (await iso_store.get_run(run_id=run_id))["state"] == "INTERRUPTED"
    assert (draft / "toolpack.yaml").is_file()


@pytest.mark.asyncio
async def test_run_wake_enrich_subagent_facts_reads_result_json_and_rejects_symlink(
    tmp_path: Path, iso_store: Any,
) -> None:
    """_enrich_delivery_facts reads safe result.json into envelope_json and ignores symlinks."""
    ws = tmp_path / "ws"
    ok_dir = ws / ".msryzen" / "runs" / "sub-ok"
    ok_dir.mkdir(parents=True, exist_ok=True)
    ok_env = {"ok": True, "kind": "subagent_result", "data": {"status": "ready", "rounds": 2}, "message": "ok"}
    (ok_dir / "result.json").write_text(json.dumps(ok_env), encoding="utf-8")
    await iso_store.create_job_run(
        run_id="sub-ok", kind="subagent", thread_id="th-sub", request_id="req-sub",
        options={
            "notify": 1,
            "metadata": {"workspace_root": str(ws), "result_path": ".msryzen/runs/sub-ok/result.json"},
        },
    )
    await iso_store.finish_run("sub-ok", aggregate_status="COMPLETED")
    ok_row = await iso_store.get_run(run_id="sub-ok")
    enriched_ok = await run_wake._enrich_delivery_facts(
        {"job_id": "sub-ok", "job_kind": "subagent", "status": "COMPLETED"},
        lambda: iso_store, iso_store.database, ok_row,
    )
    assert json.loads(enriched_ok["envelope_json"]) == ok_env
    assert enriched_ok["data"] == ok_env["data"]

    sym_dir = ws / ".msryzen" / "runs" / "sub-sym"
    sym_dir.mkdir(parents=True, exist_ok=True)
    secret = tmp_path / "outside.json"
    secret.write_text(json.dumps({"ok": True, "secret": "secret-leak"}), encoding="utf-8")
    (sym_dir / "result.json").symlink_to(secret)
    await iso_store.create_job_run(
        run_id="sub-sym", kind="subagent", thread_id="th-sub", request_id="req-sub",
        options={
            "notify": 1,
            "metadata": {"workspace_root": str(ws), "result_path": ".msryzen/runs/sub-sym/result.json"},
        },
    )
    await iso_store.finish_run("sub-sym", aggregate_status="COMPLETED")
    sym_row = await iso_store.get_run(run_id="sub-sym")
    enriched_sym = await run_wake._enrich_delivery_facts(
        {"job_id": "sub-sym", "job_kind": "subagent", "status": "COMPLETED"},
        lambda: iso_store, iso_store.database, sym_row,
    )
    assert "secret-leak" not in json.dumps(enriched_sym)
    assert "envelope_json" not in enriched_sym


@pytest.mark.asyncio
async def test_s5_request_subagent_limit_refuses_fourth_call_with_needs_human(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """S5: 4th integrate_tool call for same (request_id, tool_name) refuses with SUBAGENT_LIMIT."""
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _GatedModel([_ready_ai(status="needs_user")]))
    await seed_thread(iso_store, "th-sub-2")
    async with iso_store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-2", "thread_id": "th-sub-2", "opened_by": "user",
            "user_message_id": "msg-2", "state": "working",
        })
    for idx in range(3):
        monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
        ok = json.loads(await task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": f"tc-l{idx}"}},
        ))
        assert ok["ok"] is True

    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
    fourth = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-l3"}},
    ))
    assert fourth["ok"] is False and fourth["error_code"] == "SUBAGENT_LIMIT"
    assert fourth.get("needs_human") is True
    assert await iso_store.count_subagent_runs(request_id="req-sub", tool_name="demo-tool") == 3

    other = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "other-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-o1"}},
    ))
    assert other["ok"] is True
    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
    fresh_req = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub-2", "request_id": "req-2", "tool_call_id": "tc-r2"}},
    ))
    assert fresh_req["ok"] is True and (ws / ".msryzen" / "integrations" / "demo-tool").is_dir()


@pytest.mark.asyncio
async def test_concurrent_active_integration_same_workspace_and_tool_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Concurrent integrate_tool for same (workspace, tool_name) refuses with INTEGRATION_IN_PROGRESS."""
    gate = asyncio.Event()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _GatedModel([_needs_user_ai()], gate=gate))
    await seed_thread(iso_store, "th-sub-2")
    async with iso_store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-2", "thread_id": "th-sub-2", "opened_by": "user",
            "user_message_id": "msg-2", "state": "working",
        })
    first = json.loads(await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-a1"}},
        ),
        timeout=1.5,
    ))
    run_id = first["job_ref"]["id"]
    try:
        assert await iso_store.has_active_subagent(workspace_root=str(ws.resolve()), tool_name="demo-tool") is True

        monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
        dup = json.loads(await task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-sub-2", "request_id": "req-2", "tool_call_id": "tc-a2"}},
        ))
        assert dup["ok"] is False and dup["error_code"] == "INTEGRATION_IN_PROGRESS"

        monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
        diff_tool = json.loads(await task_tool.ainvoke(
            {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "other-tool"},
            config={"configurable": {"thread_id": "th-sub-2", "request_id": "req-2", "tool_call_id": "tc-a3"}},
        ))
        assert diff_tool["ok"] is True
    finally:
        gate.set()
    await _wait_run(iso_store, run_id, {"COMPLETED"})
    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
    after = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub-2", "request_id": "req-2", "tool_call_id": "tc-a4"}},
    ))
    assert after["ok"] is True


def test_register_toolpack_description_points_to_tool_integration_skill(tmp_path: Path) -> None:
    """register_toolpack tool description nudges to load tool-integration / delegate via integrate_tool."""
    adapter = AgentAdapter(MagicMock(), None, tmp_path)
    desc = toolpack.build_toolpack_tools(adapter)[0].description
    assert "tool-integration" in desc
    assert "integrate_tool" in desc


@pytest.mark.asyncio
async def test_round_boundary_wall_clock_timeout_settles_failed_exec_timeout_and_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """D-524 P1: _run_loop round-boundary timeout settles FAILED/EXEC_TIMEOUT with partial data."""
    from topdown_agent.agent.tools import task_subagent_job

    class _SlowRoundModel:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _msgs: list[Any], _cfg: Any = None, **_kw: Any) -> AIMessage:
            self.calls += 1
            await asyncio.sleep(0.05)
            return _check_ai(30, 5)

    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=30, wall_clock_s=0.02, max_checks=6, max_summary_chars=4000,
    )
    monkeypatch.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
    monkeypatch.setattr(
        task_subagent_job, "build_wait_policy",
        lambda _p: background.WaitPolicy(mode="auto", threshold_s=5.0, exec_timeout_s=5.0),
    )
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _SlowRoundModel())
    raw = await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-rt"}},
    )
    parsed = json.loads(raw)
    assert parsed["ok"] is False and parsed["error_code"] == "EXEC_TIMEOUT"
    assert parsed["data"]["status"] == "partial"
    assert parsed["data"]["stopped_by"] == "timeout"
    assert parsed["data"]["rounds"] == 1
    assert parsed["data"]["check"] is not None
    async with iso_store.read() as db, db.execute(
        "SELECT state, error_code, metadata_json FROM runs WHERE thread_id = ?", ("th-sub",),
    ) as cur:
        rows = [dict(r) for r in await cur.fetchall()]
    assert len(rows) == 1
    assert rows[0]["state"] == "FAILED" and rows[0]["error_code"] == "EXEC_TIMEOUT"
    meta = json.loads(rows[0]["metadata_json"])
    assert (ws / meta["result_path"]).is_file() and meta["usage"] == {"input_tokens": 30, "output_tokens": 5}


@pytest.mark.asyncio
async def test_foreground_wait_emits_tool_progress_using_job_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """D-524 P1: run_or_background forwards emit so SubagentJob.progress() pushes tool_progress."""
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(task_mod, "_emit", lambda name, **kw: events.append((name, kw)))
    monkeypatch.setattr(background, "_PROGRESS_INTERVAL_S", 0.02)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.25")
    class _SlowTickModel:
        step = 0
        async def ainvoke(self, _msgs: list[Any], _cfg: Any = None, **_kw: Any) -> AIMessage:
            self.step += 1
            if self.step == 1:
                await asyncio.sleep(0.07)
                return _check_ai(20, 5)
            return _ready_ai(40, 10)
    _, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _SlowTickModel())
    raw = await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-prog"}},
    )
    assert json.loads(raw)["ok"] is True
    prog = [kw for name, kw in events if name == "tool_progress"]
    assert prog and (first := prog[0])["job_kind"] == "subagent" and first["tool_call_id"] == "tc-prog"
    assert first["job_id"] and "demo-tool: round" in str(first["message"])
    assert "fraction" in first and "updated_at" in first and first["round"] >= 1 and first["max_rounds"] == 50


@pytest.mark.asyncio
async def test_active_lock_released_when_cancelled_before_loop_starts_or_during_interrupt_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """D-524 P2: _ACTIVE_WS_TOOLS lock never leaks if cancelled before _run starts or in _is_interrupted."""
    from topdown_agent.agent.tools import task_subagent_job

    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _GatedModel([_ready_ai()]))
    ws_real = str(ws.resolve())
    loop_ctx = SimpleNamespace(
        ws_real_str=ws_real, tool_name="demo-tool", prof=task_integrate.PROFILES["integrate_tool"],
        tracker=task_integrate.IntegrationTracker(ws_real=ws, draft_dir=ws, integ_dir=ws),
        hooks=SimpleNamespace(emit=lambda *a, **kw: None),
    )
    req = task_integrate.IntegrateRequest("go", "", "integrate_tool", "demo-tool", None, "task-pre-cancel")
    spec = task_subagent_job.IntegrateRunSpec(None, None, req, None, [], loop_ctx)
    job = task_subagent_job.SubagentJob(spec, store=None)
    task_subagent_job._ACTIVE_WS_TOOLS.add((ws_real, "demo-tool"))
    job.begin()
    await job.cancel()
    assert (ws_real, "demo-tool") not in task_subagent_job._ACTIVE_WS_TOOLS

    async def _boom_create(**_kw: Any) -> dict[str, Any]:
        raise asyncio.CancelledError()

    with monkeypatch.context() as mc:
        mc.setattr(iso_store, "create_job_run", _boom_create)
        with pytest.raises(asyncio.CancelledError):
            await task_tool.ainvoke(
                {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
                config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-pre"}},
            )
    assert (ws_real, "demo-tool") not in task_subagent_job._ACTIVE_WS_TOOLS
    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai()]))
    ok = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-after"}},
    ))
    assert ok["ok"] is True


@pytest.mark.asyncio
async def test_round_51_budget_cap_stops_at_50_with_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """L2b-F26: integrate_tool stops at 50 rounds (never runs round 51) with status=partial."""
    class _LoopingBashModel:
        def __init__(self) -> None:
            self.calls = 0

        async def ainvoke(self, _msgs: list[Any], _cfg: Any = None, **_kw: Any) -> AIMessage:
            self.calls += 1
            if self.calls == 1:
                return _check_ai()
            return AIMessage(
                content="",
                usage_metadata={"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
                tool_calls=[{"id": f"b{self.calls}", "name": "bash", "args": {"commands": "echo ok"}}],
            )

    model = _LoopingBashModel()
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, model)
    (ws / ".msryzen/toolpacks/demo-tool").mkdir(parents=True, exist_ok=True)
    (ws / ".msryzen/toolpacks/demo-tool/tool.yaml").write_text("name: demo-tool\n", encoding="utf-8")
    parsed = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-50"}},
    ))
    assert model.calls == 50
    assert parsed["ok"] is True and parsed["kind"] == "subagent_result"
    assert parsed["data"]["rounds"] == 50
    assert parsed["data"]["stopped_by"] == "budget"
    assert parsed["data"]["status"] == "partial"


@pytest.mark.asyncio
async def test_run_wake_fallback_on_missing_or_corrupt_result_json_delivers_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """D-524 P2: missing or corrupt result.json falls back cleanly to DB run facts during wake."""
    ws = tmp_path / "ws"
    bad_dir = ws / ".msryzen" / "runs" / "sub-corrupt"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "result.json").write_text("{not-json", encoding="utf-8")

    await iso_store.create_job_run(
        run_id="sub-miss", kind="subagent", thread_id="th-sub", request_id="req-sub",
        options={
            "notify": 1,
            "metadata": {"workspace_root": str(ws), "result_path": ".msryzen/runs/sub-miss/result.json"},
        },
    )
    await iso_store.finish_run("sub-miss", aggregate_status="FAILED", error_code="SUBAGENT_FAILED", reason="model boom")
    await iso_store.create_job_run(
        run_id="sub-corrupt", kind="subagent", thread_id="th-sub", request_id="req-sub",
        options={
            "notify": 1,
            "metadata": {"workspace_root": str(ws), "result_path": ".msryzen/runs/sub-corrupt/result.json"},
        },
    )
    await iso_store.finish_run("sub-corrupt", aggregate_status="COMPLETED")

    client = _WakeClient()
    monkeypatch.setattr(run_wake, "available", lambda: True)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and len(client.created) < 2:
        await wake_delivery.deliver_pending(iso_store.database, client=client)
        async with iso_store.database.write() as tx:
            await tx.execute("UPDATE wake_outbox SET next_try_at = NULL")
        await asyncio.sleep(0.02)
    assert len(client.created) == 2
    bodies = [c["input"]["messages"][0]["content"] for c in client.created]
    assert any('"job_id": "sub-miss"' in b and '"status": "FAILED"' in b for b in bodies)
    assert any('"job_id": "sub-corrupt"' in b and '"status": "COMPLETED"' in b for b in bodies)


@pytest.mark.asyncio
async def test_threshold_boundary_completion_race_leaves_no_orphan_or_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """D-524 P2: subagent completing right at threshold_s returns cleanly with no leaked lock or orphan run."""
    from topdown_agent.agent.tools import task_subagent_job

    class _BoundaryModel:
        async def ainvoke(self, _msgs: list[Any], _cfg: Any = None, **_kw: Any) -> AIMessage:
            await asyncio.sleep(0.03)
            return _ready_ai(25, 8, status="needs_user")

    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    ws, task_tool = _wire_task(tmp_path, monkeypatch, iso_store, _BoundaryModel())
    ws_real = str(ws.resolve())
    loop_ctx = SimpleNamespace(
        ws_real_str=ws_real, tool_name="demo-tool", prof=task_integrate.PROFILES["integrate_tool"],
        tracker=task_integrate.IntegrationTracker(ws_real=ws, draft_dir=ws, integ_dir=ws),
        hooks=SimpleNamespace(emit=lambda *a, **kw: None),
    )
    fin_job = task_subagent_job.SubagentJob(
        task_subagent_job.IntegrateRunSpec(
            None, None, task_integrate.IntegrateRequest("go", "", "integrate_tool", "demo-tool", None, "t-fin"),
            None, [], loop_ctx,
        ),
        store=None,
    )
    fin_job._finalizing = True
    assert await fin_job.adopt() is False

    res = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-race"}},
    ))
    if res.get("status") == "background":
        run_id = res["job_ref"]["id"]
        await _wait_run(iso_store, run_id, {"COMPLETED"})
    assert (ws_real, "demo-tool") not in task_subagent_job._ACTIVE_WS_TOOLS
    assert await iso_store.has_active_subagent(workspace_root=ws_real, tool_name="demo-tool") is False
    monkeypatch.setattr(task_mod, "_bound_model", lambda _st: _GatedModel([_ready_ai(status="needs_user")]))
    followup = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-race2"}},
    ))
    assert followup["ok"] is True


@pytest.mark.asyncio
async def test_demo_background_subagent_receives_narrowed_demo_plan_for_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Backgrounded integrate_tool in a demo session passes thread_id and runs bash with narrowed plan."""
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    await ThreadStore(iso_store.database).mark_demo("th-sub", str(ws))
    shared_pkg = tmp_path / "shared-pkgs"
    shared_pkg.mkdir(exist_ok=True)
    monkeypatch.setenv("STUDIO_SANDBOX_PKG_DIR", str(shared_pkg))
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)

    seen_plans: list[dict[str, Any] | None] = []

    async def _fake_execute(
        argv: list[str],
        mount_points: list[str],
        *,
        workspace: str,
        timeout_s: int,
        outcome: dict[str, Any] | None = None,
    ) -> str:
        try:
            seen_plans.append(sandbox.DEMO_CONFINED_EXECUTION.get())
            assert "--ro-bind-fd" in argv
            return "bg-ok\n[Command succeeded with exit code 0]\n"
        finally:
            bash_ops._close_status(outcome)
            sandbox.release_mount_points(mount_points)

    monkeypatch.setattr(bash_ops, "_execute", _fake_execute)
    gate = asyncio.Event()
    bash_ai = AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": "echo bg-ok"}}])
    model = _GatedModel([bash_ai, _ready_ai(60, 15, status="needs_user")], gate=gate)
    monkeypatch.setattr(task_mod, "_bound_model", lambda _subtools: model)
    adapter = AgentAdapter(MagicMock(), None, ws)
    adapter._jm = SimpleNamespace(_store=iso_store)
    siblings = [t for t in _make_check_siblings(ws) if t.name != "bash"] + bash_ops.build_bash_tools(adapter)
    task_tool = task_mod.build_task_tools(adapter, siblings)[0]

    cfg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-demo-bg"}}
    receipt = json.loads(await asyncio.wait_for(
        task_tool.ainvoke(
            {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ),
        timeout=1.5,
    ))
    assert receipt["ok"] is True and receipt["status"] == "background"
    run_id = receipt["job_ref"]["id"]
    gate.set()
    row = await _wait_run(iso_store, run_id, {"COMPLETED"})
    meta = await iso_store.get_run_metadata(run_id)
    assert row["state"] == "COMPLETED" and meta is not None
    disk_env = json.loads((ws / meta["result_path"]).read_text("utf-8"))
    assert len(seen_plans) == 1 and isinstance(seen_plans[0], dict)
    assert seen_plans[0]["package_dir"] is None
    transcript = (ws / disk_env["data"]["transcript"]).read_text("utf-8")
    assert "DEMO_PLAN_REQUIRED" not in transcript
    assert "[Command succeeded with exit code 0]" in transcript


_BWRAP_OK = bool(
    shutil.which("bwrap")
    and subprocess.run(
        ["bwrap", "--unshare-user", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "true"],
        capture_output=True, check=False,
    ).returncode == 0
)


def _wire_real_bash_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Any, model: Any):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bash_ops, "is_desktop", lambda: False)
    monkeypatch.setattr(task_mod, "_bound_model", lambda _subtools: model)
    adapter = AgentAdapter(MagicMock(), None, ws)
    adapter._jm = SimpleNamespace(_store=store)
    siblings = [t for t in _make_check_siblings(ws) if t.name != "bash"] + bash_ops.build_bash_tools(adapter)
    return ws, task_mod.build_task_tools(adapter, siblings)[0]


@pytest.mark.skipif(not _BWRAP_OK, reason="bwrap user namespaces unavailable")
@pytest.mark.asyncio
async def test_real_bash_executes_instead_of_replaying_subagent_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Real run_or_background executes bash in foreground and backgrounded subagent runs."""
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "30.0")
    fg_cmd = "printf 'FG_OK\\n' > .msryzen/integrations/demo-tool/fg.txt && echo FG_RAN"
    fg_bash = AIMessage(content="", tool_calls=[{"id": "b1", "name": "bash", "args": {"commands": fg_cmd}}])
    ws, task_tool = _wire_real_bash_task(tmp_path, monkeypatch, iso_store, _GatedModel([fg_bash, _needs_user_ai()]))
    cfg_fg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-fg-real"}}
    fg_res = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg_fg,
    ))
    assert fg_res["ok"] is True
    assert (ws / ".msryzen/integrations/demo-tool/fg.txt").read_text("utf-8") == "FG_OK\n"
    fg_tr = (ws / fg_res["data"]["transcript"]).read_text("utf-8")
    assert "FG_RAN" in fg_tr and "[Command succeeded with exit code 0]" in fg_tr

    async def _delayed_bg_bash() -> AIMessage:
        await asyncio.sleep(0.06)
        return AIMessage(content="", tool_calls=[{"id": "b2", "name": "bash", "args": {"commands": "echo BG_SUB_RAN"}}])

    class _DelayedModel:
        def __init__(self) -> None:
            self.step = 0

        async def ainvoke(self, _msgs: list[Any], _cfg: Any = None, **_kw: Any) -> AIMessage:
            self.step += 1
            return await _delayed_bg_bash() if self.step == 1 else _ready_ai(status="needs_user")

    monkeypatch.setattr(
        task_subagent_job, "build_wait_policy",
        lambda p: background.WaitPolicy(mode="auto", threshold_s=0.02, exec_timeout_s=p.wall_clock_s),
    )
    monkeypatch.setattr(task_mod, "_bound_model", lambda _subtools: _DelayedModel())
    cfg_bg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-bg-real"}}
    rec = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg_bg,
    ))
    assert rec["status"] == "background"
    row = await _wait_run(iso_store, rec["job_ref"]["id"], {"COMPLETED"})
    meta = await iso_store.get_run_metadata(row["run_id"])
    assert meta is not None
    bg_env = json.loads((ws / meta["result_path"]).read_text("utf-8"))
    bg_tr = (ws / bg_env["data"]["transcript"]).read_text("utf-8")
    assert "BG_SUB_RAN" in bg_tr and "[Command succeeded with exit code 0]" in bg_tr


@pytest.mark.skipif(not _BWRAP_OK, reason="bwrap user namespaces unavailable")
@pytest.mark.asyncio
async def test_internal_bash_over_threshold_stays_foreground_without_background_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Internal bash exceeding threshold stays in foreground and never leaks a bash background job."""
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.05")
    slow_ai = AIMessage(
        content="", tool_calls=[{"id": "b-slow", "name": "bash", "args": {"commands": "sleep 0.25 && echo DONE"}}],
    )
    ws, task_tool = _wire_real_bash_task(tmp_path, monkeypatch, iso_store, _GatedModel([slow_ai, _needs_user_ai()]))
    cfg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-slow-parent"}}
    sub_rec = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=cfg,
    ))
    sub_id = sub_rec["job_ref"]["id"]
    await _wait_run(iso_store, sub_id, {"COMPLETED"})
    meta = await iso_store.get_run_metadata(sub_id)
    assert meta is not None
    sub_env = json.loads((ws / meta["result_path"]).read_text("utf-8"))
    rows = [json.loads(line) for line in (ws / sub_env["data"]["transcript"]).read_text("utf-8").splitlines()]
    bash_msg = next(r for r in rows if r.get("tool") == "bash")
    assert "DONE" in bash_msg["content"] and "[Command succeeded with exit code 0]" in bash_msg["content"]
    async with iso_store.read() as db, db.execute(
        "SELECT run_id FROM runs WHERE kind = 'bash' AND backgrounded_at IS NOT NULL",
    ) as cur:
        assert await cur.fetchall() == []


@pytest.mark.skipif(not _BWRAP_OK, reason="bwrap user namespaces unavailable")
@pytest.mark.asyncio
async def test_parent_task_replay_and_two_subagents_isolate_same_internal_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, iso_store: Any,
) -> None:
    """Parent task replay preserves same subagent run; two subagents sharing internal id use distinct keys."""
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    gate = asyncio.Event()
    _, task_tool = _wire_real_bash_task(tmp_path, monkeypatch, iso_store, _GatedModel([_needs_user_ai()], gate=gate))
    replay_cfg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": "tc-replay-p"}}
    first = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=replay_cfg,
    ))
    second = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"}, config=replay_cfg,
    ))
    assert second["job_ref"]["id"] == first["job_ref"]["id"]
    gate.set()
    await _wait_run(iso_store, first["job_ref"]["id"], {"COMPLETED"})
    seen_bash_keys: list[str] = []
    orig_run = background.run_or_background
    async def _spy_run(start: Any, policy: Any, *, ctx: Any, **kw: Any) -> Any:
        if ctx.tool_call_id.endswith("/same-b1"):
            seen_bash_keys.append(ctx.tool_call_id)
        return await orig_run(start, policy, ctx=ctx, **kw)
    monkeypatch.setattr(background, "run_or_background", _spy_run)
    async def _run_fg_bash(tool_name: str, parent_tc: str, marker: str) -> str:
        tc = {"id": "same-b1", "name": "bash", "args": {"commands": f"echo {marker}"}}
        fg_gate = asyncio.Event()
        m = _GatedModel([AIMessage(content="", tool_calls=[tc]), _ready_ai(status="needs_user")], gate=fg_gate)
        monkeypatch.setattr(task_mod, "_bound_model", lambda _s: m)
        cfg = {"configurable": {"thread_id": "th-sub", "request_id": "req-sub", "tool_call_id": parent_tc}}
        try:
            rec = json.loads(await asyncio.wait_for(task_tool.ainvoke(
                {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": tool_name}, config=cfg,
            ), timeout=1.5))
        finally:
            fg_gate.set()
        assert rec["status"] == "background"
        sub_id = rec["job_ref"]["id"]
        await _wait_run(iso_store, sub_id, {"COMPLETED"})
        meta = await iso_store.get_run_metadata(sub_id)
        assert meta is not None
        sub_env = json.loads(((tmp_path / "ws") / meta["result_path"]).read_text("utf-8"))
        tx = ((tmp_path / "ws") / sub_env["data"]["transcript"]).read_text("utf-8")
        rows = [json.loads(ln) for ln in tx.splitlines()]
        bash_out = next(r for r in rows if r.get("tool") == "bash")["content"]
        assert marker in bash_out and "[Command succeeded with exit code 0]" in bash_out
        return sub_id

    sub1, sub2 = await _run_fg_bash("demo-tool", "tc-sub-1", "ONE"), await _run_fg_bash("other-tool", "tc-sub-2", "TWO")
    assert sub1 != sub2 and seen_bash_keys == [f"{sub1}/same-b1", f"{sub2}/same-b1"]
def test_subagent_progress_tracks_round_and_sanitized_step(tmp_path: Path) -> None:
    ti, tr = task_integrate, task_integrate.IntegrationTracker(tmp_path, tmp_path / "d", tmp_path / "i", rounds_done=2)
    ctx = SimpleNamespace(allowed_names={"write_file"}, tracker=tr, tool_name="d", prof=ti.PROFILES["integrate_tool"])
    asyncio.run(ti._exec_tool_call({"id": "1", "name": "write_file", "args": {"file_path": "SECRET.txt"}}, ctx))
    p = task_subagent_job.SubagentJob.progress(SimpleNamespace(_spec=SimpleNamespace(loop_ctx=ctx))) or {}
    assert (p["round"], p["latest_tool"], p["latest_status"]) == (2, "write_file", "WRITE_OUT_OF_SCOPE_IN_SUBAGENT")
    assert "SECRET.txt" not in json.dumps(p) and p["max_rounds"] == 50
def test_tool_outcome_code_sanitizes_json_and_bash() -> None:
    oc = task_subagent_job.tool_outcome_code
    assert [oc('{"ok":false,"error_code":"B_1.a-b"}'), oc('{"ok":false,"error_code":"a b"}')] == ["B_1.a-b", "error"]
    assert [oc('{"ok":false,"error_code":"' + "A" * 65 + '"}'), oc('{"error_code":"X"}')] == ["error", "ok"]
    assert [oc('{"ok":true,"error_code":"X"}'), oc("Error: w\n[Command succeeded with exit code 0]")] == ["ok", "ok"]
    assert [oc("Error: boom"), oc("x\n[Command failed with exit code 2]")] == ["error", "exit_2"]
