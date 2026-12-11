"""Tests for platform auto-resume of incomplete integrate_tool sub-agent runs."""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool, StructuredTool

from tests.helpers.state import seed_thread, state_env
from topdown_agent.agent import bash_rules, request_scope, run_wake, wake_delivery
from topdown_agent.agent.adapter import AgentAdapter
from topdown_agent.agent.tools import task as task_mod
from topdown_agent.agent.tools import task_integrate, toolpack
from topdown_agent.repos import agent_requests
from topdown_agent.runtime import state_db


class _RecordedModel:
    """Fake chat model returning scripted messages and recording prompts seen."""

    def __init__(self, responses: list[AIMessage], *, gate: asyncio.Event | None = None) -> None:
        self._responses = list(responses)
        self._gate = gate
        self.seen_messages: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any], config: Any = None, **kwargs: Any) -> AIMessage:
        if self._gate is not None and not self.seen_messages:
            await self._gate.wait()
        self.seen_messages.append(list(messages))
        return self._responses[min(len(self.seen_messages) - 1, len(self._responses) - 1)]


class _FakeWakeClient:
    """Minimal LangGraph SDK stand-in capturing wake turns vs history updates."""

    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []

    class _Runs:
        def __init__(self, parent: _FakeWakeClient) -> None:
            self._p = parent

        async def list(self, thread_id: str, limit: int = 10) -> list[dict[str, Any]]:
            return []

        async def create(self, thread_id: str, assistant_id: str, **kw: Any) -> dict[str, Any]:
            self._p.created.append({"thread_id": thread_id, "assistant_id": assistant_id, **kw})
            return {"run_id": f"wake-{len(self._p.created)}", "status": "success"}

    class _Threads:
        def __init__(self, parent: _FakeWakeClient) -> None:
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


def _siblings(ws: Path, *, use_real_check: bool = False, adapter: AgentAdapter | None = None) -> list[BaseTool]:
    def _write_fn(file_path: str, text: str = "") -> str:
        target = (ws / file_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        return json.dumps({"ok": True, "path": str(target)})

    def _check_fn(path: str, action: str = "check", replace: bool = False) -> str:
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
                "example": {"present": True, "ran": True, "ok": True, "records": 2, "warnings": []},
                "trial": {"matched": False, "draft_digest": "sha256:abc"},
                "ready_to_register": True,
                "missing": [],
            },
        })

    reg_tool = (
        toolpack.build_toolpack_tools(adapter)[0]
        if use_real_check and adapter is not None
        else StructuredTool.from_function(_check_fn, name="register_toolpack", description="check")
    )
    return [
        _noop("bash"),
        _noop("read_file"),
        StructuredTool.from_function(_write_fn, name="write_file", description="write"),
        _noop("edit_file"),
        _noop("find_tools"),
        reg_tool,
    ]


def _bash_ai(cid: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"id": cid, "name": "bash", "args": {"commands": "echo ok"}}])


def _write_ai(cid: str, file_path: str, text: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": cid, "name": "write_file", "args": {"file_path": file_path, "text": text}}],
    )


def _write_pack_ai() -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": "w2",
                "name": "write_file",
                "args": {
                    "file_path": ".msryzen/toolpacks/demo-tool/1.0/suite.yml",
                    "text": "pack_schema: 1\nid: demo-tool\nversion: '1.0'\n",
                },
            },
            {
                "id": "w3",
                "name": "write_file",
                "args": {
                    "file_path": ".msryzen/toolpacks/demo-tool/1.0/tools/demo-tool/meta.yml",
                    "text": "id: demo-tool\n",
                },
            },
        ],
    )


def _check_ai(cid: str = "c1") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{
            "id": cid,
            "name": "register_toolpack",
            "args": {"path": ".msryzen/toolpacks/demo-tool", "action": "check"},
        }],
    )


def _submit_ai(status: str = "ready_to_register", note: str = "done") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": "s1", "name": "submit_result", "args": {"status": status, "note": note}}],
    )


async def _wait_subagent_count(store: Any, request_id: str, tool_name: str, expected: int) -> list[dict[str, Any]]:
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        async with store.read() as db, db.execute(
            "SELECT run_id, state, metadata_json FROM runs "
            "WHERE kind = 'subagent' AND request_id = ? AND json_extract(metadata_json, '$.tool_name') = ? "
            "ORDER BY submitted_at, rowid",
            (request_id, tool_name),
        ) as cur:
            rows = [dict(r) for r in await cur.fetchall()]
        if len(rows) >= expected and all(r["state"] == "COMPLETED" for r in rows):
            return rows
        await asyncio.sleep(0.02)
    raise AssertionError(f"timed out waiting for {expected} completed subagent runs")


async def _deliver_all(store: Any, client: _FakeWakeClient) -> None:
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        await wake_delivery.deliver_pending(store.database, client=client)
        async with store.database.read() as db, db.execute(
            "SELECT 1 FROM wake_outbox WHERE delivered_at IS NULL LIMIT 1",
        ) as cur:
            if await cur.fetchone() is None:
                return
        await asyncio.sleep(0.02)
    raise AssertionError("wake_outbox still has undelivered entries")


@pytest_asyncio.fixture
async def auto_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite JobStore and reset wake state on teardown."""
    state_env(monkeypatch, tmp_path)
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setenv("TOPDOWN_UNSANDBOXED", "")
    monkeypatch.setattr(bash_rules, "unsandboxed", lambda: False)
    store = state_db.get_job_store()
    await seed_thread(store, "th-auto")
    async with store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-auto", "thread_id": "th-auto", "opened_by": "user",
            "user_message_id": "msg-auto", "state": "working",
        })
    try:
        yield store
    finally:
        await run_wake.shutdown()
        await state_db.aclose_stores()
        state_db.get_job_store.cache_clear()


def _wire(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    store: Any,
    model_factory: Callable[[], Any],
    *,
    use_real_check: bool = False,
) -> tuple[Path, Any]:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: model_factory())
    adapter = AgentAdapter(MagicMock(), None, ws)
    adapter._jm = SimpleNamespace(_store=store)
    tools = task_mod.build_task_tools(adapter, _siblings(ws, use_real_check=use_real_check, adapter=adapter))
    return ws, tools[0]


@pytest.mark.asyncio
async def test_foreground_partial_budget_missing_yaml_auto_resumes_in_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_store: Any,
) -> None:
    """Partial/budget run missing suite.yml/meta.yml auto-resumes in background, increments count, and wakes parent."""
    run1 = _RecordedModel([
        _write_ai("w1", ".msryzen/integrations/demo-tool/probe.json", '{"ok":true}'),
        _bash_ai("b2"),
        _bash_ai("b3"),
    ])
    run2 = _RecordedModel([
        _write_pack_ai(),
        _check_ai(),
        _submit_ai("ready_to_register", "finished on auto-resume"),
    ])
    models = [run1, run2]
    ws, task_tool = _wire(tmp_path, monkeypatch, auto_store, lambda: models.pop(0))
    monkeypatch.setattr(run_wake, "available", lambda: True)
    client = _FakeWakeClient()

    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=3, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    seg = request_scope.Segment(
        thread_id="th-auto", request_id="req-auto", kind=request_scope.SegmentKind.USER,
        mode="continue", run_id="seg-auto-fg",
    )
    request_scope.segments.register(seg)
    try:
        with monkeypatch.context() as mp:
            mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
            cfg = {"configurable": {
                "thread_id": "th-auto", "request_id": "req-auto",
                "run_id": "seg-auto-fg", "segment_id": "seg-auto-fg", "tool_call_id": "tc-fg-auto",
            }}
            receipt = json.loads(await task_tool.ainvoke(
                {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
                config=cfg,
            ))
    finally:
        request_scope.segments.remove(seg)

    assert receipt["ok"] is True and receipt["status"] == "background"
    assert receipt["job_ref"]["kind"] == "subagent"
    assert "auto-resumed" in receipt["message"].lower()
    assert receipt["next"]["auto_resumed"] is True
    assert receipt["next"]["attempt"] == 2 and receipt["next"]["max_attempts"] == 3
    run2_id = receipt["job_ref"]["id"]
    assert run2_id in seg.subagent_task_ids

    rows = await _wait_subagent_count(auto_store, "req-auto", "demo-tool", 2)
    assert await auto_store.count_subagent_runs(request_id="req-auto", tool_name="demo-tool") == 2
    assert rows[1]["run_id"] == run2_id

    human_prompt = run2.seen_messages[0][1].content
    assert "续跑状态" in human_prompt and "probe.json" in human_prompt and "2/3" in human_prompt

    await _deliver_all(auto_store, client)
    assert len(client.created) == 1
    wake_env = json.loads(client.created[0]["input"]["messages"][0]["content"].partition("\n")[2])
    assert wake_env["data"]["status"] == "ready_to_register"
    assert wake_env["data"]["auto_resumed"] is True and wake_env["data"]["attempt"] == 2
    assert "auto-resumed" in wake_env["message"].lower()
    assert (ws / ".msryzen/toolpacks/demo-tool/1.0/suite.yml").is_file()


@pytest.mark.asyncio
async def test_background_partial_missing_yaml_auto_resumes_without_early_wake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_store: Any,
) -> None:
    """Background partial run auto-resumes attempt 2 silently (is_last=0) and wakes parent once at end."""
    gate = asyncio.Event()
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.03")
    run1 = _RecordedModel([_bash_ai("b1"), _bash_ai("b2"), _bash_ai("b3")], gate=gate)
    run2 = _RecordedModel([
        _write_pack_ai(),
        _check_ai(),
        _submit_ai("ready_to_register"),
    ])
    models = [run1, run2]
    _, task_tool = _wire(tmp_path, monkeypatch, auto_store, lambda: models.pop(0))
    monkeypatch.setattr(run_wake, "available", lambda: True)
    client = _FakeWakeClient()

    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=3, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
        cfg = {"configurable": {"thread_id": "th-auto", "request_id": "req-auto", "tool_call_id": "tc-bg-auto"}}
        rec1 = json.loads(await asyncio.wait_for(
            task_tool.ainvoke(
                {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
                config=cfg,
            ),
            timeout=1.5,
        ))
        assert rec1["status"] == "background"
        gate.set()
        await _wait_subagent_count(auto_store, "req-auto", "demo-tool", 2)

    await _deliver_all(auto_store, client)
    assert len(client.created) == 1
    assert len(client.messages) == 1
    wake_env = json.loads(client.created[0]["input"]["messages"][0]["content"].partition("\n")[2])
    assert wake_env["data"]["status"] == "ready_to_register"
    assert wake_env["data"]["attempt"] == 2 and wake_env["data"]["auto_resumed"] is True


@pytest.mark.asyncio
async def test_delegation_cap_stops_auto_resume_and_returns_partial_with_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_store: Any,
) -> None:
    """Auto-resume stops at the 3-delegation cap and returns partial + guidance without infinite loops."""
    models = [
        _RecordedModel([_bash_ai("a1"), _bash_ai("a2")]),
        _RecordedModel([_bash_ai("b1"), _bash_ai("b2")]),
        _RecordedModel([_bash_ai("c1"), _bash_ai("c2")]),
    ]
    _, task_tool = _wire(tmp_path, monkeypatch, auto_store, lambda: models.pop(0))
    monkeypatch.setattr(run_wake, "available", lambda: True)
    client = _FakeWakeClient()

    short_prof = task_integrate.SubagentProfile(
        name="integrate_tool", max_iterations=2, wall_clock_s=1800.0, max_checks=6, max_summary_chars=4000,
    )
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
        cfg = {"configurable": {"thread_id": "th-auto", "request_id": "req-auto", "tool_call_id": "tc-cap"}}
        rec = json.loads(await task_tool.ainvoke(
            {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config=cfg,
        ))
        assert rec["status"] == "background" and rec["next"]["attempt"] == 2
        rows = await _wait_subagent_count(auto_store, "req-auto", "demo-tool", 3)

    assert len(rows) == 3
    assert await auto_store.count_subagent_runs(request_id="req-auto", tool_name="demo-tool") == 3
    await _deliver_all(auto_store, client)
    assert len(client.created) == 1
    final_env = json.loads(client.created[0]["input"]["messages"][0]["content"].partition("\n")[2])
    assert final_env["data"]["status"] == "partial"
    assert final_env["data"]["attempt"] == 3
    assert "resume" in final_env["data"]["next"].lower()

    # Calling directly when 2 runs already exist settles the 3rd run as partial without a 4th.
    await seed_thread(auto_store, "th-at3")
    async with auto_store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-at3", "thread_id": "th-at3", "opened_by": "user",
            "user_message_id": "msg-at3", "state": "working",
        })
    for idx in range(2):
        await auto_store.create_job_run(
            run_id=f"pre-{idx}", kind="subagent", thread_id="th-at3", request_id="req-at3",
            options={"state": "RUNNING", "metadata": {"tool_name": "demo-tool"}},
        )
        await auto_store.finish_run(f"pre-{idx}", aggregate_status="COMPLETED")
    models_at3 = [_RecordedModel([_bash_ai("x1"), _bash_ai("x2")])]
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: models_at3.pop(0))
    with monkeypatch.context() as mp:
        mp.setitem(task_integrate.PROFILES, "integrate_tool", short_prof)
        res_at3 = json.loads(await task_tool.ainvoke(
            {"instruction": "Integrate demo-tool", "profile": "integrate_tool", "tool_name": "demo-tool"},
            config={"configurable": {"thread_id": "th-at3", "request_id": "req-at3", "tool_call_id": "tc-at3"}},
        ))
    assert res_at3["kind"] == "subagent_result" and res_at3["data"]["status"] == "partial"
    assert "resume" in res_at3["data"]["next"].lower()
    assert await auto_store.count_subagent_runs(request_id="req-at3", tool_name="demo-tool") == 3


@pytest.mark.asyncio
async def test_partial_with_yaml_and_passing_check_or_needs_user_does_not_auto_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_store: Any,
) -> None:
    """Partial outcome when pack manifests exist and check passed (or non-partial needs_user) does not auto-resume."""
    ready_partial = _RecordedModel([_check_ai(), AIMessage(content="stopping after passing check")])
    ws, task_tool = _wire(tmp_path, monkeypatch, auto_store, lambda: ready_partial)
    draft = ws / ".msryzen/toolpacks/demo-tool/1.0"
    (draft / "tools/demo-tool").mkdir(parents=True, exist_ok=True)
    (draft / "suite.yml").write_text("pack_schema: 1\nid: demo-tool\nversion: '1.0'\n", encoding="utf-8")
    (draft / "tools/demo-tool/meta.yml").write_text("id: demo-tool\n", encoding="utf-8")

    res_ready_partial = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-auto", "request_id": "req-auto", "tool_call_id": "tc-rp"}},
    ))
    assert res_ready_partial["kind"] == "subagent_result"
    assert res_ready_partial["data"]["status"] == "partial"
    assert res_ready_partial["data"]["check"]["ready_to_register"] is True
    assert await auto_store.count_subagent_runs(request_id="req-auto", tool_name="demo-tool") == 1

    await seed_thread(auto_store, "th-nu")
    async with auto_store.transaction() as tx:
        await agent_requests.insert(tx, {
            "request_id": "req-nu", "thread_id": "th-nu", "opened_by": "user",
            "user_message_id": "msg-nu", "state": "working",
        })
    needs_user = _RecordedModel([_submit_ai("needs_user", "missing source url")])
    monkeypatch.setattr(task_mod, "_bound_model", lambda _tools: needs_user)
    res_nu = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "other-tool"},
        config={"configurable": {"thread_id": "th-nu", "request_id": "req-nu", "tool_call_id": "tc-nu"}},
    ))
    assert res_nu["kind"] == "subagent_result" and res_nu["data"]["status"] == "needs_user"
    assert await auto_store.count_subagent_runs(request_id="req-nu", tool_name="other-tool") == 1


@pytest.mark.asyncio
async def test_integrate_subagent_real_check_missing_tool_yaml_guides_subagent_not_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auto_store: Any,
) -> None:
    """Inside integrate_tool, real check without suite.yml/meta.yml tells subagent to write them first."""
    model = _RecordedModel([_check_ai(), _submit_ai("needs_user", "blocked")])
    _, task_tool = _wire(tmp_path, monkeypatch, auto_store, lambda: model, use_real_check=True)
    res = json.loads(await task_tool.ainvoke(
        {"instruction": "Integrate", "profile": "integrate_tool", "tool_name": "demo-tool"},
        config={"configurable": {"thread_id": "th-auto", "request_id": "req-auto", "tool_call_id": "tc-chk-sub"}},
    ))
    assert res["ok"] is True
    tool_msg = next(m for m in model.seen_messages[1] if getattr(m, "type", "") == "tool")
    chk_err = json.loads(tool_msg.content)
    assert chk_err["ok"] is False and chk_err["error_code"] == "TOOLPACK_INVALID"
    assert "suite.yml" in chk_err["next_step"].lower()
    assert "check" in chk_err["next_step"].lower()
    assert "task(" not in chk_err["next_step"]
