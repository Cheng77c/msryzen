"""DEC-358 (R4-P1, plan b): a library conversion started in the background holds a run_wake
obligation like a workflow run or AutoSearch: its end (converted, failed, cancelled) wakes the
thread with the end state and output path, and a backend restart reports an unfinished one as
interrupted. While it runs, the reply waits for the notification and keeps the question the
model asked."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver

from tests.agent.test_continuation_review_a2 import CFG, ScriptedModel, call, decision, setup_graph, state  # noqa: F401
from tests.agent.test_run_wake import _Client
from tests.helpers.state import state_env
from tests.service.test_transition_streaming import source_table
from topdown_agent.agent import continuation, run_wake
from topdown_agent.agent.graph import build_agent_graph
from topdown_agent.agent.request_scope import compile_agent_graph
from topdown_agent.agent.tools import build_agent_tools, library
from topdown_agent.agent.tools.file_ops import build_file_tools
from topdown_agent.agent.tools.plan import build_plan_tools

THREAD = "conv-thread"
QUESTION = "Which retention-time unit does the second library use?"
_REAL_PENDING_FOR = run_wake.pending_for


async def _until(cond, timeout: float = 30.0) -> bool:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond() and loop.time() < end:
        await asyncio.sleep(0.02)
    return cond()


@pytest.fixture
def wake(tmp_path, monkeypatch):
    """run_wake inside a (simulated) server, delivering to a fake client; the conversion worker
    waits for a gate file, then converts, or exits with an error when the fail file exists."""
    from topdown_agent.agent import wake_delivery

    state_env(monkeypatch, tmp_path)
    monkeypatch.setenv("STUDIO_BACKGROUND_THRESHOLD_S", "0.02")
    monkeypatch.setattr(wake_delivery, "MAX_POLL_SECONDS", 0.02)
    monkeypatch.setattr(run_wake, "available", lambda: True)
    monkeypatch.setattr(run_wake, "pending_for", _REAL_PENDING_FOR)
    client = _Client()
    monkeypatch.setattr(run_wake, "_client", lambda: client)
    gate, fail = tmp_path / "gate", tmp_path / "fail"
    script = tmp_path / "gated_conversion.py"
    script.write_text(f'''import os, sys, time
sys.path.insert(0, {str(Path(library.__file__).resolve().parents[3])!r})
while not os.path.exists({str(gate)!r}):
    time.sleep(0.02)
if os.path.exists({str(fail)!r}):
    sys.stderr.write("synthetic worker failure\\n")
    sys.exit(1)
from topdown_agent.service import library_conversion as c
c.main()
''')
    spawn = library.proc.spawn

    async def gated(kind, argv, **kw):
        return await spawn(kind, [sys.executable, str(script), *argv[3:]], **kw)
    monkeypatch.setattr(library.proc, "spawn", gated)
    return SimpleNamespace(client=client, gate=gate, fail=fail, source=source_table(tmp_path))


def _notices(client):
    return [c["input"]["messages"][0] for c in client.created]


def _cfg(thread=THREAD):
    return {"configurable": {"thread_id": thread, "ui_lang": "en"}}


async def _start(tool, wake, **extra):
    return json.loads(await tool.ainvoke(
        {"source_path": str(wake.source), "output_path": "out/lib.tsv", **extra}, _cfg()))


async def _tool(tmp_path, file_workspace):
    adapter = SimpleNamespace(_workspace_root=tmp_path)
    await file_workspace(adapter, THREAD)
    return next(t for t in build_agent_tools(adapter) if t.name == "convert_library")


# ── a. graph level: the wait keeps the question, the end wakes the thread ───────

async def test_a_running_conversion_waits_with_the_question_and_its_end_wakes_the_thread(setup_graph, wake, tmp_path,
                                                                                         monkeypatch, file_workspace):
    monkeypatch.setattr(run_wake, "pending_for", _REAL_PENDING_FOR)
    adapter = setup_graph.adapter
    await file_workspace(adapter, THREAD)
    adapter._svc = None                    # no configured resource limits for the worker
    model = ScriptedModel([
        call("convert_library", {"source_path": str(wake.source), "output_path": "out/lib.tsv"}, "conv"),
        AIMessage(content=f"The first library is converting in the background. {QUESTION}"),
    ], decision("needs_user", blocker=QUESTION, remaining_inputs=["retention-time unit"]))
    tools = build_file_tools(adapter) + build_plan_tools(adapter) + library.build_library_tools(adapter)
    graph = compile_agent_graph(build_agent_graph(model, tools, adapter), checkpointer=MemorySaver())
    result = await graph.ainvoke(state(messages=[HumanMessage(
        content="Convert `transitions.data` to `out/lib.tsv`, then tell me what you need for the second library.",
        id="request")]), {**CFG, "configurable": {**CFG["configurable"], "thread_id": THREAD}})
    final = result["messages"][-1]
    # The model's waiting reply is delivered as written, its question included.
    from topdown_agent.runtime import state_db

    assert final.content == f"The first library is converting in the background. {QUESTION}", final.content
    store = state_db.get_job_store()
    active = [r for r in await store.list_active_run_records() if r["kind"] == "conversion"]
    assert len(active) == 1
    run_row = await store.get_run(run_id=active[0]["run_id"])
    assert run_row is not None and run_row["notify"] == 1
    assert not wake.client.created
    wake.gate.touch()
    assert await _until(lambda: wake.client.created), "the conversion's end did not wake the thread"
    notice = _notices(wake.client)[0]
    assert notice["id"].startswith(run_wake.NOTICE_ID_PREFIX)
    body = notice["content"]
    assert '"status": "converted"' in body and "out/lib.tsv" in body, body
    assert await _until(lambda: not run_wake.pending_for(THREAD))


async def test_the_receipt_says_the_end_will_be_reported(wake, tmp_path, file_workspace):
    from topdown_agent.runtime import state_db

    tool = await _tool(tmp_path, file_workspace)
    submitted = await _start(tool, wake)
    assert submitted["status"] == "background" and submitted["wake"] is True, submitted
    assert submitted["next"]["action"] == "end_turn", submitted
    run_row = await state_db.get_job_store().get_run(run_id=submitted["job_ref"]["id"])
    assert run_row is not None and run_row["notify"] == 1
    wake.gate.touch()
    assert await _until(lambda: wake.client.created)


async def test_a_conversion_awaited_in_the_call_holds_no_obligation(wake, tmp_path, file_workspace):
    wake.gate.touch()
    done = await _start(await _tool(tmp_path, file_workspace), wake, wait=True)
    assert done["status"] == "converted", done
    assert not run_wake.pending_for(THREAD) and not wake.client.created


# ── b. failure, cancellation, restart ────────────────────────────────────────

async def test_a_failed_conversion_reports_failed(wake, tmp_path, file_workspace):
    await _start(await _tool(tmp_path, file_workspace), wake)
    wake.fail.touch()
    wake.gate.touch()
    assert await _until(lambda: wake.client.created)
    body = _notices(wake.client)[0]["content"]
    assert '"status": "failed"' in body and "synthetic worker failure" in body and "out/lib.tsv" in body, body
    assert await _until(lambda: not run_wake.pending_for(THREAD))


async def test_a_cancelled_conversion_reports_cancelled(wake, tmp_path, file_workspace):
    tool = await _tool(tmp_path, file_workspace)
    await _start(tool, wake)
    cancelled = json.loads(await tool.ainvoke({"action": "cancel", "output_path": "out/lib.tsv"}, _cfg()))
    assert cancelled["status"] == "cancelled"
    assert await _until(lambda: wake.client.created)
    assert '"status": "cancelled"' in _notices(wake.client)[0]["content"]
    assert await _until(lambda: not run_wake.pending_for(THREAD))


@pytest.mark.skip(reason="TODO-L3 (L3-S4b): unfinished conversion moves into runs in L3-S4b (D-251 Ruling 4)")
async def test_after_a_restart_an_unfinished_conversion_is_reported_interrupted(wake, tmp_path, file_workspace):
    tool = await _tool(tmp_path, file_workspace)
    await _start(tool, wake)
    assert run_wake.pending_for(THREAD)
    await run_wake.shutdown()
    await tool.ainvoke({"action": "cancel", "output_path": "out/lib.tsv"}, _cfg())
    assert await run_wake.resume(lambda: None) == 0
    assert await _until(lambda: wake.client.created), "a restart left the conversion unreported"
    body = _notices(wake.client)[0]["content"]
    assert '"status": "interrupted"' in body and "restarted" in body and "out/lib.tsv" in body, body
    assert await _until(lambda: not run_wake.pending_for(THREAD))


# ── the deduplication of R2 and a conversion's end ───────────────────────────

async def test_a_conversion_end_is_notified_even_after_the_agent_read_it(wake, tmp_path, file_workspace):
    """R2's _already_reported recognises only a run's own end state (upper-case run words); a
    conversion reports its own lower-case states, so doubt holds and the notice is sent."""
    tool = await _tool(tmp_path, file_workspace)
    await _start(tool, wake)
    wake.client.messages = [
        {"type": "tool", "name": "convert_library", "tool_call_id": "s",
         "content": json.dumps({"ok": True, "status": "converted", "output_path": "out/lib.tsv"})},
        {"type": "ai", "content": "The conversion to out/lib.tsv has finished.", "tool_calls": []},
    ]
    wake.gate.touch()
    assert await _until(lambda: wake.client.created)


# ── the reply that waits keeps the question ──────────────────────────────────

