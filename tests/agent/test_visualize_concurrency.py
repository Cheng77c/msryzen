"""Concurrency tests for visualize staging within the M2 tools_node model."""
from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.types import Command

from tests.helpers.request_scope import invoke_tools_node
from topdown_agent.agent import tool_registry
from topdown_agent.agent.graph import _segment_tool_calls, build_agent_graph
from topdown_agent.agent.tools import visualize as viz_tool
from topdown_agent.service import staging
from topdown_agent.service import viewer_stage as vs
from topdown_agent.workspace.paths import PathContext, RootRef


def _make_trial(tmp_path: Path, *, mzml_size: int = 4096) -> tuple[Path, Path]:
    ws = tmp_path / "ws"
    run = ws / "jobs" / "t1" / "td" / "20261115T0000-r-1"
    mzml = ws / "raw" / "s1.mzML"
    mzml.parent.mkdir(parents=True, exist_ok=True)
    mzml.write_bytes(b"Z" * mzml_size)

    msalign = ws / "shared" / "s1_ms2.msalign"
    msalign.parent.mkdir(parents=True, exist_ok=True)
    msalign.write_text("BEGIN IONS\nEND IONS\n", encoding="utf-8")

    trial = run / "trials" / "t_01"
    trial.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(
        f"mzml_path: {mzml}\ndataset_path: {msalign}\n",
        encoding="utf-8",
    )
    (trial / "p_000.tsv").write_text("row\t0\n", encoding="utf-8")
    return ws, trial


def test_visualize_prepare_does_not_block_concurrent_event_loop_coroutines(monkeypatch, tmp_path):
    chunk_size = 1024
    ws, trial = _make_trial(tmp_path, mzml_size=chunk_size * 4)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    monkeypatch.setattr(vs, "STAGE_COPY_CHUNK_BYTES", chunk_size)

    in_worker = threading.Event()
    release_worker = threading.Event()
    orig_write = vs.os.write

    def gated_write(fd, data):
        if len(data) == chunk_size and not in_worker.is_set():
            in_worker.set()
            assert release_worker.wait(timeout=5.0)
        return orig_write(fd, data)

    monkeypatch.setattr(vs.os, "write", gated_write)

    from topdown_agent.service import viewer_client as vc

    monkeypatch.setattr(
        vc,
        "prepare",
        lambda *, candidates, slug, name, **kw: {
            "slug": slug,
            "url": f"https://viewer.example.org/datasets/{slug}",
            "views": [],
            "counts": {},
        },
    )

    adapter = Mock()
    adapter.workspace_root = str(ws)
    adapter.thread_id = "t1"
    adapter.path_context = AsyncMock(return_value=PathContext("t1", RootRef("ws", ws), {"ws": ws}, Mock()))
    adapter._jm._store.get_root_thread = AsyncMock(return_value="t1")
    adapter._jm._store.list_nodes_by_job_group = AsyncMock(return_value=[])
    adapter.query_job = AsyncMock(return_value=None)
    (tool,) = viz_tool.build_visualize_tools(adapter)

    fast_finished_while_staging_blocked = {"value": False}

    async def fast_peer():
        await asyncio.get_running_loop().run_in_executor(None, in_worker.wait, 5.0)
        fast_finished_while_staging_blocked["value"] = not release_worker.is_set()
        release_worker.set()

    async def scenario():
        prep_coro = tool.ainvoke(
            {"action": "prepare", "path": str(trial), "import_type": "TD_TOPPIC_NATIVE"},
            config={"configurable": {"thread_id": "t1"}},
        )
        res, _ = await asyncio.gather(prep_coro, fast_peer())
        return json.loads(res)

    out = asyncio.run(scenario())
    assert out["ok"] is True
    assert fast_finished_while_staging_blocked["value"] is True


def test_m2_segmentation_and_timeout_unblocks_sibling_bash_in_same_batch(monkeypatch, tmp_path):
    assert tool_registry.OP_POLICY["visualize.prepare"].read_only is False

    chunk_size = 1024
    ws, trial = _make_trial(tmp_path, mzml_size=chunk_size * 8)
    monkeypatch.setattr(staging, "try_clone", lambda src, dst: False)
    monkeypatch.setattr(vs, "STAGE_TIMEOUT_S", 10.0)
    monkeypatch.setattr(vs, "STAGE_COPY_CHUNK_BYTES", chunk_size)

    clock = {"now": 100.0}
    orig_write = vs.os.write

    def slow_write(fd, data):
        out = orig_write(fd, data)
        if len(data) == chunk_size:
            clock["now"] += 4.0
        return out

    monkeypatch.setattr(vs.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(vs.os, "write", slow_write)

    calls = [
        {"name": "find_tools", "args": {"action": "describe", "tool": "topfd"}, "id": "c0", "type": "tool_call"},
        {"name": "find_tools", "args": {"action": "describe", "tool": "toppic"}, "id": "c1", "type": "tool_call"},
        {
            "name": "visualize",
            "args": {"action": "prepare", "path": str(trial), "import_type": "TD_TOPPIC_NATIVE"},
            "id": "c2",
            "type": "tool_call",
        },
        {"name": "bash", "args": {"command": "head -n 5 config.yaml"}, "id": "c3", "type": "tool_call"},
    ]
    # Because visualize.prepare has read_only=False, M2 groups leading read-only
    # find_tools calls into [0, 1], isolates visualize.prepare into [2], and places
    # trailing bash(head) into [3].
    assert _segment_tool_calls(calls, [0, 1, 2, 3]) == [[0, 1], [2], [3]]

    ran: list[str] = []

    async def fake_find_tools(action: str, tool: str = "") -> str:
        ran.append(f"find:{tool}")
        return json.dumps({"ok": True, "kind": "query", "message": tool})

    async def fake_bash(command: str) -> str:
        ran.append("bash")
        return json.dumps({"ok": True, "kind": "data", "message": command})

    find_tool = StructuredTool.from_function(coroutine=fake_find_tools, name="find_tools", description="find")
    bash_tool = StructuredTool.from_function(coroutine=fake_bash, name="bash", description="bash")

    adapter = Mock()
    adapter.workspace_root = str(ws)
    adapter._workspace_root = str(ws)
    adapter.path_context = AsyncMock(return_value=PathContext("t-par", RootRef("ws", ws), {"ws": ws}, Mock()))
    adapter.get_workspace_for_thread = AsyncMock(return_value=str(ws))
    adapter._jm._store.get_root_thread = AsyncMock(return_value="t-par")
    adapter._jm._store.list_nodes_by_job_group = AsyncMock(return_value=[])
    adapter.query_job = AsyncMock(return_value=None)
    (vtool,) = viz_tool.build_visualize_tools(adapter)

    model = Mock()
    model.bind_tools = Mock(return_value=Mock())
    graph = build_agent_graph(model, [find_tool, vtool, bash_tool], adapter)
    tools_node = graph.nodes["tools"].runnable

    last_ai = AIMessage(content="", id="ai-1", tool_calls=calls)
    state = {
        "messages": [last_ai],
        "elevated_paths": [],
        "batch_verdicts": {tc["id"]: {"action": "execute"} for tc in calls},
    }
    cmd = asyncio.run(invoke_tools_node(tools_node, state, {"configurable": {"thread_id": "t-par"}}))
    assert isinstance(cmd, Command)
    msgs = cmd.update["messages"]
    assert [m.tool_call_id for m in msgs] == ["c0", "c1", "c2", "c3"]
    assert set(ran[:2]) == {"find:topfd", "find:toppic"}
    assert ran[2] == "bash"
    viz_payload = json.loads(msgs[2].content)
    assert viz_payload["ok"] is False
    assert viz_payload["error_code"] == "STAGE_TIMEOUT"
    assert viz_payload["retryable"] is True
    assert json.loads(msgs[3].content)["ok"] is True
