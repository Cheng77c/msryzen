"""M2 §2 —— tools 节点的读写锁并行门。

判据（设计稿 §7.3）：两只读调用总耗时 ≈ 较慢的那一个；结果顺序 = 调用顺序；
写调用独占；断路器在并行与串行下产出同一串 error_code。
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command

from tests.helpers.request_scope import invoke_tools_node
from topdown_agent.agent import retry_ledger, tool_registry
from topdown_agent.agent.graph import (
    PARALLEL_READ_MAX,
    _segment_tool_calls,
    build_agent_graph,
)
from topdown_agent.agent.permissions import is_read_only
from tests.helpers.state import make_job_store


# ── 夹具 ─────────────────────────────────────────────────────────────────────

class _FakeTool:
    """最小工具：只需要 name 与 ainvoke，tool_map 与执行器只用这两样。"""

    def __init__(self, name: str, fn) -> None:
        self.name = name
        self._fn = fn

    async def ainvoke(self, args: dict, config=None) -> str:
        return await self._fn(args)


def _timed_tool(name: str, delay: float, log: list, *, raises: bool = False,
                payload: dict | None = None) -> _FakeTool:
    async def _fn(args: dict) -> str:
        log.append((name, "start", time.perf_counter()))
        await asyncio.sleep(delay)
        log.append((name, "end", time.perf_counter()))
        if raises:
            raise RuntimeError(f"boom {name}")
        return json.dumps(payload or {"ok": True, "kind": "data", "tool": name})
    return _FakeTool(name, _fn)


def _register(monkeypatch: pytest.MonkeyPatch, name: str, *, read_only: bool) -> None:
    monkeypatch.setitem(
        tool_registry.TOOL_POLICY, name,
        tool_registry.ToolPolicy(risk="low", read_only=read_only),
    )


def _fake_adapter() -> Mock:
    adapter = Mock()
    adapter._workspace_root = ""          # 关掉 L0：Mock 属性会变成真路径
    adapter.get_workspace_for_thread = AsyncMock(return_value=None)
    return adapter


def _tools_node(tools: list[_FakeTool], adapter: Mock | None = None):
    """从建好的图里取出 tools 节点本体（这一层不需要 reason / gate）。"""
    model = Mock()
    model.bind_tools = Mock(return_value=Mock())
    graph = build_agent_graph(model, tools, adapter or _fake_adapter())
    return graph.nodes["tools"].runnable


def _ai(calls: list[tuple[str, dict, str]]) -> AIMessage:
    return AIMessage(content="", id="ai-1", tool_calls=[
        {"name": n, "args": a, "id": i, "type": "tool_call"} for n, a, i in calls
    ])


def _all_execute(last_ai: AIMessage) -> dict:
    """gate 对一批全放行时写下的裁决。"""
    return {tc["id"]: {"action": "execute"} for tc in last_ai.tool_calls}


async def _run_tools(tools, last_ai: AIMessage, *, history: list | None = None,
                     verdicts: dict | None = None, adapter: Mock | None = None,
                     tool_failures: dict | None = None, request_id: str = ""):
    node = _tools_node(tools, adapter)
    state = {
        "messages": (history or []) + [last_ai],
        "elevated_paths": [],
        "batch_verdicts": _all_execute(last_ai) if verdicts is None else verdicts,
        "request_id": request_id,
    }
    if tool_failures is not None:
        state["tool_failures"] = tool_failures
    out = await invoke_tools_node(node, state, {"configurable": {"thread_id": "t-par"}})
    assert isinstance(out, Command)
    return out


def _codes(cmd: Command) -> list[str]:
    out = []
    for m in cmd.update["messages"]:
        try:
            out.append(json.loads(m.content).get("error_code") or "OK")
        except Exception:
            out.append("?")
    return out


# ── 判据 1：连续只读并发，总耗时 ≈ 最慢的那一个 ───────────────────────────────

@pytest.mark.asyncio
async def test_read_only_batch_costs_the_slowest_call(monkeypatch) -> None:
    """Consecutive read-only calls overlap concurrently and finish when the slowest completes."""
    names = ("slow_read", "fast_read", "mid_read")
    for n in names:
        _register(monkeypatch, n, read_only=True)

    started: list[str] = []
    finished: list[str] = []
    all_started = asyncio.Event()
    slow_release = asyncio.Event()

    def _barrier_tool(name: str, *, wait_for: asyncio.Event | None = None) -> _FakeTool:
        async def _fn(_args: dict) -> str:
            started.append(name)
            if len(started) == len(names):
                all_started.set()
            await asyncio.wait_for(all_started.wait(), timeout=5.0)
            if wait_for is not None:
                await asyncio.wait_for(wait_for.wait(), timeout=5.0)
            finished.append(name)
            if len(finished) == len(names) - 1:
                slow_release.set()
            return json.dumps({"ok": True, "kind": "data", "tool": name})

        return _FakeTool(name, _fn)

    tools = [
        _barrier_tool("slow_read", wait_for=slow_release),
        _barrier_tool("fast_read"),
        _barrier_tool("mid_read"),
    ]
    last_ai = _ai([("slow_read", {}, "c1"), ("fast_read", {}, "c2"), ("mid_read", {}, "c3")])
    node = _tools_node(tools)

    cmd = await invoke_tools_node(
        node,
        {"messages": [last_ai], "elevated_paths": [],
         "batch_verdicts": _all_execute(last_ai)},
        {"configurable": {"thread_id": "t-par"}},
    )

    assert all_started.is_set(), f"calls did not overlap concurrently: started={started}"
    assert _codes(cmd) == ["OK", "OK", "OK"]
    assert set(finished) == set(names) and finished[-1] == "slow_read"
    assert [m.tool_call_id for m in cmd.update["messages"]] == ["c1", "c2", "c3"]


# ── 判据 2：结果顺序 = 调用顺序（与完成顺序无关）────────────────────────────

@pytest.mark.asyncio
async def test_results_follow_call_order_not_completion_order(monkeypatch) -> None:
    log: list = []
    for n in ("r_a", "r_b", "r_c"):
        _register(monkeypatch, n, read_only=True)
    tools = [_timed_tool("r_a", 0.15, log), _timed_tool("r_b", 0.02, log),
             _timed_tool("r_c", 0.08, log)]
    last_ai = _ai([("r_a", {}, "c1"), ("r_b", {}, "c2"), ("r_c", {}, "c3")])

    cmd = await _run_tools(tools, last_ai)

    # 完成顺序确实是乱的 —— 否则这条判据是空的
    finished = [n for n, kind, _ in log if kind == "end"]
    assert finished == ["r_b", "r_c", "r_a"]
    assert [m.tool_call_id for m in cmd.update["messages"]] == ["c1", "c2", "c3"]
    assert [m.name for m in cmd.update["messages"]] == ["r_a", "r_b", "r_c"]


# ── 判据 3：写调用独占 ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_write_call_never_overlaps_its_neighbours(monkeypatch) -> None:
    log: list = []
    _register(monkeypatch, "r1", read_only=True)
    _register(monkeypatch, "w1", read_only=False)
    _register(monkeypatch, "r2", read_only=True)
    tools = [_timed_tool("r1", 0.05, log), _timed_tool("w1", 0.05, log),
             _timed_tool("r2", 0.05, log)]
    last_ai = _ai([("r1", {}, "c1"), ("w1", {}, "c2"), ("r2", {}, "c3")])

    cmd = await _run_tools(tools, last_ai)

    when = {(n, k): t for n, k, t in log}
    assert when[("w1", "start")] >= when[("r1", "end")]
    assert when[("r2", "start")] >= when[("w1", "end")]
    assert [m.tool_call_id for m in cmd.update["messages"]] == ["c1", "c2", "c3"]


@pytest.mark.asyncio
async def test_two_writes_stay_serialized(monkeypatch) -> None:
    log: list = []
    _register(monkeypatch, "w_a", read_only=False)
    _register(monkeypatch, "w_b", read_only=False)
    tools = [_timed_tool("w_a", 0.05, log), _timed_tool("w_b", 0.05, log)]
    last_ai = _ai([("w_a", {}, "c1"), ("w_b", {}, "c2")])
    node = _tools_node(tools)

    t0 = time.perf_counter()
    await invoke_tools_node(
        node,
        {"messages": [last_ai], "elevated_paths": [],
         "batch_verdicts": _all_execute(last_ai)},
        {"configurable": {"thread_id": "t-par"}},
    )
    elapsed = time.perf_counter() - t0

    assert elapsed >= 0.10, f"两个写调用并发了（{elapsed:.3f}s）"


# ── 分段算法本身 ─────────────────────────────────────────────────────────────

def test_segmentation_groups_consecutive_reads(monkeypatch) -> None:
    for n in ("r1", "r2", "r3"):
        _register(monkeypatch, n, read_only=True)
    _register(monkeypatch, "w1", read_only=False)
    calls = [{"name": n, "args": {}, "id": f"c{i}"} for i, n in
             enumerate(["r1", "r2", "w1", "r3"])]
    assert _segment_tool_calls(calls, [0, 1, 2, 3]) == [[0, 1], [2], [3]]


def test_segmentation_skips_calls_not_in_runnable(monkeypatch) -> None:
    """未知工具 / 已被答复的调用不进任何段，也不把只读段劈开。"""
    for n in ("r1", "r2"):
        _register(monkeypatch, n, read_only=True)
    _register(monkeypatch, "w1", read_only=False)
    calls = [{"name": n, "args": {}, "id": f"c{i}"} for i, n in
             enumerate(["r1", "w1", "r2"])]
    assert _segment_tool_calls(calls, [0, 2]) == [[0, 2]]


def test_segmentation_asks_permissions_with_real_args() -> None:
    """R1 / M8 §10：bash 是唯一按参数判定的工具，段划分必须看真实命令。"""
    assert is_read_only("bash", {"commands": "ls -l"}) is True
    assert is_read_only("bash", {"commands": "rm -rf /tmp/x"}) is False
    assert is_read_only("bash", {}) is False
    calls = [
        {"name": "bash", "args": {"commands": "ls -l"}, "id": "c1"},
        {"name": "bash", "args": {"commands": "cat a.txt"}, "id": "c2"},
        {"name": "bash", "args": {"commands": "rm -rf /tmp/x"}, "id": "c3"},
    ]
    assert _segment_tool_calls(calls, [0, 1, 2]) == [[0, 1], [2]]


def test_every_concurrent_segment_member_is_read_only(monkeypatch) -> None:
    """R1：并发段里出现的每一条调用都必须 is_read_only(name, 真实 args) 为真。"""
    for n in ("r1", "r2", "r3"):
        _register(monkeypatch, n, read_only=True)
    for n in ("w1", "w2"):
        _register(monkeypatch, n, read_only=False)
    names = ["r1", "w1", "r2", "r3", "w2", "bash", "bash"]
    args = [{}, {}, {}, {}, {}, {"commands": "ls"}, {"commands": "curl http://x"}]
    calls = [{"name": n, "args": a, "id": f"c{i}"}
             for i, (n, a) in enumerate(zip(names, args))]
    for segment in _segment_tool_calls(calls, list(range(len(calls)))):
        if len(segment) == 1:
            continue
        for i in segment:
            assert is_read_only(calls[i]["name"], dict(calls[i]["args"])) is True


@pytest.mark.asyncio
async def test_concurrency_is_capped_by_parallel_read_max(monkeypatch) -> None:
    """R9：模型一口气发 20 个 read_file 也只会同时跑 PARALLEL_READ_MAX 个。"""
    live = 0
    peak = 0

    async def _fn(args: dict) -> str:
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        await asyncio.sleep(0.02)
        live -= 1
        return json.dumps({"ok": True, "kind": "data"})

    _register(monkeypatch, "r_many", read_only=True)
    tools = [_FakeTool("r_many", _fn)]
    last_ai = _ai([("r_many", {}, f"c{i}") for i in range(20)])

    cmd = await _run_tools(tools, last_ai)

    assert peak <= PARALLEL_READ_MAX
    assert peak > 1
    assert len(cmd.update["messages"]) == 20
    assert [m.tool_call_id for m in cmd.update["messages"]] == [f"c{i}" for i in range(20)]


# ── R3：段内一条抛异常，其余结果完整且顺序不变 ───────────────────────────────

@pytest.mark.asyncio
async def test_one_exception_in_a_segment_keeps_the_siblings(monkeypatch) -> None:
    log: list = []
    for n in ("r_ok1", "r_bad", "r_ok2"):
        _register(monkeypatch, n, read_only=True)
    tools = [_timed_tool("r_ok1", 0.02, log),
             _timed_tool("r_bad", 0.01, log, raises=True),
             _timed_tool("r_ok2", 0.03, log)]
    last_ai = _ai([("r_ok1", {}, "c1"), ("r_bad", {}, "c2"), ("r_ok2", {}, "c3")])

    cmd = await _run_tools(tools, last_ai)

    assert [m.tool_call_id for m in cmd.update["messages"]] == ["c1", "c2", "c3"]
    assert _codes(cmd) == ["OK", "INTERNAL_ERROR", "OK"]
    assert cmd.update["messages"][1].status == "error"
    assert "boom r_bad" not in str(cmd.update["messages"][1].content)   # raw text goes to the log only


# ── R2：断路器在并行与串行下产出同一串 error_code ────────────────────────────

async def _serial_reference(tools, last_ai: AIMessage, tool_failures: dict, request_id: str) -> list[str]:
    """Serial baseline matching retry_ledger pre-escalation semantics."""
    tool_map = {t.name: t for t in tools}
    ledger = retry_ledger.ensure_ledger(tool_failures, request_id)
    produced: list[ToolMessage] = []
    for tc in last_ai.tool_calls:
        if tc["name"] not in tool_map:
            produced.append(ToolMessage(
                content=json.dumps({"ok": False, "error_code": "TOOL_NOT_FOUND"}),
                tool_call_id=tc["id"], name=tc["name"]))
            continue
        if retry_ledger.should_pre_escalate(ledger, tc["name"], tc.get("args") or {}):
            produced.append(ToolMessage(
                content=json.dumps({"ok": False, "error_code": "ESCALATED", "needs_human": True}),
                tool_call_id=tc["id"], name=tc["name"]))
            continue
        content = await tool_map[tc["name"]].ainvoke(dict(tc["args"]))
        produced.append(ToolMessage(content=content, tool_call_id=tc["id"], name=tc["name"]))
    out = []
    for m in produced:
        try:
            out.append(json.loads(m.content).get("error_code") or "OK")
        except Exception:
            out.append("?")
    return out


def _err(name: str, code: str, tc_id: str) -> ToolMessage:
    return ToolMessage(
        content=json.dumps({"ok": False, "kind": "error", "error_code": code, "message": "boom"}),
        tool_call_id=tc_id, name=name)


def _seed_failures(tool_name: str, code: str, *, count: int = 2, request_id: str = "req-par") -> dict:
    ledger: dict | None = None
    for idx in range(count):
        tc = {"id": f"h{idx}", "name": tool_name, "args": {}}
        ledger, _ = retry_ledger.record_batch(
            ledger, request_id=request_id, calls=[tc], messages=[_err(tool_name, code, tc["id"])],
        )
    assert ledger is not None
    return ledger


@pytest.mark.asyncio
@pytest.mark.parametrize("names", [
    ["w_x", "w_x"],
    ["r_y", "w_x"],
    ["r_y", "r_y", "w_x"],
])
async def test_breaker_sequence_matches_a_serial_run(monkeypatch, names) -> None:
    log: list = []
    _register(monkeypatch, "w_x", read_only=False)
    _register(monkeypatch, "r_y", read_only=True)
    tools = [_timed_tool("w_x", 0.0, log, payload={"ok": False, "kind": "error",
                                                   "error_code": "RUNTIME_ERROR", "message": "boom"}),
             _timed_tool("r_y", 0.0, log)]
    tool_failures = _seed_failures("w_x", "RUNTIME_ERROR", count=2, request_id="req-test")
    last_ai = _ai([(n, {}, f"c{i}") for i, n in enumerate(names)])

    cmd = await _run_tools(tools, last_ai, tool_failures=tool_failures, request_id="req-test")
    expected = await _serial_reference(tools, last_ai, tool_failures, "req-test")

    assert _codes(cmd) == expected


@pytest.mark.asyncio
async def test_read_only_bash_no_longer_resets_the_streak() -> None:
    """Read-only bash succeeds without resetting another tool's retry streak."""
    ledger = _seed_failures("edit_workflow", "VALIDATION_FAILED", count=1, request_id="req-ro")
    ledger, _ = retry_ledger.record_batch(
        ledger,
        request_id="req-ro",
        calls=[{"id": "h2", "name": "bash", "args": {"commands": "ls -l"}}],
        messages=[ToolMessage(
            content="file.txt\n[Command succeeded with exit code 0]",
            tool_call_id="h2",
            name="bash",
        )],
    )
    ledger, _ = retry_ledger.record_batch(
        ledger,
        request_id="req-ro",
        calls=[{"id": "h3", "name": "edit_workflow", "args": {}}],
        messages=[_err("edit_workflow", "VALIDATION_FAILED", "h3")],
    )
    assert retry_ledger.should_pre_escalate(ledger, "edit_workflow", {}) is True


@pytest.mark.asyncio
async def test_only_same_tool_success_resets_the_streak() -> None:
    """Writing bash does not reset edit_workflow's streak; edit_workflow succeeding does."""
    ledger = _seed_failures("edit_workflow", "VALIDATION_FAILED", count=1, request_id="req-wr")
    assert is_read_only("bash", {"commands": "ls > out.txt"}) is False
    ledger, _ = retry_ledger.record_batch(
        ledger,
        request_id="req-wr",
        calls=[{"id": "h2", "name": "bash", "args": {"commands": "ls > out.txt"}}],
        messages=[ToolMessage(content="[Command succeeded with exit code 0]", tool_call_id="h2", name="bash")],
    )
    assert len(ledger["streaks"]) == 1
    ledger, _ = retry_ledger.record_batch(
        ledger,
        request_id="req-wr",
        calls=[{"id": "h3", "name": "edit_workflow", "args": {}}],
        messages=[ToolMessage(
            content=json.dumps({"ok": True, "kind": "data"}),
            tool_call_id="h3",
            name="edit_workflow",
        )],
    )
    assert ledger["streaks"] == {}
    assert retry_ledger.should_pre_escalate(ledger, "edit_workflow", {}) is False


# ── R7：并发 SELECT 不打爆单条 aiosqlite 连接 ────────────────────────────────

@pytest.mark.asyncio
async def test_concurrent_reads_against_one_aiosqlite_connection(
    tmp_path: Path, monkeypatch,
) -> None:

    store = await make_job_store(tmp_path)
    try:
        async def _fn(args: dict) -> str:
            node = await store.get_node(str(args.get("node_id") or "missing"))
            return json.dumps({"ok": True, "kind": "data", "found": node is not None})

        _register(monkeypatch, "db_read", read_only=True)
        tools = [_FakeTool("db_read", _fn)]
        last_ai = _ai([("db_read", {"node_id": f"n-{i}"}, f"c{i}") for i in range(200)])

        cmd = await _run_tools(tools, last_ai)

        assert len(cmd.update["messages"]) == 200
        assert _codes(cmd) == ["OK"] * 200
    finally:
        await store.close()


# ── R8：并发子任务里 get_stream_writer() 仍然拿得到 ──────────────────────────

@pytest.mark.asyncio
async def test_custom_events_survive_the_concurrent_segment(
    tmp_path: Path, monkeypatch,
) -> None:
    """`tools/_shared._emit` 靠 contextvar 拿 writer；asyncio 子任务拷贝 context，
    所以并发段里的三条自定义事件一条都不能少（spike 1 已验，这里钉住）。"""
    from langgraph.config import get_stream_writer

    from tests.agent import test_permission_gating as pg
    from topdown_agent.agent.tools._shared import _emit

    seen_writer: list[bool] = []

    def _mk(name: str):
        async def _fn(args: dict) -> str:
            try:
                seen_writer.append(get_stream_writer() is not None)
            except Exception:
                seen_writer.append(False)
            await asyncio.sleep(0.02)
            _emit("tool_progress", tool=name, ok=True)
            return json.dumps({"ok": True, "kind": "data", "tool": name})
        return _FakeTool(name, _fn)

    tools = [_mk("ev_a"), _mk("ev_b"), _mk("ev_c")]
    for t in tools:
        _register(monkeypatch, t.name, read_only=True)
    monkeypatch.setattr(pg, "build_agent_tools", lambda adapter: tools)

    calls = AIMessage(content="", tool_calls=[
        {"name": n, "args": {}, "id": f"c{i}", "type": "tool_call"}
        for i, n in enumerate(["ev_a", "ev_b", "ev_c"])])
    compiled = pg._build_graph(tmp_path, [calls, AIMessage(content="读完了。")])

    events = []
    async for chunk in compiled.astream(
        {"messages": [HumanMessage(content="并发读三份")], "approval_mode": "auto",
         "pending_approval": None, "approved_call_ids": []},
        {"configurable": {"thread_id": "t-events"}}, stream_mode="custom",
    ):
        events.append(chunk)

    assert seen_writer == [True, True, True]
    tool_events = [e for e in events if e.get("event") == "tool_progress"]
    assert sorted(e["tool"] for e in tool_events) == ["ev_a", "ev_b", "ev_c"]
