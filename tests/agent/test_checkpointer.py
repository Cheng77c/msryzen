"""The two out-of-repo prerequisites for the DeltaChannel `messages` channel.

See `docs/design/m9-session-state.md` §1.3 and the m9-0 report §四.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.helpers.state import state_env
from topdown_agent.agent import checkpointer as ckpt

_REPO_ROOT = Path(__file__).resolve().parents[2]

# `langgraph_api.config` reads these at import time and has no defaults for
# them; `langgraph dev` patches them in before it loads this repo's modules.
_SERVER_ENV = {"REDIS_URI": "redis://127.0.0.1:6379", "DATABASE_URI": "sqlite:///:memory:"}

_PROBE = """
import json
from topdown_agent.agent import checkpointer as ckpt
from langgraph_api._checkpointer._adapter import _CustomCheckpointerAdapter as A
print(json.dumps({
    "applied": ckpt.DELTA_ADAPTER_PATCH_APPLIED,
    "upstream_has_own": ckpt._UPSTREAM_HAS_DELTA_DELEGATION,
    "aqualname": A.aget_delta_channel_history.__qualname__,
    "qualname": A.get_delta_channel_history.__qualname__,
    "amodule": A.__dict__["aget_delta_channel_history"].__module__,
}))
"""


def _probe() -> dict:
    """Run the probe in a fresh interpreter that looks like `langgraph dev`."""
    import os

    env = {**os.environ, **_SERVER_ENV}
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=_REPO_ROOT, capture_output=True, text=True, env=env,
    )
    if proc.returncode != 0:
        pytest.skip(f"langgraph-api not importable here: {proc.stderr[-400:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_adapter_delegation_patch_is_applied() -> None:
    """T4 — without it, reads under `langgraph dev` are 12-14x slower."""
    got = _probe()
    assert got["applied"] is True
    for key in ("aqualname", "qualname"):
        assert not got[key].startswith("BaseCheckpointSaver."), got
    assert got["amodule"] == "topdown_agent.agent.checkpointer"


def test_upstream_still_lacks_delta_delegation() -> None:
    """Reminder test: red means langgraph-api fixed it and the patch can go.

    Delete `_patch_custom_checkpointer_adapter` (and this test) when this
    turns red — do not "fix" it by loosening the assertion.
    """
    assert _probe()["upstream_has_own"] is False, (
        "langgraph-api's _CustomCheckpointerAdapter now implements "
        "aget_delta_channel_history itself — drop the local monkey-patch in "
        "topdown_agent/agent/checkpointer.py."
    )


def test_patch_is_a_no_op_when_langgraph_api_is_absent(monkeypatch) -> None:
    """T5 — Standalone Server and plain unit runs have no langgraph-api."""
    monkeypatch.setitem(sys.modules, "langgraph_api._checkpointer._adapter", None)
    assert ckpt._patch_custom_checkpointer_adapter() is False


def test_langgraph_api_version_floor_rejects_too_old(monkeypatch) -> None:
    """Below 0.9.1 the server reads `messages` back as None (m9-0 §四 坑 1)."""
    monkeypatch.setattr(ckpt.importlib.metadata, "version", lambda _name: "0.8.7")
    with pytest.raises(RuntimeError, match="0.9.1"):
        ckpt._require_langgraph_api_floor()


def test_langgraph_api_version_floor_is_silent_when_absent(monkeypatch) -> None:
    def _missing(_name: str) -> str:
        raise ckpt.importlib.metadata.PackageNotFoundError(_name)

    monkeypatch.setattr(ckpt.importlib.metadata, "version", _missing)
    assert ckpt._require_langgraph_api_floor() is None


def test_installed_langgraph_api_meets_the_floor() -> None:
    assert ckpt.LANGGRAPH_API_VERSION is None or (
        ckpt._parse_version(ckpt.LANGGRAPH_API_VERSION)
        >= ckpt.MIN_LANGGRAPH_API_VERSION
    )


# ── aprune (docs/design/m9-session-state.md §2.2) ────────────────────────────

import typing

import aiosqlite
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import _messages_delta_reducer, add_messages


def _echo(state: dict) -> dict:
    return {"messages": [AIMessage(content=f"reply {len(state['messages'])}")]}


def _graph(reducer: typing.Any) -> StateGraph:
    state_schema = typing.TypedDict(
        "S", {"messages": typing.Annotated[list, reducer]}, total=False
    )
    builder = StateGraph(state_schema)
    builder.add_node("echo", _echo)
    builder.add_edge(START, "echo")
    builder.add_edge("echo", END)
    return builder


async def _run_turns(saver: ckpt.TopdownSqliteSaver, reducer, thread_id, turns):
    app = _graph(reducer).compile(checkpointer=saver)
    config = {"configurable": {"thread_id": thread_id}}
    for i in range(turns):
        await app.ainvoke({"messages": [HumanMessage(content=f"ask {i}")]}, config)
    return app, config


async def _counts(conn, thread_id: str) -> tuple[int, int]:
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (thread_id,)
        )
        checkpoints = (await cur.fetchone())[0]
        await cur.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id = ?", (thread_id,)
        )
        return checkpoints, (await cur.fetchone())[0]



@pytest.fixture
async def saver(tmp_path: Path):
    conn = await aiosqlite.connect(str(tmp_path / "checkpoints.db"))
    await conn.execute("PRAGMA busy_timeout=10000")
    instance = ckpt.TopdownSqliteSaver(conn)
    await instance.setup()
    try:
        yield instance
    finally:
        await conn.close()


def test_aprune_is_detected_as_overridden() -> None:
    """This is exactly the check langgraph-api runs to emit (or not) the
    "thread history pruning is not supported" startup warning."""
    assert ckpt.TopdownSqliteSaver.aprune is not BaseCheckpointSaver.aprune


async def test_keep_latest_keeps_a_delta_thread_readable(saver) -> None:
    """The invariant: after pruning, the newest state still rebuilds intact."""
    reducer = DeltaChannel(_messages_delta_reducer, snapshot_frequency=4)
    app, config = await _run_turns(saver, reducer, "delta-thread", 12)
    before = (await app.aget_state(config)).values["messages"]
    checkpoints_before, writes_before = await _counts(saver.conn, "delta-thread")

    await saver.aprune(["delta-thread"])

    after = (await app.aget_state(config)).values["messages"]
    assert [m.id for m in after] == [m.id for m in before]
    assert [m.content for m in after] == [m.content for m in before]
    checkpoints_after, writes_after = await _counts(saver.conn, "delta-thread")
    assert checkpoints_after < checkpoints_before
    assert writes_after < writes_before


async def test_keep_latest_stops_at_the_seed_not_at_the_tip(saver) -> None:
    """A naive keep-latest would delete the ancestors the tip is rebuilt from.

    7 turns at cadence 5 lands on a tip that is *not* itself a snapshot, so
    the cut has to stop short of it.
    """
    reducer = DeltaChannel(_messages_delta_reducer, snapshot_frequency=5)
    app, config = await _run_turns(saver, reducer, "delta-thread", 7)
    await saver.aprune(["delta-thread"])
    checkpoints, _ = await _counts(saver.conn, "delta-thread")
    assert checkpoints > 1, "kept only the tip — the delta seed would be gone"
    assert len((await app.aget_state(config)).values["messages"]) == 14


async def test_keep_latest_prunes_nothing_before_the_first_snapshot(saver) -> None:
    """A thread shorter than one snapshot interval has no seed but the root;
    dropping anything there would empty the conversation."""
    reducer = DeltaChannel(_messages_delta_reducer, snapshot_frequency=20)
    app, config = await _run_turns(saver, reducer, "young-thread", 5)
    before = await _counts(saver.conn, "young-thread")

    await saver.aprune(["young-thread"])

    assert await _counts(saver.conn, "young-thread") == before
    assert len((await app.aget_state(config)).values["messages"]) == 10


async def test_keep_latest_on_a_pre_switch_thread_keeps_only_the_tip(saver) -> None:
    """Threads written before the DeltaChannel switch carry the whole value in
    every checkpoint, so nothing but the newest one is needed."""
    app, config = await _run_turns(saver, add_messages, "legacy-thread", 6)
    before = (await app.aget_state(config)).values["messages"]

    await saver.aprune(["legacy-thread"])

    after = (await app.aget_state(config)).values["messages"]
    assert [m.content for m in after] == [m.content for m in before]
    checkpoints, _ = await _counts(saver.conn, "legacy-thread")
    assert checkpoints == 1


async def test_keep_latest_leaves_other_threads_alone(saver) -> None:
    reducer = DeltaChannel(_messages_delta_reducer, snapshot_frequency=4)
    await _run_turns(saver, reducer, "pruned", 10)
    app, config = await _run_turns(saver, reducer, "untouched", 10)
    untouched_before = await _counts(saver.conn, "untouched")

    await saver.aprune(["pruned"])

    assert await _counts(saver.conn, "untouched") == untouched_before
    assert len((await app.aget_state(config)).values["messages"]) == 20


async def test_delete_all_drops_the_thread(saver) -> None:
    reducer = DeltaChannel(_messages_delta_reducer, snapshot_frequency=4)
    await _run_turns(saver, reducer, "doomed", 5)
    await saver.aprune(["doomed"], strategy="delete_all")
    assert await _counts(saver.conn, "doomed") == (0, 0)


async def test_aprune_rejects_an_unknown_strategy(saver) -> None:
    with pytest.raises(ValueError, match="unknown prune strategy"):
        await saver.aprune(["whatever"], strategy="burn_it_down")


async def test_aprune_on_an_unknown_thread_is_a_no_op(saver) -> None:
    await saver.aprune(["never-existed"])
    assert await _counts(saver.conn, "never-existed") == (0, 0)


# ── generate_checkpointer must not leak its connection when setup() fails ────


async def test_a_failed_setup_still_closes_the_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On WSL1, a second process on the WAL-mode checkpoints.db makes setup()
    raise ``locking protocol`` (desk-T6). The connection opened just before it
    must still be closed: its aiosqlite worker thread is not a daemon, so a
    leaked one keeps the interpreter alive after "Application startup failed"
    and runtime-start waits out its whole 420 s agent timeout (D124 shape)."""
    import sqlite3
    import threading

    state_env(monkeypatch, tmp_path)
    seen: set[threading.Thread] = set()
    # Only the worker thread this connection starts counts: other tests in the
    # same xdist worker may leave cached stores' threads running.
    before = set(threading.enumerate())

    async def locking_protocol(self) -> None:
        seen.update(t for t in threading.enumerate()
                    if "_connection_worker_thread" in t.name and t not in before)
        raise sqlite3.OperationalError("locking protocol")

    monkeypatch.setattr(ckpt.TopdownSqliteSaver, "setup", locking_protocol)

    # pytest.raises keeps the traceback — and with it generate_checkpointer's
    # frame and `conn` — alive, so Connection.__del__ cannot paper over a leak.
    with pytest.raises(sqlite3.OperationalError) as excinfo:
        async with ckpt.generate_checkpointer():
            pass

    assert seen, "前置条件不成立：setup() 被调用时没有 aiosqlite 工作线程，这条测试证明不了任何事"
    for t in seen:
        t.join(timeout=5.0)
    alive = sorted(t.name for t in seen if t.is_alive())
    assert not alive, (
        f"setup() 失败后连接没关，aiosqlite 工作线程仍存活: {alive}（{excinfo.value}）。"
        "非守护线程会让后端在启动失败后挂住不退出。"
    )
