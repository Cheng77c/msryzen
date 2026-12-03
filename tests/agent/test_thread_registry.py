"""D143: langgraph dev's thread registry rebuilt from checkpoints.db at startup."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import sqlite3
import sys
import types
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import aiosqlite
from langgraph.checkpoint.memory import PersistentDict
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from tests.helpers.state import make_job_store, seed_thread, state_db_file, state_env
from topdown_agent.agent.thread_registry import checkpoint_time, rebuild_thread_registry, reconcile, scan_checkpoints
from topdown_agent.db.bootstrap import SCHEMA_VERSION
from topdown_agent.runtime.thread_store import ThreadStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))
from desktop_token_stub_graph import _builder  # noqa: E402  (approval round trip, no LLM)

META = {"graph_id": "desktop_token_stub", "assistant_id": "a-1"}


async def _conversations(db: Path) -> dict[str, str]:
    """Three real threads: finished, waiting on approval, and one run elsewhere."""
    ids = {name: str(uuid.uuid4()) for name in ("done", "waiting", "known")}
    async with aiosqlite.connect(db) as conn:
        saver = AsyncSqliteSaver(conn)
        graph = _builder.compile(checkpointer=saver)
        for name, tid in ids.items():
            cfg = {"configurable": {"thread_id": tid}, "metadata": META}
            await graph.ainvoke({"request": "x"}, cfg)
            if name != "waiting":
                aid = (await graph.aget_state(cfg)).values["approval_id"]
                await graph.ainvoke(Command(resume={"approved": True, "approval_id": aid}), cfg)
    return ids


def test_checkpoint_ids_carry_their_write_time() -> None:
    from langgraph.checkpoint.base.id import uuid6

    before = datetime.now(timezone.utc)
    t = checkpoint_time(str(uuid6(clock_seq=3)))
    assert abs((t - before).total_seconds()) < 1


async def test_threads_the_registry_lost_are_put_back(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"
    ids = await _conversations(db)
    registry = [
        # flushed before its run started: present, but no graph_id -> empty /state
        {"thread_id": uuid.UUID(ids["waiting"]), "metadata": {}, "status": "idle"},
        # flushed after its run: complete, must be left alone
        {"thread_id": uuid.UUID(ids["known"]), "metadata": dict(META), "status": "idle",
         "values": {"approved": True}},
    ]
    found = scan_checkpoints(str(db), skip={ids["known"]})
    assert {f["thread_id"] for f in found} == {ids["done"], ids["waiting"]}

    assert reconcile(registry, found) == (1, 1)
    by_id = {str(t["thread_id"]): t for t in registry}
    done = by_id[ids["done"]]
    assert isinstance(done["thread_id"], uuid.UUID)
    assert done["metadata"] == META
    assert done["status"] == "idle"
    assert done["created_at"] <= done["updated_at"] == done["state_updated_at"]
    assert by_id[ids["waiting"]]["metadata"] == META
    assert by_id[ids["known"]]["values"] == {"approved": True}

    assert reconcile(registry, scan_checkpoints(str(db), skip=set())) == (0, 0)  # idempotent


async def test_a_thread_waiting_for_approval_comes_back_interrupted(tmp_path: Path) -> None:
    db = tmp_path / "checkpoints.db"
    ids = await _conversations(db)
    registry: list[dict] = []
    reconcile(registry, scan_checkpoints(str(db), skip=set()))
    status = {str(t["thread_id"]): t["status"] for t in registry}
    assert status == {ids["done"]: "idle", ids["waiting"]: "interrupted", ids["known"]: "idle"}


async def test_rebuild_mutates_the_inmem_runtime_registry(tmp_path, monkeypatch) -> None:
    db = tmp_path / "checkpoints.db"
    ids = await _conversations(db)
    store = {"threads": []}
    monkeypatch.setitem(sys.modules, "langgraph_runtime_inmem.database",
                        types.SimpleNamespace(GLOBAL_STORE=store))
    await rebuild_thread_registry(str(db))
    assert {str(t["thread_id"]) for t in store["threads"]} == set(ids.values())


async def test_rebuild_is_a_no_op_outside_the_inmem_runtime(tmp_path, monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "langgraph_runtime_inmem.database", raising=False)
    await rebuild_thread_registry(str(tmp_path / "missing.db"))  # nothing to touch, no error


def test_a_fresh_or_missing_database_has_nothing_to_rebuild(tmp_path: Path) -> None:
    assert scan_checkpoints(str(tmp_path / "missing.db"), set()) == []
    assert not (tmp_path / "missing.db").exists()
    (tmp_path / "empty.db").touch()
    assert scan_checkpoints(str(tmp_path / "empty.db"), set()) == []


async def test_the_server_checkpointer_rebuilds_on_startup(tmp_path, monkeypatch) -> None:
    """Wiring: langgraph enters generate_checkpointer after loading its pickle."""
    from topdown_agent.agent.checkpointer import generate_checkpointer

    state_env(monkeypatch, tmp_path)
    checkpoints = state_db_file(tmp_path).with_name("checkpoints.db")
    checkpoints.parent.mkdir(parents=True)
    ids = await _conversations(checkpoints)
    store = {"threads": []}
    monkeypatch.setitem(sys.modules, "langgraph_runtime_inmem.database",
                        types.SimpleNamespace(GLOBAL_STORE=store))
    async with generate_checkpointer():
        assert {str(t["thread_id"]) for t in store["threads"]} == set(ids.values())


async def _upgrade_registry(tmp_path, monkeypatch) -> tuple[PersistentDict, dict[str, str]]:
    state = state_env(monkeypatch, tmp_path)
    old_data = state / f"db-v{SCHEMA_VERSION + 1}"
    old_data.mkdir(parents=True)
    old_ids = await _conversations(old_data / "checkpoints.db")
    registry = PersistentDict(filename=str(tmp_path / "registry.pckl"))
    registry["threads"] = [{"thread_id": uuid.UUID(tid), "metadata": dict(META)} for tid in old_ids.values()]
    registry.sync()
    monkeypatch.setitem(sys.modules, "langgraph_runtime_inmem.database",
                        types.SimpleNamespace(GLOBAL_STORE=registry))
    return registry, old_ids


async def test_upgrade_hides_old_sessions(tmp_path, monkeypatch) -> None:
    from topdown_agent.agent.checkpointer import generate_checkpointer

    registry, old_ids = await _upgrade_registry(tmp_path, monkeypatch)
    old_dir = state_db_file(tmp_path).parent.with_name(f"db-v{SCHEMA_VERSION + 1}")
    old_db = old_dir / "checkpoints.db"
    with closing(sqlite3.connect(old_db)) as conn:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in old_dir.iterdir()}
    assert before.keys() == {"checkpoints.db"}

    store = await make_job_store(tmp_path)
    try:
        await seed_thread(store, old_ids["waiting"])
        current = state_db_file(tmp_path).with_name("checkpoints.db")
        async with aiosqlite.connect(current) as conn:
            graph = _builder.compile(checkpointer=AsyncSqliteSaver(conn))
            cfg = {"configurable": {"thread_id": old_ids["known"]}, "metadata": META}
            await graph.ainvoke({"request": "x"}, cfg)

        async with generate_checkpointer():
            assert {str(t["thread_id"]) for t in registry["threads"]} == {old_ids["waiting"], old_ids["known"]}
        assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in old_dir.iterdir()} == before
    finally:
        await store.close()


async def test_ghost_removal_is_persisted_by_langgraph_refresh(tmp_path, monkeypatch) -> None:
    from langgraph_runtime_inmem import _persistence

    from topdown_agent.agent.checkpointer import generate_checkpointer

    registry, old_ids = await _upgrade_registry(tmp_path, monkeypatch)
    async with generate_checkpointer():
        assert registry["threads"] == []

    reloaded = PersistentDict(filename=registry.filename)
    reloaded.load()
    assert {str(t["thread_id"]) for t in reloaded["threads"]} == set(old_ids.values())

    # Isolate the writer from stores registered by the real runtime on import.
    spec = importlib.util.spec_from_file_location("test_registry_persistence", _persistence.__file__)
    persistence = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(persistence)
    persistence._flush_interval = 0.01
    persistence.register_persistent_dict(registry)
    try:
        async with asyncio.timeout(5):
            while reloaded["threads"]:
                await asyncio.sleep(0.01)
                reloaded.load()
    finally:
        persistence.stop_flush_loop()


async def test_ghost_session_keeps_new_thread(tmp_path, monkeypatch) -> None:
    from topdown_agent.agent.checkpointer import generate_checkpointer

    registry, old_ids = await _upgrade_registry(tmp_path, monkeypatch)
    new_id = uuid.uuid4()
    assert str(new_id) not in old_ids.values()
    registry["threads"].append({"thread_id": new_id, "metadata": {}})
    store = await make_job_store(tmp_path)
    try:
        assert await ThreadStore(store.database).get_thread(str(new_id)) is None
        async with generate_checkpointer() as saver:
            cfg = {"configurable": {"thread_id": str(new_id), "checkpoint_ns": ""}}
            assert await saver.aget_tuple(cfg) is None
            assert [t["thread_id"] for t in registry["threads"]] == [new_id]
    finally:
        await store.close()
