"""``roots`` registration and ``locate`` (L8-S2a X6, X7, X9, X12; L9 §3.2, §3.3)."""
from __future__ import annotations

import asyncio
import os
import re
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime.models import NodeFact
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore, locate, realpaths
from topdown_agent.workspace import WorkspaceNotSelectedError


async def _locate(tx, path: str) -> tuple[str, str]:
    """``locate`` for thread t1, its path resolved first (as a store write does)."""
    return await locate(tx, "t1", path, await realpaths([path]))


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> AsyncIterator[JobStore]:
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


async def _rows(store: JobStore, sql: str, params: tuple = ()) -> list[tuple]:
    async with store.read() as db, db.execute(sql, params) as cur:
        return [tuple(r) for r in await cur.fetchall()]


async def test_workspace_root_registered_once_per_path(store: JobStore, tmp_path: Path) -> None:
    ws = tmp_path / "proj"
    ws.mkdir()
    a = await ThreadStore(store.database).set_workspace("t-a", str(ws))
    b = await ThreadStore(store.database).set_workspace("t-b", str(ws))
    roots = await _rows(store, "SELECT root_id, kind, abs_path FROM roots")
    assert len(roots) == 1
    root_id, kind, abs_path = roots[0]
    assert kind == "workspace" and abs_path == str(ws.resolve())
    assert re.fullmatch(r"w_[0-9a-f]{12}", root_id)
    assert a.workspace_root == b.workspace_root == str(ws.resolve())


async def test_locate_registers_one_external_root_per_dir(store: JobStore, tmp_path: Path) -> None:
    await seed_thread(store, "t1")
    ext = tmp_path / "ext"
    ext.mkdir()

    async def one(name: str) -> tuple[str, str]:
        async with store.transaction() as tx:
            return await _locate(tx, str(ext / name))

    first = await one("a.raw")
    second = await one("b.raw")
    parallel = await asyncio.gather(*(one(f"c{i}.raw") for i in range(8)))
    ids = {first[0], second[0], *(r for r, _ in parallel)}
    assert len(ids) == 1
    assert re.fullmatch(r"x_[0-9a-f]{12}", first[0])
    assert (first[1], second[1]) == ("a.raw", "b.raw")
    rows = await _rows(store, "SELECT kind, abs_path, origin FROM roots WHERE kind = 'external'")
    assert rows == [("external", str(ext.resolve()), "auto")]


@pytest.mark.parametrize("case", ["workspace_is_link", "input_is_link_into_workspace"])
async def test_locate_prefers_workspace_root_after_realpath(
    store: JobStore, tmp_path: Path, case: str,
) -> None:
    real_ws = tmp_path / "real-ws"
    (real_ws / "sub").mkdir(parents=True)
    (real_ws / "sub" / "a.raw").write_text("x")
    if case == "workspace_is_link":
        link_ws = tmp_path / "link-ws"
        link_ws.symlink_to(real_ws, target_is_directory=True)
        await seed_thread(store, "t1", link_ws)
        given = link_ws / "sub" / "a.raw"
    else:
        await seed_thread(store, "t1", real_ws)
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        given = outside / "a.raw"
        given.symlink_to(real_ws / "sub" / "a.raw")
    async with store.transaction() as tx:
        root_id, rel = await _locate(tx, str(given))
    kinds = await _rows(store, "SELECT kind FROM roots")
    assert kinds == [("workspace",)]
    assert (await _rows(store, "SELECT workspace_root_id FROM threads"))[0][0] == root_id
    assert rel == "sub/a.raw"


async def test_locate_picks_the_deepest_covering_root(store: JobStore, tmp_path: Path) -> None:
    ws = await seed_thread(store, "t1")
    async with store.transaction() as tx:
        ext_id, _ = await _locate(tx, str(tmp_path / "data" / "a.raw"))
        nested_id, rel = await _locate(tx, str(tmp_path / "data" / "deep" / "b.raw"))
        ws_id, ws_rel = await _locate(tx, str(ws / "x" / "y.txt"))
    assert nested_id == ext_id and rel == "deep/b.raw"
    assert ws_id != ext_id and ws_rel == "x/y.txt"


async def test_lineage_write_rolled_back_leaves_no_root(store: JobStore, tmp_path: Path) -> None:
    await seed_thread(store, "t1")
    before = await _rows(store, "SELECT COUNT(*) FROM roots")
    await store.ensure_lineage_root("r1", str(tmp_path / "in" / "a.raw"), thread_id="t1")
    registered = await _rows(store, "SELECT COUNT(*) FROM roots")
    assert registered[0][0] == before[0][0] + 1
    with pytest.raises(RuntimeError, match="injected"):
        async with store.transaction() as tx:
            await _locate(tx, str(tmp_path / "out-elsewhere" / "run"))
            raise RuntimeError("injected")
    assert await _rows(store, "SELECT COUNT(*) FROM roots") == registered


async def test_node_insert_failure_rolls_back_its_roots(store: JobStore, tmp_path: Path) -> None:
    await seed_thread(store, "t1")
    await store.ensure_lineage_root("r1", str(tmp_path / "in" / "a.raw"), thread_id="t1")
    before = await _rows(store, "SELECT COUNT(*) FROM roots")
    node = NodeFact(node_id="n1", root_id="r1", parent_node_id="no-such-parent", job_group_id=None,
                    tool="topfd", output_dir=str(tmp_path / "out-elsewhere" / "run"))
    with pytest.raises(Exception, match="FOREIGN KEY"):
        await store.insert_node(node)
    assert await _rows(store, "SELECT COUNT(*) FROM roots") == before
    assert await _rows(store, "SELECT COUNT(*) FROM nodes") == [(0,)]


async def test_lineage_without_workspace_is_refused_and_writes_nothing(
    store: JobStore, tmp_path: Path,
) -> None:
    with pytest.raises(WorkspaceNotSelectedError):
        await store.ensure_lineage_root("r1", str(tmp_path / "a.raw"), thread_id="no-workspace")
    with pytest.raises(WorkspaceNotSelectedError):
        await store.ensure_dataset_node(str(tmp_path / "a.raw"), None)
    for table in ("roots", "lineage_roots", "nodes", "threads"):
        assert await _rows(store, f"SELECT COUNT(*) FROM {table}") == [(0,)], table


async def test_set_workspace_keeps_panel_type(store: JobStore, tmp_path: Path) -> None:
    threads = ThreadStore(store.database)
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    await threads.set_workspace("t1", str(first))
    await threads.set_panel_type("t1", "bottom-up")
    record = await threads.set_workspace("t1", os.fspath(second))
    assert record.panel_type == "bottom-up"
    assert record.workspace_root == str(second.resolve())


async def test_a_stored_path_is_resolved_before_the_write_transaction(
    store: JobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L8 §5.3: no file IO inside a write transaction. A path no root covers as given is
    compared after ``realpath``; that read happens before the transaction takes the lock."""
    await seed_thread(store, "t1", tmp_path / "ws")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    held: list[bool] = []
    realpath = os.path.realpath

    def spy(path, *args, **kwargs):
        held.append(store.database._lock._lock.locked())
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", spy)
    await store.ensure_lineage_root("r-out", str(outside / "a.raw"), thread_id="t1")
    monkeypatch.undo()
    assert held and not any(held), held
    rows = await _rows(store, "SELECT abs_path, origin FROM roots WHERE kind = 'external'")
    assert rows == [(str(outside.resolve()), "auto")]


async def test_a_path_not_resolved_before_the_write_is_refused(store: JobStore, tmp_path: Path) -> None:
    """The same rule, the other way: ``locate`` reads no file itself, so a path the caller did
    not resolve, and no root covers as given, is an error, not a lookup inside the write."""
    await seed_thread(store, "t1", tmp_path / "ws")
    with pytest.raises(ValueError, match="not resolved"):
        async with store.transaction() as tx:
            await locate(tx, "t1", str(tmp_path / "elsewhere" / "a.raw"), {})


def _spy_realpath(store: JobStore, monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Record, for every ``os.path.realpath`` call, whether the database lock is held."""
    held: list[bool] = []
    realpath = os.path.realpath

    def spy(path, *args, **kwargs):
        held.append(store.database._lock._lock.locked())
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", spy)
    return held


async def test_lookups_by_path_resolve_it_before_taking_the_lock(
    store: JobStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L8 §9.2: a read does not span file IO. The lookups that compare a path after
    ``realpath`` (covering_keys) read it before the read takes the lock."""
    from topdown_agent.runtime.artifact_store import ArtifactStore

    await seed_thread(store, "t1", tmp_path / "ws")
    raw = tmp_path / "data" / "a.raw"
    raw.parent.mkdir()
    raw.write_text("x")
    await store.ensure_lineage_root("r1", str(raw), thread_id="t1")
    held = _spy_realpath(store, monkeypatch)
    assert await store.get_root_by_input_path(str(raw)) == "r1"
    assert await store.get_node_by_output_dir(str(tmp_path / "data" / "out")) is None
    assert await store.get_dataset_node_by_path(str(raw), "t1") is None
    assert await ArtifactStore(store).find_by_source("t1", raw) is None
    monkeypatch.undo()
    assert held and not any(held), held


async def test_a_demo_claim_checks_the_folder_outside_the_write_transaction(
    store: JobStore, tmp_path: Path,
) -> None:
    """L8 §5.3: the check (file IO in the API's validate) runs with no transaction open."""
    threads = ThreadStore(store.database)
    folder = tmp_path / "demo" / "t1"
    folder.mkdir(parents=True)
    held: list[bool] = []

    async def validate(existing, workspaces, projects) -> bool:
        held.append(store.database._lock._lock.locked())
        return True

    record = await threads.claim_demo_workspace("t1", str(folder), validate, mark_demo=True)
    assert record is not None and record.workspace_root == str(folder.resolve())
    assert held == [False]


async def test_a_demo_claim_checks_again_when_the_rows_changed_meanwhile(
    store: JobStore, tmp_path: Path,
) -> None:
    """The write compares the rows the check saw; another conversation's workspace taken
    meanwhile is seen by a second check, which refuses the overlapping folder."""
    threads = ThreadStore(store.database)
    folder = tmp_path / "demo" / "t1"
    folder.mkdir(parents=True)
    seen: list[dict[str, str]] = []

    async def validate(existing, workspaces, projects) -> bool:
        seen.append(dict(workspaces))
        if len(seen) == 1:
            await threads.set_workspace("other", str(folder))
        return str(folder.resolve()) not in workspaces.values()

    assert await threads.claim_demo_workspace("t1", str(folder), validate, mark_demo=True) is None
    assert seen == [{}, {"other": str(folder.resolve())}]
    assert await threads.get_thread("t1") is None
