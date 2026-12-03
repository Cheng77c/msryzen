"""Only ``roots.abs_path`` holds an absolute path (L8 §3.1, L9 §5.1; L8-S2a, L9-W3 ④).

The database is filled through the product's own writers, with inputs inside and
outside the workspace, then every TEXT column that names a location (``*_rel`` or a
name containing ``path``) is scanned. Every table that has such a column gets rows, so
no scan is of an empty table.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime import session_data
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact, NodeRun, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.service.models import ToolResult

ALLOWED = {("roots", "abs_path")}


async def _location_columns(db, table: str) -> list[str]:
    async with db.execute(f"PRAGMA table_info({table})") as cur:
        cols = [r[1] for r in await cur.fetchall() if r[2].upper() == "TEXT"]
    return [c for c in cols if (table, c) not in ALLOWED and (c.endswith("_rel") or "path" in c)]


async def location_cells(store: JobStore) -> dict[tuple[str, str], int]:
    """``{(table, column): non-null values}`` of every location column."""
    out: dict[tuple[str, str], int] = {}
    async with store.read() as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cur:
            tables = [r[0] for r in await cur.fetchall()]
        cells = [(table, col) for table in tables for col in await _location_columns(db, table)]
        for table, col in cells:
            async with db.execute(f"SELECT COUNT({col}) FROM {table}") as cur:
                out[(table, col)] = (await cur.fetchone())[0]
    return out


async def absolute_path_cells(store: JobStore) -> list[tuple[str, str, str]]:
    """``(table, column, value)`` of every location cell that starts with ``/``."""
    found: list[tuple[str, str, str]] = []
    async with store.read() as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cur:
            tables = [r[0] for r in await cur.fetchall()]
        cells = [(table, col) for table in tables for col in await _location_columns(db, table)]
        for table, col in cells:
            async with db.execute(f"SELECT {col} FROM {table} WHERE {col} LIKE '/%'") as cur:
                found += [(table, col, r[0]) for r in await cur.fetchall()]
    return found


@pytest_asyncio.fixture
async def filled(tmp_path: Path) -> AsyncIterator[JobStore]:
    store = await make_job_store(tmp_path)
    ws = await seed_thread(store, "t1")
    outside = tmp_path / "data"
    await store.ensure_lineage_root("r1", str(outside / "a.raw"), thread_id="t1")
    await store.ensure_dataset_node(str(ws / "in" / "b.mzML"), "t1")
    run_dir = ws / ".msryzen" / "runs" / "run-1"
    node = NodeFact(
        node_id="n1", root_id="r1", parent_node_id=None, job_group_id=None, tool="topfd",
        inputs=[InputSpec(path=str(outside / "a.raw"), input_type=InputType.PRIMARY, name="raw")],
        output_dir=str(run_dir),
    )
    await store.insert_node(node)
    await store.update_node_running("n1", "run-1", log_file=str(run_dir / "topfd.log"))
    await store.insert_node_run(NodeRun(run_id="nr-1", node_id="n1", version=1, params={},
                                        status="RUNNING", submitted_at=_utcnow(),
                                        output_dir=str(run_dir), log_file=str(run_dir / "topfd.log")))
    now = _utcnow()
    await store.finalize_node("n1", ToolResult(
        tool="topfd", run_id="run-1", status="completed", output_dir=str(run_dir),
        output_files=(str(run_dir / "a_ms2.msalign"), str(outside / "side.txt")),
        params_used={}, exit_code=0, started_at=now, finished_at=now, duration_seconds=1.0,
        log_file=str(run_dir / "topfd.log"),
    ), mirror_run=True)
    await _fill_the_other_writers(store, ws, outside)
    yield store
    await store.close()


async def _fill_the_other_writers(store: JobStore, ws: Path, outside: Path) -> None:
    """AutoSearch runs, artifacts and the cleanup queue, inside and outside the workspace."""
    sweeps = ExperimentalistStore(store)
    await sweeps.insert_run("s1", "{}", thread_id="t1", outputs_dir=str(ws / "autosearch" / "s1"))
    await sweeps.update_run_state(
        "s1", "COMPLETED", final_report_path=str(ws / "autosearch" / "s1" / "r.md"),
        expected_state="CREATED",
    )
    await sweeps.insert_run("s2", "{}", thread_id="t1", outputs_dir=str(outside / "autosearch" / "s2"))
    snapshot = ws / ".msryzen" / "artifacts" / "a1" / "v1-plot.png"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"x")
    source = outside / "plot.png"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"x")
    await ArtifactStore(store).register(
        thread_id="t1", title="plot", kind="image", mime="image/png", path=snapshot, sha256="0" * 64,
        bytes=1, source_path=source, source_state="bound")
    await seed_thread(store, "t2", ws)                    # a conversation being deleted, in the same project
    inv = session_data.Inventory("t2")
    for target in (ws / ".msryzen" / "runs" / "run1", outside / ".msryzen" / "runs" / "run2"):
        inv.items.append(session_data.CleanupItem(str(target), "product_runs", str(target.parent)))
    await session_data.mark_pending(store, "t2")
    await session_data.delete_rows(store, "t2", inv)


async def test_no_absolute_paths(filled: JobStore) -> None:
    assert await absolute_path_cells(filled) == []
    async with filled.read() as db, db.execute("SELECT COUNT(*) FROM roots WHERE kind = 'external'") as cur:
        assert (await cur.fetchone())[0] >= 1


async def test_every_location_column_is_filled(filled: JobStore) -> None:
    """The scan above covers every table with a location column, not an empty one."""
    cells = await location_cells(filled)
    assert {table for table, _ in cells} == {
        "lineage_roots", "nodes", "node_inputs", "node_outputs", "node_runs", "sweep_runs",
        "artifacts", "cleanup_queue"}
    assert [cell for cell, filled_values in cells.items() if not filled_values] == []


async def test_concurrent_writers_share_one_transaction_lock(tmp_path: Path) -> None:
    """Writers of different stores on one Database, interleaved: no nested transaction, no
    duplicate external root, no absolute path."""
    store = await make_job_store(tmp_path)
    try:
        ws = await seed_thread(store, "t1")
        outside = tmp_path / "data"
        outside.mkdir()
        arts, sweeps = ArtifactStore(store), ExperimentalistStore(store)

        async def artifact(i: int) -> None:
            path = ws / f"a{i}.txt"
            await asyncio.to_thread(path.write_text, str(i))
            await arts.register(thread_id="t1", title=f"a{i}", kind="text", mime="text/plain", path=path,
                                sha256=f"{i:064x}", bytes=1, source_path=outside / f"a{i}.txt",
                                source_state="bound")

        async def lineage(i: int) -> None:
            await store.ensure_lineage_root(f"r{i}", str(outside / f"in{i}.raw"), thread_id="t1")

        async def sweep(i: int) -> None:
            await sweeps.insert_run(f"s{i}", "{}", thread_id="t1", outputs_dir=str(outside / f"s{i}"))

        n = 30
        results = await asyncio.gather(*(w(i) for i in range(n) for w in (artifact, lineage, sweep)),
                                       return_exceptions=True)
        assert [r for r in results if isinstance(r, BaseException)] == []
        assert await _counts(store, "artifacts", "lineage_roots", "sweep_runs") == [n, n, n]
        async with store.read() as db, db.execute("SELECT abs_path FROM roots WHERE kind = 'external'") as cur:
            external = [r[0] for r in await cur.fetchall()]
        assert sorted(external) == sorted(set(external))
        assert await absolute_path_cells(store) == []
    finally:
        await store.close()


async def _counts(store: JobStore, *tables: str) -> list[int]:
    out = []
    async with store.read() as db:
        for table in tables:
            async with db.execute(f"SELECT COUNT(*) FROM {table}") as cur:
                out.append((await cur.fetchone())[0])
    return out


async def test_no_absolute_paths_catches_an_absolute_output_rel(filled: JobStore) -> None:
    async with filled.transaction() as tx:
        await tx.execute("UPDATE nodes SET output_rel = '/abs/run' WHERE node_id = 'n1'")
    assert await absolute_path_cells(filled) == [("nodes", "output_rel", "/abs/run")]
