"""Every path column round-trips through its writer and reader (L8-S2a X8; L8 §3.1).

The twelve tables whose locations became ``root id + relative path``: each is written
through its product writer with a path inside the workspace and one outside it, and read
back through its product reader (or the roots join where none exists); the absolute
path read back equals the one written. ``root_join`` hands back an absolute ``rel``
unchanged, so each case also checks that no ``*_rel`` cell starts with ``/``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.runtime import sample_manifest as sm
from topdown_agent.runtime import session_data
from topdown_agent.runtime.artifact_store import ArtifactStore
from topdown_agent.runtime.experimentalist.store import ExperimentalistStore
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact, NodeRun, _utcnow
from topdown_agent.runtime.store import JobStore
from topdown_agent.runtime.thread_store import ThreadStore, root_join

PLACES = ["inside", "outside"]


@pytest_asyncio.fixture
async def env(tmp_path: Path) -> AsyncIterator[tuple[JobStore, Path, Path]]:
    store = await make_job_store(tmp_path)
    ws = (await seed_thread(store, "t1")).resolve()
    yield store, ws, (tmp_path / "ext").resolve()
    await store.close()


def _place(ws: Path, ext: Path, where: str, *parts: str) -> str:
    return str((ws if where == "inside" else ext).joinpath(*parts))


async def _assert_relative(store: JobStore) -> None:
    """No ``*_rel`` cell holds an absolute path (the round trip alone cannot tell)."""
    async with store.read() as db:
        async with db.execute("SELECT name FROM sqlite_master WHERE type = 'table'") as cur:
            tables = [r[0] for r in await cur.fetchall()]
        cells = [(table, col) for table in tables for col in await _rel_columns(db, table)]
        found = []
        for table, col in cells:
            async with db.execute(f"SELECT {col} FROM {table} WHERE {col} LIKE '/%'") as cur:
                found += [(table, col, r[0]) for r in await cur.fetchall()]
    assert found == []


async def _rel_columns(db, table: str) -> list[str]:
    async with db.execute(f"PRAGMA table_info({table})") as cur:
        return [r[1] for r in await cur.fetchall() if r[1].endswith("_rel")]


async def _joined(store: JobStore, sql: str, params: tuple) -> list[str]:
    async with store.read() as db, db.execute(sql, params) as cur:
        return [root_join(r[0], r[1]) for r in await cur.fetchall()]


@pytest.mark.parametrize("where", PLACES)
async def test_threads_and_projects(env, where: str) -> None:
    store, ws, ext = env
    threads = ThreadStore(store.database)
    folder = Path(_place(ws, ext, where, "proj"))
    folder.mkdir(parents=True)
    assert (await threads.set_workspace("t2", str(folder))).workspace_root == str(folder)
    await threads.add_project(str(folder))
    assert str(folder) in [p["path"] for p in await threads.list_projects()]
    await threads.mark_demo("t2", str(folder))
    assert await _joined(store, "SELECT r.abs_path, '' FROM demo_sessions d JOIN roots r "
                                "ON r.root_id = d.workspace_root_id WHERE d.thread_id = ?", ("t2",)) == [str(folder)]
    await _assert_relative(store)


@pytest.mark.parametrize("where", PLACES)
async def test_lineage_nodes_inputs_outputs_and_runs(env, where: str) -> None:
    store, ws, ext = env
    raw = _place(ws, ext, where, "in", "a.raw")
    out = _place(ws, ext, where, "runs", "r1")
    await store.ensure_lineage_root("r1", raw, thread_id="t1")
    assert await store.get_root_input_path("r1") == raw
    node = NodeFact(node_id="n1", root_id="r1", parent_node_id=None, job_group_id=None, tool="topfd",
                    inputs=[InputSpec(path=raw, input_type=InputType.PRIMARY, name="raw")],
                    output_dir=out, log_file=f"{out}/topfd.log", output_files=[f"{out}/a.msalign"])
    await store.insert_node(node)
    got = await store.get_node("n1")
    assert got is not None
    assert (got.output_dir, got.log_file, got.output_files) == (out, f"{out}/topfd.log", [f"{out}/a.msalign"])
    assert [i.path for i in got.inputs] == [raw]
    await store.insert_node_run(NodeRun(run_id="nr1", node_id="n1", version=1, params={}, status="COMPLETED",
                                        submitted_at=_utcnow(), output_dir=out, log_file=f"{out}/topfd.log",
                                        output_files=[f"{out}/a.msalign", _place(ws, ext, where, "x.txt")]))
    run = (await store.list_node_runs("n1"))[0]
    assert (run.output_dir, run.log_file) == (out, f"{out}/topfd.log")
    assert run.output_files == [f"{out}/a.msalign", _place(ws, ext, where, "x.txt")]
    await _assert_relative(store)


@pytest.mark.parametrize("where", PLACES)
async def test_sweep_runs(env, where: str) -> None:
    store, ws, ext = env
    sweeps = ExperimentalistStore(store)
    out = _place(ws, ext, where, "autosearch", "s1")
    await sweeps.insert_run("s1", "{}", thread_id="t1", outputs_dir=out)
    assert (await sweeps.get_run("s1"))["outputs_dir"] == out
    await _assert_relative(store)


@pytest.mark.parametrize("where", PLACES)
async def test_artifacts(env, where: str) -> None:
    store, ws, ext = env
    snapshot = ws / ".msryzen" / "artifacts" / "a1" / "v1-plot.png"
    snapshot.parent.mkdir(parents=True)
    snapshot.write_bytes(b"x")
    source = Path(_place(ws, ext, where, "plot.png"))
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"x")
    rec = await ArtifactStore(store).register(
        thread_id="t1", title="plot", kind="image", mime="image/png", path=snapshot, sha256="0" * 64,
        bytes=1, source_path=source, source_state="bound")
    again = await ArtifactStore(store).get(rec.artifact_id)
    assert again is not None and (again.path, again.source_path) == (str(snapshot), str(source))
    await _assert_relative(store)


@pytest.mark.parametrize("where", PLACES)
async def test_sample_manifests(env, where: str) -> None:
    store, ws, ext = env
    project = Path(_place(ws, ext, where, "proj"))
    project.mkdir(parents=True)
    made = await sm.create_manifest(store, project_key=str(project), name="m1",
                                    rows=[{"file": "a.raw", "sample_key": "s1"}])
    assert made["project_path"] == str(project)
    assert [m["name"] for m in await sm.list_manifests(store, str(project))] == ["m1"]
    await _assert_relative(store)


@pytest.mark.parametrize("where", PLACES)
async def test_cleanup_queue(env, where: str) -> None:
    store, ws, ext = env
    target = _place(ws, ext, where, ".msryzen", "runs", "run1")
    inv = session_data.Inventory("t1")
    inv.items.append(session_data.CleanupItem(target, "product_runs", str(Path(target).parent)))
    await session_data.mark_pending(store, "t1")
    await session_data.delete_rows(store, "t1", inv)
    assert [r["path"] for r in await session_data.queue_rows(store, "t1")] == [target]
    await _assert_relative(store)
