"""P0-11 x S2: a run.json with pre-listed PENDING shards (no node yet), a SKIPPED shard and a step
with finished_at, as S2 writes them. Deleting the conversation must not read or depend on that
step list: the whole run directory goes, nothing is refused."""
from __future__ import annotations

import json
import sqlite3

from topdown_agent.runtime import session_data as sd
from topdown_agent.runtime import session_delete as sdel
from topdown_agent.workspace import layout
from tests.runtime._session_seed import NOW, ins, write
from tests.runtime.test_session_delete import (  # noqa: F401  (fixtures)
    A, B, FakeLG, FakeSweepManager, _Client, env, seed, services, store, rows_of,
)
from tests.helpers.state import seed_thread

MANIFEST = {
    "job_group_id": "g1",
    "steps": [
        {"step_id": "search", "node_id": "node-dag", "status": "COMPLETED", "finished_at": "2026-10-03T00:01:00Z"},
        {"step_id": "post__a", "status": "PENDING"},                  # pre-listed shard, never started
        {"step_id": "post__b", "status": "PENDING"},
        {"step_id": "report", "status": "SKIPPED", "finished_at": "2026-10-03T00:02:00Z"},
    ],
}


async def test_delete_with_prelisted_pending_shards_removes_the_whole_run(env, store):
    info = seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    base = info["proj"] / layout.PRODUCT_RUNS_DIR / "20261003T0000-dag-oneshot-abc"
    step = base / "oneshot-x__g1" / "search"
    write(step / "out.pin", b"P")
    write(base / ".run" / "run.json", json.dumps(MANIFEST).encode())
    write(base / "ro-crate-metadata.json", b"{}")
    c = sqlite3.connect(env.db)
    ins(c, "nodes", node_id="node-dag", root_id=info["root_id"], tool="msfragger-closed", status="COMPLETED",
        submitted_at=NOW, params_json="{}", params_fingerprint="fpd", output_root_id=info["ws_root"],
        output_rel=str(step.relative_to(info["proj"])), parent_version=0, job_group_id="g1")
    c.commit(); c.close()
    out = await sdel.delete(services(store), A)
    t = sdel._bg.get(A)
    if t is not None:
        await t
    assert out.status == "deleted" and out.remaining == []
    assert not base.exists() and not info["out_dirs"][0].exists()
    assert await sd.list_pending(store) == []


async def test_p13_deleting_a_conversation_keeps_the_projects_sample_manifests(env, store):
    """P13: manifests belong to the project (D10); the conversation delete must not touch them."""
    from topdown_agent.runtime import sample_manifest as sm
    info = seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    m = await sm.create_manifest(store, project_key="/proj/ws", name="keep",
                                 rows=[{"file": "a.raw", "sample_key": "S1"}])
    out = await sdel.delete(services(store), A)
    t = sdel._bg.get(A)
    if t is not None:
        await t
    assert out.status == "deleted"
    v = await sm.get_version(store, m["manifest_id"], 1)
    assert v["status"] == "confirmed" and len(v["rows"]) == 1
    assert not info["out_dirs"][0].exists()


async def test_p13_a4_deleting_a_conversation_clears_its_run_decisions_and_only_those(env, store):
    """P13 (A4): the decision log of the conversation's runs goes with the conversation; another
    conversation's log stays."""
    from topdown_agent.runtime import run_table
    seed(env, A, n_nodes=1, with_sweep=False, with_goal=False, with_run_wake=False)
    for thread, run_id, group in ((A, "run-del-a", "g-del-a"), (B, "run-del-b", "g-del-b")):
        await seed_thread(store, thread)
        await store.create_run(run_id=run_id, thread_id=thread, panel="bottom-up", tab_id=None,
                               job_group_id=group, plan={})
        await store.transition_run(run_id=run_id, to=run_table.RUNNING)
        await store.enter_decision(run_id, {"failed": [], "skipped_steps": [], "options": ["retry_failed"]})
    out = await sdel.delete(services(store), A)
    t = sdel._bg.get(A)
    if t is not None:
        await t
    assert out.status == "deleted"
    assert await store.get_decisions("run-del-a") == []
    assert len(await store.get_decisions("run-del-b")) == 1
