"""P4-B3 M1: a multi-tab start makes one runs row per tab, kept apart by metadata.batch_id; the
table and its one-active-run-per-tab index are as they were (real submit_dag_oneshot, real table)."""
from __future__ import annotations

import pytest

from tests.helpers.state import seed_thread
from topdown_agent.runtime import run_table
from tests.runtime.test_group_cancel_and_tables import _await_pid, _gone, _until, env  # noqa: F401


async def _go(env, tab: str, batch: str | None):
    return await env["adapter"].submit_dag_oneshot(
        steps=[{"step_id": "s0", "tool": "msconvert"}], edges=[], raw_paths=[], fasta_path=None,
        overrides=None, idempotency_key=None, thread_id="th-cancel", panel="bottom-up",
        tab_id=tab, batch_id=batch)


@pytest.mark.asyncio
async def test_a_row_per_tab_with_the_batch_id_and_the_active_index_still_holds(env) -> None:
    await seed_thread(env["store"], "th-cancel")
    env["ctl"]["plan"] = ["sleep"]
    (ref_a, _), (ref_b, _) = await _go(env, "tab-a", "BATCH1"), await _go(env, "tab-b", "BATCH1")
    store = env["store"]
    rows = [await store.get_run(job_group_id=r["job_group_id"]) for r in (ref_a, ref_b)]
    assert [r["tab_id"] for r in rows] == ["tab-a", "tab-b"]
    assert len({r["run_id"] for r in rows}) == 2 and all(r["idempotency_key"] is None for r in rows)
    for r in rows:
        assert (await store.get_run_metadata(r["run_id"]))["batch_id"] == "BATCH1"
    # a single-tab run carries no batch_id
    ref_c, _ = await _go(env, "tab-c", None)
    meta_c = await store.get_run_metadata((await store.get_run(job_group_id=ref_c["job_group_id"]))["run_id"])
    assert "batch_id" not in meta_c
    # the one-active-run-per-tab rule is unchanged: tab-a again is refused
    with pytest.raises(run_table.RunActive):
        await _go(env, "tab-a", "BATCH2")
    pids = [await _await_pid(env, i) for i in range(3)]
    for ref in (ref_a, ref_b, ref_c):
        await env["adapter"].cancel(ref["job_group_id"])
    for pid in pids:
        await _until(lambda pid=pid: _gone(pid), "the child to end")
