"""P0-5: a scoped run reuses the latest run of an upstream step only while that
run still matches the graph (parameters, input files, the whole chain behind
it). Everything goes through the real ``_plan_scoped_run`` — preview, preflight
and submit."""
from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio

from tests.helpers.state import make_job_store, seed_thread
from topdown_agent.agent.adapter import AgentAdapter, ReuseMismatchError
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from topdown_agent.runtime.store import JobStore

TID, TAB = "thr-reuse", "tab-reuse"


@pytest_asyncio.fixture
async def store(tmp_path: Path) -> JobStore:  # type: ignore[misc]
    s = await make_job_store(tmp_path)
    yield s
    await s.close()


@pytest_asyncio.fixture
async def adapter(tmp_path: Path, store: JobStore) -> AgentAdapter:  # type: ignore[misc]
    jm = MagicMock()
    jm._store = store
    svc = MagicMock()
    svc.locate = lambda spec: ("/bin/true", None)   # the product asks ToolService.locate (tool_status)
    return AgentAdapter(jm, svc, tmp_path / "ws")


def canvas(a=None, b=None, c=None, b_tool="topfd") -> list[dict]:
    return [
        {"step_id": "A", "tool": "msconvert", "params": a or {}},
        {"step_id": "B", "tool": b_tool, "params": b or {}},
        {"step_id": "C", "tool": "toppic", "params": c or {}},
    ]


EDGES = [{"from": "A", "to": "B"}, {"from": "B", "to": "C"}]


async def seed(store: JobStore, *, a_params=None, b_params=None, b_tool="topfd",
               raw: Path | None = None, started: float | None = None,
               b_status="COMPLETED") -> None:
    """A tab A->B->C with COMPLETED runs of A and B (B fed by A)."""
    await store.save_draft_dag_snapshot(TID, "bottom-up", {
        "schema_version": 2, "active_tab_id": TAB,
        "tabs": [{"tab_id": TAB, "title": "t", "steps": canvas(b_tool=b_tool),
                  "edges": EDGES}],
    })
    await seed_thread(store, TID)
    await store.ensure_lineage_root("root", str(raw or "/raw/x.raw"), thread_id=TID)
    iso = None
    if started is not None:
        from datetime import datetime, timezone
        iso = datetime.fromtimestamp(started, timezone.utc).isoformat()
    await store.insert_node(NodeFact(
        node_id="nodeA", root_id="root", parent_node_id=None, job_group_id="g",
        tool="msconvert", status="COMPLETED", params=a_params or {},
        started_at=iso, output_files=["/out/A.mzML"],
        inputs=[InputSpec(path=str(raw or "/raw/x.raw"), input_type=InputType.PRIMARY,
                          name="x")] if raw else [],
        metadata={"workflow_step_id": "A", "tab_id": TAB},
    ))
    await store.insert_node(NodeFact(
        node_id="nodeB", root_id="root", parent_node_id="nodeA", job_group_id="g",
        tool=b_tool, status=b_status, params=b_params or {}, started_at=iso,
        output_files=["/out/B.msalign"],
        inputs=[InputSpec(path="/out/A.mzML", input_type=InputType.PRIMARY, name="A",
                          source_node_id="nodeA")],
        metadata={"workflow_step_id": "B", "tab_id": TAB},
    ))


async def preview(adapter, steps, edges=EDGES, **kw):
    return await adapter.preview_scoped_run(
        steps, edges, thread_id=TID, tab_id=TAB, target_step_id="C",
        scope="forward", **kw)


# R1 — DAG-2: the upstream's parameter was edited after it ran ---------------

@pytest.mark.asyncio
async def test_r1_edited_upstream_param_is_refused(adapter, store):
    await seed(store, b_params={"mz_error": 0.02})
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, canvas(b={"mz_error": 0.01}))
    msg = str(exc.value)
    assert "REUSE_MISMATCH" in msg and "step B" in msg and "mz_error" in msg
    assert "0.02" in msg and "0.01" in msg and "to_target" in msg


@pytest.mark.asyncio
async def test_unchanged_upstream_is_reused(adapter, store):
    await seed(store, b_params={"mz_error": 0.02})
    out = await preview(adapter, canvas(b={"mz_error": 0.02}))
    assert out["reused"]["B"] == "latest"


@pytest.mark.asyncio
async def test_r1_preflight_reports_it_as_an_error(adapter, store):
    await seed(store, b_params={"mz_error": 0.02})
    report = await adapter.preview_dag_execution(
        canvas(b={"mz_error": 0.01}), EDGES, thread_id=TID, tab_id=TAB,
        target_step_id="C", scope="forward")
    assert report["valid"] is False
    assert report["errors"][0]["code"] == "REUSE_MISMATCH"
    assert "mz_error" in report["errors"][0]["message"]


@pytest.mark.asyncio
async def test_r1_submit_refuses_before_anything_runs(adapter, store, monkeypatch):
    await seed(store, b_params={"mz_error": 0.02})
    submitted = AsyncMock()
    monkeypatch.setattr("topdown_agent.runtime.dag_runner.submit_workflow", submitted)
    with pytest.raises(ReuseMismatchError):
        await adapter.submit_dag_oneshot(
            steps=canvas(b={"mz_error": 0.01}), edges=EDGES, raw_paths=[],
            fasta_path=None, overrides=None, idempotency_key=None, thread_id=TID,
            panel="bottom-up", tab_id=TAB, target_step_id="C", scope="forward")
    submitted.assert_not_called()


# R2 — a spec default changed, the canvas did not ---------------------------

@pytest.mark.asyncio
async def test_r2_changed_spec_default_is_refused(adapter, store, monkeypatch):
    from topdown_agent.service import specs as specs_mod
    spec = specs_mod.TOOL_SPECS["topfd"]
    await seed(store, b_params={"mz_error": 0.02})  # ran with the old default
    # control: default unchanged, canvas leaves the param to the default
    assert (await preview(adapter, canvas()))["reused"]["B"] == "latest"
    pd = dataclasses.replace(spec.param_defs["mz_error"], default=0.5)
    monkeypatch.setitem(spec.param_defs, "mz_error", pd)
    with pytest.raises(ReuseMismatchError, match="mz_error"):
        await preview(adapter, canvas())


# R3 — runtime-injected params are not edits --------------------------------

@pytest.mark.asyncio
async def test_r3_injected_blank_param_is_not_a_change(adapter, store):
    await seed(store, b_tool="msfragger-closed",
               b_params={"database_path": "/db/decoy.fasta"})
    out = await preview(adapter, canvas(b_tool="msfragger-closed",
                                        b={"database_path": ""}))
    assert out["reused"]["B"] == "latest"
    # absent from the canvas altogether is the same thing for a bound param
    out = await preview(adapter, canvas(b_tool="msfragger-closed"))
    assert out["reused"]["B"] == "latest"


@pytest.mark.asyncio
async def test_r3_a_typed_value_changed_is_still_a_change(adapter, store):
    await seed(store, b_tool="msfragger-closed",
               b_params={"database_path": "/db/decoy.fasta"})
    with pytest.raises(ReuseMismatchError, match="database_path"):
        await preview(adapter, canvas(b_tool="msfragger-closed",
                                      b={"database_path": "/db/other.fasta"}))


# R4 — a root input file changed after the run started ----------------------

@pytest.mark.asyncio
async def test_r4_changed_root_input_is_refused(adapter, store, tmp_path):
    raw = tmp_path / "x.raw"
    raw.write_bytes(b"1")
    started = time.time() + 5
    await seed(store, raw=raw, started=started)
    assert (await preview(adapter, canvas()))["reused"]["A"] == "latest"
    os.utime(raw, (started + 60, started + 60))
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, canvas())
    assert "x.raw" in str(exc.value) and "step A" in str(exc.value)


# R5 — a step further up the chain changed ----------------------------------

@pytest.mark.asyncio
async def test_r5_changed_ancestor_param_is_refused(adapter, store):
    await seed(store, a_params={"precision": 64}, b_params={})
    assert (await preview(adapter, canvas(a={"precision": 64})))["reused"]["B"] == "latest"
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, canvas(a={"precision": 32}))
    assert "step A" in str(exc.value) and "precision" in str(exc.value)


@pytest.mark.asyncio
async def test_r5_upstream_no_longer_wired_is_refused(adapter, store):
    await seed(store)
    with pytest.raises(ReuseMismatchError, match="no longer"):
        await preview(adapter, canvas(), edges=[{"from": "B", "to": "C"}])


# R6 — a pinned run is reused as asked, with a warning ----------------------

@pytest.mark.asyncio
async def test_r6_pinned_run_reuses_and_warns(adapter, store):
    await seed(store, b_params={"mz_error": 0.02})
    steps = canvas(b={"mz_error": 0.01})
    steps[1]["pinned_run"] = {"node_id": "nodeB", "output_files": []}
    report = await adapter.preview_dag_execution(
        steps, EDGES, thread_id=TID, tab_id=TAB, target_step_id="C",
        scope="forward")
    assert not any(e["code"] == "REUSE_MISMATCH" for e in report["errors"])
    warned = [w for w in report["warnings"] if w["code"] == "REUSE_MISMATCH"]
    assert warned and "mz_error" in warned[0]["message"]
    out = await preview(adapter, steps)
    assert out["reused"]["B"] == "pinned"


# R7 — a fanned-out step is reused (or refused) as a whole batch ------------

async def seed_shards(store, params):
    await store.save_draft_dag_snapshot(TID, "bottom-up", {
        "schema_version": 2, "active_tab_id": TAB,
        "tabs": [{"tab_id": TAB, "title": "t", "steps": canvas(), "edges": EDGES}],
    })
    await seed_thread(store, TID)
    await store.ensure_lineage_root("root", "/raw/x.raw", thread_id=TID)
    for key in ("a", "c"):
        await store.insert_node(NodeFact(
            node_id=f"n-{key}", root_id="root", parent_node_id=None,
            job_group_id="g-s", tool="topfd", status="COMPLETED", params=params,
            output_files=[f"/out/{key}.msalign"],
            metadata={"workflow_step_id": f"B[{key}]", "tab_id": TAB},
        ))


@pytest.mark.asyncio
async def test_r7_shard_batch_reused_when_params_agree(adapter, store):
    await seed_shards(store, {"mz_error": 0.02})
    out = await preview(adapter, canvas(b={"mz_error": 0.02}))
    assert out["reused"]["B"] == "latest"


@pytest.mark.asyncio
async def test_r7_shard_batch_refused_as_a_whole(adapter, store):
    await seed_shards(store, {"mz_error": 0.02})
    with pytest.raises(ReuseMismatchError, match="mz_error"):
        await preview(adapter, canvas(b={"mz_error": 0.01}))
