"""P3-B1a fix 1: a scoped run reuses an upstream run only while it was made the way the
graph now says to make it. ``set_map_over`` changes the fan-out axis of a step; a run made
unsharded (it saw only the first pseudo-spectra file) or sharded (one run per file) must not be
handed on silently to a graph that now says the opposite. Through the real ``_plan_scoped_run``."""
from __future__ import annotations

import pytest

from topdown_agent.agent.adapter import ReuseMismatchError
from topdown_agent.runtime.models import InputSpec, InputType, NodeFact
from tests.agent.test_scope_reuse_compare import (  # noqa: F401  (fixtures)
    EDGES, TAB, TID, adapter, canvas, preview, seed, store,
)

MAPPED = "A"     # msconvert: a spectra producer upstream of B


def mapped_canvas(map_over: str | None) -> list[dict]:
    steps = canvas()
    if map_over:
        steps[1]["map_over"] = map_over
    return steps


async def mark_b(store, **metadata) -> None:
    """What the run of B recorded about itself (the seed wrote only its label)."""
    node = await store.get_node("nodeB")
    meta = {**(node.metadata or {}), **metadata}
    async with store.transaction() as db:
        await db.execute("UPDATE nodes SET metadata_json = ? WHERE node_id = ?",
                         (__import__("json").dumps(meta), "nodeB"))


async def seed_sharded_b(store) -> None:
    """B ran once per file: two completed shards of one batch, each fed by A (no unsharded run)."""
    await mark_b(store, workflow_step_id="B-before")      # no longer a run of any step of the graph
    for key in ("x1", "x2"):
        await store.insert_node(NodeFact(
            node_id=f"nodeB-{key}", root_id="root", parent_node_id="nodeA", job_group_id="g2",
            tool="topfd", status="COMPLETED", params={}, started_at=None,
            output_files=[f"/out/{key}.msalign"],
            inputs=[InputSpec(path="/out/A.mzML", input_type=InputType.PRIMARY, name="A",
                              source_node_id="nodeA")],
            metadata={"workflow_step_id": f"B[{key}]", "tab_id": TAB, "map_over": MAPPED},
        ))


# the run was unsharded, the graph now fans out ----------------------------------------------

@pytest.mark.asyncio
async def test_a_run_made_without_map_over_is_not_handed_to_a_graph_that_maps(adapter, store):
    await seed(store)
    await mark_b(store, map_over=None)
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, mapped_canvas(MAPPED))
    assert "step B" in str(exc.value) and "map_over" in str(exc.value)


@pytest.mark.asyncio
async def test_a_run_of_an_older_version_that_ran_unsharded_is_not_handed_on_either(adapter, store):
    await seed(store)                      # no map_over recorded at all (made before this was kept)
    with pytest.raises(ReuseMismatchError):
        await preview(adapter, mapped_canvas(MAPPED))


# the run was sharded, the graph no longer fans out ------------------------------------------

@pytest.mark.asyncio
async def test_a_sharded_run_is_not_handed_to_a_graph_that_cleared_map_over(adapter, store):
    await seed(store)
    await seed_sharded_b(store)
    with pytest.raises(ReuseMismatchError) as exc:
        await preview(adapter, mapped_canvas(None))
    assert "step B" in str(exc.value) and "map_over" in str(exc.value)


# controls: the same shape on both sides is reused --------------------------------------------

@pytest.mark.asyncio
async def test_an_unsharded_run_is_reused_by_an_unmapped_graph(adapter, store):
    await seed(store)
    await mark_b(store, map_over=None)
    assert (await preview(adapter, mapped_canvas(None)))["reused"]["B"] == "latest"


@pytest.mark.asyncio
async def test_a_sharded_run_is_reused_by_a_graph_that_maps_over_the_same_step(adapter, store):
    await seed(store)
    await seed_sharded_b(store)
    assert (await preview(adapter, mapped_canvas(MAPPED)))["reused"]["B"] == "latest"


@pytest.mark.asyncio
async def test_a_run_mapped_over_another_step_is_not_reused(adapter, store):
    await seed(store)
    await seed_sharded_b(store)
    steps = mapped_canvas(MAPPED)
    steps[0] = {"step_id": "A", "tool": "msconvert", "params": {}}
    steps.insert(0, {"step_id": "Z", "tool": "msconvert", "params": {}})
    with pytest.raises(ReuseMismatchError):
        await preview(adapter, [{**s, **({"map_over": "Z"} if s["step_id"] == "B" else {})} for s in steps],
                      edges=[*EDGES, {"from": "Z", "to": "B"}])
