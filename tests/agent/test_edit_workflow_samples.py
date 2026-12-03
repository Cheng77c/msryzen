"""P3-A2: the agent's two sample-manifest ops. It can propose a version (never confirm it) and
point its tab at one; a bad batch writes nothing."""
from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from tests.agent.test_edit_workflow import CFG, TID, _edit, _tab, _tool, adapter  # noqa: F401  (fixture)
from topdown_agent.runtime import sample_manifest as sm

ROWS = [{"file": "S1.mzML", "experiment": "e1"}, {"file": "S2.mzML", "experiment": "e1"}]


async def _store_manifests(adapter) -> list[dict]:
    from pathlib import Path
    from topdown_agent.path_bounds import path_key
    return await sm.list_manifests(adapter._jm._store, path_key(Path(adapter._workspace_root).resolve()))


@pytest.mark.asyncio
async def test_propose_samples_writes_a_proposed_version_and_set_samples_points_the_tab_at_it(adapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "tool": "msconvert", "step_id": "c"},
                                {"op": "propose_samples", "name": "inferred", "rows": ROWS}])
    assert env["ok"], env
    rec = env["data"]["applied"][1]
    assert rec["status"] == "proposed" and rec["version"] == 1 and rec["manifest_id"], rec
    [m] = await _store_manifests(adapter)
    assert m["latest"]["status"] == "proposed" and m["latest"]["origin"] == "agent"
    # the same proposal again: the same version, not a second one
    again = await _edit(adapter, [{"op": "propose_samples", "name": "inferred", "rows": ROWS}])
    assert again["data"]["applied"][0]["version"] == 1
    # the tab uses it, with an exclusion; a proposed version is usable for editing, not for running
    tid = env["data"]["tab_id"]
    ok = await _edit(adapter, [{"op": "set_samples", "manifest_id": rec["manifest_id"], "version": 1,
                                "excluded": ["S2"]}], tab_id=tid)
    assert ok["ok"], ok
    entry = ok["data"]["applied"][0]
    assert entry["enabled"] == 1 and "尚未由用户确认" in entry["note"]
    tab = await _tab(adapter, tid)
    assert tab["samples"] == {"manifest_id": rec["manifest_id"], "version": 1, "excluded": ["S2"]}


@pytest.mark.asyncio
async def test_the_agent_has_no_op_that_confirms(adapter) -> None:
    from topdown_agent.agent.tools.edit_workflow import OPS
    assert not [o for o in OPS if "confirm" in o or "decide" in o]
    bad = [{"op": "confirm_samples", "manifest_id": "x", "version": 1}]
    with pytest.raises(ValidationError):
        await _edit(adapter, bad)
    env = json.loads(await _tool(adapter).coroutine(ops=bad, config=CFG))
    assert env["ok"] is False and env["error_code"] == "INVALID_OP"


@pytest.mark.asyncio
async def test_a_bad_batch_writes_neither_a_manifest_nor_a_tab(adapter) -> None:
    bad = await _edit(adapter, [
        {"op": "add_step", "tool": "msconvert", "step_id": "c"},
        {"op": "propose_samples", "name": "bad", "rows": [{"file": "a.raw", "sample_key": "A b"}]}])
    assert bad["ok"] is False and bad["error_code"] == "INVALID_OP"
    assert await _store_manifests(adapter) == []
    assert await adapter._jm._store.get_graph_doc(TID) is None          # nothing of the batch was kept
    neither = await _edit(adapter, [{"op": "propose_samples", "name": "n"}])
    assert neither["ok"] is False and "exactly one of files" in neither["message"]


@pytest.mark.asyncio
async def test_set_samples_refuses_a_version_that_is_not_there(adapter) -> None:
    env = await _edit(adapter, [{"op": "add_step", "tool": "msconvert", "step_id": "c"},
                                {"op": "set_samples", "manifest_id": "sm-gone", "version": 1}])
    assert env["ok"] is False and env["data"]["op"] == "set_samples"
    assert await adapter._jm._store.get_graph_doc(TID) is None


@pytest.mark.asyncio
async def test_moving_a_tab_to_a_newer_version_keeps_its_exclusions(adapter) -> None:
    """P3-A5 / DEC-093 P2: appending samples (v1 -> v2) carries the exclusions over; an explicit
    list replaces them and `[]` clears them; another manifest starts with none."""
    env = await _edit(adapter, [{"op": "add_step", "tool": "msconvert", "step_id": "c"},
                                {"op": "propose_samples", "name": "inferred", "rows": ROWS}])
    mid, tid = env["data"]["applied"][1]["manifest_id"], env["data"]["tab_id"]
    await _edit(adapter, [{"op": "set_samples", "manifest_id": mid, "version": 1, "excluded": ["S2"]}], tab_id=tid)
    await sm.create_version(adapter._jm._store, mid, base_version=1, origin="agent",
                            rows=ROWS + [{"file": "S3.mzML", "experiment": "e1"}])

    async def tab_ref(ops):
        out = await _edit(adapter, ops, tab_id=tid)
        assert out["ok"], out
        return (await _tab(adapter, tid))["samples"]

    assert await tab_ref([{"op": "set_samples", "manifest_id": mid, "version": 2}]) == {
        "manifest_id": mid, "version": 2, "excluded": ["S2"]}
    assert (await tab_ref([{"op": "set_samples", "manifest_id": mid, "version": 2, "excluded": ["S1"]}]))[
        "excluded"] == ["S1"]
    assert (await tab_ref([{"op": "set_samples", "manifest_id": mid, "version": 2, "excluded": []}]))[
        "excluded"] == []
