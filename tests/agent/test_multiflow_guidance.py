"""R1-AGENT10 (DEC-116): what the agent is told when it uses clone_tab / share_upstream_of / tab_ids
wrongly. Behaviour, not wording: the step a message suggests must really make the next call work, and
the notice must carry what the agent needs to label each run (the tab's title) by itself."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.agent.test_edit_workflow_clone import (  # noqa: F401  (fixtures + helpers)
    _clone, _complete, _doc, _edit, _source, _tab_in, adapter,
)
from topdown_agent.agent import run_wake
from tests.helpers.state import make_job_store

pytestmark = pytest.mark.asyncio


def _pinned(tab: dict) -> set[str]:
    return {s["step_id"] for s in tab["steps"] if "pinned_run" in s}


async def test_naming_a_step_that_is_itself_finished_says_it_will_run_again_and_what_to_name(adapter):
    """The step the agent meant to keep was named instead of the one after it: the clone succeeds, so
    the receipt itself has to say that this step is not shared and which step to name."""
    src = await _source(adapter)
    for s in ("convert", "deconv", "search"):
        await _complete(adapter, src, s, f"n-{s}")
    env = await _clone(adapter, src, share_upstream_of="deconv")
    assert env["ok"] is True, env
    entry = env["data"]["applied"][0]
    assert entry["pinned"] == {"convert": "n-convert"}
    assert entry["reruns"] == ["deconv", "search"]
    assert "search" in entry["hint"] and "deconv" in entry["hint"]
    # following the hint does what it promises: deconv is shared as well
    again = await _clone(adapter, src, share_upstream_of="search")
    b = _tab_in(await _doc(adapter), again["data"]["tab_id"])
    assert _pinned(b) == {"convert", "deconv"}
    assert "hint" not in again["data"]["applied"][0]      # the last step: nothing to point at


async def test_a_refusal_names_a_step_that_works_and_it_does(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")        # deconv never ran
    before = await _doc(adapter)
    env = await _clone(adapter, src, share_upstream_of="search")
    assert env["ok"] is False
    suggested = env["data"]["suggested_share_upstream_of"]
    assert suggested == "deconv" and f"share_upstream_of={suggested}" in env["message"]
    assert await _doc(adapter) == before
    ok = await _clone(adapter, src, share_upstream_of=suggested)
    assert ok["ok"] is True, ok
    assert _pinned(_tab_in(await _doc(adapter), ok["data"]["tab_id"])) == {"convert"}


async def test_a_refusal_with_nothing_finished_suggests_running_the_source_not_a_step(adapter):
    src = await _source(adapter)
    env = await _clone(adapter, src, share_upstream_of="search")
    assert "suggested_share_upstream_of" not in env["data"]
    assert "run the source tab" in env["message"]


async def test_pin_run_with_another_tabs_node_points_to_clone_tab(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-convert")
    env = await _clone(adapter, src)
    clone = env["data"]["tab_id"]
    bad = await _edit(adapter, [{"op": "pin_run", "step_id": "convert", "node_id": "n-convert"}],
                      tab_id=clone)
    assert bad["ok"] is False
    assert "clone_tab" in bad["message"] and "share_upstream_of" in bad["message"]
    # and what it points to works: the clone with that step named shares the source's run
    ok = await _clone(adapter, src, share_upstream_of="deconv")
    assert _pinned(_tab_in(await _doc(adapter), ok["data"]["tab_id"])) == {"convert"}


async def test_the_batch_notice_labels_every_run_with_its_tabs_title(tmp_path):
    from tests.runtime._p4b1_world import THREAD, make_world

    store = await make_job_store(tmp_path)
    await make_world(store, tmp_path)
    done = {"status": "COMPLETED", "message": "m", "data": {}}
    bad = {"status": "FAILED", "message": "m", "data": {"failed_at": "search"}}
    env = await run_wake.batch_envelope(
        batch_id="B", thread_id=THREAD, store=store, submitted="S",
        runs=[{"tab_id": "tab_a", "job_group_id": "gA", "envelope": bad},
              {"tab_id": "tab_b", "job_group_id": "gB", "envelope": done}], not_started=[])
    doc = await store.get_graph_doc(THREAD)
    titles = {t["tab_id"]: t["title"] for t in doc["tabs"]}
    assert titles["tab_a"] and titles["tab_b"]
    for r in env["data"]["runs"]:
        assert r["tab_title"] == titles[r["tab_id"]]
        assert f"{r['tab_id']} ({titles[r['tab_id']]}) {r['status']}" in env["message"]
    await store.close()


async def test_a_title_that_cannot_be_read_does_not_stop_the_notice():
    env = await run_wake.batch_envelope(
        batch_id="B", thread_id="t", store=SimpleNamespace(), submitted="S", not_started=[],
        runs=[{"tab_id": "ta", "job_group_id": "g1", "envelope": {"status": "COMPLETED", "message": "m", "data": {}}},
              {"tab_id": "tb", "job_group_id": "g2", "envelope": {"status": "COMPLETED", "message": "m", "data": {}}}])
    assert env["status"] == "COMPLETED" and "ta COMPLETED" in env["message"]


async def test_the_resume_refusal_names_no_agent_tool_in_the_workbench_text_and_the_agent_gets_the_fix(adapter):
    """The workbench shows plan_scope's text to a person: no tool names there. The agent's own
    envelope adds the clone fix, and cloning as it says shares the missing step."""
    from topdown_agent.agent.approval import _make_validation_error
    from topdown_agent.runtime.dag_plan import plan_scope

    steps = ["convert", "deconv", "search"]
    edges = [("convert", "deconv"), ("deconv", "search")]
    with pytest.raises(ValueError) as exc:
        plan_scope(steps, edges, scope="single", target="search", pinned={"convert"}, completed=set())
    msg = str(exc.value)
    assert "deconv" in msg and "clone_tab" not in msg and "share_upstream_of" not in msg
    env = _make_validation_error([{"field": "$dag", "message": msg}], "tc", "run_workflow")
    first = env["data"]["errors"][0]["message"]
    assert "clone_tab" in first and "share_upstream_of" in first
    other = _make_validation_error([{"field": "x", "message": "unrelated"}], "tc", "run_workflow")
    assert other["data"]["errors"] == [{"field": "x", "message": "unrelated"}]
    src = await _source(adapter)
    for s in steps:
        await _complete(adapter, src, s, f"n-{s}")
    ok = await _clone(adapter, src, share_upstream_of="search")
    assert "deconv" in _pinned(_tab_in(await _doc(adapter), ok["data"]["tab_id"]))


async def test_naming_a_step_with_nothing_above_it_says_nothing_is_shared(adapter):
    src = await _source(adapter)
    for s in ("convert", "deconv", "search"):
        await _complete(adapter, src, s, f"n-{s}")
    env = await _clone(adapter, src, share_upstream_of="convert")
    entry = env["data"]["applied"][0]
    assert entry["pinned"] == {} and entry["reruns"] == ["convert", "deconv", "search"]
    assert "nothing is shared" in entry["hint"]


async def _chain(adapter, ids: list[str], *, reverse_add: bool = False) -> str:
    order = list(reversed(ids)) if reverse_add else ids
    ops = [{"op": "add_step", "step_id": s, "tool": "msconvert"} for s in order]
    ops += [{"op": "connect", "from": a, "to": b} for a, b in zip(ids, ids[1:])]
    env = await _edit(adapter, ops, title="chain")
    assert env["ok"] is True, env
    return env["data"]["tab_id"]


async def test_a_single_step_tab_says_how_to_get_a_downstream_step_to_name(adapter):
    src = await _chain(adapter, ["only"])
    await _complete(adapter, src, "only", "n-only")
    env = await _clone(adapter, src, share_upstream_of="only")
    e = env["data"]["applied"][0]
    assert e["pinned"] == {} and e["reruns"] == ["only"]
    assert "only step" in e["hint"] and "add and connect" in e["hint"] and "clone and name" in e["hint"]
    assert "suggested_share_upstream_of" not in e


async def test_a_finished_root_with_a_next_step_gives_the_step_as_a_field_that_works(adapter):
    src = await _chain(adapter, ["a", "b", "c"])
    for s in "abc":
        await _complete(adapter, src, s, f"n-{s}")
    e = (await _clone(adapter, src, share_upstream_of="a"))["data"]["applied"][0]
    assert e["pinned"] == {} and e["suggested_share_upstream_of"] == "b"
    again = await _clone(adapter, src, share_upstream_of=e["suggested_share_upstream_of"])
    assert _pinned(_tab_in(await _doc(adapter), again["data"]["tab_id"])) == {"a"}


async def test_the_hint_does_not_offer_to_reuse_a_target_whose_latest_run_failed(adapter):
    src = await _source(adapter)
    await _complete(adapter, src, "convert", "n-c")
    await _complete(adapter, src, "deconv", "n-d", status="FAILED")
    env = await _clone(adapter, src, share_upstream_of="deconv")
    assert env["ok"] is True, env
    e = env["data"]["applied"][0]
    assert "FAILED" in e["hint"] and "no finished result" in e["hint"] and "To reuse" not in e["hint"]
    assert "suggested_share_upstream_of" not in e


async def test_reruns_follow_the_dependencies_not_the_order_steps_were_added(adapter):
    src = await _chain(adapter, ["a", "b", "c"], reverse_add=True)       # steps listed c, b, a
    for s in "abc":
        await _complete(adapter, src, s, f"n-{s}")
    e = (await _clone(adapter, src, share_upstream_of="b"))["data"]["applied"][0]
    assert e["reruns"] == ["b", "c"]
    assert "with ['c']" in e["hint"] and e["suggested_share_upstream_of"] == "c"


async def test_two_missing_steps_in_a_four_step_chain_suggest_the_nearest_usable_one_as_a_field(adapter):
    src = await _chain(adapter, ["s1", "s2", "s3", "s4"])
    await _complete(adapter, src, "s1", "n-1")
    env = await _clone(adapter, src, share_upstream_of="s4")
    assert env["ok"] is False and set(env["data"]["missing"]) == {"s2", "s3"}
    field = env["data"]["suggested_share_upstream_of"]
    assert field == "s2"
    ok = await _clone(adapter, src, share_upstream_of=field)         # fill the field as given
    assert ok["ok"] is True, ok
    assert _pinned(_tab_in(await _doc(adapter), ok["data"]["tab_id"])) == {"s1"}


async def _refusal_with(adapter, prep) -> str:
    src = await _source(adapter)
    await prep(src)
    return (await _clone(adapter, src, share_upstream_of="search"))["message"]


async def test_refusal_advice_while_the_upstream_is_running_is_to_wait(adapter):
    m = await _refusal_with(adapter, lambda src: _complete(adapter, src, "convert", "n-c", status="RUNNING"))
    assert "wait for the source tab's run to end" in m and "run the source tab" not in m


async def test_refusal_advice_after_a_failed_upstream_is_to_fix_it(adapter):
    m = await _refusal_with(adapter, lambda src: _complete(adapter, src, "convert", "n-c", status="FAILED"))
    assert "fix the source tab" in m and "run the source tab" not in m and "wait" not in m


async def test_refusal_advice_for_a_fanned_out_upstream_is_to_clone_without(adapter):
    async def fanned(src):
        await _complete(adapter, src, "convert[a]", "n-ca")
        await _complete(adapter, src, "convert[b]", "n-cb")

    m = await _refusal_with(adapter, fanned)
    assert "clone without share_upstream_of" in m and "run the source tab" not in m and "wait" not in m
