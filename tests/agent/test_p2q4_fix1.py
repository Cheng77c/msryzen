"""P2-Q4 fix round 1 on the agent side: no blocking read, the agent's own edits are the agent's,
and the agent can read the values a step will really use."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (adapter is a fixture)
from topdown_agent.service.specs import TOOL_SPECS


@pytest.fixture
def blockbuster():
    queue = pytest.importorskip("langgraph_runtime_inmem.queue")
    bb = queue._enable_blockbuster()
    try:
        yield bb
    finally:
        bb.deactivate()


async def _template_tab(adapter) -> str:  # noqa: F811
    env = await _edit(adapter, [{"op": "load_template", "template_id": "bottomup-closed"}])
    assert env["ok"] is True, env
    return (await adapter._jm._store.get_graph_doc("t-edit"))["tabs"][0]["tab_id"]


@pytest.mark.asyncio
async def test_set_params_on_a_template_tab_does_not_read_the_disk_on_the_event_loop(adapter, blockbuster) -> None:  # noqa: F811
    tab_id = await _template_tab(adapter)
    adapter._workflow_templates = None                         # a cold cache: the first read walks the disk
    env = await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {"x_unknown": None}}], tab_id)
    assert env["ok"] is True, env


@pytest.mark.asyncio
async def test_fork_step_labels_what_the_agent_changed_agent(adapter) -> None:  # noqa: F811
    tab_id = await _template_tab(adapter)
    tab = await _tab(adapter, tab_id)
    search = next(s for s in tab["steps"] if s["step_id"] == "search")
    k, v = next(iter(search["params"].items()))
    env = await _edit(adapter, [{"op": "fork_step", "step_id": "search",
                                 "params": {k: "forked", "brand_new": 1}}], tab_id)
    assert env["ok"] is True, env
    tab = await _tab(adapter, tab_id)
    fork = next(s for s in tab["steps"] if s["step_id"] != "search" and s["tool"] == search["tool"])
    assert fork["param_by"][k] == "agent" and fork["param_by"]["brand_new"] == "agent"
    others = [x for x in fork["params"] if x not in (k, "brand_new")]
    assert others and all(fork["param_by"][x] == "template" for x in others)


@pytest.mark.asyncio
async def test_writing_the_templates_value_back_marks_the_agent_as_the_writer(adapter) -> None:  # noqa: F811
    tab_id = await _template_tab(adapter)
    search = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    k, v = next(iter(search["params"].items()))
    await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {k: v}}], tab_id)
    search = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    assert search["param_by"][k] == "agent"


@pytest.mark.asyncio
async def test_the_agent_can_say_what_parameters_a_step_uses_and_a_change_keeps_the_others(adapter) -> None:  # noqa: F811
    """The question 'which parameters is this step using?' is answered from what the tool returns."""
    tab_id = await _template_tab(adapter)
    before = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    k, v = next(iter(before["params"].items()))
    env = await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {"threads": 99}}], tab_id)
    assert env["ok"] is True, env
    view = env["data"]["effective_view"]["search"]
    for key, val in before["params"].items():              # everything the template said is still there
        if key != "threads":
            assert view[key] == {"value": val, "by": "template"}, key
    assert view["threads"]["value"] <= 99 and view["threads"]["by"] in ("system", "agent")
    spec = TOOL_SPECS[before["tool"]]
    omitted = next(n for n, pd in spec.param_defs.items() if pd.default is not None
                   and n not in before["params"] and n != "threads")
    assert omitted not in view                              # a default is counted, not listed (R1-AGENT6) ...
    assert env["data"]["defaults_omitted"]["search"] > 0
    after = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    assert {key: val for key, val in after["params"].items() if key != "threads"} == {
        key: val for key, val in before["params"].items() if key != "threads"}
    # the same view again, asked for with an empty set_params (a read, nothing changes)
    env2 = await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {}}], tab_id)
    full = env2["data"]["effective_view"]["search"]         # ... and the empty read gives all of them
    assert full[omitted]["by"] == "default"
    assert {k: v for k, v in full.items() if v["by"] != "default"} == view
