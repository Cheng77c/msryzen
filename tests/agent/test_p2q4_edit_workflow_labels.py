"""P2-Q4: what edit_workflow writes into a step's parameters, and the label each key gets."""
from __future__ import annotations

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter  # noqa: F401  (adapter is a fixture)
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.asyncio
async def test_add_step_stores_only_what_the_agent_stated_and_labels_it(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "add_step", "step_id": "d", "tool": "topfd",
                                 "params": {"max_charge": 25}}])
    assert env["ok"] is True, env
    doc = await adapter._jm._store.get_graph_doc("t-edit")
    step = doc["tabs"][0]["steps"][0]
    assert step["params"] == {"max_charge": 25}                    # no defaults copied in
    assert step["param_by"] == {"max_charge": "agent"}
    assert len(TOOL_SPECS["topfd"].param_defs) > 1     # it has defaults; none of them were stored


@pytest.mark.asyncio
async def test_set_params_labels_agent_and_null_removes_the_explicit_value(adapter) -> None:  # noqa: F811
    await _edit(adapter, [{"op": "add_step", "step_id": "d", "tool": "topfd"}])
    tab_id = (await adapter._jm._store.get_graph_doc("t-edit"))["tabs"][0]["tab_id"]
    await _edit(adapter, [{"op": "set_params", "step_id": "d", "params": {"max_charge": 25, "mz_error": 0.02}}],
                tab_id)
    step = (await _tab(adapter, tab_id))["steps"][0]
    assert step["params"] == {"max_charge": 25, "mz_error": 0.02}
    assert step["param_by"] == {"max_charge": "agent", "mz_error": "agent"}
    await _edit(adapter, [{"op": "set_params", "step_id": "d", "params": {"max_charge": None}}], tab_id)
    step = (await _tab(adapter, tab_id))["steps"][0]
    assert step["params"] == {"mz_error": 0.02} and step["param_by"] == {"mz_error": "agent"}


@pytest.mark.asyncio
async def test_a_loaded_template_labels_its_values_template_and_null_goes_back_to_them(adapter) -> None:  # noqa: F811
    env = await _edit(adapter, [{"op": "load_template", "template_id": "bottomup-closed"}])
    assert env["ok"] is True, env
    tab = (await adapter._jm._store.get_graph_doc("t-edit"))["tabs"][0]
    tab_id = tab["tab_id"]
    search = next(s for s in tab["steps"] if s["step_id"] == "search")
    assert search["params"] and set(search["param_by"].values()) == {"template"}
    k, v = next(iter(search["params"].items()))
    await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {k: "changed"}}], tab_id)
    step = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    assert step["params"][k] == "changed" and step["param_by"][k] == "agent"
    await _edit(adapter, [{"op": "set_params", "step_id": "search", "params": {k: None}}], tab_id)
    step = next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "search")
    assert step["params"][k] == v and step["param_by"][k] == "template"
