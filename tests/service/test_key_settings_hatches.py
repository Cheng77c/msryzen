"""Key settings of a completed run read the tool's escape hatches and any registered tool (review P1-2)."""
from __future__ import annotations

from dataclasses import replace

from topdown_agent.agent.tools import _shared
from topdown_agent.agent.tools._shared import key_run_parameters
from topdown_agent.runtime import param_record
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service import registry
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs.fields import EscapeHatch

_NOTE = "已由扩展参数覆盖，见运行参数"


def test_every_opaque_hatch_of_the_tool_marks_the_settings_overridden():
    spec = TOOL_SPECS["easypqp"]
    for hatch in spec.escape_hatches:
        assert _shared._recorded_key_parameters(spec, {hatch.param: "--x"}) == {"override_note": _NOTE}


def test_a_user_packs_own_argv_hatch_marks_them_overridden_too():
    spec = replace(TOOL_SPECS["toppic"], name="my-search", origin="user",
                   escape_hatches=(EscapeHatch(param="extra_flags", style="argv"),))
    assert _shared._recorded_key_parameters(spec, {"extra_flags": "-e 2"}) == {"override_note": _NOTE}


def test_a_key_value_hatch_does_not_hide_the_settings():
    spec = TOOL_SPECS["msfragger-closed"]
    got = _shared._recorded_key_parameters(spec, {"extra_params": "x = 1", "enzyme_name": "trypsin"})
    assert got.get("enzyme_name") == "trypsin"


async def test_a_registered_user_pack_reports_its_key_settings(monkeypatch):
    pack = replace(TOOL_SPECS["toppic"], name="my-search", origin="user")
    real = registry.view
    monkeypatch.setattr(registry, "view", lambda ws, **kw: replace(
        real(ws, **kw), tools={**real(ws, **kw).tools, pack.name: pack}))
    params = {"mass_error_tolerance": 7}
    effective = param_record.effective(pack, graph=params, params=params, total=8)
    node = NodeFact(node_id="n1", root_id="root", parent_node_id=None, job_group_id="g",
                    tool=pack.name, status="COMPLETED",
                    metadata={"workflow_step_id": "search", "param_record": effective.record(),
                              "execution": {"params_effective": dict(params)}})
    [group] = await key_run_parameters([node], None)
    assert group["parameters"].get("mass_error_tolerance") == 7
