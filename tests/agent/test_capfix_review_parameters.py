"""Recorded settings stay accurate and concise across completion notices."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from topdown_agent.agent import run_wake
from topdown_agent.agent.tools._shared import _json, key_run_parameters
from topdown_agent.runtime import param_record
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.tooldefs import hooks_module


def _node(params, *, tool="msfragger-closed", index=0, step=None):
    effective = param_record.effective(TOOL_SPECS[tool], graph=params, params=params, total=8)
    used = {**param_record.spec_defaults(TOOL_SPECS[tool]), **effective.run_params}
    return NodeFact(
        node_id=f"internal-{index}", root_id="root", parent_node_id=None,
        job_group_id="group", tool=tool, status="COMPLETED",
        metadata={"workflow_step_id": step or f"search[s{index:05}]",
                  "sample_key": f"s{index:05}", "param_record": effective.record(),
                  "execution": {"params_effective": used}},
    ), used


@pytest.mark.parametrize("params, field, expected, omitted", [
    ({"extra_params": "precursor_mass_lower = -50\nprecursor_mass_upper = 100"},
     "precursor_window", {"lower": -50, "upper": 100, "unit": "ppm"}, "precursor_tolerance_ppm"),
    ({"extra_params": "fragment_mass_tolerance = 0.5\nfragment_mass_units = 0"},
     "fragment_tolerance", {"value": 0.5, "unit": "Da"}, "fragment_tolerance_ppm"),
    ({"precursor_mass_lower_da": -100, "precursor_mass_upper_da": 500},
     "precursor_window", {"lower": -100, "upper": 500, "unit": "Da"}, "precursor_tolerance_ppm"),
])
async def test_tolerance_projection_matches_rendered_window(params, field, expected, omitted):
    node, used = _node(params)
    rendered = dict(line.split(" = ", 1) for line in
                    hooks_module("msfragger-closed")._render_msfragger_closed_params(used, db="db.fasta",
                                                                                     threads=8).splitlines()
                    if " = " in line)
    if field == "precursor_window":
        assert float(rendered["precursor_mass_lower"]) == expected["lower"]
        assert float(rendered["precursor_mass_upper"]) == expected["upper"]
        unit = rendered["precursor_mass_units"]
    else:
        assert float(rendered["fragment_mass_tolerance"]) == expected["value"]
        unit = rendered["fragment_mass_units"]
    assert {"0": "Da", "1": "ppm"}[unit] == expected["unit"]
    parameters = (await key_run_parameters([node], None))[0]["parameters"]
    assert parameters.get(field) == expected, parameters
    assert omitted not in parameters, parameters


async def test_command_extension_does_not_repeat_template_tolerance():
    node, _ = _node({"mass_error_tolerance": 20, "extra_cmdline": "-e 42"}, tool="toppic")
    parameters = (await key_run_parameters([node], None))[0]["parameters"]
    assert "mass_error_tolerance" not in parameters, parameters
    assert "已由扩展参数覆盖，见运行参数" in json.dumps(parameters, ensure_ascii=False)


async def _notice(nodes):
    async def list_nodes_by_job_group(job_id):
        return nodes
    store = SimpleNamespace(list_nodes_by_job_group=list_nodes_by_job_group)
    return await run_wake._envelope_from_store(lambda: store, {"job_id": "group"})


async def test_same_settings_are_reported_once_for_a_thousand_samples():
    env = await _notice([_node({}, index=i)[0] for i in range(1000)])
    rows = env["data"]["key_parameters"]
    assert len(rows) == 1, len(rows)
    assert rows[0]["step_id"] == "search"
    assert rows[0]["sample_count"] == 1000
    assert rows[0]["parameters"]["precursor_tolerance_ppm"] == 20
    assert len(_json(rows).encode()) <= 16384
    assert "internal-" not in _json(rows)


async def test_distinct_settings_have_an_explicit_bounded_summary():
    env = await _notice([_node({"precursor_tolerance_ppm": i + 1}, index=i)[0]
                         for i in range(1000)])
    rows = env["data"]["key_parameters"]
    assert len(_json(rows).encode()) <= 16384
    assert len(rows) <= 33
    summary = rows[-1]
    assert summary["omitted_groups"] > 0
    assert summary["omitted_samples"] + sum(r.get("sample_count", 0) for r in rows) == 1000
    assert "运行参数" in summary["note"]


async def test_long_recorded_value_cannot_expand_the_summary_without_limit():
    node, _ = _node({"enzyme_name": "K" * 20000})
    rows = (await _notice([node]))["data"]["key_parameters"]
    assert len(_json(rows).encode()) <= 16384
    assert rows[-1]["omitted_samples"] == 1
