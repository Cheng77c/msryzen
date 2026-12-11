"""Recorded settings stay accurate and concise across completion notices."""
from __future__ import annotations

from types import SimpleNamespace

from topdown_agent.agent import run_wake
from topdown_agent.agent.tools._shared import _json
from topdown_agent.runtime import param_record
from topdown_agent.runtime.models import NodeFact
from topdown_agent.service.specs import TOOL_SPECS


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
