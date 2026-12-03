"""A scoped rerun cannot keep upstream results made for a different sample choice."""
from __future__ import annotations

import pytest

from tests.agent.test_scope_reuse_compare import adapter, canvas, EDGES, seed, store, TAB, TID  # noqa: F401
from topdown_agent.agent.adapter import ReuseMismatchError
from topdown_agent.runtime.samples import SampleSet
from topdown_agent.service.specs import TOOL_SPECS


async def test_changing_the_sample_selection_refuses_latest_upstream_reuse(adapter, store, tmp_path):
    a, b = tmp_path / "a.raw", tmp_path / "b.raw"
    a.write_text("a")
    b.write_text("b")
    await seed(store, raw=a)
    steps = canvas()
    steps[0]["inputs"] = {"spectra": {"from": "workflow.raw", "sample_keys": ["b"]}}
    samples = SampleSet.build(["a", "b"], [str(a), str(b)], manifest_id="sm", version=1)
    with pytest.raises(ReuseMismatchError, match="sample"):
        await adapter._plan_scoped_run(steps, EDGES, thread_id=TID, panel="bottom-up", tab_id=TAB,
            target_step_id="C", scope="forward", seed_overrides=None, specs=TOOL_SPECS, samples=samples)


@pytest.mark.parametrize("sample_keys", [None, ["a"]])
async def test_scope_keeps_implicit_database_dependency_for_selected_search(adapter, tmp_path, sample_keys):
    from topdown_agent.runtime.dag_plan import compile_execution_plan
    from topdown_agent.templates.loader import validate

    a, b = tmp_path / "a.mzML", tmp_path / "b.mzML"
    a.write_text("a")
    b.write_text("b")
    samples = SampleSet.build(["a", "b"], [str(a), str(b)], manifest_id="sm", version=1)
    binding = {"from": "workflow.raw"}
    if sample_keys is not None:
        binding["sample_keys"] = sample_keys
    steps = [
        {"step_id": "db", "tool": "philosopher-database"},
        {"step_id": "search", "tool": "msfragger-closed", "inputs": {"spectra": binding}},
    ]
    template = validate({"id": "scope", "label": "scope", "description": "scope",
                         "steps": steps, "edges": []}, origin="user")
    full = compile_execution_plan(template, samples=samples, raw_paths=list(samples.files.values()))
    assert ("db", "search") in full.synthetic_edges

    scoped_steps, _, _, plan = await adapter._plan_scoped_run(
        steps, [], thread_id=TID, panel="bottom-up", tab_id=None,
        target_step_id="search", scope="to_target", seed_overrides=None,
        specs=TOOL_SPECS, samples=samples)
    assert {s["step_id"] for s in scoped_steps} == {"db", "search"}
    assert plan.run == ("db", "search")
