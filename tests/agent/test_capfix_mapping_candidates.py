"""An unknown sample-mapping target names usable steps and the nearest match."""
from __future__ import annotations

import copy

import pytest

from tests.agent.test_edit_workflow import _edit, _tab, adapter, TID  # noqa: F401
from topdown_agent.agent import approval


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong", ["ionquant", "qunat"])
@pytest.mark.parametrize("route", ["tool", "preflight"])
async def test_sample_mapping_error_names_template_steps_and_candidate(adapter, tmp_path, wrong, route):
    loaded = await _edit(adapter, [{"op": "load_template", "template_id": "bottomup-lfq"}])
    assert loaded["ok"], loaded
    tab_id = loaded["data"]["tab_id"]
    before = await _tab(adapter, tab_id)
    for name in ("sampleA", "sampleB"):
        (tmp_path / f"{name}.mzML").write_text("<mzML></mzML>", encoding="utf-8")
    ops = [
        {"op": "propose_samples", "name": "samples", "rows": [
            {"sample_key": n, "file": f"{n}.mzML", "experiment": n} for n in ("sampleA", "sampleB")]},
        {"op": "set_map_over", "step_id": "search", "map_over": "samples"},
        {"op": "set_map_over", "step_id": wrong, "map_over": "samples"},
    ]
    args = {"tab_id": tab_id, "ops": ops}
    if route == "tool":
        refused = await _edit(adapter, ops, tab_id)
        assert not refused["ok"] and refused["error_code"] == "INVALID_OP", refused
        message = refused["message"]
    else:
        pending, refused = await approval.build_edit_workflow_approval(adapter, args, TID, "call-1")
        assert pending is None and refused is not None
        assert refused["error_code"] == "VALIDATION_FAILED", refused
        message = refused["data"]["errors"][0]["message"]
    assert await _tab(adapter, tab_id) == before
    assert "unknown step" in message
    assert "sample-mapping steps" in message
    for sid in ("search", "validate", "report", "quant"):
        assert sid in message
    assert "closest step_id: 'quant'" in message
    assert "ionquant" in message
    corrected = copy.deepcopy(ops)
    corrected[-1]["step_id"] = "quant"
    env = await _edit(adapter, corrected, tab_id)
    assert env["ok"], env
    assert next(s for s in (await _tab(adapter, tab_id))["steps"] if s["step_id"] == "quant")["map_over"] == "samples"
