"""The public run preview must preserve an unchecked input contract."""
from dataclasses import replace

import pytest

from tests.agent.test_edit_workflow import _edit, adapter  # noqa: F401
from topdown_agent.runtime.plan_run import RunPlan
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.asyncio
async def test_preview_reports_missing_roles_as_valid_but_unchecked(adapter, monkeypatch, tmp_path):
    monkeypatch.setitem(TOOL_SPECS, "sage", replace(TOOL_SPECS["sage"], inputs=(), input_roles=()))
    spectrum = tmp_path / "sample.mzML"
    spectrum.write_text("<mzML/>\n")
    report = await adapter.preview_dag_execution(
        [{"step_id": "search", "tool": "sage"}], [], raw_paths=[str(spectrum)])
    assert report["valid"] is True
    assert report["checked"] is False
    assert not report["errors"]
    assert any(w["code"] == "INPUT_ROLES_UNDECLARED" for w in report["warnings"])
    assert report["execution_plan"]["unchecked_inputs"]


def test_unchecked_preview_does_not_invent_a_submission_error():
    plan = RunPlan(execution_plan={"unchecked_inputs": [
        {"step_id": "search", "role": "inputs", "reason": "input slots are not declared"}]})
    report = plan.report()
    assert report["valid"] is True
    assert report["checked"] is False
    assert not report["errors"]
    plan.raise_for_errors()


@pytest.mark.asyncio
async def test_editor_describes_unchecked_inputs_without_claiming_an_error(adapter, monkeypatch):
    monkeypatch.setitem(TOOL_SPECS, "sage", replace(TOOL_SPECS["sage"], inputs=(), input_roles=()))
    result = await _edit(adapter, [{"op": "add_step", "step_id": "search", "tool": "sage"}])
    assert result["ok"]
    assert result["data"]["preflight"]["valid"] is True
    assert result["data"]["preflight"]["checked"] is False
    assert not result["data"]["preflight"]["errors"]
    assert "not fully checked" in result["message"]
    assert "has errors" not in result["message"]
