from dataclasses import replace

import pytest

from tests.runtime.test_dag_runner import TH, _isolated_out, _result, fake_svc, manager, store
from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.runtime.dag_runner import submit_workflow
from topdown_agent.service.specs import TOOL_SPECS, InputRole, OutputDecl
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def make_chain(monkeypatch, tmp_path, outputs):
    common = dict(input_roles=(), param_defs={}, expected_output_patterns=(), auto_fanout_inputs=True,
                  fanout_blocked_by_params=(), reuse_completed_runs=False)
    upstream = replace(TOOL_SPECS["sage"],
                       inputs=(InputRole("spectra", (".mzml",), type="mzml"),
                               InputRole("database", (".fasta",), type="fasta")),
                       outputs=outputs, supported_input_extensions=(".mzml", ".fasta"), **common)
    downstream = replace(TOOL_SPECS["percolator"], inputs=(InputRole("table", (".tsv",), type="file"),),
                         outputs=(), supported_input_extensions=(".tsv",), **common)
    monkeypatch.setitem(TOOL_SPECS, "sage", upstream)
    monkeypatch.setitem(TOOL_SPECS, "percolator", downstream)
    template = validate({"id": "u", "label": "u", "description": "test", "steps": [
        {"step_id": "up", "tool": "sage"}, {"step_id": "down", "tool": "percolator"}],
        "edges": [{"from": "up", "to": "down"}]}, origin="user", specs=TOOL_SPECS)
    mzml, fasta = tmp_path / "A.mzML", tmp_path / "db.fasta"
    mzml.write_text("spectrum")
    fasta.write_text("database")
    return template, mzml, fasta


@pytest.mark.parametrize("outputs, missing", [
    ((), False),
    ((OutputDecl("*.mzML", type="mzml"),), True),
    ((OutputDecl("*.tsv", type="file"),), False),
], ids=["undeclared", "declared-other", "declared-tsv"])
def test_upstream_output_uncertainty_is_not_a_missing_input(monkeypatch, tmp_path, outputs, missing):
    template, mzml, fasta = make_chain(monkeypatch, tmp_path, outputs)
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[str(mzml)],
                                fasta_path=str(fasta), submitting=True)
    issues = [issue for issue in report.errors if issue.code == "MISSING_INPUT" and
              issue.field == "steps.down.inputs.table"]
    assert bool(issues) is missing, report.errors
    if not outputs:
        plan = compile_execution_plan(template, specs=TOOL_SPECS, raw_paths=[str(mzml)],
                                      fasta_given=True, fasta_path=str(fasta))
        assert any(item["step_id"] == "down" and item["role"] == "table"
                   for item in plan.unchecked_inputs), plan.unchecked_inputs


async def test_unknown_upstream_product_is_consumed_by_the_next_step(monkeypatch, tmp_path, manager, fake_svc):
    template, mzml, fasta = make_chain(monkeypatch, tmp_path, ())
    report = preflight_template(template, specs=TOOL_SPECS, raw_paths=[str(mzml)],
                                fasta_path=str(fasta), submitting=True)
    assert not report.errors, report.errors
    product = tmp_path / "up_out.tsv"
    product.write_text("table")
    fake_svc.set("sage", _result("sage", outs=(str(product),)))
    fake_svc.set("percolator", _result("percolator"))
    result = await submit_workflow(manager, template=template, raw_files=[str(mzml)],
                                   fasta_path=str(fasta), output_root=tmp_path, thread_id=TH)
    assert result.ok, [(step.step_id, step.status, step.error) for step in result.steps]
    assert {step.step_id: step.status for step in result.steps} == {"up": "COMPLETED", "down": "COMPLETED"}
    assert str(product) in next(call["inputs"] for call in fake_svc.calls if call["tool"] == "percolator")
