"""Template validation, preflight, and plan-hash invariance tests for kind=verify steps."""
from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from topdown_agent.runtime.dag_plan import compile_execution_plan
from topdown_agent.runtime.plan_run import RunPlan
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.templates import loader, semantic_preflight
from topdown_agent.templates.models import Template


def _base_doc(verify_step: dict[str, Any], *, edges: list[dict[str, str]] | None = None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "id": "verify-test",
        "label": "Verify Test",
        "description": "Workflow with verify gate.",
        "steps": [
            {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML"}},
            {"step_id": "deconv", "tool": "topfd", "params": {}},
            {
                "step_id": "search",
                "tool": "toppic",
                "params": {},
                "inputs": {"spectra": {"from": "deconv._ms2.msalign"}, "fasta": {"from": "workflow.fasta"}},
            },
            verify_step,
        ],
        "edges": edges if edges is not None else [
            {"from": "convert", "to": "deconv"},
            {"from": "deconv", "to": "search"},
            {"from": "search", "to": "qc"},
        ],
    }


def _valid_verify_step(*, inputs: Any = None, severity: str | None = None) -> dict[str, Any]:
    step: dict[str, Any] = {
        "step_id": "qc",
        "kind": "verify",
        "checks": [
            {"id": "has_tsv", "type": "exists", "of": "search.tsv"},
            {"id": "nonempty_tsv", "type": "nonempty", "of": "search.tsv"},
            {"id": "row_count", "type": "count_range", "of": "search.tsv", "min": 1, "max": 50000},
            {"id": "params_ok", "type": "params_match_plan", "steps": ["deconv", "search"]},
            {
                "id": "tsv_cols", "type": "schema", "of": "search.tsv",
                "format": "tsv", "required_columns": ["Scan(s)", "Peptide"],
            },
        ],
    }
    if inputs is not None:
        step["inputs"] = inputs
    if severity is not None:
        step["severity"] = severity
    return step


def test_load_verify_step_with_dict_and_list_inputs() -> None:
    dict_doc = _base_doc(_valid_verify_step(inputs={"tsv": {"from": "search.tsv"}}))
    tpl_dict = loader.validate(dict_doc, specs=TOOL_SPECS)
    qc_dict = next(s for s in tpl_dict.steps if s.step_id == "qc")
    assert qc_dict.kind == "verify"
    assert qc_dict.tool == "verify"
    assert qc_dict.severity == "block"
    assert len(qc_dict.checks) == 5
    assert [b.source for b in qc_dict.inputs] == ["search.tsv"]

    list_doc = _base_doc(_valid_verify_step(inputs=[{"from": "search.tsv"}], severity="warn"))
    tpl_list = loader.validate(list_doc, specs=TOOL_SPECS)
    qc_list = next(s for s in tpl_list.steps if s.step_id == "qc")
    assert qc_list.kind == "verify"
    assert qc_list.severity == "warn"
    assert [b.source for b in qc_list.inputs] == ["search.tsv"]


@pytest.mark.parametrize(
    ("mutator", "err_fragment"),
    [
        (lambda s: s.__setitem__("kind", "custom"), "kind"),
        (lambda s: s.__setitem__("severity", "critical"), "severity"),
        (lambda s: s.__setitem__("checks", []), "checks"),
        (lambda s: s.pop("checks"), "checks"),
        (lambda s: s["checks"][0].__setitem__("type", "expr"), "type"),
        (lambda s: s["checks"][0].__setitem__("type", "shell"), "type"),
        (lambda s: s["checks"].append({"id": "has_tsv", "type": "exists", "of": "search.tsv"}), "duplicate"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "count_range", "of": "search.tsv", "min": 10, "max": 2}],
        ), "max"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "schema", "of": "search.tsv"}]), "schema"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "/etc/passwd"}]), "selector"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "../outside.tsv"}]), "selector"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "search/sub.tsv"}]), "selector"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "workflow.raw_files"}]), "selector"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "missing_step.tsv"}]), "upstream"),
        (lambda s: s.__setitem__("checks", [{"id": "bad", "type": "exists", "of": "qc.tsv"}]), "upstream"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "exists", "of": "search.tsv", "min_files": 0}],
        ), "min_files"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "count_range", "of": "search.tsv", "unit": "bytes", "min": 1}],
        ), "unit"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "count_range", "of": "search.tsv", "header_lines": 1, "min": 1}],
        ), "unsupported"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "schema", "of": "search.tsv", "columns": ["a"]}],
        ), "unsupported"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "schema", "of": "search.tsv", "format": "xml", "required_columns": ["a"]}],
        ), "format"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "params_match_plan", "steps": ["deconv"], "ignore_keys": ["k"]}],
        ), "unsupported"),
        (lambda s: s.__setitem__(
            "checks", [{"id": "bad", "type": "params_match_plan", "steps": ["unknown"]}],
        ), "upstream"),
    ],
)
def test_reject_invalid_verify_definitions_and_selectors(mutator: Any, err_fragment: str) -> None:
    step = _valid_verify_step(inputs=[{"from": "search.tsv"}])
    mutator(step)
    with pytest.raises(loader.TemplateValidationError) as exc_info:
        loader.validate(_base_doc(step), specs=TOOL_SPECS)
    assert err_fragment.lower() in str(exc_info.value).lower()


def test_reject_downstream_selector_for_verify_step() -> None:
    doc = {
        "schema_version": 1,
        "id": "verify-order",
        "label": "Order check",
        "description": "Reject verify referencing downstream step.",
        "steps": [
            {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML"}},
            {
                "step_id": "qc",
                "kind": "verify",
                "checks": [{"id": "c1", "type": "exists", "of": "deconv._ms2.msalign"}],
            },
            {"step_id": "deconv", "tool": "topfd", "params": {}},
        ],
        "edges": [
            {"from": "convert", "to": "qc"},
            {"from": "qc", "to": "deconv"},
        ],
    }
    with pytest.raises(loader.TemplateValidationError):
        loader.validate(doc, specs=TOOL_SPECS)


def test_preflight_passes_for_verify_template() -> None:
    doc = _base_doc(_valid_verify_step(inputs=[{"from": "search.tsv"}]))
    tpl: Template = loader.validate(doc, specs=TOOL_SPECS)

    report = semantic_preflight.preflight_template(
        tpl,
        raw_paths=["/data/sample1.raw"],
        fasta_path="/data/db.fasta",
        specs=TOOL_SPECS,
        unavailable={"verify": {"reason": "should not be queried"}},
    )
    assert not any(issue.step_id == "qc" for issue in report.errors), report.errors

    exec_plan = compile_execution_plan(
        tpl,
        specs=TOOL_SPECS,
        raw_paths=["/data/sample1.raw"],
        fasta_path="/data/db.fasta",
    )
    assert not any(entry.get("step_id") == "qc" for entry in exec_plan.unchecked_inputs), exec_plan.unchecked_inputs


def test_existing_official_templates_unchanged_and_no_verify_metadata_emitted() -> None:
    from topdown_agent.agent import adapter

    official_dir = Path("templates/official")
    for path in sorted(official_dir.glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        tpl = loader.validate(copy.deepcopy(raw), specs=TOOL_SPECS)
        for step in tpl.steps:
            assert step.kind == "tool"
            assert step.checks == ()
            assert step.severity == "block"
        dumped = adapter.template_to_yaml_dict(tpl)
        for sdict in dumped["steps"]:
            assert "kind" not in sdict
            assert "checks" not in sdict
            assert "severity" not in sdict

    topfd_raw = yaml.safe_load((official_dir / "topdown-topfd.yaml").read_text(encoding="utf-8"))
    topfd_tpl = loader.validate(copy.deepcopy(topfd_raw), specs=TOOL_SPECS)
    plan_steps = adapter.template_to_yaml_dict(topfd_tpl)["steps"]
    base_steps = [
        {
            "step_id": s.step_id,
            "tool": s.tool,
            **({"params": dict(s.params)} if s.params else {}),
            **({"inputs": {b.name: b.as_dict() for b in s.inputs}} if s.inputs else {}),
        }
        for s in topfd_tpl.steps
    ]
    kw = {
        "edges": topfd_raw["edges"],
        "raw_paths": ["/a.raw"],
        "fasta_path": "/b.fasta",
        "abs_raws": ["/a.raw"],
        "abs_fasta": "/b.fasta",
        "reused": {},
    }
    p1 = RunPlan(graph=SimpleNamespace(steps=plan_steps, **kw))
    p2 = RunPlan(graph=SimpleNamespace(steps=base_steps, **kw))
    assert p1.plan_hash() == p2.plan_hash()


def test_l3_5_1_design_example_passes_loader_validate() -> None:
    doc = yaml.safe_load(
        """
        schema_version: 1
        id: l3-5-1-example
        label: L3 5.1 Example
        description: Verbatim verify step example from L3-design section 5.1.
        steps:
          - step_id: toppic
            tool: toppic
            params: {}
            inputs:
              spectra: {from: workflow.raw}
              fasta: {from: workflow.fasta}
          - step_id: check_search
            kind: verify
            inputs: [{from: toppic.tsv}]
            checks:
              - {id: out_exists, type: exists, of: toppic.tsv, min_files: 1}
              - {id: out_rows, type: count_range, of: toppic.tsv, unit: rows, header: 1, min: 1}
              - {id: params, type: params_match_plan, steps: [toppic]}
              - {id: cols, type: schema, of: toppic.tsv, format: tsv, required_columns: ["Scan(s)", "Peptide"]}
            severity: block
        edges:
          - {from: toppic, to: check_search}
        """
    )
    tpl = loader.validate(doc, specs=TOOL_SPECS)
    chk_step = next(s for s in tpl.steps if s.step_id == "check_search")
    assert chk_step.kind == "verify"
    assert [c["id"] for c in chk_step.checks] == ["out_exists", "out_rows", "params", "cols"]
    assert chk_step.severity == "block"
