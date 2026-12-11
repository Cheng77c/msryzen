"""Tests for graph_rules/where message placeholder interpolation and real-hook equivalences."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs
from topdown_agent.service.packs.graph import Binding, GraphView, StepView
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template


def _suite_doc(suite_id: str = "gr-msg-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {"linux-64": {"source": "link"}, "win-64": {"source": "link"}},
        "requires_types": ["_formats>=1"],
    }


def _meta_doc(
    tool_id: str,
    *,
    capabilities: list[str] | None = None,
    inputs: list[dict[str, Any]] | None = None,
    outputs: list[dict[str, Any]] | None = None,
    params: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    in_slots = inputs or [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}]
    out_slots = outputs or [{"pattern": "*.tsv", "type": "tsv", "required": True}]
    param_defs = params or [{"name": "threads", "type": "int", "default": 1, "core": True, "min": 1}]
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": tool_id,
        "summary": "Synthetic tool for graph_rules placeholder tests",
        "family": ["convert"],
        "capabilities": capabilities or [],
        "binary": {"program": "demo-bin"},
        "supported_input_extensions": [".mzML"],
        "inputs": in_slots,
        "outputs": out_slots,
        "params": param_defs,
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": in_slots[0]["role"], "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if extra:
        doc.update(extra)
    return doc


def _load_pack_tools(tmp_path: Path, tools: dict[str, dict[str, Any]]) -> dict[str, Any]:
    packs_root = tmp_path / "packs"
    suite_dir = packs_root / "gr-msg-suite" / "1.0.0"
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(), sort_keys=False), encoding="utf-8")
    for tool_id, meta in tools.items():
        tdir = suite_dir / "tools" / tool_id
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64", packs_root=packs_root)


def _merged_specs(extra: dict[str, Any]) -> dict[str, Any]:
    merged = dict(TOOL_SPECS)
    merged.update(extra)
    return merged


def _tpl(
    steps: list[dict[str, Any]],
    edges: list[tuple[str, str]],
    specs: dict[str, Any] | None = None,
) -> Any:
    return validate(
        {
            "id": "synth-gr-msg",
            "label": "Synthetic DAG",
            "description": "Synthetic DAG for graph_rules placeholder tests",
            "steps": steps,
            "edges": [{"from": a, "to": b} for a, b in edges],
        },
        origin="user",
        specs=specs,
    )


class TestPlaceholderValidation:
    @pytest.mark.parametrize(
        "bad_msg",
        [
            "unknown {ghost_var}",
            "positional {0}",
            "auto {}",
            "attr {step.__class__}",
            "index {step[0]}",
            "unclosed {step",
            "dangling step}",
            "huge width {step:>2000000000}",
            "format spec {step:10}",
            "conversion {step!r}",
            "nested field {step:{step.__class__.__name__}}",
            "nested valid {step:{step}}",
        ],
    )
    def test_invalid_placeholder_rejected_at_load_time(self, tmp_path: Path, bad_msg: str) -> None:
        meta = _meta_doc(
            "bad-msg-tool",
            inputs=[
                {
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "where": {"id": "w1", "source": "workflow.raw", "message": bad_msg},
                },
            ],
        )
        with pytest.raises(ToolpackError) as exc_info:
            _load_pack_tools(tmp_path, {"bad-msg-tool": meta})
        err_text = str(exc_info.value)
        assert "inputs[0].where.message" in err_text
        # Ensure nested expressions were never evaluated or leaked into load errors.
        assert "'str'" not in err_text

    def test_invalid_placeholder_in_graph_requires_rejected(self, tmp_path: Path) -> None:
        meta = _meta_doc(
            "bad-gr-tool",
            extra={
                "graph_requires": [
                    {
                        "id": "r1",
                        "ancestor_capability": "psm_search",
                        "message": "needs search ({step:>2000000000})",
                    },
                ],
            },
        )
        with pytest.raises(ToolpackError) as exc_info:
            _load_pack_tools(tmp_path, {"bad-gr-tool": meta})
        assert "graph_requires[0].message" in str(exc_info.value)

    def test_message_templates_helper_reusable_for_dotted_keys_and_rejects_attacks(self) -> None:
        from topdown_agent.service.message_templates import render_template, validate_template

        allowed = frozenset({"step", "context.labeling", "y_masses"})
        assert validate_template("Step {step} ({context.labeling}) {{lit}}", allowed, field_path="p.msg") == []
        rendered = render_template(
            "Step {step} ({context.labeling}) {{lit}}",
            {"step": "s1", "context.labeling": "TMT10", "y_masses": None},
            allowed=allowed,
        )
        assert rendered == "Step s1 (TMT10) {lit}"

        # Substituted values containing braces are never re-evaluated.
        assert render_template("val={y_masses}", {"y_masses": "{step:>9999999}"}, allowed=allowed) == (
            "val={step:>9999999}"
        )

        for bad in (
            "{step:>2000000000}",
            "{step:{step.__class__.__name__}}",
            "{step!r}",
            "{step.__class__}",
            "{context.other}",
        ):
            probs = validate_template(bad, allowed, field_path="param_rules.requires[0].message")
            assert probs
            assert probs[0].startswith("param_rules.requires[0].message:")
            with pytest.raises(ValueError):
                render_template(bad, {"step": "s1"}, allowed=allowed)


class TestPlaceholderInterpolationAndVerbatimBody:
    def test_where_interpolates_role_param_value_count_upstream_without_suffix(self, tmp_path: Path) -> None:
        decl = _load_pack_tools(
            tmp_path,
            {
                "conv": _meta_doc(
                    "conv",
                    capabilities=["format_converter"],
                    outputs=[{"pattern": "*.mzML", "type": "mzml", "required": True}],
                    params=[{"name": "merge", "type": "bool", "default": False, "core": True}],
                    extra={"dag": {"fanout": {"blocked_by_params": ["merge"]}}},
                ),
                "consumer": _meta_doc(
                    "consumer",
                    inputs=[
                        {
                            "role": "spectra",
                            "type": "mzml",
                            "extensions": [".mzML"],
                            "where": {
                                "id": "no_merge",
                                "code": "NO_MERGE",
                                "merged": False,
                                "message": (
                                    "slot={role} step={step} up={upstream} "
                                    "param={param} val={value} n={count} literal={{ok}}"
                                ),
                            },
                        },
                    ],
                ),
            },
        )
        specs = _merged_specs(decl)
        tpl = _tpl(
            [
                {"step_id": "c1", "tool": "conv", "params": {"merge": True}},
                {"step_id": "d1", "tool": "consumer"},
            ],
            [("c1", "d1")],
            specs,
        )
        rep = preflight_template(tpl, raw_paths=["a.raw", "b.raw", "c.raw"], specs=specs)
        hit = next(i for i in rep.errors if i.code == "NO_MERGE")
        assert hit.field == "steps.c1.params.merge"
        assert hit.message == (
            "step 'd1' [no_merge]: slot=spectra step=d1 up=c1 param=merge val=True n=3 literal={ok}"
        )

    def test_graph_requires_interpolates_when_param_value_and_offenders(self, tmp_path: Path) -> None:
        decl = _load_pack_tools(
            tmp_path,
            {
                "up-quant": _meta_doc("up-quant", capabilities=["isobaric_quant_psm"]),
                "sink": _meta_doc(
                    "sink",
                    inputs=[
                        {
                            "role": "psms",
                            "type": "tsv",
                            "extensions": [".tsv"],
                            "where": {
                                "id": "ban_quant",
                                "code": "BAN_QUANT",
                                "not_from_capability": "isobaric_quant_psm",
                                "message": "slot {role} cannot read from {upstream} (all: {offenders})",
                            },
                        },
                    ],
                    params=[{"name": "mod_tag", "type": "str", "default": "", "core": True}],
                    extra={
                        "graph_requires": [
                            {
                                "id": "need_loc",
                                "code": "NEED_LOC",
                                "field": "params.mod_tag",
                                "when": {"param": {"mod_tag": {"in": ["k(114.0429)"]}}},
                                "graph_has": {"capability": "ptm_localization"},
                                "message": "{step}.{param}={value} needs localization across {count} files",
                            },
                        ],
                    },
                ),
            },
        )
        specs = _merged_specs(decl)
        tpl = _tpl(
            [
                {"step_id": "q1", "tool": "up-quant"},
                {"step_id": "s1", "tool": "sink", "params": {"mod_tag": "K(114.0429)"}},
            ],
            [("q1", "s1")],
            specs,
        )
        rep = preflight_template(tpl, raw_paths=["r1.raw", "r2.raw"], specs=specs)
        ban = next(i for i in rep.errors if i.code == "BAN_QUANT")
        assert ban.message == "step 's1' [ban_quant]: slot psms cannot read from q1 (all: q1)"
        loc = next(i for i in rep.errors if i.code == "NEED_LOC")
        assert loc.field == "steps.s1.params.mod_tag"
        assert loc.message == "step 's1' [need_loc]: s1.mod_tag=K(114.0429) needs localization across 2 files"


class TestRealPreflightHookEquivalences:
    def test_equivalence_topfd_preflight_verbatim_body(self, tmp_path: Path) -> None:
        """Equivalence: inputs[].where placeholders reproduce topfd hooks.py::preflight body verbatim."""
        decl = _load_pack_tools(
            tmp_path,
            {
                "decl-deconv": _meta_doc(
                    "decl-deconv",
                    capabilities=["deconvolution"],
                    inputs=[
                        {
                            "role": "spectra",
                            "type": "mzml",
                            "extensions": [".mzML"],
                            "where": {
                                "id": "reject_merged_mzml",
                                "code": "TOPFD_MERGED_RUNS",
                                "merged": False,
                                "message": (
                                    "步骤 {upstream_step} 开启了合并（{param}），会把 {count} 个原始文件合成一个 mzML，"
                                    "而 {step}（TopFD）不支持这样的输入，运行时会崩溃。"
                                    "请关闭 {upstream_step} 的合并，让每个原始文件分别处理"
                                ),
                            },
                        },
                    ],
                ),
            },
        )
        specs = _merged_specs(decl)
        raws = ["a.raw", "b.raw"]
        old_tpl = _tpl(
            [
                {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML", "merge": True}},
                {"step_id": "deconv", "tool": "topfd"},
            ],
            [("convert", "deconv")],
            specs,
        )
        new_tpl = _tpl(
            [
                {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML", "merge": True}},
                {"step_id": "deconv", "tool": "decl-deconv"},
            ],
            [("convert", "deconv")],
            specs,
        )
        old_rep = preflight_template(old_tpl, raw_paths=raws, specs=specs)
        new_rep = preflight_template(new_tpl, raw_paths=raws, specs=specs)
        old_issue = next(i for i in old_rep.errors if i.code == "TOPFD_MERGED_RUNS")
        new_issue = next(i for i in new_rep.errors if i.code == "TOPFD_MERGED_RUNS")

        expected_body = (
            "步骤 convert 开启了合并（merge），会把 2 个原始文件合成一个 mzML，"
            "而 deconv（TopFD）不支持这样的输入，运行时会崩溃。"
            "请关闭 convert 的合并，让每个原始文件分别处理"
        )

        assert new_issue.code == old_issue.code
        assert new_issue.field == old_issue.field == "steps.convert.params.merge"
        assert old_issue.message == f"step 'deconv' [TOPFD_MERGED_RUNS]: {expected_body}"
        assert new_issue.message == f"step 'deconv' [reject_merged_mzml]: {expected_body}"

    def test_equivalence_philosopher_report_preflight_verbatim_body(self, tmp_path: Path) -> None:
        """Equivalence: inputs[].where.upstream placeholders reproduce philosopher-report preflight body verbatim."""
        decl = _load_pack_tools(
            tmp_path,
            {
                "decl-report": _meta_doc(
                    "decl-report",
                    capabilities=["sample_grouped_report"],
                    inputs=[
                        {
                            "role": "psms",
                            "type": "pepxml",
                            "extensions": [".pepXML", ".pep.xml"],
                            "where": {
                                "id": "experiments_need_per_run",
                                "code": "EXPERIMENTS_NEED_PER_RUN_PSMS",
                                "when": {"param": {"experiments": {"truthy": True}}},
                                "upstream": {
                                    "scope": "ancestor",
                                    "capability": "psm_validation",
                                    "param": {"combine": False},
                                    "match": "all",
                                    "allow_empty": True,
                                },
                                "message": (
                                    "{step}.experiments groups runs into experiments, but {ancestor} combine=true "
                                    "merges every run into one pepXML; set {ancestor}.combine=false, or clear "
                                    "{step}.experiments to report a single experiment"
                                ),
                            },
                        },
                    ],
                    params=[{"name": "experiments", "type": "str_list", "default": [], "core": True}],
                ),
            },
        )
        specs = _merged_specs(decl)
        old_tpl = _tpl(
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "validate", "tool": "peptideprophet", "params": {"combine": True}},
                {"step_id": "report", "tool": "philosopher-report", "params": {"experiments": ["*"]}},
            ],
            [("search", "validate"), ("validate", "report")],
            specs,
        )
        new_tpl = _tpl(
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "validate", "tool": "peptideprophet", "params": {"combine": True}},
                {"step_id": "report", "tool": "decl-report", "params": {"experiments": ["*"]}},
            ],
            [("search", "validate"), ("validate", "report")],
            specs,
        )
        old_rep = preflight_template(old_tpl, specs=specs)
        new_rep = preflight_template(new_tpl, specs=specs)
        old_issue = next(i for i in old_rep.errors if i.code == "EXPERIMENTS_NEED_PER_RUN_PSMS")
        new_issue = next(i for i in new_rep.errors if i.code == "EXPERIMENTS_NEED_PER_RUN_PSMS")

        expected_body = (
            "report.experiments groups runs into experiments, but validate combine=true "
            "merges every run into one pepXML; set validate.combine=false, or clear "
            "report.experiments to report a single experiment"
        )
        assert new_issue.code == old_issue.code
        assert new_issue.field == old_issue.field == "steps.validate.params.combine"
        assert old_issue.message == f"step 'report' [experiments_need_per_run]: {expected_body}"
        assert new_issue.message == f"step 'report' [experiments_need_per_run]: {expected_body}"

    def test_equivalence_msfragger_preflight_direct_hook_call(self, tmp_path: Path) -> None:
        """Equivalence: graph_requires {step} placeholder matches msfragger-closed preflight hook body verbatim."""
        from topdown_agent.service.graph_rules import evaluate_step

        decl = _load_pack_tools(
            tmp_path,
            {
                "decl-search": _meta_doc(
                    "decl-search",
                    capabilities=["psm_search"],
                    inputs=[
                        {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                        {"role": "database", "type": "fasta", "extensions": [".fasta"]},
                    ],
                    extra={
                        "graph_requires": [
                            {
                                "id": "require_typed_spectra",
                                "code": "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA",
                                "field": "inputs",
                                "when": {"parent_capability": "decoy_database_producer"},
                                "input_binding": {
                                    "exclude_roles": ["database"],
                                    "required": True,
                                    "not_from_capability": "decoy_database_producer",
                                },
                                "message": (
                                    "an explicit database → MSFragger dependency requires a "
                                    "typed spectra binding (for example workflow.raw or convert.mzML): "
                                    "add bind_input(step_id='{step}', role='spectra', "
                                    "source='workflow.raw') on the search step itself; the decoy step "
                                    "takes only the FASTA"
                                ),
                            },
                        ],
                    },
                ),
            },
        )
        decoy_step = StepView("decoy", {}, {}, ("decoy_database_producer",), (), False)
        search_step = StepView(
            "search", {}, {}, ("psm_search",), (Binding("database", "decoy.fasta", "decoy"),), False,
        )
        graph = GraphView({"decoy": decoy_step, "search": search_step}, (("decoy", "search"),))

        builtin_issues = evaluate_step(TOOL_SPECS["msfragger-closed"], search_step, graph)
        new_issues = evaluate_step(decl["decl-search"], search_step, graph)
        assert len(builtin_issues) == 1 and len(new_issues) == 1
        assert new_issues[0].code == builtin_issues[0].code == "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA"
        assert new_issues[0].field == builtin_issues[0].field == "steps.search.inputs"
        assert new_issues[0].message == builtin_issues[0].message
