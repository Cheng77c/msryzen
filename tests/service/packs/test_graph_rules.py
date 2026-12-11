"""Tests for declarative inputs.<role>.where and graph_requires rules."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from topdown_agent.service import packs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError
from topdown_agent.templates.loader import validate
from topdown_agent.templates.semantic_preflight import preflight_template

RAWS = ("/data/a.raw", "/data/b.raw")


def _suite_doc(suite_id: str = "rules-suite", version: str = "1.0.0") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "id": suite_id,
        "version": version,
        "pack_rev": 1,
        "license": {"spdx": "MIT", "redistributable": True},
        "platforms": {
            "linux-64": {"source": "link"},
            "win-64": {"source": "link"},
        },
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
    doc: dict[str, Any] = {
        "id": tool_id,
        "label": tool_id,
        "summary": f"Synthetic tool {tool_id}",
        "family": ["top-down", "convert"],
        "binary": {"program": f"{tool_id}-bin"},
        "supported_input_extensions": [".mzML", ".tsv", ".pepXML", ".fasta"],
        "inputs": inputs or [{"role": "spectra", "type": "mzml", "extensions": [".mzML"]}],
        "outputs": outputs or [{"pattern": "out.tsv", "type": "tsv", "required": True}],
        "params": params or [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1},
        ],
        "run": {
            "form": "command",
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "spectra", "extensions": [".mzML"]}],
                "output": {"name": "out.tsv"},
            },
        },
    }
    if capabilities:
        doc["capabilities"] = capabilities
    if extra:
        doc.update(extra)
    return doc


def _load_pack_tools(tmp_path: Path, tools: dict[str, dict[str, Any]], suite_id: str = "rules-suite") -> dict[str, Any]:
    suite_dir = tmp_path / suite_id / "1.0.0"
    suite_dir.mkdir(parents=True, exist_ok=True)
    (suite_dir / "suite.yml").write_text(yaml.safe_dump(_suite_doc(suite_id), sort_keys=False), encoding="utf-8")
    for tid, meta in tools.items():
        tdir = suite_dir / "tools" / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "meta.yml").write_text(yaml.safe_dump(meta, sort_keys=False), encoding="utf-8")
    return packs.load_builtin(tmp_path, platform="linux-64")


def _tpl(steps: list[dict[str, Any]], edges: list[tuple[str, str]], specs: dict[str, Any] | None = None) -> Any:
    return validate(
        {
            "id": "synth-dag",
            "label": "Synthetic DAG",
            "description": "Synthetic DAG for graph rule tests",
            "steps": steps,
            "edges": [{"from": a, "to": b} for a, b in edges],
        },
        origin="user",
        specs=specs,
    )


def _error_codes(report: Any) -> set[str]:
    return {issue.code for issue in report.errors}


def _merged_specs(extra: dict[str, Any]) -> dict[str, Any]:
    return {**TOOL_SPECS, **extra}


# ---------------------------------------------------------------------------
# Schema validation at load time


@pytest.mark.parametrize(
    ("meta_extra", "expected_match"),
    [
        (
            {
                "inputs": [{
                    "role": "spectra", "type": "mzml", "extensions": [".mzML"],
                    "where": {"not_from_capability": "bogus_cap"},
                }],
            },
            "bogus_cap",
        ),
        (
            {
                "inputs": [{
                    "role": "psms", "type": "pepxml", "extensions": [".pepXML"],
                    "where": {"upstream": {"capability": "no_such_cap", "match": "all"}},
                }],
            },
            "no_such_cap",
        ),
        ({"graph_requires": [{"ancestor_capability": "unknown_cap"}]}, "unknown_cap"),
        ({"graph_requires": [{"ancestor": {"capability": "unknown_cap", "match": "any"}}]}, "unknown_cap"),
        ({"graph_requires": [{"parent": {"capability": "unknown_cap", "match": "none"}}]}, "unknown_cap"),
        ({"graph_requires": [{"graph_has": {"capability": "unknown_cap"}}]}, "unknown_cap"),
        (
            {
                "graph_requires": [{
                    "ancestor_mods": {"contains_mass": 229.16, "capability": "unknown_cap", "match": "any"},
                }],
            },
            "unknown_cap",
        ),
        (
            {
                "graph_requires": [{
                    "when": {"ancestor_capability": "unknown_cap"},
                    "graph_has": {"capability": "psm_search"},
                }],
            },
            "unknown_cap",
        ),
        (
            {
                "graph_requires": [{
                    "when": {"parent_capability": "unknown_cap"},
                    "graph_has": {"capability": "psm_search"},
                }],
            },
            "unknown_cap",
        ),
        (
            {"graph_requires": [{"input_binding": {"not_from_capability": "unknown_cap"}}]},
            "unknown_cap",
        ),
        (
            {
                "graph_requires": [{
                    "any_of": [
                        {"graph_has": {"capability": "unknown_cap"}},
                        {"graph_has": {"capability": "psm_search"}},
                    ],
                }],
            },
            "unknown_cap",
        ),
    ],
)
def test_unknown_capability_rejected_at_load_time(
    tmp_path: Path,
    meta_extra: dict[str, Any],
    expected_match: str,
) -> None:
    """Unknown capability names anywhere in where or graph_requires must fail pack loading."""
    meta = _meta_doc("bad-cap-tool", extra=meta_extra)
    with pytest.raises(ToolpackError, match=expected_match):
        _load_pack_tools(tmp_path, {"bad-cap-tool": meta})


@pytest.mark.parametrize(
    "meta_extra",
    [
        {"graph_requires": [{"ancestor": {"capability": "psm_search"}}]},
        {"graph_requires": [{"parent": {"capability": "psm_validation"}}]},
        {"graph_requires": [{"ancestor_mods": {"contains_mass": 229.1629}}]},
        {
            "inputs": [{
                "role": "psms", "type": "pepxml", "extensions": [".pepXML"],
                "where": {"upstream": {"capability": "psm_validation"}},
            }],
        },
        {"inputs": [{"role": "spectra", "type": "mzml", "extensions": [".mzML"], "where": {}}]},
        {"graph_requires": [{"ancestor_capability": "psm_search", "graph_has": {"capability": "ptm_localization"}}]},
        {"graph_requires": [{"any_of": [{"graph_has": {"capability": "ptm_localization"}}]}]},
        {"graph_requires": [{"graph_has": {"capability": "psm_search"}, "unknown_rule_key": True}]},
    ],
)
def test_malformed_where_or_graph_requires_rejected_at_load_time(
    tmp_path: Path,
    meta_extra: dict[str, Any],
) -> None:
    """Missing explicit match quantifier, empty where, multi-clause rules, and unknown keys fail closed."""
    meta = _meta_doc("bad-shape-tool", extra=meta_extra)
    with pytest.raises(ToolpackError):
        _load_pack_tools(tmp_path, {"bad-shape-tool": meta})


# ---------------------------------------------------------------------------
# Equivalence tests for all 6 graph-level preflight hooks


def test_equivalence_hook1_topfd_merged_mzml(tmp_path: Path) -> None:
    """Equivalence #1: inputs.spectra.where.merged=false matches topfd preflight hook."""
    decl_specs = _load_pack_tools(
        tmp_path,
        {
            "decl-deconv": _meta_doc(
                "decl-deconv",
                capabilities=["deconvolution"],
                inputs=[{
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "where": {
                        "id": "reject_merged_mzml",
                        "code": "TOPFD_MERGED_RUNS",
                        "merged": False,
                        "message": "merged mzML input is not supported",
                    },
                }],
            ),
        },
    )
    specs = _merged_specs(decl_specs)

    for merge, raws, reused in [
        (True, RAWS, ()),
        (False, RAWS, ()),
        (True, ("/data/a.raw",), ()),
        (True, RAWS, ("deconv",)),
    ]:
        old_tpl = _tpl(
            [
                {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML", "merge": merge}},
                {"step_id": "deconv", "tool": "topfd"},
            ],
            [("convert", "deconv")],
        )
        new_tpl = _tpl(
            [
                {"step_id": "convert", "tool": "msconvert", "params": {"output_format": "mzML", "merge": merge}},
                {"step_id": "deconv", "tool": "decl-deconv"},
            ],
            [("convert", "deconv")],
            specs,
        )
        old_rep = preflight_template(old_tpl, raw_paths=raws, reused=reused, specs=specs)
        new_rep = preflight_template(new_tpl, raw_paths=raws, reused=reused, specs=specs)

        old_hits = [i for i in old_rep.errors if i.code == "TOPFD_MERGED_RUNS"]
        new_hits = [i for i in new_rep.errors if i.code == "TOPFD_MERGED_RUNS"]
        assert bool(old_hits) is bool(new_hits)
        if old_hits:
            assert new_hits[0].field == old_hits[0].field == "steps.convert.params.merge"
            assert "deconv" in new_hits[0].message and "reject_merged_mzml" in new_hits[0].message


def test_equivalence_hook2_philosopher_report_combine(tmp_path: Path) -> None:
    """Equivalence #2: inputs.psms.where.upstream matches philosopher-report combine preflight hook."""
    decl_specs = _load_pack_tools(
        tmp_path,
        {
            "decl-report": _meta_doc(
                "decl-report",
                capabilities=["sample_grouped_report"],
                inputs=[{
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
                        "message": "experiments require per-run validated PSMs (combine=false)",
                    },
                }],
                params=[
                    {"name": "experiments", "type": "str_list", "default": [], "core": True},
                ],
            ),
        },
    )
    specs = _merged_specs(decl_specs)

    for combine_params, experiments in [
        ({"combine": True}, ["*"]),
        ({}, ["*"]),
        ({"combine": False}, ["*"]),
        ({"combine": True}, []),
    ]:
        old_tpl = _tpl(
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "validate", "tool": "peptideprophet", "params": combine_params},
                {"step_id": "report", "tool": "philosopher-report", "params": {"experiments": experiments}},
            ],
            [("search", "validate"), ("validate", "report")],
        )
        new_tpl = _tpl(
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "validate", "tool": "peptideprophet", "params": combine_params},
                {"step_id": "report", "tool": "decl-report", "params": {"experiments": experiments}},
            ],
            [("search", "validate"), ("validate", "report")],
            specs,
        )
        old_rep = preflight_template(old_tpl, specs=specs)
        new_rep = preflight_template(new_tpl, specs=specs)
        old_hits = [i for i in old_rep.errors if i.code == "EXPERIMENTS_NEED_PER_RUN_PSMS"]
        new_hits = [i for i in new_rep.errors if i.code == "EXPERIMENTS_NEED_PER_RUN_PSMS"]
        assert bool(old_hits) is bool(new_hits)
        if old_hits:
            assert [i.field for i in new_hits] == [i.field for i in old_hits] == ["steps.validate.params.combine"]


def test_equivalence_hook3_percolator_to_pepxml_ancestors(tmp_path: Path) -> None:
    """Equivalence #3: graph_requires ancestor rules match percolator-to-pepxml preflight hook."""
    decl_specs = _load_pack_tools(
        tmp_path,
        {
            "decl-p2p": _meta_doc(
                "decl-p2p",
                inputs=[{"role": "percolator_psms", "type": "percolator_tsv", "extensions": [".tsv"]}],
                extra={
                    "graph_requires": [
                        {
                            "id": "require_search",
                            "code": "MISSING_SEARCH_ANCESTOR",
                            "ancestor": {"capability": "psm_search", "match": "any"},
                            "message": "requires an upstream psm_search step",
                        },
                        {
                            "id": "require_spectra",
                            "code": "MISSING_SPECTRA_ANCESTOR",
                            "ancestor": {"capability": "spectra_producer", "match": "any"},
                            "message": "requires an upstream spectra_producer step",
                        },
                    ],
                },
            ),
        },
    )
    specs = _merged_specs(decl_specs)
    target_codes = {"MISSING_SEARCH_ANCESTOR", "MISSING_SPECTRA_ANCESTOR"}

    cases = [
        (
            [
                {"step_id": "convert", "tool": "msconvert"},
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "rescore", "tool": "percolator"},
            ],
            [("convert", "search"), ("search", "rescore"), ("rescore", "conv_psm")],
        ),
        (
            [{"step_id": "rescore", "tool": "percolator"}],
            [("rescore", "conv_psm")],
        ),
        (
            [
                {"step_id": "search", "tool": "msfragger-closed"},
                {"step_id": "rescore", "tool": "percolator"},
            ],
            [("search", "rescore"), ("rescore", "conv_psm")],
        ),
    ]
    for prefix_steps, edges in cases:
        old_tpl = _tpl([*prefix_steps, {"step_id": "conv_psm", "tool": "percolator-to-pepxml"}], edges, specs)
        new_tpl = _tpl([*prefix_steps, {"step_id": "conv_psm", "tool": "decl-p2p"}], edges, specs)
        old_codes = _error_codes(preflight_template(old_tpl, specs=specs)) & target_codes
        new_codes = _error_codes(preflight_template(new_tpl, specs=specs)) & target_codes
        assert new_codes == old_codes


def _tmt_decl_meta() -> dict[str, Any]:
    return _meta_doc(
        "decl-tmt",
        capabilities=["isobaric_integration"],
        inputs=[{
            "role": "psms",
            "type": "psm_tsv.quant",
            "extensions": [".tsv"],
            "where": {
                "id": "forbid_sample_column_quant",
                "code": "LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE",
                "not_from_capability": "isobaric_quant_psm",
                "late": True,
                "message": "direct parent with isobaric_quant_psm is incompatible",
            },
        }],
        params=[{"name": "mod_tag", "type": "str", "default": "", "core": True}],
        extra={
            "graph_requires": [{
                "id": "site_quant_localization",
                "code": "SITE_QUANT_REQUIRES_LOCALIZATION",
                "field": "params.mod_tag",
                "late": True,
                "when": {"param": {"mod_tag": {"in": ["k(114.0429)", "k(114.04293)"]}}},
                "any_of": [
                    {"graph_has": {"capability": "ptm_localization"}},
                    {
                        "ancestor_mods": {
                            "capability": "psm_search",
                            "scope": "graph",
                            "contains_mass": -115.12,
                            "tolerance": 0.01,
                            "match": "any",
                        },
                    },
                ],
                "message": "site-level quantification requires ptm_localization or -115.12 mod",
            }],
        },
    )


def test_equivalence_hook4_tmtintegrator_parent_and_localization(tmp_path: Path) -> None:
    """Equivalence #4: where + any_of(graph_has, ancestor_mods) match tmtintegrator preflight hook."""
    specs = _merged_specs(_load_pack_tools(tmp_path, {"decl-tmt": _tmt_decl_meta()}))
    target_codes = {"LABELQUANT_TMTINTEGRATOR_INCOMPATIBLE", "SITE_QUANT_REQUIRES_LOCALIZATION"}

    cases = [
        (
            [
                {"step_id": "report", "tool": "philosopher-report"},
                {"step_id": "lq", "tool": "labelquant"},
            ],
            [("report", "lq"), ("lq", "quant")],
            {},
        ),
        (
            [
                {"step_id": "report", "tool": "philosopher-report"},
                {"step_id": "iq", "tool": "ionquant"},
            ],
            [("report", "iq"), ("iq", "quant")],
            {"mod_tag": "K(114.0429)"},
        ),
        (
            [
                {"step_id": "loc", "tool": "ptmprophet"},
                {"step_id": "report", "tool": "philosopher-report"},
                {"step_id": "iq", "tool": "ionquant"},
            ],
            [("loc", "report"), ("report", "iq"), ("iq", "quant")],
            {"mod_tag": "K(114.0429)"},
        ),
        (
            [
                {
                    "step_id": "search",
                    "tool": "msfragger-closed",
                    "params": {"variable_mods": "15.9949 M 3; -115.12 K 1"},
                },
                {"step_id": "report", "tool": "philosopher-report"},
                {"step_id": "iq", "tool": "ionquant"},
            ],
            [("search", "report"), ("report", "iq"), ("iq", "quant")],
            {"mod_tag": "K(114.0429)"},
        ),
    ]
    for prefix_steps, edges, tmt_params in cases:
        old_step = {"step_id": "quant", "tool": "tmtintegrator", "params": tmt_params}
        new_step = {"step_id": "quant", "tool": "decl-tmt", "params": tmt_params}
        old_codes = _error_codes(preflight_template(_tpl([*prefix_steps, old_step], edges, specs), specs=specs))
        new_codes = _error_codes(preflight_template(_tpl([*prefix_steps, new_step], edges, specs), specs=specs))
        assert (new_codes & target_codes) == (old_codes & target_codes)


def test_equivalence_hook5_diann_raw_bypass(tmp_path: Path) -> None:
    """Equivalence #5: graph_requires input_binding matches diann raw-bypass preflight hook."""
    decl_specs = _load_pack_tools(
        tmp_path,
        {
            "decl-dia": _meta_doc(
                "decl-dia",
                inputs=[
                    {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                    {"role": "library", "type": "speclib_tsv", "extensions": [".tsv"], "optional": True},
                ],
                extra={
                    "graph_requires": [{
                        "id": "raw_bypass_after_speclib",
                        "code": "DIANN_RAW_BYPASS_REQUIRED",
                        "field": "inputs",
                        "when": {"ancestor_capability": "spectral_library_builder"},
                        "input_binding": {"source": "workflow.raw"},
                        "message": "after spectral_library_builder, spectra must bind from workflow.raw",
                    }],
                },
            ),
        },
    )
    specs = _merged_specs(decl_specs)

    cases = [
        ([{"step_id": "library", "tool": "easypqp"}], [("library", "quant")], {}),
        (
            [{"step_id": "library", "tool": "easypqp"}],
            [("library", "quant")],
            {"spectra": {"from": "workflow.raw"}},
        ),
        ([], [], {}),
    ]
    for prefix_steps, edges, inputs in cases:
        old_step: dict[str, Any] = {"step_id": "quant", "tool": "diann"}
        new_step: dict[str, Any] = {"step_id": "quant", "tool": "decl-dia"}
        if inputs:
            old_step["inputs"] = inputs
            new_step["inputs"] = inputs
        old_codes = _error_codes(preflight_template(_tpl([*prefix_steps, old_step], edges, specs), specs=specs))
        new_codes = _error_codes(preflight_template(_tpl([*prefix_steps, new_step], edges, specs), specs=specs))
        assert ("DIANN_RAW_BYPASS_REQUIRED" in new_codes) is ("DIANN_RAW_BYPASS_REQUIRED" in old_codes)


def test_equivalence_hook6_msfragger_database_edge_spectra(tmp_path: Path) -> None:
    """Equivalence #6: graph_requires input_binding matches msfragger-closed database-edge hook."""
    decl_specs = _load_pack_tools(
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
                    "graph_requires": [{
                        "id": "db_edge_typed_spectra",
                        "code": "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA",
                        "field": "inputs",
                        "when": {"parent_capability": "decoy_database_producer"},
                        "input_binding": {
                            "exclude_roles": ["database"],
                            "required": True,
                            "not_from_capability": "decoy_database_producer",
                        },
                        "message": "explicit decoy_database_producer parent requires typed spectra binding",
                    }],
                },
            ),
        },
    )
    specs = _merged_specs(decl_specs)
    db_step = {
        "step_id": "database",
        "tool": "philosopher-database",
        "inputs": {"database": {"from": "workflow.fasta"}},
    }

    cases = [
        ([db_step], [("database", "search")], {}),
        ([db_step], [("database", "search")], {"database": {"from": "database"}}),
        ([db_step], [("database", "search")], {"spectra": {"from": "database"}}),
        ([db_step], [("database", "search")], {"database": {"from": "database"}, "spectra": {"from": "workflow.raw"}}),
        ([], [], {}),
    ]
    for prefix_steps, edges, inputs in cases:
        old_step: dict[str, Any] = {"step_id": "search", "tool": "msfragger-closed"}
        new_step: dict[str, Any] = {"step_id": "search", "tool": "decl-search"}
        if inputs:
            old_step["inputs"] = inputs
            new_step["inputs"] = inputs
        old_codes = _error_codes(preflight_template(_tpl([*prefix_steps, old_step], edges, specs), specs=specs))
        new_codes = _error_codes(preflight_template(_tpl([*prefix_steps, new_step], edges, specs), specs=specs))
        assert ("DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" in new_codes) is (
            "DATABASE_EDGE_REQUIRES_TYPED_SPECTRA" in old_codes
        )


# ---------------------------------------------------------------------------
# Attack & boundary tests


def test_multi_parent_any_vs_all_explicit_quantifier(tmp_path: Path) -> None:
    """Multi-parent DAG distinguishes match=any from match=all on both params and mods."""
    pack_specs = _load_pack_tools(
        tmp_path,
        {
            "val-tool": _meta_doc(
                "val-tool",
                capabilities=["psm_validation"],
                inputs=[{"role": "psms", "type": "pepxml", "extensions": [".pepXML"]}],
                outputs=[{"pattern": "*.pep.xml", "type": "pepxml.interact", "required": True}],
                params=[{"name": "combine", "type": "bool", "default": True, "core": True}],
            ),
            "search-tool": _meta_doc(
                "search-tool",
                capabilities=["psm_search"],
                outputs=[{"pattern": "*.pepXML", "type": "pepxml", "required": True}],
                params=[{"name": "variable_mods", "type": "str", "default": "", "core": True}],
            ),
            "sink-any": _meta_doc(
                "sink-any",
                inputs=[{"role": "psms", "type": "pepxml", "extensions": [".pepXML", ".pep.xml"]}],
                extra={
                    "graph_requires": [
                        {
                            "id": "any_uncombined",
                            "code": "NEED_UNCOMBINED",
                            "ancestor": {"capability": "psm_validation", "param": {"combine": False}, "match": "any"},
                        },
                        {
                            "id": "any_tmt_mod",
                            "code": "NEED_TMT_MOD",
                            "ancestor_mods": {"contains_mass": 229.1629, "tolerance": 0.01, "match": "any"},
                        },
                    ],
                },
            ),
            "sink-all": _meta_doc(
                "sink-all",
                inputs=[{"role": "psms", "type": "pepxml", "extensions": [".pepXML", ".pep.xml"]}],
                extra={
                    "graph_requires": [
                        {
                            "id": "all_uncombined",
                            "code": "NEED_ALL_UNCOMBINED",
                            "ancestor": {"capability": "psm_validation", "param": {"combine": False}, "match": "all"},
                        },
                        {
                            "id": "all_tmt_mod",
                            "code": "NEED_ALL_TMT_MOD",
                            "ancestor_mods": {"contains_mass": 229.1629, "tolerance": 0.01, "match": "all"},
                        },
                    ],
                },
            ),
        },
    )
    specs = _merged_specs(pack_specs)
    parents = [
        {"step_id": "s1", "tool": "search-tool", "params": {"variable_mods": "229.16293 K 2"}},
        {"step_id": "s2", "tool": "search-tool", "params": {"variable_mods": "15.9949 M 3"}},
        {"step_id": "v1", "tool": "val-tool", "params": {"combine": False}},
        {"step_id": "v2", "tool": "val-tool", "params": {"combine": True}},
    ]
    edges = [("s1", "v1"), ("s2", "v2"), ("v1", "sink"), ("v2", "sink")]

    any_tpl = _tpl([*parents, {"step_id": "sink", "tool": "sink-any"}], edges, specs)
    any_report = preflight_template(any_tpl, specs=specs)
    assert not ({"NEED_UNCOMBINED", "NEED_TMT_MOD"} & _error_codes(any_report))

    all_tpl = _tpl([*parents, {"step_id": "sink", "tool": "sink-all"}], edges, specs)
    all_report = preflight_template(all_tpl, specs=specs)
    assert {"NEED_ALL_UNCOMBINED", "NEED_ALL_TMT_MOD"} <= _error_codes(all_report)
    uncombined_err = next(i for i in all_report.errors if i.code == "NEED_ALL_UNCOMBINED")
    assert uncombined_err.field == "steps.v2.params.combine"
    assert "sink" in uncombined_err.message and "all_uncombined" in uncombined_err.message
    mod_err = next(i for i in all_report.errors if i.code == "NEED_ALL_TMT_MOD")
    assert "sink" in mod_err.message and "all_tmt_mod" in mod_err.message and "s2" in mod_err.message


def test_optional_input_unbound_does_not_fail_where(tmp_path: Path) -> None:
    """An optional input slot with a where constraint is skipped when unbound, and checked when bound."""
    pack_specs = _load_pack_tools(
        tmp_path,
        {
            "conv-tool": _meta_doc(
                "conv-tool",
                capabilities=["format_converter"],
                outputs=[{"pattern": "*.mzML", "type": "mzml", "required": True}],
            ),
            "val-tool": _meta_doc(
                "val-tool",
                capabilities=["psm_validation"],
                outputs=[{"pattern": "*.pep.xml", "type": "pepxml.interact", "required": True}],
                params=[{"name": "combine", "type": "bool", "default": True, "core": True}],
            ),
            "consumer": _meta_doc(
                "consumer",
                inputs=[
                    {"role": "spectra", "type": "mzml", "extensions": [".mzML"]},
                    {
                        "role": "opt_psms",
                        "type": "pepxml",
                        "extensions": [".pepXML", ".pep.xml"],
                        "optional": True,
                        "where": {
                            "id": "opt_psms_uncombined",
                            "code": "OPT_PSMS_COMBINED",
                            "upstream": {
                                "capability": "psm_validation",
                                "param": {"combine": False},
                                "match": "all",
                            },
                        },
                    },
                ],
            ),
        },
    )
    specs = _merged_specs(pack_specs)

    # Unbound: no parents at all
    alone = preflight_template(_tpl([{"step_id": "c", "tool": "consumer"}], [], specs), specs=specs)
    assert "OPT_PSMS_COMBINED" not in _error_codes(alone)

    # Unbound: parent produces mzml only, not pepxml
    with_mzml = preflight_template(
        _tpl([{"step_id": "conv", "tool": "conv-tool"}, {"step_id": "c", "tool": "consumer"}], [("conv", "c")], specs),
        specs=specs,
    )
    assert "OPT_PSMS_COMBINED" not in _error_codes(with_mzml)

    # Connected via explicit binding to violating parent: must fail
    bound_bad = preflight_template(
        _tpl(
            [
                {"step_id": "val", "tool": "val-tool", "params": {"combine": True}},
                {"step_id": "c", "tool": "consumer", "inputs": {"opt_psms": {"from": "val"}}},
            ],
            [("val", "c")],
            specs,
        ),
        specs=specs,
    )
    assert "OPT_PSMS_COMBINED" in _error_codes(bound_bad)


def test_broken_ancestor_chain_fails_ancestor_and_mod_rules(tmp_path: Path) -> None:
    """When an intermediate step is excluded so the edge chain breaks, ancestor rules must fail."""
    pack_specs = _load_pack_tools(
        tmp_path,
        {
            "src-search": _meta_doc(
                "src-search",
                capabilities=["psm_search"],
                params=[{"name": "variable_mods", "type": "str", "default": "229.16293 K 2", "core": True}],
            ),
            "mid-step": _meta_doc(
                "mid-step",
                inputs=[{"role": "data", "type": "tsv", "extensions": [".tsv"]}],
            ),
            "leaf-step": _meta_doc(
                "leaf-step",
                inputs=[{"role": "data", "type": "tsv", "extensions": [".tsv"]}],
                extra={
                    "graph_requires": [
                        {
                            "id": "need_search_anc",
                            "code": "BROKEN_SEARCH_ANC",
                            "ancestor": {"capability": "psm_search", "match": "any"},
                        },
                        {
                            "id": "need_tmt_anc_mod",
                            "code": "BROKEN_MOD_ANC",
                            "ancestor_mods": {"contains_mass": 229.1629, "tolerance": 0.01, "match": "any"},
                        },
                    ],
                },
            ),
        },
    )
    specs = _merged_specs(pack_specs)

    connected = preflight_template(
        _tpl(
            [
                {"step_id": "s", "tool": "src-search"},
                {"step_id": "m", "tool": "mid-step"},
                {"step_id": "leaf", "tool": "leaf-step"},
            ],
            [("s", "m"), ("m", "leaf")],
            specs,
        ),
        specs=specs,
    )
    assert not ({"BROKEN_SEARCH_ANC", "BROKEN_MOD_ANC"} & _error_codes(connected))

    # Intermediate step excluded: s is still in the graph, but no path reaches leaf
    broken = preflight_template(
        _tpl(
            [
                {"step_id": "s", "tool": "src-search"},
                {"step_id": "leaf", "tool": "leaf-step"},
            ],
            [],
            specs,
        ),
        specs=specs,
    )
    assert {"BROKEN_SEARCH_ANC", "BROKEN_MOD_ANC"} <= _error_codes(broken)


def test_error_messages_name_step_and_rule_and_existing_tools_unchanged(tmp_path: Path) -> None:
    """Every error message identifies step_id and rule id/code; undeclared packs produce no issues."""
    from topdown_agent.service.graph_rules import evaluate_step
    from topdown_agent.service.packs.graph import GraphView, StepView

    pack_specs = _load_pack_tools(
        tmp_path,
        {
            "named-rules": _meta_doc(
                "named-rules",
                inputs=[{
                    "role": "spectra",
                    "type": "mzml",
                    "extensions": [".mzML"],
                    "where": {"source": "workflow.raw"},
                }],
                extra={
                    "graph_requires": [
                        {"graph_has": {"capability": "ptm_localization"}, "code": "NEED_LOC"},
                    ],
                },
            ),
        },
    )
    specs = _merged_specs(pack_specs)
    rep = preflight_template(_tpl([{"step_id": "step_x", "tool": "named-rules"}], [], specs), specs=specs)
    where_err = next(i for i in rep.errors if i.code == "INPUT_WHERE_FAILED")
    graph_err = next(i for i in rep.errors if i.code == "NEED_LOC")
    assert "step_x" in where_err.message and "inputs.spectra.where" in where_err.message
    assert "step_x" in graph_err.message and "NEED_LOC" in graph_err.message

    # Existing builtin pack tool without where/graph_requires emits zero issues from graph_rules
    step_view = StepView("d", {}, {}, ("deconvolution",), (), False)
    assert evaluate_step(TOOL_SPECS["topfd"], step_view, GraphView({"d": step_view}, ())) == []


def _where_case(role: str, where: dict[str, Any]) -> dict[str, Any]:
    return {"inputs": [{"role": role, "type": "mzml", "extensions": [".mzML"], "where": where}]}


def _req_case(rule: dict[str, Any]) -> dict[str, Any]:
    return {"graph_requires": [rule]}


@pytest.mark.parametrize(
    ("meta_extra", "rule_id", "field_path"),
    [
        (
            _where_case("spectra", {
                "id": "where_when", "when": {"param": {"experimnts": {"truthy": True}}}, "merged": False,
            }),
            "where_when", "inputs[0].where.when.param.experimnts",
        ),
        (
            _req_case({
                "id": "req_when", "when": {"param": {"mod_tga": "k(114.0429)"}},
                "graph_has": {"capability": "ptm_localization"},
            }),
            "req_when", "graph_requires[0].when.param.mod_tga",
        ),
        (
            _req_case({"id": "req_role", "input_binding": {"role": "spectr", "source": "workflow.raw"}}),
            "req_role", "graph_requires[0].input_binding.role",
        ),
        (
            _req_case({"id": "req_excl", "input_binding": {"exclude_roles": ["databse"], "required": True}}),
            "req_excl", "graph_requires[0].input_binding.exclude_roles",
        ),
        (
            _req_case({
                "id": "req_anyof_role",
                "any_of": [
                    {"input_binding": {"role": "missing_slot", "source": "workflow.raw"}},
                    {"graph_has": {"capability": "ptm_localization"}},
                ],
            }),
            "req_anyof_role", "graph_requires[0].any_of[0].input_binding.role",
        ),
    ],
)
def test_unknown_self_param_or_role_rejected_at_load_time(
    tmp_path: Path,
    meta_extra: dict[str, Any],
    rule_id: str,
    field_path: str,
) -> None:
    """Misspelled when.param or input_binding role/exclude_roles fail pack loading with rule and path."""
    with pytest.raises(ToolpackError) as exc_info:
        _load_pack_tools(tmp_path, {"typo-self-tool": _meta_doc("typo-self-tool", extra=meta_extra)})
    msg = str(exc_info.value)
    assert rule_id in msg and field_path in msg


@pytest.mark.parametrize(
    ("meta_extra", "rule_id", "field_path"),
    [
        (
            _where_case("psms", {
                "id": "up_typo",
                "upstream": {"capability": "psm_validation", "param": {"combin": False}, "match": "all"},
            }),
            "up_typo", "inputs[0].where.upstream.param.combin",
        ),
        (
            _req_case({
                "id": "anc_typo",
                "ancestor": {"capability": "psm_validation", "param": {"combin": True}, "match": "any"},
            }),
            "anc_typo", "graph_requires[0].ancestor.param.combin",
        ),
        (
            _req_case({
                "id": "par_typo",
                "parent": {"capability": "format_converter", "param": {"merg": False}, "match": "all"},
            }),
            "par_typo", "graph_requires[0].parent.param.merg",
        ),
        (
            _req_case({
                "id": "has_typo",
                "graph_has": {"capability": "ptm_localization", "param": {"bogus_opt": True}},
            }),
            "has_typo", "graph_requires[0].graph_has.param.bogus_opt",
        ),
        (
            _req_case({
                "id": "mods_typo",
                "ancestor_mods": {"contains_mass": 229.16, "param": "var_mods_typo", "match": "any"},
            }),
            "mods_typo", "graph_requires[0].ancestor_mods.param",
        ),
        (
            _req_case({
                "id": "anyof_mods_typo",
                "any_of": [
                    {"graph_has": {"capability": "ptm_localization"}},
                    {"ancestor_mods": {"contains_mass": -115.12, "param": "bad_mod_key", "match": "any"}},
                ],
            }),
            "anyof_mods_typo", "graph_requires[0].any_of[1].ancestor_mods.param",
        ),
    ],
)
def test_unknown_upstream_or_mod_param_rejected_on_registry_merge(
    tmp_path: Path,
    meta_extra: dict[str, Any],
    rule_id: str,
    field_path: str,
) -> None:
    """Misspelled upstream param or ancestor_mods.param fail closed when merging the registry."""
    loaded = _load_pack_tools(tmp_path, {"typo-cross-tool": _meta_doc("typo-cross-tool", extra=meta_extra)})
    with pytest.raises(ToolpackError) as exc_info:
        packs.validate_builtin_specs({**TOOL_SPECS, **loaded})
    msg = str(exc_info.value)
    assert rule_id in msg and field_path in msg


def test_valid_cross_tool_params_pass_registry_merge(tmp_path: Path) -> None:
    """Params declared by at least one tool with the target capability pass merged registry validation."""
    up = {"capability": "psm_validation", "param": {"combine": False}, "match": "all"}
    mods = {"contains_mass": -115.12, "param": "variable_mods", "match": "any"}
    meta = _meta_doc(
        "valid-cross-tool",
        inputs=[{"role": "psms", "type": "pepxml", "extensions": [".pepXML"], "where": {"id": "ok", "upstream": up}}],
        extra=_req_case({"id": "ok_mods", "ancestor_mods": mods}),
    )
    merged = packs.validate_builtin_specs({**TOOL_SPECS, **_load_pack_tools(tmp_path, {"valid-cross-tool": meta})})
    assert "valid-cross-tool" in merged
