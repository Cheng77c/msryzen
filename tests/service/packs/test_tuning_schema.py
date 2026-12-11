"""Schema and loader validation tests for packs/<suite>/<version>/tuning.yml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.service.packs.test_pack_loader import _meta_doc, _suite_doc, _write_pack
from topdown_agent.service.packs import loader, schema
from topdown_agent.service.toolpacks import ToolpackError


def _tuning_meta_doc(tool_id: str = "demo-tool") -> dict[str, Any]:
    return _meta_doc(
        tool_id,
        extra={
            "params": [
                {
                    "name": "threads",
                    "type": "int",
                    "default": 1,
                    "core": True,
                    "effect": "resource",
                    "min": 1,
                    "description": "Worker threads",
                },
                {
                    "name": "tol_ppm",
                    "type": "float",
                    "default": 10.0,
                    "min": 1.0,
                    "max": 50.0,
                    "exclusive_min": True,
                    "description": "Precursor tolerance in ppm",
                },
                {
                    "name": "max_mods",
                    "type": "int",
                    "default": 1,
                    "min": 0,
                    "max": 4,
                    "description": "Maximum variable mods",
                },
                {
                    "name": "mode",
                    "type": "enum",
                    "default": "fast",
                    "enum_values": ["fast", "accurate"],
                    "description": "Search mode",
                },
                {
                    "name": "decoy",
                    "type": "bool",
                    "default": False,
                    "description": "Enable decoy database",
                },
                {
                    "name": "spectrum_cutoff_type",
                    "type": "enum",
                    "default": "EVALUE",
                    "enum_values": ["EVALUE", "FDR"],
                    "description": "Spectrum cutoff mode",
                },
                {
                    "name": "spectrum_cutoff_value",
                    "type": "float",
                    "default": 0.01,
                    "min": 0.0,
                    "max": 1.0,
                    "description": "Spectrum cutoff threshold",
                },
                {
                    "name": "aux_db",
                    "type": "str",
                    "default": "",
                    "description": "Auxiliary path parameter",
                },
            ],
        },
    )


def _valid_tuning_doc(tool_id: str = "demo-tool") -> dict[str, Any]:
    return {
        "pack_schema": 1,
        "tools": {
            tool_id: {
                "comparability_locks": {
                    "locked": ["decoy", "spectrum_cutoff_type", "spectrum_cutoff_value"],
                    "defaults": {
                        "decoy": True,
                        "spectrum_cutoff_type": "FDR",
                        "spectrum_cutoff_value": 0.01,
                    },
                },
                "path_params": ["aux_db"],
                "axes": {
                    "tol_ppm": {"min": 2.0, "max": 30.0, "default": 10.0},
                    "max_mods": {"min": 0, "max": 3, "values": [0, 1, 2]},
                    "mode": {"values": ["fast", "accurate"]},
                },
            },
        },
    }


def _write_suite_with_tuning(
    tmp_path: Path,
    tuning_doc: dict[str, Any],
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    suite = _suite_doc("demo-suite", "1.0.0")
    tool_meta = meta if meta is not None else _tuning_meta_doc("demo-tool")
    suite_dir = _write_pack(tmp_path, suite, {str(tool_meta["id"]): tool_meta})
    (suite_dir / schema.TUNING_FILENAME).write_text(
        yaml.safe_dump(tuning_doc, sort_keys=False),
        encoding="utf-8",
    )
    return suite_dir


def test_valid_tuning_yml_loads_and_attaches_to_pack_meta(tmp_path: Path) -> None:
    tuning_doc = _valid_tuning_doc()
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)

    loaded = loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
    spec = loaded["demo-tool"]

    assert spec.pack is not None
    assert spec.pack.tuning is not None
    assert spec.pack.tuning["comparability_locks"]["defaults"] == {
        "decoy": True,
        "spectrum_cutoff_type": "FDR",
        "spectrum_cutoff_value": 0.01,
    }
    assert list(spec.pack.tuning["path_params"]) == ["aux_db"]
    assert spec.pack.tuning["axes"]["tol_ppm"]["max"] == 30.0


@pytest.mark.parametrize(
    ("mutator", "expected_path"),
    [
        (lambda d: d.update({"unexpected_root": True}), "unexpected_root"),
        (lambda d: d["tools"]["demo-tool"].update({"extra_tool_key": 1}), "tools.demo-tool"),
        (
            lambda d: d["tools"]["demo-tool"]["comparability_locks"].update({"bogus": []}),
            "tools.demo-tool.comparability_locks",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["axes"]["tol_ppm"].update({"step": 1.0}),
            "tools.demo-tool.axes.tol_ppm",
        ),
        (lambda d: d.update({"pack_schema": 2}), "pack_schema"),
    ],
)
def test_unknown_keys_and_schema_generation_rejected(
    tmp_path: Path,
    mutator: Any,
    expected_path: str,
) -> None:
    tuning_doc = _valid_tuning_doc()
    mutator(tuning_doc)
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)

    with pytest.raises(ToolpackError, match=expected_path):
        loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")


@pytest.mark.parametrize(
    ("mutator", "expected_path"),
    [
        (
            lambda d: d["tools"].update({"ghost-tool": {"comparability_locks": {"locked": []}}}),
            "tools.ghost-tool",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["comparability_locks"]["locked"].append("no_such_param"),
            "tools.demo-tool.comparability_locks.locked.no_such_param",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["comparability_locks"]["defaults"].update({"no_such_param": 1}),
            "tools.demo-tool.comparability_locks.defaults.no_such_param",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["path_params"].append("ghost_path"),
            "tools.demo-tool.path_params.ghost_path",
        ),
        (
            lambda d: d["tools"]["demo-tool"].update({"non_tunable": ["ghost_nt"]}),
            "tools.demo-tool.non_tunable.ghost_nt",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["axes"].update({"ghost_axis": {"min": 1}}),
            "tools.demo-tool.axes.ghost_axis",
        ),
    ],
)
def test_nonexistent_tool_or_param_rejected_with_field_path(
    tmp_path: Path,
    mutator: Any,
    expected_path: str,
) -> None:
    tuning_doc = _valid_tuning_doc()
    mutator(tuning_doc)
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)

    with pytest.raises(ToolpackError, match=expected_path):
        loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")


@pytest.mark.parametrize(
    ("axis_name", "axis_cfg", "expected_path"),
    [
        ("tol_ppm", {"min": 0.5, "max": 20.0}, "tools.demo-tool.axes.tol_ppm.min"),
        ("tol_ppm", {"min": 1.0, "exclusive_min": False}, "tools.demo-tool.axes.tol_ppm.min"),
        ("tol_ppm", {"max": 60.0}, "tools.demo-tool.axes.tol_ppm.max"),
        ("tol_ppm", {"min": 30.0, "max": 10.0}, "tools.demo-tool.axes.tol_ppm"),
        ("tol_ppm", {"values": [5.0, 99.0]}, "tools.demo-tool.axes.tol_ppm.values.1"),
        ("tol_ppm", {"default": "ten"}, "tools.demo-tool.axes.tol_ppm.default"),
        ("max_mods", {"min": 1.5}, "tools.demo-tool.axes.max_mods.min"),
        ("max_mods", {"values": [1, True]}, "tools.demo-tool.axes.max_mods.values.1"),
        ("max_mods", {"max": 10}, "tools.demo-tool.axes.max_mods.max"),
        ("mode", {"min": 0}, "tools.demo-tool.axes.mode"),
        ("mode", {"values": ["fast", "turbo"]}, "tools.demo-tool.axes.mode.values.1"),
        ("mode", {"default": "turbo"}, "tools.demo-tool.axes.mode.default"),
    ],
)
def test_axis_out_of_range_or_wrong_type_rejected(
    tmp_path: Path,
    axis_name: str,
    axis_cfg: dict[str, Any],
    expected_path: str,
) -> None:
    tuning_doc = _valid_tuning_doc()
    tuning_doc["tools"]["demo-tool"]["axes"] = {axis_name: axis_cfg}
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)

    with pytest.raises(ToolpackError, match=expected_path):
        loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")


@pytest.mark.parametrize(
    ("mutator", "expected_match"),
    [
        (lambda d: d["tools"]["demo-tool"].pop("comparability_locks"), "comparability_locks"),
        (
            lambda d: d["tools"]["demo-tool"]["comparability_locks"]["locked"].remove("spectrum_cutoff_value"),
            "spectrum_cutoff_value",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["comparability_locks"]["defaults"].pop("decoy"),
            "decoy",
        ),
        (
            lambda d: d["tools"]["demo-tool"]["axes"].update({"decoy": {"locked": False}}),
            "tools.demo-tool.axes.decoy",
        ),
    ],
)
def test_missing_or_relaxed_fdr_comparability_lock_rejected(
    tmp_path: Path,
    mutator: Any,
    expected_match: str,
) -> None:
    tuning_doc = _valid_tuning_doc()
    mutator(tuning_doc)
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)

    with pytest.raises(ToolpackError, match=expected_match):
        loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")


def test_weakened_or_mismatched_comparability_defaults_rejected(tmp_path: Path) -> None:
    for param, bad_val, expected_val in (
        ("spectrum_cutoff_value", 0.05, "0.01"),
        ("decoy", False, "True"),
        ("spectrum_cutoff_type", "EVALUE", "FDR"),
    ):
        tuning_doc = _valid_tuning_doc()
        tuning_doc["tools"]["demo-tool"]["comparability_locks"]["defaults"][param] = bad_val
        suite_dir = _write_suite_with_tuning(tmp_path / f"bad-{param}", tuning_doc)
        expected = rf"tools\.demo-tool\.comparability_locks\.defaults\.{param}:.*{expected_val}"
        with pytest.raises(ToolpackError, match=expected):
            loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")

    tda_meta = _meta_doc(
        "ic-tool",
        extra={
            "params": [
                {"name": "tda", "type": "int", "default": 1, "core": True, "min": 0, "max": 1, "description": "TDA"},
                {"name": "include_decoys", "type": "bool", "default": True, "description": "Include decoys"},
            ],
        },
    )
    bad_tda = {
        "pack_schema": 1,
        "tools": {
            "ic-tool": {
                "comparability_locks": {
                    "locked": ["tda", "include_decoys"],
                    "defaults": {"tda": 0},
                },
            },
        },
    }
    tda_dir = _write_suite_with_tuning(tmp_path / "bad-tda", bad_tda, meta=tda_meta)
    with pytest.raises(ToolpackError, match=r"tools\.ic-tool\.comparability_locks\.defaults\.tda:.*1"):
        loader.load_suite(tda_dir, origin="builtin", strict=True, platform="linux-64")


def test_tool_without_fdr_params_allows_empty_comparability_locks(tmp_path: Path) -> None:
    meta = _meta_doc("clean-tool")
    tuning_doc = {
        "pack_schema": 1,
        "tools": {
            "clean-tool": {
                "comparability_locks": {"locked": []},
            },
        },
    }
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc, meta=meta)
    loaded = loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
    assert loaded["clean-tool"].pack is not None
    assert loaded["clean-tool"].pack.tuning is not None
    assert loaded["clean-tool"].pack.tuning["comparability_locks"]["locked"] == []


def test_valid_knobs_and_conditions_load_in_tuning_yml(tmp_path: Path) -> None:
    tuning_doc = _valid_tuning_doc()
    tuning_doc["tools"]["demo-tool"]["knobs"] = [
        {
            "param": "tol_ppm",
            "class": "tunable",
            "flag": "--tol-ppm",
            "type": "float",
            "default": 10.0,
            "min": 2.0,
            "max": 30.0,
            "ladder": [10.0, 5.0],
            "confounds": ["max_mods"],
            "condition": {"label": "max_mods >= 1", "all": [{"param": "max_mods", "gte": 1, "default": 1}]},
            "heuristic": "Tolerance knob.",
        },
        {"param": "strategy", "class": "tunable", "type": "symbolic", "default": "auto"},
        {"param": "decoy", "class": "fixed_infra", "flag": "--decoy", "type": "bool", "default": True},
    ]
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)
    loaded = loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
    knobs = loaded["demo-tool"].pack.tuning["knobs"]
    assert [k["param"] for k in knobs] == ["tol_ppm", "strategy", "decoy"]


@pytest.mark.parametrize(
    ("knobs_list", "expected_match"),
    [
        ([{"param": "ghost", "class": "tunable"}], "unknown parameter not declared in meta.yml"),
        ([{"param": "tol_ppm", "class": "tunable"}, {"param": "tol_ppm", "class": "tunable"}], "duplicate knob"),
        ([{"param": "decoy", "class": "tunable"}], "comparability-locked parameter"),
        ([{"param": "tol_ppm", "class": "tunable", "min": 20.0, "max": 5.0}], "exceeds max"),
        ([{"param": "tol_ppm", "class": "tunable", "confounds": ["missing_conf"]}], "confounds"),
        (
            [{
                "param": "tol_ppm",
                "class": "tunable",
                "condition": {"label": "bad", "all": [{"param": "ghost", "gte": 1}]},
            }],
            "unknown parameter 'ghost'",
        ),
        (
            [{
                "param": "tol_ppm",
                "class": "tunable",
                "condition": {
                    "label": "both",
                    "all": [{"param": "max_mods", "gte": 1}],
                    "any": [{"param": "max_mods", "gte": 1}],
                },
            }],
            "exactly one of 'all' or 'any'",
        ),
        (
            [{"param": "tol_ppm", "class": "tunable", "condition": {"label": "noop", "all": [{"param": "max_mods"}]}}],
            "predicate must specify",
        ),
        ([{"param": "tol_ppm", "class": "tunable", "bogus_key": 1}], "knobs"),
    ],
)
def test_invalid_knobs_declaration_rejected_fail_closed(
    tmp_path: Path,
    knobs_list: list[dict[str, Any]],
    expected_match: str,
) -> None:
    tuning_doc = _valid_tuning_doc()
    tuning_doc["tools"]["demo-tool"]["knobs"] = knobs_list
    suite_dir = _write_suite_with_tuning(tmp_path, tuning_doc)
    with pytest.raises(ToolpackError, match=expected_match):
        loader.load_suite(suite_dir, origin="builtin", strict=True, platform="linux-64")
