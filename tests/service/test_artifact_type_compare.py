"""Tests for artifact-type default compare declarations and pack fallback resolution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.tool_dirs import tool_decl
from tests.helpers.user_pack import write_user_pack
from topdown_agent.runtime import compare_io
from topdown_agent.service import artifact_types, packs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "compare_spec_snapshot.json"

_PEPXML_METRIC = {
    "metric": "psm@all_hits",
    "level": "psm",
    "fact": "psm",
    "value": "count",
    "definition": "工具写出的全部命中（未做 FDR 截断）",
}


def _minimal_pack(
    tmp_path: Path,
    name: str,
    outputs: list[dict[str, Any]],
    compare: dict[str, Any] | None = None,
) -> Path:
    """Write a minimal valid pack for compare loader tests."""
    overrides: dict[str, Any] = {
        "label": name,
        "summary": "Synthetic tool for type-default compare tests",
        "family": ["convert"],
        "binary": {"program": "echo"},
        "supported_input_extensions": [".txt"],
        "inputs": [{"role": "input", "type": "file", "extensions": [".txt"]}],
        "outputs": outputs,
        "params": [
            {"name": "threads", "type": "int", "default": 1, "core": True, "min": 1, "description": "Worker threads"},
        ],
        "run": {
            "kind": "argv",
            "argv": {
                "param_style": "gnu",
                "inputs": [{"role": "input", "extensions": [".txt"]}],
                "output": {"name": "out.txt"},
            },
        },
    }
    if compare is not None:
        overrides["compare"] = compare
    return write_user_pack(tmp_path, name, "1.0.0", tools={name: overrides})


def _load_one(suite_dir: Path, *, origin: packs.Origin) -> Any:
    return next(iter(packs.load_suite(suite_dir, origin=origin, strict=False).values()))


def _use_custom_types(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, yaml_body: str) -> None:
    """Point artifact_types.load() at a temporary type table for isolated conflict/merge tests."""
    table_path = tmp_path / "artifact-types.yaml"
    table_path.write_text(yaml_body, encoding="utf-8")
    real_load = artifact_types.load
    monkeypatch.setattr(artifact_types, "load", lambda path=table_path: real_load(path))


def test_loaded_tool_compare_equals_pre_migration_snapshot() -> None:
    """Every builtin tool's resolved spec.compare and declared_compare must match the snapshot byte for byte."""
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = {name: spec.compare for name, spec in sorted(TOOL_SPECS.items())}
    assert actual == expected
    assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
    via_io = {name: compare_io.declared_compare(name) for name in sorted(TOOL_SPECS)}
    assert json.dumps(via_io, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)


def test_type_default_compare_filled_when_tool_declares_none(tmp_path: Path) -> None:
    pack_dir = _minimal_pack(tmp_path, "pepxml-writer", [{"pattern": "*.pepXML", "type": "pepxml", "required": True}])
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == {"metrics": [_PEPXML_METRIC]}


@pytest.mark.parametrize("type_id", ["pepxml.interact", "pepxml.mod"])
def test_refinement_inherits_parent_type_default_compare(tmp_path: Path, type_id: str) -> None:
    pack_dir = _minimal_pack(tmp_path, f"writer-{type_id.replace('.', '-')}", [
        {"pattern": "interact-*.pep.xml", "type": type_id, "required": True},
    ])
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == {"metrics": [_PEPXML_METRIC]}


def test_identical_type_default_compare_deduplicates_across_outputs(tmp_path: Path) -> None:
    outputs = [
        {"pattern": "*.pepXML", "type": "pepxml", "required": True},
        {"pattern": "interact-*.pep.xml", "type": "pepxml.interact"},
    ]
    pack_dir = _minimal_pack(tmp_path, "dual-pepxml", outputs)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == {"metrics": [_PEPXML_METRIC]}


def test_non_conflicting_type_default_compare_merges_across_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_custom_types(
        monkeypatch,
        tmp_path,
        "schema_version: 1\ntypes:\n"
        "  - {id: file, extensions: []}\n"
        "  - id: rep_a\n    extensions: [.tsv]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: precursors, level: precursor, fact: precursors, "
        "value: count, definition: 'Precursor rows'}\n"
        "  - id: rep_b\n    extensions: [.tsv]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: protein_groups, level: protein, fact: protein_groups, "
        "value: count, definition: 'Protein rows'}\n",
    )
    outputs = [
        {"pattern": "a.tsv", "type": "rep_a", "required": True},
        {"pattern": "b.tsv", "type": "rep_b"},
    ]
    pack_dir = _minimal_pack(tmp_path, "multi-report", outputs)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == {
        "metrics": [
            {
                "metric": "precursors",
                "level": "precursor",
                "fact": "precursors",
                "value": "count",
                "definition": "Precursor rows",
            },
            {
                "metric": "protein_groups",
                "level": "protein",
                "fact": "protein_groups",
                "value": "count",
                "definition": "Protein rows",
            },
        ],
    }


def test_conflicting_type_default_compare_metrics_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_custom_types(
        monkeypatch,
        tmp_path,
        "schema_version: 1\ntypes:\n"
        "  - {id: file, extensions: []}\n"
        "  - id: alpha\n    extensions: [.a]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: psm@all_hits, level: psm, fact: psm, value: count, definition: 'Alpha hits'}\n"
        "  - id: beta\n    extensions: [.b]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: psm@all_hits, level: psm, fact: psm, value: count, definition: 'Beta hits'}\n",
    )
    outputs = [{"pattern": "*.a", "type": "alpha", "required": True}, {"pattern": "*.b", "type": "beta"}]
    pack_dir = _minimal_pack(tmp_path, "conflict-metrics", outputs)
    with pytest.raises(ToolpackError, match=r"conflict-metrics.*psm@all_hits.*alpha.*beta"):
        _load_one(pack_dir, origin="builtin")


def test_conflicting_type_default_compare_overlap_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_custom_types(
        monkeypatch,
        tmp_path,
        "schema_version: 1\ntypes:\n"
        "  - {id: file, extensions: []}\n"
        "  - id: alpha\n    extensions: [.a]\n"
        "    compare:\n"
        "      overlap: {role: alpha, pattern: '*.a', metric: m, key_rule: k1, method: exact}\n"
        "  - id: beta\n    extensions: [.b]\n"
        "    compare:\n"
        "      overlap: {role: beta, pattern: '*.b', metric: m, key_rule: k2, method: exact}\n",
    )
    outputs = [{"pattern": "*.a", "type": "alpha", "required": True}, {"pattern": "*.b", "type": "beta"}]
    pack_dir = _minimal_pack(tmp_path, "conflict-overlap", outputs)
    with pytest.raises(ToolpackError, match=r"conflict-overlap.*overlap.*alpha.*beta"):
        _load_one(pack_dir, origin="builtin")


def test_conflicting_type_default_compare_unsupported_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_custom_types(
        monkeypatch,
        tmp_path,
        "schema_version: 1\ntypes:\n"
        "  - {id: file, extensions: []}\n"
        "  - id: alpha\n    extensions: [.a]\n"
        "    compare: {unsupported: alpha}\n"
        "  - id: beta\n    extensions: [.b]\n"
        "    compare: {unsupported: beta}\n",
    )
    outputs = [{"pattern": "*.a", "type": "alpha", "required": True}, {"pattern": "*.b", "type": "beta"}]
    pack_dir = _minimal_pack(tmp_path, "conflict-unsupported", outputs)
    with pytest.raises(ToolpackError, match=r"conflict-unsupported.*unsupported.*alpha.*beta"):
        _load_one(pack_dir, origin="builtin")


def test_explicit_tool_compare_overrides_type_default_and_resolves_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_custom_types(
        monkeypatch,
        tmp_path,
        "schema_version: 1\ntypes:\n"
        "  - {id: file, extensions: []}\n"
        "  - id: alpha\n    extensions: [.a]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: psm@all_hits, level: psm, fact: psm, value: count, definition: 'Alpha hits'}\n"
        "  - id: beta\n    extensions: [.b]\n"
        "    compare:\n"
        "      metrics:\n"
        "        - {metric: psm@all_hits, level: psm, fact: psm, value: count, definition: 'Beta hits'}\n",
    )
    override = {
        "metrics": [
            {"metric": "psm@custom", "level": "psm", "fact": "psm", "value": "count", "definition": "Custom"},
        ],
    }
    outputs = [{"pattern": "*.a", "type": "alpha", "required": True}, {"pattern": "*.b", "type": "beta"}]
    pack_dir = _minimal_pack(tmp_path, "override-compare", outputs, compare=override)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == override


def test_tool_declared_extra_compare_key_merges_with_type_default(tmp_path: Path) -> None:
    overlap = {
        "role": "pepxml",
        "pattern": "*.pepXML",
        "metric": "psm@all_hits",
        "key_rule": "Spectrum+Peptide",
        "method": "exact",
    }
    pack_dir = _minimal_pack(
        tmp_path,
        "pepxml-with-overlap",
        [{"pattern": "*.pepXML", "type": "pepxml", "required": True}],
        compare={"overlap": overlap},
    )
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.compare == {"metrics": [_PEPXML_METRIC], "overlap": overlap}


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_non_builtin_packs_do_not_receive_type_default_compare(tmp_path: Path, origin: str) -> None:
    bare = _minimal_pack(tmp_path, f"bare-cmp-{origin}", [{"pattern": "*.pepXML", "type": "pepxml", "required": True}])
    assert _load_one(bare, origin=origin).compare == {}
    extra = {"unsupported": "pepxml"}
    with_extra = _minimal_pack(
        tmp_path,
        f"extra-cmp-{origin}",
        [{"pattern": "*.pepXML", "type": "pepxml", "required": True}],
        compare=extra,
    )
    assert _load_one(with_extra, origin=origin).compare == extra


@pytest.mark.parametrize(
    ("yaml_body", "match"),
    [
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: [bad]\n",
            "compare must be a mapping",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: {bogus: 1}\n",
            "unknown field",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: {metrics: bad}\n",
            "compare.metrics must be a list",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: {metrics: [bad]}\n",
            "compare.metrics\\[0\\] must be a mapping",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n"
            "    compare:\n      metrics: [{metric: m, level: psm, fact: psm, value: count}]\n",
            "missing required field",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n"
            "    compare:\n"
            "      metrics: [{metric: m, level: psm, fact: psm, value: count, definition: d, extra: 1}]\n",
            "unknown field",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n"
            "    compare:\n"
            "      metrics: [{metric: m, level: psm, fact: psm, value: count, definition: d, scopes: bad}]\n",
            "scopes must be a list",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: {overlap: bad}\n",
            "compare.overlap must be a mapping",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n"
            "    compare:\n      overlap: {role: r, pattern: p, metric: m, key_rule: k}\n",
            "missing required field",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n"
            "    compare:\n      overlap: {role: r, pattern: p, metric: m, key_rule: k, method: exact, bogus: 1}\n",
            "unknown field",
        ),
        (
            "schema_version: 1\ntypes:\n  - id: demo\n    extensions: [.d]\n    compare: {unsupported: ''}\n",
            "compare.unsupported must be a non-empty string",
        ),
    ],
)
def test_invalid_compare_declaration_in_artifact_types_fails_closed(
    tmp_path: Path, yaml_body: str, match: str,
) -> None:
    p = tmp_path / "artifact-types.yaml"
    p.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(artifact_types.ArtifactTypeError, match=match):
        artifact_types.load(p)


def test_compare_of_returns_fresh_copies_and_handles_unknown_types() -> None:
    table = artifact_types.load()
    first = artifact_types.compare_of(table, "pepxml")
    assert first == {"metrics": [_PEPXML_METRIC]}
    first["metrics"][0]["definition"] = "mutated"
    assert artifact_types.compare_of(table, "pepxml")["metrics"][0]["definition"] == _PEPXML_METRIC["definition"]
    assert artifact_types.compare_of(table, "pepxml.interact") == {"metrics": [_PEPXML_METRIC]}
    assert artifact_types.compare_of(table, None) == {}
    assert artifact_types.compare_of(table, "nonexistent") == {}


def test_pepxml_family_tool_yamls_inherit_compare_from_artifact_types() -> None:
    pepxml_tools = (
        "crystalc",
        "iprophet",
        "msfragger-closed",
        "peptideprophet",
        "percolator-to-pepxml",
        "ptmprophet",
    )
    for tool in pepxml_tools:
        raw = tool_decl(tool)
        assert raw is not None
        assert "compare" not in raw, f"{tool}/meta.yml should inherit compare from pepxml type default"
