"""Tests for artifact-type default facts and pack fallback resolution."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.tool_dirs import tool_decl
from tests.helpers.user_pack import write_user_pack
from topdown_agent.service import artifact_types, packs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "facts_spec_snapshot.json"


def _minimal_pack(
    tmp_path: Path,
    name: str,
    outputs: list[dict[str, Any]],
    facts: dict[str, Any] | None = None,
) -> Path:
    """Write a minimal valid pack for loader tests."""
    overrides: dict[str, Any] = {
        "label": name,
        "summary": "Synthetic tool for type-default facts tests",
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
    if facts is not None:
        overrides["facts"] = facts
    return write_user_pack(tmp_path, name, "1.0.0", tools={name: overrides})


def _load_one(suite_dir: Path, *, origin: packs.Origin) -> Any:
    return next(iter(packs.load_suite(suite_dir, origin=origin, strict=False).values()))


def test_loaded_tool_facts_equal_pre_migration_snapshot() -> None:
    """Every builtin tool's resolved spec.facts must match the pre-migration snapshot field for field."""
    expected = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
    actual = {name: spec.facts for name, spec in sorted(TOOL_SPECS.items())}
    assert actual == expected
    assert json.dumps(actual, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)


def test_type_default_fact_filled_when_tool_declares_none(tmp_path: Path) -> None:
    pack_dir = _minimal_pack(tmp_path, "mzml-writer", [{"pattern": "*.mzML", "type": "mzml", "required": True}])
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == {"spectra": {"kind": "mzml_spectra", "output_type": "mzml"}}


def test_matching_type_defaults_merge_output_types_across_outputs(tmp_path: Path) -> None:
    outputs = [
        {"pattern": "*.mzML", "type": "mzml"},
        {"pattern": "*.mzXML", "type": "mzxml"},
    ]
    pack_dir = _minimal_pack(tmp_path, "multi-spectra", outputs)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == {"spectra": {"kind": "mzml_spectra", "output_type": ["mzml", "mzxml"]}}


def test_refinement_inherits_parent_type_default_fact_with_own_output_type(tmp_path: Path) -> None:
    outputs = [{"pattern": "interact-*.pep.xml", "type": "pepxml.interact", "required": True}]
    pack_dir = _minimal_pack(tmp_path, "interact-writer", outputs)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == {
        "psm": {"kind": "xml_tag", "output_type": "pepxml.interact", "tag": "<spectrum_query", "scope": "all_hits"},
    }


def test_conflicting_type_defaults_for_same_fact_fail_closed(tmp_path: Path) -> None:
    outputs = [
        {"pattern": "*.pepXML", "type": "pepxml", "required": True},
        {"pattern": "*.pin", "type": "pin"},
    ]
    pack_dir = _minimal_pack(tmp_path, "search-dual", outputs)
    with pytest.raises(ToolpackError, match=r"search-dual.*psm.*pepxml.*pin"):
        _load_one(pack_dir, origin="builtin")


def test_explicit_tool_fact_resolves_conflicting_type_defaults(tmp_path: Path) -> None:
    outputs = [
        {"pattern": "*.pepXML", "type": "pepxml", "required": True},
        {"pattern": "*.pin", "type": "pin"},
    ]
    explicit = {"psm": {"kind": "xml_tag", "output_type": "pepxml", "tag": "<spectrum_query", "scope": "all_hits"}}
    pack_dir = _minimal_pack(tmp_path, "search-dual-explicit", outputs, facts=explicit)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == explicit


def test_tool_declared_fact_overrides_type_default(tmp_path: Path) -> None:
    assert "psm" in artifact_types.facts_of(artifact_types.load(), "psm_tsv.sage")
    outputs = [{"pattern": "results.tsv", "type": "psm_tsv.sage", "required": True}]
    override = {"psm": {"output_type": "psm_tsv.sage", "q_column": "custom_q"}}
    pack_dir = _minimal_pack(tmp_path, "custom-psm", outputs, facts=override)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == override


def test_tool_declared_extra_fact_merges_with_type_default(tmp_path: Path) -> None:
    outputs = [{"pattern": "results.tsv", "type": "psm_tsv.sage", "required": True}]
    extra = {"input_spectra": {"kind": "input_spectra"}}
    pack_dir = _minimal_pack(tmp_path, "psm-with-input", outputs, facts=extra)
    spec = _load_one(pack_dir, origin="builtin")
    assert spec.facts == {
        "psm": {
            "output_type": "psm_tsv.sage",
            "label_column": "label",
            "decoy_values": ["-1"],
            "q_column": "spectrum_q",
        },
        "input_spectra": {"kind": "input_spectra"},
    }


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_non_builtin_packs_do_not_receive_type_default_facts(tmp_path: Path, origin: str) -> None:
    bare = _minimal_pack(tmp_path, f"bare-{origin}", [{"pattern": "*.mzML", "type": "mzml", "required": True}])
    assert _load_one(bare, origin=origin).facts == {}
    extra = {"input_spectra": {"kind": "input_spectra"}}
    with_extra = _minimal_pack(
        tmp_path, f"extra-{origin}", [{"pattern": "results.tsv", "type": "psm_tsv.sage", "required": True}],
        facts=extra,
    )
    assert _load_one(with_extra, origin=origin).facts == extra


@pytest.mark.parametrize(
    ("yaml_body", "match"),
    [
        (
            "schema_version: 1\ntypes:\n"
            "  - id: demo\n    extensions: [.demo]\n"
            "    facts:\n      psm: {kind: table_rows, bogus_field: true}\n",
            "unknown field",
        ),
        (
            "schema_version: 1\ntypes:\n"
            "  - id: demo\n    extensions: [.demo]\n"
            "    facts: [not_a_mapping]\n",
            "facts must be a mapping",
        ),
        (
            "schema_version: 1\ntypes:\n"
            "  - id: demo\n    extensions: [.demo]\n"
            "    facts:\n      psm: not_a_mapping\n",
            "must be a mapping",
        ),
        (
            "schema_version: 1\ntypes:\n"
            "  - id: demo\n    extensions: [.demo]\n"
            "    facts:\n      psm: {kind: nonexistent_extractor}\n",
            "unknown kind",
        ),
        (
            "schema_version: 1\ntypes:\n"
            "  - id: demo\n    extensions: [.demo]\n"
            "    facts:\n      psm: {kind: table_rows, output_type: missing_type}\n",
            "unknown output_type",
        ),
    ],
)
def test_invalid_fact_declaration_in_artifact_types_fails_closed(
    tmp_path: Path, yaml_body: str, match: str,
) -> None:
    p = tmp_path / "artifact-types.yaml"
    p.write_text(yaml_body, encoding="utf-8")
    with pytest.raises(artifact_types.ArtifactTypeError, match=match):
        artifact_types.load(p)


def test_facts_of_returns_fresh_copies_and_handles_unknown_types() -> None:
    table = artifact_types.load()
    first = artifact_types.facts_of(table, "mzml")
    assert first == {"spectra": {"kind": "mzml_spectra", "output_type": "mzml"}}
    first["spectra"]["kind"] = "mutated"
    assert artifact_types.facts_of(table, "mzml")["spectra"]["kind"] == "mzml_spectra"
    assert artifact_types.facts_of(table, None) == {}
    assert artifact_types.facts_of(table, "nonexistent") == {}


def test_fact_vocab_is_single_source_for_extractors_and_artifact_types() -> None:
    from topdown_agent.service import fact_vocab, facts

    assert set(facts._EXTRACTORS) == set(fact_vocab.OUTPUT_FACT_KINDS)
    assert artifact_types.KNOWN_FACT_KINDS is fact_vocab.OUTPUT_FACT_KINDS
    assert artifact_types.KNOWN_FACT_FIELDS is fact_vocab.FACT_FIELDS
    used_fields = {
        key
        for spec in TOOL_SPECS.values()
        for conf in (spec.facts or {}).values()
        for key in conf
    }
    assert used_fields <= fact_vocab.FACT_FIELDS


def test_artifact_types_load_caches_parsed_yaml_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    real_safe_load = artifact_types.yaml_fast.safe_load

    def counting_load(text: str) -> Any:
        nonlocal calls
        calls += 1
        return real_safe_load(text)

    monkeypatch.setattr(artifact_types.yaml_fast, "safe_load", counting_load)
    p1 = tmp_path / "a.yaml"
    p1.write_text("schema_version: 1\ntypes:\n  - {id: alpha, extensions: [.a]}\n", encoding="utf-8")
    p2 = tmp_path / "b.yaml"
    p2.write_text("schema_version: 1\ntypes:\n  - {id: beta, extensions: [.b]}\n", encoding="utf-8")

    first = artifact_types.load(p1)
    second = artifact_types.load(p1)
    other = artifact_types.load(p2)

    assert set(first) == {"alpha"} and set(second) == {"alpha"} and set(other) == {"beta"}
    assert calls == 2
    first["injected"] = first["alpha"]
    assert "injected" not in artifact_types.load(p1)


def test_refined_subtypes_provide_default_facts_for_abacus_and_maxquant() -> None:
    table = artifact_types.load()
    expected_parents = {
        "combined_tsv.protein": "combined_tsv",
        "combined_tsv.peptide": "combined_tsv",
        "maxquant_txt.protein_groups": "maxquant_txt",
        "maxquant_txt.evidence": "maxquant_txt",
    }
    for tid, parent in expected_parents.items():
        assert tid in table and table[tid].parent == parent
        assert artifact_types.satisfies(tid, parent)
    assert artifact_types.facts_of(table, "combined_tsv.protein") == {
        "proteins": {"kind": "table_rows", "output_type": "combined_tsv", "pattern": "combined_protein.tsv"},
    }
    assert artifact_types.facts_of(table, "combined_tsv.peptide") == {
        "peptides": {"kind": "table_rows", "output_type": "combined_tsv", "pattern": "combined_peptide.tsv"},
    }
    assert artifact_types.facts_of(table, "maxquant_txt.protein_groups") == {
        "protein_groups": {
            "kind": "table_rows",
            "output_type": "maxquant_txt",
            "pattern": "combined/txt/proteinGroups.txt",
        },
    }
    assert artifact_types.facts_of(table, "maxquant_txt.evidence") == {
        "peptides": {
            "kind": "table_rows",
            "output_type": "maxquant_txt",
            "pattern": "combined/txt/evidence.txt",
        },
    }
    for tool in ("abacus", "maxquant"):
        raw = tool_decl(tool)
        assert raw is not None
        assert "facts" not in raw, f"{tool}/meta.yml should inherit facts from refined output subtypes"


def test_maxquant_refined_subtype_keeps_table_fallback_category() -> None:
    from topdown_agent.service import facts

    table = artifact_types.load()
    assert facts._fallback_category("maxquant_txt.protein_groups", table) == ("table", "", None)
    assert facts._fallback_category("maxquant_txt.evidence", table) == ("table", "", None)


def test_refined_subtype_outputs_are_counted_via_parent_output_type_and_pattern(tmp_path: Path) -> None:
    from topdown_agent.service.facts import compute_facts

    abacus_dir = tmp_path / "abacus"
    abacus_dir.mkdir()
    prot = abacus_dir / "combined_protein.tsv"
    pep = abacus_dir / "combined_peptide.tsv"
    reprint = abacus_dir / "reprint.spc.tsv"
    prot.write_text("Protein\nP1\nP2\n", encoding="utf-8")
    pep.write_text("Peptide\nA\nB\nC\n", encoding="utf-8")
    reprint.write_text("Col\n1\n2\n3\n4\n", encoding="utf-8")
    ab_facts = compute_facts(
        TOOL_SPECS["abacus"],
        output_files=(str(prot), str(pep), str(reprint)),
        input_paths=(),
        params={},
    )
    assert ab_facts["facts_status"] == "ok"
    assert ab_facts["proteins"]["count"] == 2 and list(ab_facts["proteins"]["files"]) == [str(prot)]
    assert ab_facts["peptides"]["count"] == 3 and list(ab_facts["peptides"]["files"]) == [str(pep)]

    mq_txt = tmp_path / "maxquant" / "combined" / "txt"
    mq_txt.mkdir(parents=True)
    pg = mq_txt / "proteinGroups.txt"
    ev = mq_txt / "evidence.txt"
    sibling = mq_txt / "peptides.txt"
    pg.write_text("Protein IDs\nP1\nP2\n", encoding="utf-8")
    ev.write_text("Sequence\nA\nB\nC\nD\n", encoding="utf-8")
    sibling.write_text("Sequence\nX\nY\nZ\nW\nV\n", encoding="utf-8")
    mq_facts = compute_facts(
        TOOL_SPECS["maxquant"],
        output_files=(str(pg), str(ev), str(sibling)),
        input_paths=(),
        params={},
    )
    assert mq_facts["facts_status"] == "ok"
    assert mq_facts["protein_groups"]["count"] == 2 and list(mq_facts["protein_groups"]["files"]) == [str(pg)]
    assert mq_facts["peptides"]["count"] == 4 and list(mq_facts["peptides"]["files"]) == [str(ev)]
