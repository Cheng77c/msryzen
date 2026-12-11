"""Every tool declares typed input slots and output patterns (design §5.1, §7)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.helpers.tool_dirs import tool_decl, tool_dir
from tests.helpers.user_pack import default_suite_doc
from topdown_agent.service import artifact_types as A
from topdown_agent.service import packs
from topdown_agent.service.specs import TOOL_SPECS, InputRole, OutputDecl
from topdown_agent.service.toolpacks import ToolpackError

TYPES = A.load()
SAGE = tool_dir("sage")


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_every_tool_declares_inputs_and_outputs(name: str) -> None:
    spec = TOOL_SPECS[name]
    assert spec.inputs, f"{name}: no input slots"
    assert spec.outputs, f"{name}: no output declarations"


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_declared_types_exist_and_slots_are_well_formed(name: str) -> None:
    spec = TOOL_SPECS[name]
    for slot in spec.inputs:
        assert slot.type in TYPES, f"{name}.{slot.role}: unknown type {slot.type!r}"
        assert slot.from_ in ("parent", "nearest", "workflow"), f"{name}.{slot.role}"
    for out in spec.outputs:
        assert out.type in TYPES, f"{name}: {out.pattern!r} has unknown type {out.type!r}"


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_outputs_are_exactly_the_expected_output_patterns(name: str) -> None:
    spec = TOOL_SPECS[name]
    assert [o.pattern for o in spec.outputs] == list(spec.expected_output_patterns)


@pytest.mark.parametrize("name", sorted(TOOL_SPECS))
def test_slot_extensions_partition_the_supported_extensions(name: str) -> None:
    spec = TOOL_SPECS[name]
    supported = {e.lower() for e in spec.supported_input_extensions}
    covered: set[str] = set()
    for slot in spec.inputs:
        exts = {e.lower() for e in slot.extensions}
        assert exts <= supported, f"{name}.{slot.role}: {sorted(exts - supported)} not supported"
        covered |= exts
    assert covered == supported, f"{name}: extensions without a slot {sorted(supported - covered)}"


def test_input_roles_stay_empty_for_in_tree_tools() -> None:
    """Batch 2 is data only: filling input_roles would switch dag_runner's root binding."""
    assert all(not s.input_roles for s in TOOL_SPECS.values() if s.origin == "builtin" and not s.invocation)


# ── the same fields declared by a pack's meta.yml ─────────────────────────

def _sage_copy(root: Path, mutate) -> Path:
    """Copy sage under ``root`` as a versioned suite pack, editing its meta.yml."""
    suite_dir = root / "sage" / "1.0.0"
    dst = suite_dir / "tools" / "sage"
    shutil.copytree(SAGE, dst)
    (suite_dir / "suite.yml").write_text(
        yaml.safe_dump(default_suite_doc("sage", "1.0.0"), sort_keys=False), encoding="utf-8",
    )
    data = tool_decl("sage")
    assert data is not None
    mutate(data)
    (dst / "meta.yml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return suite_dir


def test_a_manifest_slot_maps_from_and_as_onto_the_dataclass(tmp_path: Path) -> None:
    def mutate(d: dict) -> None:
        d["inputs"] = [{"role": "database", "type": "fasta", "extensions": [".fasta"],
                        "from": "workflow", "as": "param:db"}]
        d["outputs"] = [{"pattern": "results.sage.tsv", "type": "psm_tsv.sage", "required": True}]
    spec = packs.load_suite(_sage_copy(tmp_path, mutate), origin="user", strict=False)["sage"]
    assert spec.inputs == (InputRole("database", (".fasta",), type="fasta",
                                     from_="workflow", as_="param:db"),)
    assert spec.outputs == (OutputDecl("results.sage.tsv", "psm_tsv.sage", required=True),)


def test_a_manifest_naming_an_unknown_type_is_refused(tmp_path: Path) -> None:
    def mutate(d: dict) -> None:
        d["outputs"] = [{"pattern": "results.sage.tsv", "type": "no_such_type"}]
    with pytest.raises(ToolpackError, match="no_such_type"):
        packs.load_suite(_sage_copy(tmp_path, mutate), origin="user", strict=False)


def test_facts_come_from_the_facts_section(tmp_path: Path) -> None:
    def top_level(d: dict) -> None:
        d["facts"] = {"psm": {"output_type": "psm_tsv.sage", "q_column": "spectrum_q"}}
    spec = packs.load_suite(_sage_copy(tmp_path / "b", top_level), origin="user", strict=False)["sage"]
    assert spec.facts == {"psm": {"output_type": "psm_tsv.sage", "q_column": "spectrum_q"}}


def test_an_unknown_fact_kind_is_refused(tmp_path: Path) -> None:
    def mutate(d: dict) -> None:
        d["facts"] = {"verdict": {"output_type": "psm_tsv.sage"}}
    with pytest.raises(ToolpackError, match="verdict"):
        packs.load_suite(_sage_copy(tmp_path, mutate), origin="user", strict=False)
