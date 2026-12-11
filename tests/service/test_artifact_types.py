"""The artifact type table: one level of refinement, nothing more."""
from __future__ import annotations


from pathlib import Path

import pytest

from topdown_agent.service import artifact_types as A


def test_the_shipped_table_loads() -> None:
    t = A.load()
    assert t["fasta.target_decoy"].parent == "fasta"
    assert t["mzml"].parent is None


def test_a_refinement_satisfies_its_parent_but_not_the_reverse() -> None:
    assert A.satisfies("fasta.target_decoy", "fasta")
    assert not A.satisfies("fasta", "fasta.target_decoy")
    assert not A.satisfies("fastaX", "fasta")


def test_an_unknown_parent_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "t.yaml"
    p.write_text("schema_version: 1\ntypes:\n  - {id: a.b, extensions: [.x]}\n")
    with pytest.raises(A.ArtifactTypeError, match="unknown type"):
        A.load(p)


def test_a_duplicate_id_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "t.yaml"
    p.write_text("schema_version: 1\ntypes:\n  - {id: a}\n  - {id: a}\n")
    with pytest.raises(A.ArtifactTypeError, match="duplicate"):
        A.load(p)


def test_the_table_types_by_extension_only() -> None:
    """这里曾有 3 项测试，锁定 §7.2 的内容嗅探（sniff / sniff_matches）。两年里
    没有一个调用方，周期 2（债务 D6）连规则带函数一起删了——理由见 yaml 头部。
    留这一条挡回头路：一个文件是什么类型只由后缀（或生产者的 outputs 声明）决定，
    表本身不读文件，所以类型对象里不该再有内容检查这一维。"""
    assert not hasattr(A, "sniff_matches")
    assert not hasattr(A.load()["fasta.target_decoy"], "sniff")


def test_viewers_are_declared_in_the_shipped_table_and_inherit_to_refinements() -> None:
    t = A.load()
    assert t["prsm_tsv"].viewers == ("viewer-td", "facts_table", "table")
    assert A.viewers_of(t, "psm_tsv.sage") == ("facts_table", "table")  # inherited from psm_tsv
    assert A.viewers_of(t, "mzxml") == ("table",)  # undeclared
    assert A.viewers_of(t, None) == ("table",) and A.viewers_of(t, "nope") == ("table",)
    assert all(set(x.viewers) <= A.KNOWN_VIEWERS for x in t.values())


def test_an_unknown_viewer_id_is_refused(tmp_path: Path) -> None:
    p = tmp_path / "t.yaml"
    p.write_text("schema_version: 1\ntypes:\n  - {id: a, viewers: [nope]}\n")
    with pytest.raises(A.ArtifactTypeError, match="unknown viewer"):
        A.load(p)
    p.write_text("schema_version: 1\ntypes:\n  - {id: a, viewers: table}\n")
    with pytest.raises(A.ArtifactTypeError, match="must be a list"):
        A.load(p)


def test_viewer_button_coverage_is_not_smaller_than_the_old_tool_name_list() -> None:
    """P4-D2: the inspector's button used to follow a hard-coded tool list
    (viewer_client._VISUALIZABLE). It now follows the viewers each product type
    declares, so every tool that list names must still own at least one product
    type declaring viewer-td. mzXML / mgf are left out on purpose: the importer
    behind msconvert's MZML_ONLY is only known to take mzML."""
    from topdown_agent.service import registry
    from topdown_agent.service.specs import TOOL_SPECS

    table = A.load()
    with_td = {tid for tid in table if "viewer-td" in A.viewers_of(table, tid)}
    assert {"mzml", "prsm_tsv", "proteoform_tsv"} <= with_td
    assert not {"diann_report", "diann_pg_matrix"} & with_td     # G4FIX-1: no all_report.parquet to import
    view = registry.view(None)
    for tool in (n for n, s in TOOL_SPECS.items() if s.viewer.imports):
        spec = view.tools.get(tool) or view.disabled.get(tool)
        assert spec is not None, tool
        assert {o.type for o in spec.outputs} & with_td, f"{tool}: no product type declares viewer-td"


def test_pack_local_types_merge_and_reject_duplicates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Pack-local types/*.yaml merge with _formats/types.yaml and duplicate ids fail closed."""
    packs = tmp_path / "packs"
    shared = packs / "_formats" / "types.yaml"
    shared.parent.mkdir(parents=True)
    shared.write_text("schema_version: 1\ntypes:\n  - {id: base, extensions: [.tsv], description: Base}\n")
    local = packs / "demo" / "1.0" / "types" / "types.yaml"
    local.parent.mkdir(parents=True)
    local.write_text("schema_version: 1\ntypes:\n  - {id: base.sub, extensions: [.tsv], description: Sub}\n")
    monkeypatch.setattr(A, "PACKS_DIR", packs)
    monkeypatch.setattr(A, "TYPES_PATH", shared)
    A._load_cached.cache_clear()

    loaded = A.load(shared)
    assert "base" in loaded and "base.sub" in loaded

    local.write_text("schema_version: 1\ntypes:\n  - {id: base, extensions: [.tsv], description: Dup}\n")
    A._load_cached.cache_clear()
    with pytest.raises(A.ArtifactTypeError, match="duplicate id"):
        A.load(shared)
