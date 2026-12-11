"""Judgement and products after the tool-name branches moved into meta.yml (L2b §2 J1–J4)."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from topdown_agent.analysis import AnalysisResult
from topdown_agent.analysis.registry import ANALYZERS
from topdown_agent.service.claiming import judge
from topdown_agent.service.execution.post import _run_analysis
from topdown_agent.service.specs import TOOL_SPECS


def test_j1_several_matching_products_give_the_first_in_output_order(monkeypatch, tmp_path):
    seen: list[str] = []

    def fake(path, **_kwargs):
        seen.append(path)
        return AnalysisResult(tool="", file_type="pbf", profile={})

    monkeypatch.setitem(ANALYZERS, "pbf_file", fake)
    files = (str(tmp_path / "b.pbf"), str(tmp_path / "a.pbf"))
    _run_analysis(TOOL_SPECS["pbfgen"], files, {})
    _run_analysis(TOOL_SPECS["pbfgen"], files[::-1], {})
    assert seen == [files[0], files[1]]


def test_j1_a_preferred_suffix_wins_over_output_order(monkeypatch, tmp_path):
    seen: list[str] = []
    monkeypatch.setitem(ANALYZERS, "ic_identification_tables",
                        lambda path, **_k: seen.append(path) or AnalysisResult("", "tsv", {}))
    target, tda = str(tmp_path / "x_IcTarget.tsv"), str(tmp_path / "x_IcTda.tsv")
    _run_analysis(TOOL_SPECS["mspathfindert"], (target, tda), {})
    assert seen == [tda]


_FACTS_SNAPSHOT = Path(__file__).resolve().parents[1] / "fixtures" / "facts_spec_snapshot.json"


@pytest.mark.parametrize("tool", sorted(n for n, s in TOOL_SPECS.items() if s.facts))
def test_j2_facts_keep_the_declared_order(tool):
    declared = json.loads(_FACTS_SNAPSHOT.read_text(encoding="utf-8"))[tool]
    assert list(TOOL_SPECS[tool].facts) == list(declared)
    assert json.dumps(TOOL_SPECS[tool].facts, ensure_ascii=False) == json.dumps(declared, ensure_ascii=False)


def _no_required(tool: str):
    return replace(TOOL_SPECS[tool], outputs=(), required_any=(), expected_output_patterns=())


def test_j3_the_four_tools_that_accept_a_nonzero_exit_with_outputs():
    assert {n for n, s in TOOL_SPECS.items() if s.accept_nonzero_exit_if_output_valid} == {
        "mspathfindert", "crystalc", "percolator-to-pepxml", "ptmshepherd"}


@pytest.mark.parametrize("tool", ["mspathfindert", "crystalc", "percolator-to-pepxml", "ptmshepherd"])
def test_j3_a_nonzero_exit_with_outputs_completes_with_a_warning(tool, tmp_path: Path):
    verdict = judge(_no_required(tool), 3, (), tmp_path)
    assert verdict.status == "completed" and verdict.warnings


def test_j3_a_tool_without_the_declaration_fails_on_the_same_exit(tmp_path: Path):
    assert judge(_no_required("topfd"), 3, (), tmp_path).status == "failed"


def test_j4_the_three_tools_whose_exit_code_is_a_hash():
    assert {n for n, s in TOOL_SPECS.items() if s.exit_code_is_hash} == {
        "pbfgen", "promex", "mspathfindert"}


_CRASH = 0xC0000005     # an NTSTATUS crash status, or a hash an exit_code_is_hash tool ended with


def test_j4_a_hash_exit_with_products_completes_and_a_crash_does_not(tmp_path: Path):
    """exit_code_is_hash keeps a crash-range code from being judged a crash: MSPathFinderT
    (hash, accepts a non-zero exit with products) completes, Crystal-C (no hash) fails."""
    assert judge(_no_required("mspathfindert"), _CRASH, (), tmp_path).status == "completed"
    assert judge(_no_required("crystalc"), _CRASH, (), tmp_path).status == "failed"


def test_j4_a_hash_exit_is_not_explained_as_a_crash(tmp_path: Path):
    hashed = judge(_no_required("pbfgen"), _CRASH, (), tmp_path)
    plain = judge(_no_required("topfd"), _CRASH, (), tmp_path)
    assert hashed.status == plain.status == "failed"
    assert "0xC0000005" in plain.message and "0xC0000005" not in hashed.message
