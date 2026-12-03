"""S1-FU (DEC-154): inputs that share a file name are staged each into its own subdirectory.

The copy tier stages every input into the node directory, so two report directories'
``psm.tsv`` (tmtintegrator, any user-integrated tool) used to fail with
INPUT_NAME_CLASH. Now each input staged only because of the copy tier goes to ``.staging-inputs/<key of its source
directory>/<its own name>``: every path the tool gets is its own, the file name is
unchanged, inputs from one source directory stay together. Inputs whose names do not
clash keep the old layout; a clash between two DECLARED names (``staged_as``), or
between inputs the tool asks to have staged (``stage_all_inputs``/``staged_input_indexes``,
products named after the input), is still refused. Deletion stays with ``staging.remove_staged``.

Also: ``runner._write_run_manifest`` logged through a ``logger`` that did not exist.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pytest

from tests.invariants.conftest import (
    BENIGN_ARGV,
    TOOL_SPECS,
    materialise,
    run_stubbed,
    snapshot,
    snapshot_diff,
    stubbed_spec,
)
from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import runner, staging
from topdown_agent.service.execution.staging_io import (
    StagedNameClash,
    _clean_staged,
    _prepare_inputs,
    preview_inputs,
    staged_name_clashes,
)
from topdown_agent.service.specs import ToolSpec

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="stub tools are /bin/sh on POSIX")


@pytest.fixture(autouse=True)
def _own_settings(tmp_path, monkeypatch):
    # tool settings (degraded / trusted) are read from the workspace: keep them private
    monkeypatch.setenv("STUDIO_WORKSPACE", str(tmp_path / "ws"))


def _file(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _inp(path: Path, staged_as: str | None = None) -> InputSpec:
    return InputSpec(path=str(path), input_type=InputType.PRIMARY, name=path.name, staged_as=staged_as)


def _spec(*, mode: str = "copy", writes_beside: bool = False, indexes=()) -> ToolSpec:
    return ToolSpec(
        name="same-name-tool",  # type: ignore[arg-type]
        default_binary="python", version="t", supported_input_extensions=(),
        param_defs={}, expected_output_patterns=(),
        build_command=lambda *a: [], hooks={"parse_progress": lambda *a, **k: None, "validate_inputs": lambda *a: None},
        copy_reason=("writes_beside_inputs" if writes_beside else ("modifies_inputs" if mode == "copy" else None)),
        staged_input_indexes=indexes,
    )


def _prepare(spec, specs, out, run_id):
    with staging.run_scope(out, [s.path for s in specs], run_id, {}):
        return _prepare_inputs(spec, tuple(specs), out, run_id=run_id)


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------- tool shapes

TOOL_CASES = [
    ("tmtintegrator", ["n1/report/psm.tsv", "n2/report/psm.tsv"]),
]


@pytest.mark.parametrize("tool,names", TOOL_CASES, ids=[c[0] for c in TOOL_CASES])
async def test_copy_tier_runs_same_named_inputs_each_on_its_own_path(tmp_path, tool, names):
    inputs, params = materialise(tmp_path, tool, names)
    for i, p in enumerate(inputs):
        p.write_text(p.read_text() + f"# sample {i}\n")      # different files, one name
    seen: dict = {}

    def stub(argv, params, prepared, out):
        seen["prepared"] = [Path(p) for p in prepared]
        return list(BENIGN_ARGV)

    spec, probe = stubbed_spec(TOOL_SPECS[tool], stub)
    before = snapshot(tmp_path / "in")
    out = tmp_path / "node"
    result = await run_stubbed(spec, inputs, params, out)
    # the stub makes no products, so the run may end on missing outputs; staging must not stop it
    assert result.error_code != "INPUT_NAME_CLASH", result.error_message
    assert probe.reached, probe.error
    assert (out / "stub_ran.txt").is_file(), (result.status, result.error_code, result.error_message)
    prepared = seen["prepared"]
    assert len(set(prepared)) == len(prepared), prepared
    for src, got in zip(inputs, prepared):
        assert got.name == src.name                   # the tool sees the original file name
        assert got != src and out in got.parents       # a copy inside the node directory
    assert not any(snapshot_diff(before, snapshot(tmp_path / "in")).values())
    # every staged copy was cleaned up after the run: only through remove_staged
    assert not list((out / ".staging-inputs").rglob("psm.tsv"))


async def test_staged_copies_carry_their_own_contents(tmp_path):
    a = _file(tmp_path / "e1" / "psm.tsv", "A\n")
    b = _file(tmp_path / "e2" / "psm.tsv", "B\n")
    out = tmp_path / "node"
    out.mkdir()
    prepared, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")
    assert [p.read_text() for p in prepared] == ["A\n", "B\n"]
    assert [p.name for p in prepared] == ["psm.tsv", "psm.tsv"]
    assert prepared[0].parent != prepared[1].parent
    # each subdirectory carries its source directory's name (TMT-Integrator's experiment name)
    assert [p.parent.name for p in prepared] == ["e1", "e2"]
    assert all(not os.path.samefile(p, s) for p, s in zip(prepared, (a, b)))
    # preview (command shown before the run) and the submit-time check agree
    assert list(preview_inputs(_spec(), (_inp(a), _inp(b)), out)) == list(prepared)
    assert staged_name_clashes(_spec(), (_inp(a), _inp(b)), out) == []
    _clean_staged(staged)
    assert not prepared[0].exists() and not prepared[1].exists()
    assert (a.read_text(), b.read_text()) == ("A\n", "B\n")


def test_inputs_from_one_directory_stay_together(tmp_path):
    e1p, e1r = _file(tmp_path / "e1" / "psm.tsv", "1p"), _file(tmp_path / "e1" / "protein.tsv", "1r")
    e2p, e2r = _file(tmp_path / "e2" / "psm.tsv", "2p"), _file(tmp_path / "e2" / "protein.tsv", "2r")
    solo = _file(tmp_path / "e1" / "peptide.tsv", "1x")
    out = tmp_path / "node"
    out.mkdir()
    prepared, _ = _prepare(_spec(), [_inp(p) for p in (e1p, e1r, e2p, e2r, solo)], out, "r1")
    assert prepared[0].parent == prepared[1].parent == prepared[4].parent
    assert prepared[2].parent == prepared[3].parent != prepared[0].parent
    assert [p.read_text() for p in prepared] == ["1p", "1r", "2p", "2r", "1x"]


def test_directories_with_one_name_get_numbered_keys(tmp_path):
    a = _file(tmp_path / "n1" / "report" / "psm.tsv", "A")
    b = _file(tmp_path / "n2" / "report" / "psm.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    prepared, _ = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")
    assert [p.parent.name for p in prepared] == ["report", "report_2"]
    assert [p.read_text() for p in prepared] == ["A", "B"]


def test_names_that_do_not_clash_keep_the_old_layout(tmp_path):
    a = _file(tmp_path / "e1" / "a.tsv", "A")
    b = _file(tmp_path / "e2" / "b.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    prepared, _ = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")
    assert list(prepared) == [out / "a.tsv", out / "b.tsv"]
    assert not (out / ".staging-inputs").exists()


@pytest.mark.parametrize("writes_beside", [True, False], ids=["writes_beside", "indexes"])
def test_inputs_the_tool_asks_to_have_staged_still_refuse_one_name(tmp_path, writes_beside):
    # writes_beside_inputs / staged_input_indexes: products are named beside inputs in output_dir,
    # so two inputs with one name stay refused (P0-2, P3-A2).
    a = _file(tmp_path / "e1" / "x.mzML", "A")
    b = _file(tmp_path / "e2" / "x.mzML", "B")
    out = tmp_path / "node"
    out.mkdir()
    spec = _spec(mode="link", writes_beside=writes_beside, indexes=() if writes_beside else (0, 1))
    with pytest.raises(StagedNameClash):
        _prepare(spec, [_inp(a), _inp(b)], out, "r1")
    assert staged_name_clashes(spec, (_inp(a), _inp(b)), out)
    assert (a.read_text(), b.read_text()) == ("A", "B")


def test_a_copy_only_input_yields_to_one_the_tool_asked_for(tmp_path):
    a = _file(tmp_path / "e1" / "psm.tsv", "A")
    b = _file(tmp_path / "e2" / "psm.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    prepared, _ = _prepare(_spec(indexes=(1,)), [_inp(a), _inp(b)], out, "r1")
    assert prepared[1] == out / "psm.tsv" and prepared[1].read_text() == "B"
    assert prepared[0] == out / ".staging-inputs" / "e1" / "psm.tsv" and prepared[0].read_text() == "A"


def test_two_declared_names_that_clash_are_still_refused(tmp_path):
    a = _file(tmp_path / "e1" / "a.tsv", "A")
    b = _file(tmp_path / "e2" / "b.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    specs = [_inp(a, staged_as="p.tsv"), _inp(b, staged_as="p.tsv")]
    with pytest.raises(StagedNameClash):
        _prepare(_spec(), specs, out, "r1")
    assert staged_name_clashes(_spec(), tuple(specs), out)


def test_undeclared_input_yields_to_a_declared_name(tmp_path):
    a = _file(tmp_path / "e1" / "psm.tsv", "A")
    b = _file(tmp_path / "e2" / "other.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    prepared, _ = _prepare(_spec(), [_inp(a), _inp(b, staged_as="psm.tsv")], out, "r1")
    assert prepared[1] == out / "psm.tsv" and prepared[1].read_text() == "B"
    assert prepared[0].name == "psm.tsv" and prepared[0].parent != out and prepared[0].read_text() == "A"


# --------------------------------------------------------------------------- reruns

def test_rerun_after_a_killed_run_replaces_its_own_subdirectory_copies(tmp_path):
    a = _file(tmp_path / "e1" / "psm.tsv", "A1")
    b = _file(tmp_path / "e2" / "psm.tsv", "B1")
    out = tmp_path / "node"
    out.mkdir()
    first, _ = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")       # never cleaned up (killed)
    ledger = json.loads((out / ".run" / "staging-created.json").read_text())
    keys = {staging._ledger_key(out, p) for p in first}
    assert keys <= set(ledger), (keys, sorted(ledger))                 # ownership covers the subdirs
    b.write_text("B2-longer")                                          # the source changed meanwhile
    second, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r2")
    assert list(second) == list(first)                                 # same, stable places
    assert [p.read_text() for p in second] == ["A1", "B2-longer"]
    assert not (out / ".staging-legacy").exists()                      # own copies, not someone else's
    _clean_staged(staged)
    assert not any(p.exists() for p in second)
    assert (a.read_text(), b.read_text()) == ("A1", "B2-longer")


def test_rerun_keeps_an_unowned_file_in_the_subdirectory(tmp_path):
    a = _file(tmp_path / "e1" / "psm.tsv", "A")
    b = _file(tmp_path / "e2" / "psm.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    first, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")
    _clean_staged(staged)
    _file(first[0], "PUT THERE BY THE USER")                           # not built by staging
    second, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r2")
    assert second[0].read_text() == "A"
    kept = [p for p in (out / ".staging-legacy").rglob("psm.tsv-*") if p.is_file() and p.suffix != ".json"]
    assert [p.read_text() for p in kept] == ["PUT THERE BY THE USER"]
    _clean_staged(staged)
    assert (a.read_text(), b.read_text()) == ("A", "B")


# --------------------------------------------------------------------------- runner logger

def test_run_manifest_failure_is_logged_not_raised(tmp_path, monkeypatch, caplog):
    def broken(*a, **k):
        raise OSError("disk went away")
    monkeypatch.setattr(runner.run_records, "write_manifest", broken)
    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        runner._write_run_manifest(str(tmp_path), "r1", "/bin/true", [], [])
    assert any("run manifest not written" in r.getMessage() for r in caplog.records)


def test_an_isolated_input_cannot_land_on_a_same_named_inputs_subdirectory(tmp_path):
    # An input already in the node directory is isolated under .staging-inputs/<its name>; that
    # place must not coincide with a same-named input's subdirectory: the key steps aside.
    out = tmp_path / "node"
    x = _file(tmp_path / "x" / "exp1" / "psm.tsv", "X")
    y = _file(tmp_path / "y" / "exp1" / "psm.tsv", "Y")
    inside = _file(out / "exp1" / "psm.tsv", "IN-PLACE")
    prepared, _ = _prepare(_spec(), [_inp(x), _inp(y), _inp(inside, staged_as="exp1/psm.tsv")], out, "r1")
    assert [p.read_text() for p in prepared] == ["X", "Y", "IN-PLACE"]
    assert len(set(prepared)) == 3
    assert (x.read_text(), y.read_text(), inside.read_text()) == ("X", "Y", "IN-PLACE")


# --------------------------------------------------------------------------- review round 1

def test_a_key_never_takes_another_source_directorys_own_name(tmp_path):
    # REVIEW-B P2-1: exp1, exp1, exp1_2 -> the real exp1_2 keeps its name (TMT-Integrator's label)
    a = _file(tmp_path / "a" / "exp1" / "psm.tsv", "A")
    b = _file(tmp_path / "b" / "exp1" / "psm.tsv", "B")
    c = _file(tmp_path / "c" / "exp1_2" / "psm.tsv", "C")
    d = _file(tmp_path / "d" / "exp1_2" / "psm.tsv", "D")      # c's name is duplicated too
    out = tmp_path / "node"
    out.mkdir()
    specs = [_inp(a), _inp(b), _inp(c), _inp(d)]
    prepared, _ = _prepare(_spec(), specs, out, "r1")
    got = [(p.parent.name, p.read_text()) for p in prepared]
    assert [t for _, t in got] == ["A", "B", "C", "D"]
    assert len({k for k, _ in got}) == 4
    assert got[0][0] == "exp1" and got[2][0] == "exp1_2", got
    assert list(preview_inputs(_spec(), tuple(specs), out)) == list(prepared)
    e = _file(tmp_path / "e" / "exp1_2" / "psm.tsv", "E")      # a lone exp1_2 among two exp1
    out2 = tmp_path / "node2"
    out2.mkdir()
    prepared, _ = _prepare(_spec(), [_inp(a), _inp(b), _inp(e)], out2, "r1")
    assert [(p.parent.name, p.read_text()) for p in prepared][2] == ("exp1_2", "E")


@pytest.mark.parametrize("inside_first", [True, False], ids=["inside-first", "inside-last"])
def test_a_key_never_lands_on_an_isolated_input_in_the_node_directory(tmp_path, inside_first):
    # REVIEW-A P1: node/exp1/ (an input already in the node dir, isolated to .staging-inputs/exp1)
    # and two psm.tsv from directories named exp1: every path keeps its own contents
    out = tmp_path / "node"
    inside = _file(out / "exp1" / "psm.tsv", "IN-PLACE").parent
    x = _file(tmp_path / "x" / "exp1" / "psm.tsv", "X")
    y = _file(tmp_path / "y" / "exp1" / "psm.tsv", "Y")
    order = [inside, x, y] if inside_first else [x, y, inside]
    specs = [_inp(p) for p in order]
    prepared, staged = _prepare(_spec(), specs, out, "r1")
    seen = {str(s): ((p / "psm.tsv") if p.is_dir() else p).read_text() for s, p in zip(order, prepared)}
    assert seen == {str(inside): "IN-PLACE", str(x): "X", str(y): "Y"}, seen
    assert list(preview_inputs(_spec(), tuple(specs), out)) == list(prepared)
    _clean_staged(staged)
    assert ((inside / "psm.tsv").read_text(), x.read_text(), y.read_text()) == ("IN-PLACE", "X", "Y")


def test_same_name_subdirs_collides_case_insensitively_across_subdirs(tmp_path):
    a = _file(tmp_path / "a" / "Exp1" / "psm.tsv", "A")
    b = _file(tmp_path / "b" / "exp1" / "psm.tsv", "B")
    out = tmp_path / "node"
    out.mkdir()
    prepared, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r1")
    assert [(p.parent.name, p.read_text()) for p in prepared] == [("Exp1", "A"), ("exp1_2", "B")]
    assert list(preview_inputs(_spec(), (_inp(a), _inp(b)), out)) == list(prepared)
    _clean_staged(staged)


@pytest.mark.parametrize(
    ("left", "right"),
    [("A.pin", "a.pin"), ("\u00e9.pin", "e\u0301.pin")],
    ids=["case", "nfc-nfd"],
)
def test_same_dir_variant_clash_is_caught_before_submit_and_at_runtime(tmp_path, left, right):
    a = _file(tmp_path / "Exp1" / left, "A")
    b = _file(tmp_path / "Exp1" / right, "B")
    out = tmp_path / "node"
    out.mkdir()
    spec = TOOL_SPECS["percolator"]
    assert staged_name_clashes(spec, (_inp(a), _inp(b)), out)
    with pytest.raises(StagedNameClash):
        _prepare(spec, [_inp(a), _inp(b)], out, "r1")


def test_isolated_copy_variant_clash_is_caught_before_submit(tmp_path):
    out = tmp_path / "node"
    a = _file(out / "A.tsv", "A")
    b = _file(out / "a.tsv", "B")
    spec = _spec(mode="copy", indexes=(0, 1))
    assert staged_name_clashes(spec, (_inp(a), _inp(b)), out)
    with pytest.raises(StagedNameClash):
        _prepare(spec, [_inp(a), _inp(b)], out, "r1")


@pytest.mark.parametrize(
    ("stale_name", "new_name"),
    [("a.tsv", "A.tsv"), ("e\u0301.tsv", "\u00e9.tsv")],
    ids=["case", "nfd-nfc"],
)
def test_find_existing_matches_colliding_names_inside_staging_subdirs(tmp_path, stale_name, new_name):
    out = tmp_path / "node"
    _file(out / ".staging-inputs" / "e1" / stale_name, "OLD")
    a = _file(tmp_path / "e1" / new_name, "NEW-A")
    b = _file(tmp_path / "e2" / new_name, "NEW-B")
    prepared, staged = _prepare(_spec(), [_inp(a), _inp(b)], out, "r2")
    assert sorted(p.name for p in prepared[0].parent.iterdir()) == [new_name]
    assert prepared[0].read_text() == "NEW-A"
    legacy = [p.read_text() for p in (out / ".staging-legacy").rglob("*") if p.is_file() and p.suffix != ".json"]
    assert legacy == ["OLD"]
    _clean_staged(staged)


@pytest.mark.parametrize("case_id", [
    "percolator_same_dir_case",
    "percolator_same_dir_nfd",
    "isolated_copy_case",
    "copy_separate_dirs",
    "copy_case_dirs_separate",
    "isolated_and_external_dirs",
    "writes_beside_root_case",
])
def test_staged_name_clashes_agrees_with_runtime_claim(tmp_path, case_id):
    out = tmp_path / "node"
    out.mkdir()
    cases = {
        "percolator_same_dir_case": (
            TOOL_SPECS["percolator"],
            [_inp(_file(tmp_path / "Exp1" / "A.pin", "A")), _inp(_file(tmp_path / "Exp1" / "a.pin", "B"))],
            True,
        ),
        "percolator_same_dir_nfd": (
            TOOL_SPECS["percolator"],
            [_inp(_file(tmp_path / "Exp1" / "\u00e9.pin", "A")), _inp(_file(tmp_path / "Exp1" / "e\u0301.pin", "B"))],
            True,
        ),
        "isolated_copy_case": (
            _spec(mode="copy", indexes=(0, 1)),
            [_inp(_file(out / "A.tsv", "A")), _inp(_file(out / "a.tsv", "B"))],
            True,
        ),
        "copy_separate_dirs": (
            _spec(mode="copy"),
            [_inp(_file(tmp_path / "e1" / "psm.tsv", "A")), _inp(_file(tmp_path / "e2" / "psm.tsv", "B"))],
            False,
        ),
        "copy_case_dirs_separate": (
            _spec(mode="copy"),
            [
                _inp(_file(tmp_path / "a" / "Exp1" / "psm.tsv", "A")),
                _inp(_file(tmp_path / "b" / "exp1" / "psm.tsv", "B")),
            ],
            False,
        ),
        "isolated_and_external_dirs": (
            _spec(mode="copy"),
            [
                _inp(_file(tmp_path / "x" / "exp1" / "psm.tsv", "X")),
                _inp(_file(tmp_path / "y" / "exp1" / "psm.tsv", "Y")),
                _inp(_file(out / "exp1" / "psm.tsv", "IN"), staged_as="exp1/psm.tsv"),
            ],
            False,
        ),
        "writes_beside_root_case": (
            _spec(mode="link", writes_beside=True),
            [_inp(_file(tmp_path / "a" / "A.mzML", "A")), _inp(_file(tmp_path / "b" / "a.mzML", "B"))],
            True,
        ),
    }
    spec, specs, expected_clash = cases[case_id]
    preflight_clash = bool(staged_name_clashes(spec, tuple(specs), out))
    try:
        _, staged = _prepare(spec, specs, out, "r1")
        runtime_clash = False
        _clean_staged(staged)
    except StagedNameClash:
        runtime_clash = True
    assert preflight_clash is runtime_clash is expected_clash
