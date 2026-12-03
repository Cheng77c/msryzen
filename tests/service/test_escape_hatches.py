"""Escape hatches: at most one per program a tool runs (L2b §3.2, §4.2; decision L2b-Q-HATCH).

E1 a single-program tool cannot declare two hatches by naming two programs; E2 an `extra_*`
param the escape_hatch section does not declare is refused; E3 EasyPQP loads with one hatch per
program, and each is appended only to its own program's command.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from topdown_agent.service import tooldefs
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.toolpacks import ToolpackError

DEMO = Path(__file__).parent / "_toolpack_fixtures" / "demotool"


def _pack(tmp_path: Path, mutate) -> Path:
    dst = tmp_path / "demotool"
    shutil.copytree(DEMO, dst)
    f = dst / "tool.yaml"
    data = yaml.safe_load(f.read_text())
    mutate(data)
    f.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return dst


def _two_programs(data: dict) -> None:
    data["params"].append({"name": "extra_params", "type": "str", "default": "",
                           "description": "second hatch"})
    data["escape_hatch"] = [{"param": "extra_cmdline", "style": "argv", "program": "a"},
                            {"param": "extra_params", "style": "key_value", "program": "b"}]


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_e1_an_argv_tool_naming_two_programs_still_gets_one_hatch(tmp_path, origin):
    with pytest.raises(ToolpackError, match="at most one escape hatch"):
        tooldefs.load(_pack(tmp_path, _two_programs), origin=origin, strict=True)


def _undeclared(data: dict) -> None:
    data.pop("escape_hatch", None)


@pytest.mark.parametrize("origin", ["user", "workspace"])
def test_e2_an_extra_param_the_section_does_not_declare_is_refused(tmp_path, origin):
    with pytest.raises(ToolpackError, match="not declared in escape_hatch.*extra_cmdline"):
        tooldefs.load(_pack(tmp_path, _undeclared), origin=origin, strict=False)


def test_e2_a_declared_hatch_loads_as_one_tuple_entry(tmp_path):
    spec = tooldefs.load(_pack(tmp_path, lambda d: None), origin="user", strict=True)
    assert [(h.param, h.style) for h in spec.escape_hatches] == [("extra_cmdline", "argv")]


def test_e2_a_hatch_param_that_is_not_a_param_is_refused(tmp_path):
    def mutate(data: dict) -> None:
        data["escape_hatch"] = {"param": "extra_nothing", "style": "argv"}
    with pytest.raises(ToolpackError, match="extra_nothing"):
        tooldefs.load(_pack(tmp_path, mutate), origin="user", strict=False)


def test_e3_easypqp_loads_with_one_hatch_per_program():
    hatches = TOOL_SPECS["easypqp"].escape_hatches
    assert [(h.program, h.param) for h in hatches] == [
        ("convert", "extra_convert_cmdline"), ("library", "extra_library_cmdline")]
    assert not hasattr(tooldefs, "_TWO_HATCHES")


def test_e3_each_easypqp_hatch_reaches_only_its_program(tmp_path):
    spec = TOOL_SPECS["easypqp"]
    out = tmp_path / "out"
    out.mkdir()
    mzml = tmp_path / "run.mzML"
    mzml.write_text("x")
    pep = tmp_path / "interact-run.pep.xml"
    pep.write_text("x")
    psm = tmp_path / "psm.tsv"
    psm.write_text("x")
    params = {**{n: p.default for n, p in spec.param_defs.items()},
              "extra_convert_cmdline": "--conv-only", "extra_library_cmdline": "--lib-only"}
    plan = spec.build_command(params, (pep, mzml, psm), out)
    commands = [list(step.argv) for step in plan.steps if hasattr(step, "argv")]
    convert = [c for c in commands if "--conv-only" in c]
    library = [c for c in commands if "--lib-only" in c]
    assert convert and library and not any(set(c) >= {"--conv-only", "--lib-only"} for c in commands)
    assert all("library" in c for c in library) and not any("library" in c for c in convert)


def test_every_builtin_hatch_param_is_declared_and_not_core():
    for name, spec in TOOL_SPECS.items():
        hatch_params = {h.param for h in spec.escape_hatches}
        extras = {p for p in spec.param_defs if p.startswith("extra_")}
        assert extras == hatch_params, name
        assert not any(spec.param_defs[p].primary for p in hatch_params), name


# ── review P1-1: the per-program rule has no way round it ─────────────────────────────────────

def _two_step(data: dict, programs: list, pieces_in_first: bool) -> None:
    data["params"].append({"name": "extra_two", "type": "str", "default": "", "description": "x"})
    first = ["binary", "extra:extra_cmdline"] + (["extra:extra_two"] if pieces_in_first else [])
    second = ["binary"] + ([] if pieces_in_first else ["extra:extra_two"])
    data["run"] = {"kind": "steps", "steps": {"chain": "bash", "steps": [{"args": first}, {"args": second}]}}
    data["escape_hatch"] = [{"param": "extra_cmdline", "style": "argv", "program": programs[0]},
                            {"param": "extra_two", "style": "argv", "program": programs[1]}]


@pytest.mark.parametrize("programs", [[" ", "  "], ["", "b"], ["a", " a "]])
def test_p1_1_a_blank_or_repeated_program_is_refused(tmp_path, programs):
    with pytest.raises(ToolpackError, match="program"):
        tooldefs.load(_pack(tmp_path, lambda d: _two_step(d, programs, False)), origin="user", strict=False)


def test_p1_1_one_step_appending_two_hatches_is_refused(tmp_path):
    with pytest.raises(ToolpackError, match="at most one escape hatch"):
        tooldefs.load(_pack(tmp_path, lambda d: _two_step(d, ["a", "b"], True)), origin="user", strict=False)


def test_p1_1_two_hatches_on_two_steps_load(tmp_path):
    spec = tooldefs.load(_pack(tmp_path, lambda d: _two_step(d, [" a ", "b"], False)),
                         origin="user", strict=False)
    assert [h.program for h in spec.escape_hatches] == ["a", "b"]


def test_p1_1_a_list_names_a_program_even_with_one_item(tmp_path):
    def mutate(data: dict) -> None:
        data["escape_hatch"] = [{"param": "extra_cmdline", "style": "argv"}]
    with pytest.raises(ToolpackError, match="program"):
        tooldefs.load(_pack(tmp_path, mutate), origin="user", strict=False)
