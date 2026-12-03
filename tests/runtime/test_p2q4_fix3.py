"""P2-Q4 fix round 3 (DEC-079 supplement 2): ``extra_params`` may rewrite a key that several
parameters render together. It is taken back to the parameters when it can be, recorded under the
file's key when it cannot, and refused only when it cannot be rendered or contradicts a parameter."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.runtime import _tool_render as tr
from topdown_agent.runtime import extra_keys
from topdown_agent.runtime import param_record as pr
from topdown_agent.service.specs import TOOL_SPECS

SPEC = TOOL_SPECS["msfragger-closed"]


@pytest.fixture(scope="module")
def work(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("render3")


def _eff(graph: dict):
    return pr.effective(SPEC, graph=graph, params=dict(graph), total=8)


@pytest.mark.parametrize("text,lo,hi", [("digest_mass_range = 600 4000", 600.0, 4000.0),
                                        ("digest_mass_range=500 5000", 500.0, 5000.0),
                                        ("digest = x\ndigest_mass_range = 450.5 6000", 450.5, 6000.0)])
def test_a_rewrite_of_the_mass_range_is_taken_back_to_its_two_parameters(text, lo, hi, work) -> None:
    graph = {"extra_params": text}
    assert extra_keys.extra_conflicts(SPEC, graph) == []
    eff = _eff(graph)
    assert (eff.values["digest_min_mass"], eff.values["digest_max_mass"]) == (lo, hi)
    file_value = tr.file_keys(tr.render("msfragger-closed", {**eff.values, **eff.run_params}, work))["digest_mass_range"]
    assert [float(x) for x in file_value.split()] == [lo, hi]            # what the tool is handed
    traced = {o["k"]: o for o in eff.trace if o["reason"] == "EXTRA_PARAMS"}
    if (lo, hi) == (500.0, 5000.0):
        assert not traced                                               # the default: nothing was changed
    else:
        assert (traced["digest_min_mass"]["to"], traced["digest_max_mass"]["to"]) == (lo, hi)
        assert traced["digest_min_mass"]["by"] == "user"


@pytest.mark.parametrize("key,value", [("add_C_cysteine", "0"), ("precursor_mass_lower", "-50"),
                                       ("use_detailed_offsets", "1")])
def test_a_key_no_parameter_stands_for_is_recorded_under_the_files_key(key, value, work) -> None:
    graph = {"extra_params": f"{key} = {value}"}
    assert extra_keys.extra_conflicts(SPEC, graph) == []
    eff = _eff(graph)
    assert eff.values[key] == value
    assert [(o["k"], o["to"], o["reason"]) for o in eff.trace if o["k"] == key] == [(key, value, "EXTRA_PARAMS")]
    assert tr.file_keys(tr.render("msfragger-closed", {**eff.values, **eff.run_params}, work))[key] == value


@pytest.mark.parametrize("graph", [
    {"extra_params": "digest_mass_range = 500"},                          # one number for two parameters
    {"extra_params": "digest_mass_range = a b"},
    {"extra_params": "digest_mass_range = 1 2 3"},
    {"extra_params": "digest_mass_range = 600 5000", "digest_min_mass": 700.0},   # contradicts its parameter
    {"extra_params": "digest_mass_range = 600 5000", "digest_max_mass": "4000"},
    {"extra_params": "digest_mass_range = 600 5000", "digest_min_mass": 500.0},   # the default, written
    {"extra_params": "digest_mass_range = 600 5000", "digest_min_mass": 500},
])
def test_an_entry_that_cannot_be_rendered_or_contradicts_its_parameter_is_refused(graph) -> None:
    assert extra_keys.extra_conflicts(SPEC, graph) == ["digest_mass_range"]


@pytest.mark.parametrize("graph", [
    {"extra_params": "digest_mass_range = 600 5000", "digest_min_mass": 600.0},   # agrees
    {"extra_params": "digest_mass_range = 600 5000", "digest_min_mass": "600"},
    {"extra_params": "digest_mass_range = 600 5000", "digest_max_mass": 5000.0},
])
def test_an_entry_that_agrees_with_its_parameter_is_not_refused(graph) -> None:
    assert extra_keys.extra_conflicts(SPEC, graph) == []
    assert _eff(graph).values["digest_min_mass"] == 600.0


@pytest.mark.parametrize("text", ["digest_mass_range = 600 5000\ndigest_min_mass = 700",
                                  "digest_min_mass = 700\ndigest_mass_range = 600 5000",
                                  "digest_mass_range = 600 5000\ndigest_min_mass = 600"])
def test_a_range_and_one_of_its_parameters_in_one_block_are_refused(text) -> None:
    assert "digest_min_mass" in extra_keys.extra_conflicts(SPEC, {"extra_params": text})


@pytest.mark.parametrize("tool,text", [
    ("msfragger-closed", "digest_min_mass = 700"), ("msfragger-closed", "digest_max_mass = 4000"),
    ("msfragger-closed", "precursor_true_tolerance_ppm = 12"), ("msfragger-closed", "enzyme_name = trypsin"),
    ("msfragger-closed", "tmt_label_mass = 229.1629"), ("msfragger-closed", "precursor_tolerance_ppm = 10"),
    ("msbooster", "threads = 4"), ("msbooster", "ppm_tolerance = 12"), ("ptmshepherd", "diag_ions_normalize = true"), ("diaumpire", "threads = 4"), ("ptmshepherd", "glyco_mode = true"),
])
def test_a_declared_parameter_name_that_is_not_a_key_of_the_file_is_refused(tool, text) -> None:
    key = text.split("=")[0].strip()
    assert extra_keys.extra_conflicts(TOOL_SPECS[tool], {"extra_params": text}) == [key]


def test_the_file_key_of_a_parameter_and_names_that_are_keys_are_not_refused() -> None:
    for tool, text in [("msfragger-closed", "precursor_true_tolerance = 12"), ("msfragger-closed", "calibrate_mass = 0"),
                       ("msfragger-closed", "digest_min_length = 6"), ("msbooster", "numThreads = 4"),
                       ("diaumpire", "Thread = 4"), ("ptmshepherd", "run_glyco_mode = true")]:
        assert extra_keys.extra_conflicts(TOOL_SPECS[tool], {"extra_params": text}) == [], text


@pytest.mark.parametrize("tool", sorted(tr.PROFILES))
def test_every_parameter_the_file_does_not_carry_by_name_is_refused_by_name(tool, work) -> None:
    """Derived by rendering: a parameter that changes the file but no key of its own name."""
    spec = TOOL_SPECS[tool]
    inf = tr.influence(tool, work)
    keys = set(inf)
    params = set().union(*inf.values()) if inf else set()
    missed = sorted(p for p in params if p not in keys and not extra_keys.not_a_key(spec, p))
    assert not missed, missed


def test_every_tool_that_takes_extra_params_is_probed_by_rendering() -> None:
    """A new tool with an ``extra_params`` escape hatch fails here until it has a render profile,
    so the derived check above covers it."""
    taking = sorted(n for n, s in TOOL_SPECS.items() if "extra_params" in s.param_defs)
    assert taking == sorted(tr.PROFILES), (taking, sorted(tr.PROFILES))
