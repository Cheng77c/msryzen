"""peptideprophet build_command: the plan a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import stepplan
from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

BINARY = "/opt/philosopher"


def _plan(params: dict, inputs: tuple[Path, ...], out: Path) -> stepplan.StepPlan:
    return hooks_module("peptideprophet").build_command({"binary_path": BINARY, **params}, inputs, out)


def _links(plan: stepplan.StepPlan) -> list[tuple[str, str]]:
    return [(s.src, s.dst) for s in plan.steps if isinstance(s, stepplan.Link)]


def test_pepxmls_are_linked_into_output_dir_calibrated_last(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    inputs = (up / "r_calibrated.pepXML", up / "db.fasta", up / "r.pepXML")
    plan = _plan({}, inputs, out)
    assert _links(plan) == [(str(up / "r.pepXML"), str(out / "r.pepXML")),
                            (str(up / "r_calibrated.pepXML"), str(out / "r_calibrated.pepXML"))]
    database, prophet = plan.main
    assert database.argv == (BINARY, "database", "--custom", str(up / "db.fasta"), "--prefix", "rev_", "--nodecoys")
    assert prophet.argv[-2:] == (str(out / "r.pepXML"), str(out / "r_calibrated.pepXML"))


def test_non_ascii_fasta_is_linked_under_an_ascii_name(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    fasta = up / "données" / "base.fasta"
    plan = _plan({}, (up / "r.pepXML", fasta), out)
    assert (str(fasta), str(out / "base.fasta")) in _links(plan)
    assert plan.main[1].argv[2:4] == ("--database", str(out / "base.fasta"))


@pytest.mark.parametrize(
    ("params", "output"),
    [({}, "interact"), ({"output_prefix": "x"}, "x"), ({"combine": False, "output_prefix": "x"}, "interact")],
)
def test_combine_decides_the_output_prefix(params: dict, output: str, tmp_path: Path) -> None:
    plan = _plan(params, (tmp_path / "r.pepXML", tmp_path / "db.fasta"), tmp_path / "out")
    argv = plan.main[1].argv
    assert argv[argv.index("--output") + 1] == output
    assert ("--combine" in argv) is params.get("combine", True)


def test_numeric_options_are_cast_and_unset_ones_absent(tmp_path: Path) -> None:
    params = {"min_prob": 0, "clevel": 2.0, "ppm": False, "glyc": True}
    argv = _plan(params, (tmp_path / "r.pepXML", tmp_path / "db.fasta"), tmp_path / "out").main[1].argv
    assert list(argv[6:argv.index("--output")]) == ["--accmass", "--nonparam", "--decoyprobs", "--combine",
                                                     "--minprob", "0.0", "--clevel", "2", "--glyc"]


@pytest.mark.parametrize(("names", "message"), [(("db.fasta",), "pepXML"), (("r.pepXML",), "fasta")])
def test_missing_role_is_refused(names: tuple[str, ...], message: str, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=message):
        _plan({}, tuple(tmp_path / n for n in names), tmp_path / "out")
