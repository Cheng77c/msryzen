"""iprophet build_command: the plan a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

BINARY = "/opt/philosopher"


def _main_argv(params: dict, inputs: tuple[Path, ...], out: Path) -> tuple[str, ...]:
    plan = hooks_module("iprophet").build_command({"binary_path": BINARY, **params}, inputs, out)
    (run,) = plan.main
    return run.argv


@pytest.mark.parametrize(
    ("min_prob", "expected"),
    [(0.0, []), (-1.0, []), (0.5, ["--minProb", "0.5"]), (1, ["--minProb", "1.0"])],
)
def test_min_prob_is_written_as_float_only_when_positive(
    min_prob: float, expected: list[str], tmp_path: Path,
) -> None:
    argv = _main_argv({"min_prob": min_prob}, (tmp_path / "a.pep.xml",), tmp_path)
    assert list(argv[8:-1]) == expected


def test_defaults_fill_decoy_threads_and_output(tmp_path: Path) -> None:
    argv = _main_argv({}, (tmp_path / "a.pep.xml",), tmp_path)
    assert argv == (BINARY, "iprophet", "--decoy", "rev_", "--threads", "4",
                    "--output", "interact.iproph", str(tmp_path / "a.pep.xml"))


def test_only_pepxml_inputs_become_positionals(tmp_path: Path) -> None:
    inputs = (tmp_path / "db.fasta", tmp_path / "a.pep.xml", tmp_path / "b.pepXML")
    argv = _main_argv({"no_nss": True, "length": True}, inputs, tmp_path)
    assert argv[-4:] == ("--length", "--nonss", str(inputs[1]), str(inputs[2]))


def test_without_pepxml_input_it_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="pep.xml"):
        hooks_module("iprophet").build_command({}, (tmp_path / "db.fasta",), tmp_path)


def test_workspace_init_in_output_dir_prepares_the_run(tmp_path: Path) -> None:
    plan = hooks_module("iprophet").build_command({"binary_path": BINARY}, (tmp_path / "a.pep.xml",), tmp_path)
    init = plan.steps[0]
    assert init.prepare and init.cwd == str(tmp_path)
    assert init.argv == (BINARY, "workspace", "--init", "--nocheck")
