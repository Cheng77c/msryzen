"""percolator-to-pepxml build_command: the positionals a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

JAR = "/t/fragpipe.jar"
MAIN_CLASS = "org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML"


def _inputs(up: Path, pepxml: str = "run.pepXML") -> tuple[Path, ...]:
    return (up / "run_percolator_target_psms.tsv", up / pepxml, up / "run.pin",
            up / "run_percolator_decoy_psms.tsv", up / "run.mzML")


def _build(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str]:
    return hooks_module("percolator-to-pepxml").build_command({"jar_path": JAR, **params}, inputs, out)


def test_inputs_are_picked_by_name_into_fixed_positions(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    cmd = _build({}, _inputs(up), out)
    assert cmd == ["java", "-cp", JAR, MAIN_CLASS,
                   str(up / "run.pin"), str(up / "run"),
                   str(up / "run_percolator_target_psms.tsv"), str(up / "run_percolator_decoy_psms.tsv"),
                   str(out / "interact-run"), "DDA", "0.0", str(up / "run.mzML"), ""]


@pytest.mark.parametrize("pepxml", ["run_rank1.pepXML", "run_rank12.pepXML"])
def test_dia_rank_suffix_is_stripped_from_the_run_name(pepxml: str, tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    cmd = _build({}, _inputs(up, pepxml), out)
    assert cmd[5] == str(up / "run")
    assert cmd[8] == str(out / "interact-run")


def test_rank_inside_the_name_is_kept(tmp_path: Path) -> None:
    cmd = _build({}, _inputs(tmp_path, "run_rank1_x.pepXML"), tmp_path)
    assert cmd[5] == str(tmp_path / "run_rank1_x")


def test_params_fill_data_type_probability_and_fasta(tmp_path: Path) -> None:
    params = {"binary_path": "/j/java", "data_type": "DIA", "min_prob": 1, "updated_fasta_path": "/db.fasta"}
    cmd = _build(params, _inputs(tmp_path), tmp_path)
    assert cmd[0] == "/j/java"
    assert cmd[9:11] == ["DIA", "1.0"]
    assert cmd[-1] == "/db.fasta"


def test_missing_role_is_refused_with_its_name(tmp_path: Path) -> None:
    inputs = tuple(p for p in _inputs(tmp_path) if p.suffix != ".mzML")
    with pytest.raises(InputError, match="lcmsPath"):
        _build({}, inputs, tmp_path)
