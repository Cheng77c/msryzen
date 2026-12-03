"""promex build_command: the argv shape a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.tooldefs import hooks_module

BINARY = "/opt/informed-proteomics/ProMex.exe"


def _build(params: dict, pbf: Path, out: Path) -> list[str]:
    return hooks_module("promex").build_command({"binary_path": BINARY, **params}, (pbf,), out)


def test_input_staged_in_output_dir_is_passed_by_bare_name(tmp_path: Path) -> None:
    cmd = _build({}, tmp_path / "run.pbf", tmp_path)
    assert cmd == [BINARY, "-i=run.pbf", "-o=."]


def test_input_outside_output_dir_keeps_its_path(tmp_path: Path) -> None:
    pbf = tmp_path / "upstream" / "run.pbf"
    cmd = _build({}, pbf, tmp_path / "out")
    assert cmd[1:3] == [f"-i={pbf}", "-o=."]


def test_launcher_path_goes_before_the_binary(tmp_path: Path) -> None:
    cmd = _build({"launcher_path": "/usr/bin/wine"}, tmp_path / "run.pbf", tmp_path)
    assert cmd[:2] == ["/usr/bin/wine", BINARY]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, []), (False, ["-FeatureMap:false"]), (True, ["-FeatureMap:true"])],
)
def test_boolean_flag_is_written_inline_and_absent_when_unset(
    value: bool | None, expected: list[str], tmp_path: Path,
) -> None:
    cmd = _build({"feature_map": value}, tmp_path / "run.pbf", tmp_path)
    assert cmd[3:] == expected


def test_numeric_flags_then_param_file_then_extra_cmdline(tmp_path: Path) -> None:
    cmd = _build(
        {"min_charge": 2, "score_extended": True, "param_file": "/p/promex.param", "extra_cmdline": "-x 1"},
        tmp_path / "run.pbf", tmp_path,
    )
    assert cmd[3:] == ["-MinCharge", "2", "-Score:true", "-ParamFile=/p/promex.param", "-x", "1"]
