"""pbfgen build_command: the argv shape a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.tooldefs import hooks_module

BINARY = "/opt/informed-proteomics/PbfGen.exe"


def _build(params: dict, tmp_path: Path) -> list[str]:
    raw = tmp_path / "run.raw"
    out = tmp_path / "out"
    return hooks_module("pbfgen").build_command({"binary_path": BINARY, **params}, (raw,), out)


def test_path_flags_are_joined_with_equals(tmp_path: Path) -> None:
    cmd = _build({"param_file": "/data/pbfgen.param"}, tmp_path)
    assert cmd[0] == BINARY
    assert f"-i={tmp_path / 'run.raw'}" in cmd
    assert f"-o={tmp_path / 'out'}" in cmd
    assert "-ParamFile=/data/pbfgen.param" in cmd


def test_launcher_path_goes_before_the_binary(tmp_path: Path) -> None:
    cmd = _build({"launcher_path": "/usr/bin/wine"}, tmp_path)
    assert cmd[:2] == ["/usr/bin/wine", BINARY]


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({}, []),
        ({"start_scan": None, "end_scan": None}, []),
        ({"start_scan": 0}, ["-start", "0"]),
        ({"start_scan": 10.0, "end_scan": 20}, ["-start", "10", "-end", "20"]),
    ],
)
def test_scan_range_is_two_words_and_absent_when_unset(
    params: dict, expected: list[str], tmp_path: Path,
) -> None:
    cmd = _build(params, tmp_path)
    assert cmd[3:] == expected


def test_extra_cmdline_comes_last(tmp_path: Path) -> None:
    cmd = _build({"start_scan": 1, "param_file": "/p.param", "extra_cmdline": "-x 'a b'"}, tmp_path)
    assert cmd[-2:] == ["-x", "a b"]
    assert cmd.index("-ParamFile=/p.param") < cmd.index("-x")
