"""msconvert build_command: the argv a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS


def _build(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str]:
    merged = {"binary_path": "msconvert", "precision": None, "filters": [], **params}
    return TOOL_SPECS["msconvert"].build_command(merged, inputs, out)


def test_output_format_is_a_flag_name_after_the_inputs(tmp_path: Path) -> None:
    cmd = _build({"output_format": "mgf"}, (tmp_path / "a.raw", tmp_path / "b.raw"), tmp_path / "out")
    assert cmd[:6] == ["msconvert", str(tmp_path / "a.raw"), str(tmp_path / "b.raw"), "--mgf", "-o",
                       str(tmp_path / "out")]


@pytest.mark.parametrize(("zlib", "flag"), [(True, "-z"), (False, "--zlib=off")])
def test_zlib_off_has_to_be_stated(zlib: bool, flag: str, tmp_path: Path) -> None:
    cmd = _build({"zlib": zlib, "verbose": False}, (tmp_path / "a.raw",), tmp_path)
    assert cmd[5:] == [flag]


@pytest.mark.parametrize(("precision", "expected"), [(None, []), (32, ["--32"]), (64, ["--64"])])
def test_precision_picks_one_of_two_flags(precision: int | None, expected: list[str], tmp_path: Path) -> None:
    cmd = _build({"precision": precision, "verbose": False}, (tmp_path / "a.raw",), tmp_path)
    assert cmd[5:-1] == expected


def test_each_filter_is_its_own_flag_and_extension_gets_a_dot(tmp_path: Path) -> None:
    params = {"filters": ["peakPicking true 1-", "msLevel 2"], "extension": "mgf", "verbose": False}
    cmd = _build(params, (tmp_path / "a.raw",), tmp_path)
    assert cmd[6:] == ["--filter", "peakPicking true 1-", "--filter", "msLevel 2", "-e", ".mgf"]


@pytest.mark.parametrize(
    ("inputs", "params", "outfile"),
    [
        (("a.mzML",), {}, ["--outfile", "a.mzML"]),
        (("a.raw",), {}, []),
        (("a.mzML", "b.mzML"), {}, []),
        (("a.mzML",), {"merge": True}, []),
        (("a.mzML",), {"outfile": "named.mzML"}, ["--outfile", "named.mzML"]),
    ],
)
def test_one_open_format_input_names_the_outfile(
    inputs: tuple[str, ...], params: dict, outfile: list[str], tmp_path: Path,
) -> None:
    cmd = _build({"verbose": False, **params}, tuple(tmp_path / n for n in inputs), tmp_path)
    tail = cmd[cmd.index("-z") + 1:]
    assert [a for a in tail if a != "--merge"] == outfile


def test_launcher_goes_first_and_abs_tol_is_one_word(tmp_path: Path) -> None:
    cmd = _build({"launcher_path": "/usr/bin/wine", "numpress_linear_abs_tol": 1, "verbose": False},
                 (tmp_path / "a.raw",), tmp_path)
    assert cmd[:2] == ["/usr/bin/wine", "msconvert"]
    assert cmd[-1] == "--numpressLinearAbsTol=1.0"
