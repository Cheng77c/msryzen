"""toppic build_command: the argv a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.tooldefs import hooks_module


def _msalign(path: Path, first_line: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(first_line + "\nBEGIN IONS\nEND IONS\n", encoding="utf-8")
    return path


def _build(params: dict, msalign: Path, out: Path) -> list[str]:
    fasta = msalign.parent / "db.fasta"
    return hooks_module("toppic").build_command({"binary_path": "toppic", **params}, (fasta, msalign), out)


@pytest.mark.parametrize(
    ("first_line", "forced"),
    [("#FLASHDeconv generated msalign file", True), ("#TopFD 1.0", False)],
)
def test_flashdeconv_msalign_content_forces_x(first_line: str, forced: bool, tmp_path: Path) -> None:
    msalign = _msalign(tmp_path / "run_ms2.msalign", first_line)
    cmd = _build({}, msalign, tmp_path / "out")
    assert ("-x" in cmd) is forced


@pytest.mark.parametrize(("value", "written"), [(15.0, "15"), (15.5, "15.5"), (10, "10"), ("5", "5")])
def test_whole_number_float_is_written_without_trailing_zero(
    value: object, written: str, tmp_path: Path,
) -> None:
    cmd = _build({"mass_error_tolerance": value}, tmp_path / "run.msalign", tmp_path)
    assert cmd[1:3] == ["-e", written]


@pytest.mark.parametrize(("value", "expected"), [(None, []), ("", []), (0, ["-s", "0"])])
def test_none_and_empty_string_are_unset_but_zero_is_kept(
    value: object, expected: list[str], tmp_path: Path,
) -> None:
    cmd = _build({"num_shift": value}, tmp_path / "run.msalign", tmp_path)
    assert cmd[1:-2] == expected


def test_extra_cmdline_precedes_the_two_positionals(tmp_path: Path) -> None:
    cmd = _build({"decoy": True, "combined_file_name": "all", "extra_cmdline": "--x 1"}, tmp_path / "run.msalign",
                 tmp_path)
    assert cmd[1:] == [
        "-t", "FDR", "-v", "0.01", "-T", "FDR", "-V", "0.01",
        "-d", "-c", "all", "--x", "1", "db.fasta", "run.msalign",
    ]


def test_inputs_staged_in_output_dir_are_bare_names_others_keep_their_paths(tmp_path: Path) -> None:
    up = tmp_path / "up"
    fasta, msalign = up / "db.fasta", tmp_path / "out" / "run.msalign"
    cmd = hooks_module("toppic").build_command({}, (msalign, fasta), tmp_path / "out")
    assert cmd == ["toppic", str(fasta), "run.msalign"]
