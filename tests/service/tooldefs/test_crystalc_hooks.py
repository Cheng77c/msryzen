"""crystalc build_command: the params file and argv a declarative run cannot produce."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, limits
from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

JARS = {"binary_path": "/t/crystalc.jar", "batmass_jar_path": "/t/batmass.jar", "grppr_jar_path": "/t/grppr.jar"}


@pytest.fixture
def local_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Where the run's local params copy goes (tempfile's directory), kept under tmp_path."""
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(local))
    return local


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "a.pepXML", tmp_path / "db.fasta", tmp_path / "raw" / "a.mzML"


def _build(params: dict, tmp_path: Path) -> list[str]:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return hooks_module("crystalc").build_command({**JARS, **params}, _inputs(tmp_path), out)


def test_params_file_lines_in_order_with_charge_range_on_one_line(tmp_path: Path, local_tmp: Path) -> None:
    _build({"precursor_charge_min": 2, "precursor_charge_max": 4, "correct_isotope_error": True}, tmp_path)
    assert (tmp_path / "out" / "crystalc.params").read_text(encoding="utf-8").splitlines() == [
        "thread = -1",
        f"fasta = {tmp_path / 'db.fasta'}",
        f"raw_file_location = {tmp_path / 'raw'}",
        "raw_file_extension = mzML",
        f"output_location = {tmp_path / 'out'}",
        "precursor_charge = 2 4",
        "isotope_number = 3",
        "precursor_mass = 20.0",
        "precursor_isolation_window = 0.7",
        "correct_isotope_error = true",
    ]


def test_run_reads_a_local_copy_of_the_params_file(tmp_path: Path, local_tmp: Path) -> None:
    cmd = _build({}, tmp_path)
    local = Path(cmd[-2])
    assert local.parent == local_tmp
    assert local.read_text(encoding="utf-8") == (tmp_path / "out" / "crystalc.params").read_text(encoding="utf-8")
    assert cmd[-1] == str(tmp_path / "a.pepXML")


def test_preview_writes_nothing_and_names_the_kept_file(tmp_path: Path, local_tmp: Path) -> None:
    with hookkit.preview():
        cmd = _build({}, tmp_path)
    assert cmd[-2] == str(tmp_path / "out" / "crystalc.params")
    assert not (tmp_path / "out" / "crystalc.params").exists()
    assert not any(local_tmp.iterdir())


def test_heap_and_three_jar_classpath(tmp_path: Path, local_tmp: Path) -> None:
    limits.take_decision()
    cmd = _build({"ram_gb": 4}, tmp_path)
    assert cmd[2:5] == ["-Xmx4G", "-cp", os.pathsep.join(["/t/crystalc.jar", "/t/batmass.jar", "/t/grppr.jar"])]
    assert cmd[5] == "crystalc.Run"
    assert limits.take_decision().heap_gb == 4


def test_missing_spectra_input_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="mzML"):
        hooks_module("crystalc").build_command(JARS, _inputs(tmp_path)[:2], tmp_path)
