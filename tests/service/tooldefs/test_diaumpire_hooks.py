"""diaumpire build_command: the params file and plan a declarative run cannot produce."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, limits
from topdown_agent.service.models import ParamError
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service.tooldefs import hooks_module

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

JARS = {"binary_path": "/t/umpire.jar", "batmass_jar_path": "/t/batmass.jar"}


def _mzml(path: Path, scans: list[int]) -> Path:
    body = "".join(
        f'<spectrum id="controllerType=0 controllerNumber=1 scan={scan}" index="{i}" defaultArrayLength="0">'
        '<cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/></spectrum>\n'
        for i, scan in enumerate(scans))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('<?xml version="1.0" encoding="utf-8"?>\n'
                    '<indexedmzML xmlns="http://psi.hupo.org/ms/mzml"><mzML version="1.1.0">'
                    f'<run id="r"><spectrumList count="{len(scans)}">\n{body}</spectrumList></run></mzML>'
                    '<indexList count="0"></indexList><indexListOffset>0</indexListOffset>'
                    '<fileChecksum>x</fileChecksum></indexedmzML>\n', encoding="utf-8")
    return path


def _build(params: dict, mzml: Path, out: Path):
    out.mkdir(exist_ok=True)
    return hooks_module("diaumpire").build_command({**JARS, **params}, (mzml,), out)


def _params_lines(out: Path) -> list[str]:
    return (out / "diaumpire_se.params").read_text(encoding="utf-8").splitlines()


def test_params_file_starts_with_the_fixed_key_order(tmp_path: Path) -> None:
    _build({"threads": 3, "AdjustFragIntensity": False}, tmp_path / "a.mzML", tmp_path / "out")
    lines = _params_lines(tmp_path / "out")
    assert lines[:7] == ["Thread = 3", "RPmax = 25", "RFmax = 500", "CorrThreshold = 0.0", "DeltaApex = 0.2",
                         "RTOverlap = 0.3", "AdjustFragIntensity = false"]
    assert lines[-1] == "SE.MaxPrecursorMass = 5000.0"


def test_extra_params_override_in_place_append_new_keys_and_end_with_the_window_table(tmp_path: Path) -> None:
    extra = "Thread = 9\nNewKey = 1\n==window setting begin\n400\t425\n425\t450\n==window setting end\n"
    _build({"extra_params": extra}, tmp_path / "a.mzML", tmp_path / "out")
    lines = _params_lines(tmp_path / "out")
    assert lines[0] == "Thread = 9"
    assert lines[-5:] == ["NewKey = 1", "==window setting begin", "400\t425", "425\t450", "==window setting end"]


def test_window_block_without_end_marker_is_a_parameter_error(tmp_path: Path) -> None:
    with pytest.raises(ParamError, match="window setting end"):
        _build({"extra_params": "==window setting begin\n400\t425\n"}, tmp_path / "a.mzML", tmp_path / "out")


def test_preview_writes_no_params_file(tmp_path: Path) -> None:
    with hookkit.preview():
        cmd = _build({}, tmp_path / "a.mzML", tmp_path / "out")
    assert cmd[-1] == str(tmp_path / "out" / "diaumpire_se.params")
    assert not (tmp_path / "out" / "diaumpire_se.params").exists()


def test_heap_and_classpath_with_batmass(tmp_path: Path) -> None:
    limits.take_decision()
    cmd = _build({"ram_gb": 6}, tmp_path / "a.mzML", tmp_path / "out")
    assert cmd[:5] == ["java", "-Xmx6G", "-cp", os.pathsep.join(["/t/umpire.jar", "/t/batmass.jar"]),
                       "dia_umpire_se.DIA_Umpire_SE"]
    assert limits.take_decision().heap_gb == 6


def test_scans_numbered_from_one_give_a_single_run(tmp_path: Path) -> None:
    mzml = _mzml(tmp_path / "out" / "a.mzML", [1, 2, 3])
    cmd = _build({}, mzml, tmp_path / "out")
    assert cmd[-2:] == [str(mzml), str(tmp_path / "out" / "diaumpire_se.params")]


def test_scans_not_from_one_are_renumbered_and_announced_before_the_run(tmp_path: Path) -> None:
    out = tmp_path / "out"
    mzml = _mzml(tmp_path / "up" / "a.mzML", [12000, 12001, 12002])
    plan = _build({}, mzml, out)
    assert isinstance(plan, StepPlan)
    note, run = plan.steps
    assert note.prepare and "renumbered 1..3" in note.argv[-1]
    assert run.argv[-2] == str(out / "a.mzML")
    assert "scan=1" in (out / "a.mzML").read_text(encoding="utf-8")
