"""diatracer build_command: the argv and heap decision a declarative run cannot produce."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import limits
from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _build(params: dict, d_path: Path, out: Path) -> list[str]:
    return hooks_module("diatracer").build_command(params, (d_path,), out)


def _value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_explicit_ram_sets_the_heap_and_the_runner_gets_the_decision(tmp_path: Path) -> None:
    limits.take_decision()
    cmd = _build({"ram_gb": 8}, tmp_path / "s.d", tmp_path)
    assert cmd[:2] == ["java", "-Xmx8G"]
    decision = limits.take_decision()
    assert (decision.tool, decision.heap_gb, decision.requested_gb) == ("diatracer", 8, 8)


@pytest.mark.parametrize(
    ("params", "write_inter", "mass_defect"),
    [({}, "0", "1"), ({"writeInter": True, "massDefectFilter": False}, "1", "0")],
)
def test_booleans_are_written_as_one_or_zero(
    params: dict, write_inter: str, mass_defect: str, tmp_path: Path,
) -> None:
    cmd = _build(params, tmp_path / "s.d", tmp_path)
    assert _value(cmd, "--writeInter") == write_inter
    assert _value(cmd, "--massDefectFilter") == mass_defect


def test_delta_apex_rt_is_cut_to_int_and_delta_apex_im_stays_float(tmp_path: Path) -> None:
    cmd = _build({"deltaApexRT": 3.9, "deltaApexIM": 1}, tmp_path / "s.d", tmp_path)
    assert _value(cmd, "--deltaApexRT") == "3"
    assert _value(cmd, "--deltaApexIM") == "1.0"


def test_bruker_library_and_paths_follow_the_jar(tmp_path: Path) -> None:
    params = {"binary_path": "/t/diaTracer.jar", "bruker_lib_dir": "/b/ext"}
    cmd = _build(params, tmp_path / "s.d", tmp_path / "out")
    assert cmd[2:8] == ["-Djava.awt.headless=true", "-Dlibs.bruker.dir=/b/ext", "-jar", "/t/diaTracer.jar",
                        "--dFilePath", str(tmp_path / "s.d")]
    assert _value(cmd, "--workDir") == str(tmp_path / "out")


def test_input_that_is_not_a_bruker_d_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="Bruker .d"):
        _build({}, tmp_path / "s.mzML", tmp_path)
