"""msbooster build_command: the params file and staging a declarative run cannot produce."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from topdown_agent.service import hookkit, limits
from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

JARS = {"msbooster_jar": "/t/msbooster.jar", "batmass_io_jar": "/t/batmass.jar", "diann_path": "/t/diann",
        "unimod_obo": "/t/unimod.obo"}


def _inputs(up: Path) -> tuple[Path, Path, Path]:
    up.mkdir(parents=True, exist_ok=True)
    pin = up / "run.pin"
    pin.write_text("SpecId\tLabel\n", encoding="utf-8")
    return pin, up / "run.mzML", up / "fragger.params"


def _build(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str]:
    out.mkdir(exist_ok=True)
    return hooks_module("msbooster").build_command({**JARS, **params}, inputs, out)


def _params(out: Path) -> dict[str, str]:
    lines = (out / "msbooster_params.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" = ", 1) for line in lines)


def test_pin_is_staged_into_output_dir_and_named_there(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    _build({}, _inputs(up), out)
    assert (out / "run.pin").read_text(encoding="utf-8") == "SpecId\tLabel\n"
    values = _params(out)
    assert values["pinPepXMLDirectory"] == str(out / "run.pin")
    assert values["mzmlDirectory"] == str(up)
    assert values["fragger"] == str(up / "fragger.params")


def test_params_file_keeps_its_key_order_and_extra_params_override(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _build({"threads": 3, "ppm_tolerance": 10, "extra_params": "useRT = false\nnewKey = 1"},
           _inputs(tmp_path / "up"), out)
    keys = list(_params(out))
    assert keys[:4] == ["useDetect", "numThreads", "DiaNN", "renamePin"]
    assert keys[-2:] == ["ppmTolerance", "newKey"]
    assert _params(out)["useRT"] == "false"
    assert _params(out)["ppmTolerance"] == "10.0"


def test_preview_writes_nothing_and_names_where_the_pin_will_be(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    with hookkit.preview():
        cmd = _build({}, _inputs(up), out)
    assert cmd[-1] == str(out / "msbooster_params.txt")
    assert not any(out.iterdir())


def test_heap_and_classpath(tmp_path: Path) -> None:
    limits.take_decision()
    cmd = _build({"ram_gb": 5}, _inputs(tmp_path / "up"), tmp_path / "out")
    assert cmd == ["java", "-Xmx5G", "-cp", os.pathsep.join(["/t/msbooster.jar", "/t/batmass.jar"]),
                   "mainsteps.MainClass", "--paramsList", str(tmp_path / "out" / "msbooster_params.txt")]
    assert limits.take_decision().heap_gb == 5


@pytest.mark.parametrize(("drop", "message"), [(".pin", "pin"), (".mzML", "mzML"), (".params", "fragger.params")])
def test_missing_role_is_refused(drop: str, message: str, tmp_path: Path) -> None:
    inputs = tuple(p for p in _inputs(tmp_path / "up") if p.suffix != drop)
    with pytest.raises(InputError, match=message):
        _build({}, inputs, tmp_path / "out")
