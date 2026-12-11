"""Tests for declarative msbooster build_command via run.steps (ported from test_msbooster_hooks.py)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.helpers.tool_dirs import tool_dir
from topdown_agent.service import hookkit, limits, roots, stepplan
from topdown_agent.service.beneath_io import BeneathPathError
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

GIB = 1024 ** 3
JARS = {
    "msbooster_jar": "/t/msbooster.jar",
    "batmass_io_jar": "/t/batmass.jar",
    "diann_path": "/t/diann",
    "unimod_obo": "/t/unimod.obo",
}


def _inputs(up: Path) -> tuple[Path, Path, Path]:
    up.mkdir(parents=True, exist_ok=True)
    pin = up / "run.pin"
    pin.write_text("SpecId\tLabel\n", encoding="utf-8")
    mz = up / "run.mzML"
    mz.write_text("<mzML/>\n", encoding="utf-8")
    fragger = up / "fragger.params"
    fragger.write_text("database_name = db.fasta\n", encoding="utf-8")
    return pin, mz, fragger


def _build(params: dict, inputs: tuple[Path, ...], out: Path) -> list[str] | stepplan.StepPlan:
    out.mkdir(exist_ok=True)
    return TOOL_SPECS["msbooster"].build_command({**JARS, **params}, inputs, out)


def _params(out: Path) -> dict[str, str]:
    lines = (out / "msbooster_params.txt").read_text(encoding="utf-8").splitlines()
    return dict(line.split(" = ", 1) for line in lines)


def test_msbooster_is_declarative_steps_without_hooks_module() -> None:
    pack = TOOL_SPECS["msbooster"].pack
    assert pack is not None
    assert pack.meta["run"]["form"] == "steps"
    assert pack.meta["run"]["kind"] == "steps"
    assert not (tool_dir("msbooster") / "hooks.py").exists()
    assert not pack.meta.get("hooks")


def test_pin_staging_returns_stepplan_and_populates_output_dir_when_executed(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    plan = _build({}, _inputs(up), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert any(isinstance(s, stepplan.Link) and Path(s.dst) == out / "run.pin" for s in plan.steps)
    values = _params(out)
    assert values["pinPepXMLDirectory"] == str(out / "run.pin")
    assert values["mzmlDirectory"] == str(up)
    assert values["fragger"] == str(up / "fragger.params")

    for st in plan.steps:
        if not isinstance(st, stepplan.Run):
            stepplan.do_local(st, output_root=out)
    assert (out / "run.pin").read_text(encoding="utf-8") == "SpecId\tLabel\n"


def test_pin_already_in_output_dir_returns_plain_argv_without_staging_step(tmp_path: Path) -> None:
    out = tmp_path / "out"
    pin, mz, fragger = _inputs(out)
    cmd = _build({}, (pin, mz, fragger), out)
    assert isinstance(cmd, list)
    assert cmd[-1] == str(out / "msbooster_params.txt")


def test_multi_dir_spectra_gathers_via_stepplan_and_writes_spectra_dir_config(tmp_path: Path) -> None:
    up = tmp_path / "up"
    pin, mz1, fragger = _inputs(up)
    other = tmp_path / "other"
    other.mkdir()
    mz2 = other / "run2.mzML"
    mz2.write_text("<mzML/>\n", encoding="utf-8")
    out = tmp_path / "out"

    plan = _build({}, (pin, mz1, mz2, fragger), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert _params(out)["mzmlDirectory"] == str(out / "spectra")
    assert any(isinstance(s, stepplan.MakeDir) and Path(s.path) == out / "spectra" for s in plan.steps)
    for st in plan.steps:
        if not isinstance(st, stepplan.Run):
            stepplan.do_local(st, output_root=out)
    assert {p.name for p in (out / "spectra").iterdir()} >= {"run.mzML", "run2.mzML"}


def test_params_file_keeps_key_order_defaults_omits_and_extra_merge(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _build(
        {
            "threads": 3,
            "ppm_tolerance": 10,
            "fragmentation_type": "",
            "instrument": " LUMOS ",
            "features": "   ",
            "extra_params": "useRT = false\nnewKey = 1",
        },
        _inputs(tmp_path / "up"),
        out,
    )
    keys = list(_params(out))
    assert keys[:4] == ["useDetect", "numThreads", "DiaNN", "renamePin"]
    assert keys[-3:] == ["ppmTolerance", "instrument", "newKey"]
    parsed = _params(out)
    assert parsed["useRT"] == "false"
    assert parsed["ppmTolerance"] == "10.0"
    assert parsed["FragmentationType"] == "auto"
    assert parsed["instrument"] == "LUMOS"
    assert "features" not in parsed

    out_default = tmp_path / "out_default"
    _build({"threads": None, "ppm_tolerance": None, "instrument": "  "}, _inputs(tmp_path / "up2"), out_default)
    defaults_parsed = _params(out_default)
    assert defaults_parsed["numThreads"] == "8"
    assert "ppmTolerance" not in defaults_parsed
    assert "instrument" not in defaults_parsed

    with pytest.raises(ParamError, match="extra_params"):
        _build({"extra_params": "no_equals"}, _inputs(tmp_path / "up3"), tmp_path / "out_bad")


def test_explicit_none_preserves_none_semantics_without_yaml_backfill(tmp_path: Path) -> None:
    out_none = tmp_path / "out_none"
    _build(
        {
            "use_rt": None,
            "use_spectra": None,
            "rt_model": None,
            "spectra_model": None,
            "im_model": None,
        },
        _inputs(tmp_path / "up_none"),
        out_none,
    )
    parsed = _params(out_none)
    assert parsed["useRT"] == "false"
    assert parsed["useSpectra"] == "false"
    assert "rtModel" not in parsed
    assert "spectraModel" not in parsed
    assert "imModel" not in parsed


def test_preview_writes_nothing_and_names_staged_locations(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    with hookkit.preview():
        plan = _build({}, _inputs(up), out)
    assert isinstance(plan, stepplan.StepPlan)
    assert plan.main[-1].argv[-1] == str(out / "msbooster_params.txt")
    assert not any(out.iterdir())


def test_heap_launcher_override_and_classpath_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    limits.take_decision()
    plan = _build({"ram_gb": 5}, _inputs(tmp_path / "up"), tmp_path / "out")
    assert isinstance(plan, stepplan.StepPlan)
    assert list(plan.main[0].argv) == [
        "java",
        "-Xmx5G",
        "-cp",
        os.pathsep.join(["/t/msbooster.jar", "/t/batmass.jar"]),
        "mainsteps.MainClass",
        "--paramsList",
        str(tmp_path / "out" / "msbooster_params.txt"),
    ]
    decision = limits.take_decision()
    assert decision is not None and decision.heap_gb == 5

    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 64 * GIB)
    monkeypatch.setattr(roots, "configured_roots", lambda r=None: {"fragpipe": "/opt/fp"})
    out2 = tmp_path / "out2"
    plan_fb = TOOL_SPECS["msbooster"].build_command(
        {"launcher_path": "/custom/java", "msbooster_jar": "", "batmass_io_jar": ""},
        _inputs(tmp_path / "up2"),
        out2,
    )
    assert isinstance(plan_fb, stepplan.StepPlan)
    assert list(plan_fb.main[0].argv)[:4] == [
        "/custom/java",
        "-Xmx44G",
        "-cp",
        os.pathsep.join([
            "/opt/fp/fragpipe-24.0/tools/MSBooster-1.4.14.jar",
            "/opt/fp/fragpipe-24.0/tools/batmass-io-1.36.5.jar",
        ]),
    ]

    monkeypatch.setattr(limits, "_usable_mem_bytes", lambda: 128 * GIB)
    plan_128 = _build({}, _inputs(tmp_path / "up3"), tmp_path / "out3")
    assert isinstance(plan_128, stepplan.StepPlan)
    assert "-Xmx64G" in list(plan_128.main[0].argv)


@pytest.mark.parametrize(
    ("drop", "expected"),
    [
        (".pin", "msbooster requires at least one pin input (.pin); got ['run.mzML', 'fragger.params']"),
        (".mzML", "msbooster requires at least one spectra input (.mzML, .mzXML); got ['run.pin', 'fragger.params']"),
        (
            ".params",
            "msbooster requires at least one fragger_params input (.params, a name containing 'fragger'); "
            "got ['run.pin', 'run.mzML']",
        ),
    ],
)
def test_missing_role_is_refused(drop: str, expected: str, tmp_path: Path) -> None:
    inputs = tuple(p for p in _inputs(tmp_path / "up") if p.suffix != drop)
    with pytest.raises(InputError) as exc:
        _build({}, inputs, tmp_path / "out")
    assert str(exc.value) == expected


def test_gather_dir_stepplan_refuses_planted_spectra_symlink(tmp_path: Path) -> None:
    pin, mz1, fragger = _inputs(tmp_path / "up")
    (other := tmp_path / "other").mkdir()
    mz2 = other / "run2.mzML"
    mz2.write_text("<mzML/>\n", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    out = tmp_path / "out"
    out.mkdir()
    (out / "spectra").symlink_to(outside, target_is_directory=True)

    plan = _build({}, (pin, mz1, mz2, fragger), out)
    assert isinstance(plan, stepplan.StepPlan)
    with pytest.raises((BeneathPathError, InputError)):
        for st in plan.steps:
            if not isinstance(st, stepplan.Run):
                stepplan.do_local(st, output_root=out)
    assert not any(outside.iterdir())
