"""Declarative steps contract for diatracer (replaces hooks.py and test_diatracer_hooks.py)."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, jvm_heap, limits
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _build(params: dict, d_path: Path, out: Path) -> list[str]:
    return TOOL_SPECS["diatracer"].build_command(params, (d_path,), out)


def _value(cmd: list[str], flag: str) -> str:
    return cmd[cmd.index(flag) + 1]


def test_diatracer_uses_declarative_steps_with_no_hooks_file() -> None:
    spec = TOOL_SPECS["diatracer"]
    assert spec.pack is not None
    assert spec.pack.meta.get("run", {}).get("form") == "steps"
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()


def test_explicit_ram_sets_the_heap_and_records_decision_and_env(tmp_path: Path) -> None:
    limits.take_decision()
    if hasattr(jvm_heap, "take_heap_env"):
        jvm_heap.take_heap_env()
    cmd = _build({"ram_gb": 8}, tmp_path / "s.d", tmp_path)
    assert cmd[:2] == ["java", "-Xmx8G"]
    decision = limits.take_decision()
    assert decision is not None
    assert (decision.tool, decision.heap_gb, decision.requested_gb) == ("diatracer", 8, 8)
    assert jvm_heap.take_heap_env() == {"MSRYZEN_HEAP_MB": "8192"}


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
    assert cmd[2:8] == [
        "-Djava.awt.headless=true", "-Dlibs.bruker.dir=/b/ext", "-jar", "/t/diaTracer.jar",
        "--dFilePath", str(tmp_path / "s.d"),
    ]
    assert _value(cmd, "--workDir") == str(tmp_path / "out")


@pytest.mark.parametrize("bad_val", ["", None])
def test_empty_or_null_bruker_lib_dir_falls_back_to_root_ref(
    bad_val: str | None, tmp_path: Path,
) -> None:
    cmd = _build({"bruker_lib_dir": bad_val}, tmp_path / "s.d", tmp_path / "out")
    bruker_arg = next(tok for tok in cmd if tok.startswith("-Dlibs.bruker.dir="))
    assert bruker_arg != "-Dlibs.bruker.dir="
    assert bruker_arg != "-Dlibs.bruker.dir=None"


@pytest.mark.parametrize(
    ("param", "rule_id", "expected_body"),
    [
        (
            "RFMax",
            "RFMAX_NULL",
            "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'",
        ),
        ("deltaApexIM", "DELTA_APEX_IM_NULL", "float() argument must be a string or a real number, not 'NoneType'"),
        ("deltaApexRT", "DELTA_APEX_RT_NULL", "float() argument must be a string or a real number, not 'NoneType'"),
        (
            "massDefectOffset",
            "MASS_DEFECT_OFFSET_NULL",
            "float() argument must be a string or a real number, not 'NoneType'",
        ),
        ("ms1MS2Corr", "MS1_MS2_CORR_NULL", "float() argument must be a string or a real number, not 'NoneType'"),
    ],
)
def test_null_numeric_params_raise_param_error_with_verbatim_body(
    param: str, rule_id: str, expected_body: str, tmp_path: Path,
) -> None:
    with pytest.raises(ParamError) as exc:
        _build({param: None}, tmp_path / "s.d", tmp_path / "out")
    assert str(exc.value) == f"step 'diatracer' [{rule_id}]: {expected_body}"


def test_input_that_is_not_a_bruker_d_is_refused(tmp_path: Path) -> None:
    mzml = tmp_path / "s.mzML"
    mzml.write_text("<mzML/>\n", encoding="utf-8")
    with pytest.raises(InputError, match="Bruker .d"):
        checks.validate_inputs(TOOL_SPECS["diatracer"], (mzml,), {})
    with pytest.raises(InputError):
        _build({}, mzml, tmp_path)
