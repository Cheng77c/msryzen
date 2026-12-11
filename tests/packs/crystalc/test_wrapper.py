"""Crystal-C wrapper, preview, progress, and input-validation tests.

Migrated from tests/service/tooldefs/test_crystalc_hooks.py to go through
public entrypoints (ToolSpec, wrapper dry-run, runner, checks).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks, hookkit, toolsandbox
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.executors import script_support
from topdown_agent.service.models import InputError, ParamError, ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")

JARS = {
    "binary_path": "/t/crystalc.jar",
    "batmass_jar_path": "/t/batmass.jar",
    "grppr_jar_path": "/t/grppr.jar",
}


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    pep = tmp_path / "a.pepXML"
    fas = tmp_path / "db.fasta"
    mz = raw / "a.mzML"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    fas.write_text(">p1\nACDE\n", encoding="utf-8")
    mz.write_text("<mzML/>", encoding="utf-8")
    return pep, fas, mz


def _dry_run(params: dict, tmp_path: Path) -> wrapper_exec.WrapperDryRunResult:
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    return wrapper_exec.dry_run(TOOL_SPECS["crystalc"], {**JARS, **params}, _inputs(tmp_path), out)


def test_params_file_lines_in_order_with_charge_range_on_one_line(tmp_path: Path) -> None:
    res = _dry_run(
        {"precursor_charge_min": 2, "precursor_charge_max": 4, "correct_isotope_error": True},
        tmp_path,
    )
    assert res.files["crystalc.params"].splitlines() == [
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


async def test_run_reads_a_local_copy_of_the_params_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(toolsandbox.ENV_DISABLE, "1")
    pep, fas, mz = _inputs(tmp_path)
    out = tmp_path / "out"
    capture = tmp_path / "captured.json"
    fake_java = tmp_path / "fake-java.sh"
    fake_java.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "argv = sys.argv[1:]\n"
        "local = pathlib.Path(argv[-2])\n"
        "payload = {'argv': argv, 'local_text': local.read_text(encoding='utf-8'), 'local_exists': local.exists()}\n"
        f"pathlib.Path({str(capture)!r}).write_text(json.dumps(payload), encoding='utf-8')\n"
        f"(pathlib.Path({str(out)!r}) / 'a_c.pepXML').write_text('<msms_pipeline_analysis/>', encoding='utf-8')\n",
        encoding="utf-8",
    )
    fake_java.chmod(0o755)
    cfg = ToolServiceConfig(heartbeat_interval=0.05, log_flush_interval=0.05, kill_grace_seconds=1.0)
    res = await run_tool_process(
        TOOL_SPECS["crystalc"],
        (
            InputSpec(path=str(pep), input_type=InputType.PRIMARY, name="psms"),
            InputSpec(path=str(fas), input_type=InputType.PRIMARY, name="database"),
            InputSpec(path=str(mz), input_type=InputType.PRIMARY, name="spectra"),
        ),
        out,
        {**JARS, "launcher_path": str(fake_java), "ram_gb": 4, "run_id": "crystalc-local-copy"},
        cfg,
    )
    assert res.status == "completed", res.error_message
    seen = json.loads(capture.read_text(encoding="utf-8"))
    local = Path(seen["argv"][-2])
    assert local.parent != out
    assert seen["local_text"] == (out / "crystalc.params").read_text(encoding="utf-8")
    assert seen["argv"][-1] == str(out / pep.name)
    assert not local.exists()


def test_preview_writes_nothing_and_names_context_file(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    with hookkit.preview():
        cmd = TOOL_SPECS["crystalc"].build_command({**JARS}, _inputs(tmp_path), out)
    assert cmd[-2:] == ["--context", str(out / ".msryzen-wrapper-context.json")]
    assert not any(out.iterdir())


def test_heap_and_three_jar_classpath(tmp_path: Path) -> None:
    res = _dry_run({"ram_gb": 4}, tmp_path)
    assert list(res.inner_argv[2:5]) == [
        "-Xmx4G",
        "-cp",
        os.pathsep.join(["/t/crystalc.jar", "/t/batmass.jar", "/t/grppr.jar"]),
    ]
    assert res.inner_argv[5] == "crystalc.Run"
    assert res.env["MSRYZEN_HEAP_MB"] == "4096"


def test_missing_spectra_input_is_refused(tmp_path: Path) -> None:
    spec = TOOL_SPECS["crystalc"]
    partial = _inputs(tmp_path)[:2]
    with pytest.raises(InputError, match="mzML"):
        checks.validate_inputs(spec, partial, JARS)
    with pytest.raises(InputError) as exc:
        wrapper_exec.dry_run(spec, JARS, partial, tmp_path / "out")
    assert str(exc.value) == "crystalc requires a .mzML/.mzXML input (raw spectra)"


@pytest.mark.parametrize(("param", "message"), [
    ("isotope_number", "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"),
    ("precursor_mass_ppm", "float() argument must be a string or a real number, not 'NoneType'"),
])
def test_null_numeric_param_is_a_param_error_with_the_conversion_message(
    param: str, message: str, tmp_path: Path,
) -> None:
    with pytest.raises(ParamError) as exc:
        _dry_run({param: None}, tmp_path)
    assert str(exc.value) == message


def test_parse_progress_matches_done_processing_and_percent() -> None:
    spec = TOOL_SPECS["crystalc"]
    done = checks.parse_progress(spec, "pxd000001.pepXML Done!   The execution time is 0.07277 min.", {}, "", 12.5)
    assert done is not None and done.status == "completed" and done.tool == "crystalc"
    running = checks.parse_progress(spec, "Reading spectra 45%", {}, "", 12.5)
    assert running is not None and running.status == "running"
    proc = checks.parse_progress(spec, "Processing pxd000001.pepXML", {}, "", 12.5)
    assert proc is not None and proc.status == "running"
    assert checks.parse_progress(spec, "Loading parameters", {}, "", 12.5) is None


@pytest.mark.parametrize(("drop", "message"), [
    (0, "crystalc requires a .pepXML input"),
    (1, "crystalc requires a .fasta input (decoy DB)"),
])
def test_wrapper_refuses_a_missing_pepxml_or_fasta_as_input_error(drop: int, message: str, tmp_path: Path) -> None:
    partial = tuple(p for i, p in enumerate(_inputs(tmp_path)) if i != drop)
    with pytest.raises(InputError) as exc:
        wrapper_exec.dry_run(TOOL_SPECS["crystalc"], JARS, partial, tmp_path / "out")
    assert str(exc.value) == message


def test_input_missing_on_disk_names_the_path(tmp_path: Path) -> None:
    pep, fas, mz = _inputs(tmp_path)
    mz.unlink()
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas, mz), JARS)
    assert str(exc.value) == f"step 'crystalc' [inputs.spectra.exists]: input does not exist: {mz}"


def test_debug_copy_never_writes_through_a_symlinked_temp_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runpy

    monkeypatch.syspath_prepend(str(script_support.script_io_dir()))
    pep, fas, mz = _inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (out / ".crystalc.params.tmp").symlink_to(victim)
    (out / "crystalc.params").symlink_to(victim)
    ctx = tmp_path / "ctx.json"
    ctx.write_text(json.dumps({
        "params": {"threads": 1}, "all_inputs": [str(pep), str(fas), str(mz)], "output_dir": str(out),
        "binary": "/t/crystalc.jar", "launcher": "true", "roots": {"fragpipe": "/opt/fp"},
    }), encoding="utf-8")
    script = TOOL_SPECS["crystalc"].pack.tool_dir / "scripts" / "run.py"
    assert runpy.run_path(str(script))["main"](["--context", str(ctx)]) == 0
    assert victim.read_text(encoding="utf-8") == "keep"


def test_availability_does_not_need_the_thermo_dir() -> None:
    spec = TOOL_SPECS["crystalc"]
    assert spec.requires_resources == ()
    mount_paths = [entry["path"] for entry in spec.pack.meta["run"]["mount_roots"]]
    assert mount_paths == [
        "fragpipe-24.0/tools/batmass-io-1.36.5.jar",
        "crystal-c/grppr-0.3.23.jar",
        "msfragger/ext/thermo",
    ]
