"""msconvert logs a failed conversion and still exits 0 — the run must fail (P3).

Seen on two corrupt timsTOF files: "Error writing run 1: zlib error" /
"Conversion failed for 1 runs in …", exit 0, step COMPLETED, a truncated mzML
handed downstream until MSFragger refused it 73 minutes later.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, OutputDecl, ToolSpec

_REAL_LOG = """writing spectra: 1816/57041
Error writing run 1:
zlib error: iostream stream error
Conversion failed for 1 runs in day30c_1_2-C,3_01_11347.mzML.
Error processing file /share/lyc/MSRyzen-Data\\day30c_1_2-C,3_01_11347.mzML
"""

_CLOSED = ('<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n<mzML>\n'
           '<spectrumList count="1"><spectrum index="0"></spectrum></spectrumList>\n'
           '</mzML>\n</indexedmzML>\n')
_TRUNCATED = ('<?xml version="1.0" encoding="utf-8"?>\n<indexedmzML>\n<mzML>\n'
              '<spectrumList count="57041"><spectrum index="0"></spectrum>\n'
              '<spectrum index="1"><binary>eJzt3Xl8VNX')


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_the_spec_declares_the_check() -> None:
    assert callable(TOOL_SPECS["msconvert"].hook("verify_run"))


def test_a_clean_run_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _CLOSED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    assert TOOL_SPECS["msconvert"].hook("verify_run")((out,), log) == []


def test_failure_lines_fail_the_run_even_when_every_output_is_closed(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _CLOSED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text(_REAL_LOG)
    problems = TOOL_SPECS["msconvert"].hook("verify_run")((out,), log)
    assert len(problems) == 1
    assert "day30c_1_2-C,3_01_11347.mzML" in problems[0]
    assert "exit code 0" in problems[0]


def test_a_truncated_output_fails_the_run_even_with_a_clean_log(tmp_path: Path) -> None:
    good = _write(tmp_path / "good.mzML", _CLOSED)
    bad = _write(tmp_path / "bad.mzML", _TRUNCATED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    problems = TOOL_SPECS["msconvert"].hook("verify_run")((good, bad), log)
    assert problems == ["output is truncated (no closing tag): bad.mzML"]


def test_non_xml_outputs_are_not_judged_by_a_closing_tag(tmp_path: Path) -> None:
    mgf = _write(tmp_path / "a.mgf", "BEGIN IONS\n")
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("")
    assert TOOL_SPECS["msconvert"].hook("verify_run")((mgf,), log) == []


def _fake_msconvert(script: str) -> ToolSpec:
    return ToolSpec(
        name="msconvert",
        default_binary="/usr/bin/python3",
        version="0",
        supported_input_extensions=(),
        param_defs={},
        expected_output_patterns=("*.mzML",),
        build_command=lambda params, inputs, out: ["python3", "-c", script],
        hooks={
            "parse_progress": lambda *a: None,
            "validate_inputs": lambda inputs, params: None,
            "verify_run": TOOL_SPECS["msconvert"].hook("verify_run"),
        },
        outputs=(OutputDecl("*.mzML", "mzml"),),
    )


async def _run(spec: ToolSpec, tmp_path: Path):
    return await run_tool_process(spec, (), tmp_path, {"binary_path": "/usr/bin/python3"},
                                  ToolServiceConfig())


@pytest.mark.asyncio
async def test_runner_fails_an_exit_zero_run_that_logged_a_failed_conversion(tmp_path: Path) -> None:
    script = (f"open('day30c.mzML','w').write({_TRUNCATED!r}); "
              f"print({_REAL_LOG!r}); raise SystemExit(0)")
    result = await _run(_fake_msconvert(script), tmp_path)
    assert result.exit_code == 0
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "day30c_1_2-C,3_01_11347.mzML" in result.error_message
    assert "truncated" in result.error_message
    assert result.output_files == ()


@pytest.mark.asyncio
async def test_runner_completes_a_clean_conversion(tmp_path: Path) -> None:
    script = f"open('a.mzML','w').write({_CLOSED!r}); print('writing spectra: 1/1')"
    result = await _run(_fake_msconvert(script), tmp_path)
    assert result.status == "completed", result.error_message
    assert result.output_files == (str(tmp_path / "a.mzML"),)


def test_a_run_that_wrote_nothing_fails_and_says_why(tmp_path: Path) -> None:
    """An argument msconvert rejects prints its usage error, writes nothing and
    exits 0 — the run was marked completed with no product (cai2019 goal run)."""
    log = tmp_path / "msconvert_stdout.log"
    log.write_text(
        'invalid syntax "1-813,815-5986" for IntegerSet interval; should be [Start,End], \n'
        "Start-End, Start- or just Start, where Start and End are integers\n")
    problems = TOOL_SPECS["msconvert"].hook("verify_run")((), log)
    assert len(problems) == 1
    assert problems[0].startswith("no output was written") and "invalid syntax" in problems[0]


# ---------------------------------------------------------------------------
# The compression the caller asked for must be the compression written.

import base64  # noqa: E402
import zlib  # noqa: E402

_ZLIB_CV = '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
_NONE_CV = '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'


def _mzml(cv: str) -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>\n<mzML>\n<spectrumList count="1">'
            f'<spectrum index="0"><binaryDataArrayList count="1"><binaryDataArray>{cv}'
            '<binary>AAAA</binary></binaryDataArray></binaryDataArrayList></spectrum>'
            '</spectrumList>\n</mzML>\n')


def test_a_zlib_output_for_a_request_to_turn_compression_off_fails(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_ZLIB_CV))
    problems = TOOL_SPECS["msconvert"].hook("verify_params")((out,), {"zlib": False})
    assert len(problems) == 1
    assert "请求的压缩设置与输出不一致" in problems[0]
    assert "a.mzML" in problems[0]


def test_an_uncompressed_output_for_a_request_to_turn_compression_off_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    assert TOOL_SPECS["msconvert"].hook("verify_params")((out,), {"zlib": False}) == []


def test_an_uncompressed_output_for_a_request_for_compression_fails(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    for params in ({}, {"zlib": True}):
        problems = TOOL_SPECS["msconvert"].hook("verify_params")((out,), params)
        assert len(problems) == 1 and "请求的压缩设置与输出不一致" in problems[0]


def test_a_zlib_output_for_a_request_for_compression_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_ZLIB_CV))
    assert TOOL_SPECS["msconvert"].hook("verify_params")((out,), {"zlib": True}) == []
    assert TOOL_SPECS["msconvert"].hook("verify_params")((out,), {}) == []


def test_formats_without_the_declaration_are_not_checked(tmp_path: Path) -> None:
    mgf = _write(tmp_path / "a.mgf", "BEGIN IONS\nEND IONS\n")
    assert TOOL_SPECS["msconvert"].hook("verify_params")((mgf,), {"zlib": False}) == []
    assert TOOL_SPECS["msconvert"].hook("verify_params")((mgf,), {"zlib": True}) == []


def test_numpress_requests_are_not_judged_by_the_zlib_marker(tmp_path: Path) -> None:
    # numpress arrays carry their own encoding terms; only "off" stays checkable.
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    assert TOOL_SPECS["msconvert"].hook("verify_params")((out,), {"zlib": True, "numpress_linear": True}) == []


def test_the_spec_declares_the_request_check() -> None:
    assert callable(TOOL_SPECS["msconvert"].hook("verify_params"))


@pytest.mark.asyncio
async def test_runner_fails_a_run_whose_output_ignores_the_compression_request(tmp_path: Path) -> None:
    spec = _fake_msconvert(f"open('a.mzML','w').write({_mzml(_ZLIB_CV)!r})")
    verify_params = TOOL_SPECS["msconvert"].hook("verify_params")
    spec = __import__("dataclasses").replace(spec, hooks={**spec.hooks, "verify_params": verify_params})
    result = await run_tool_process(spec, (), tmp_path,
                                    {"binary_path": "/usr/bin/python3", "zlib": False},
                                    ToolServiceConfig())
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "请求的压缩设置与输出不一致" in result.error_message


@pytest.mark.asyncio
async def test_runner_completes_a_run_whose_output_matches_the_request(tmp_path: Path) -> None:
    spec = _fake_msconvert(f"open('a.mzML','w').write({_mzml(_NONE_CV)!r})")
    verify_params = TOOL_SPECS["msconvert"].hook("verify_params")
    spec = __import__("dataclasses").replace(spec, hooks={**spec.hooks, "verify_params": verify_params})
    result = await run_tool_process(spec, (), tmp_path,
                                    {"binary_path": "/usr/bin/python3", "zlib": False},
                                    ToolServiceConfig())
    assert result.status == "completed", result.error_message


# Real conversion: needs wine, the bundled msconvert and a prepared prefix.
_WINE = __import__("shutil").which("wine")
_MSCONVERT_EXE = Path("/opt/ProteoWizard_Win/msconvert.exe")
_PREFIX = __import__("os").environ.get("TD_TEST_WINEPREFIX")


def _zlib_mzml_source() -> str:
    import struct
    arr = base64.b64encode(zlib.compress(struct.pack("<4d", 100.0, 200.0, 300.0, 400.0))).decode()
    def cv(acc: str, name: str, val: str = "") -> str:
        return f'<cvParam cvRef="MS" accession="{acc}" name="{name}" value="{val}"/>'
    def spec(i: int) -> str:
        def da(kind: tuple[str, str]) -> str:
            return ('<binaryDataArray encodedLength="%d">' % len(arr)
                    + cv("MS:1000523", "64-bit float") + cv("MS:1000574", "zlib compression")
                    + cv(*kind) + f"<binary>{arr}</binary></binaryDataArray>")
        return (f'<spectrum index="{i}" id="scan={i + 1}" defaultArrayLength="4">'
                + cv("MS:1000511", "ms level", "1") + cv("MS:1000127", "centroid spectrum")
                + '<scanList count="1">' + cv("MS:1000795", "no combination")
                + '<scan>' + cv("MS:1000016", "scan start time", str(0.1 * i)) + '</scan></scanList>'
                + '<binaryDataArrayList count="2">'
                + da(("MS:1000514", "m/z array")) + da(("MS:1000515", "intensity array"))
                + '</binaryDataArrayList></spectrum>')
    return ('<?xml version="1.0" encoding="utf-8"?>\n'
            '<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">\n'
            '<cvList count="1"><cv id="MS" fullName="PSI-MS" version="4.1.1" URI="x"/></cvList>\n'
            '<fileDescription><fileContent>' + cv("MS:1000579", "MS1 spectrum") + '</fileContent></fileDescription>\n'
            '<softwareList count="1"><software id="s" version="1">' + cv("MS:1000799", "custom unreleased software tool", "t") + '</software></softwareList>\n'
            '<instrumentConfigurationList count="1"><instrumentConfiguration id="IC">' + cv("MS:1000031", "instrument model") + '</instrumentConfiguration></instrumentConfigurationList>\n'
            '<dataProcessingList count="1"><dataProcessing id="dp"><processingMethod order="0" softwareRef="s">' + cv("MS:1000544", "Conversion to mzML") + '</processingMethod></dataProcessing></dataProcessingList>\n'
            '<run id="r" defaultInstrumentConfigurationRef="IC"><spectrumList count="3" defaultDataProcessingRef="dp">'
            + "".join(spec(i) for i in range(3)) + '</spectrumList></run></mzML>\n')


@pytest.mark.skipif(not (_WINE and _MSCONVERT_EXE.is_file() and _PREFIX and Path(_PREFIX).is_dir()),
                    reason="needs wine, /opt/ProteoWizard_Win/msconvert.exe and TD_TEST_WINEPREFIX "
                           "(a prepared prefix copy; the live prefix is never used by tests)")
@pytest.mark.parametrize("zlib_on", [False, True])
def test_real_msconvert_honours_the_zlib_setting(tmp_path: Path, zlib_on: bool) -> None:
    import os
    import subprocess
    src = tmp_path / "in.mzML"
    src.write_text(_zlib_mzml_source(), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    params = {"binary_path": str(_MSCONVERT_EXE), "launcher_path": _WINE, "zlib": zlib_on,
              "precision": 64, "outfile": "o.mzML"}
    cmd = TOOL_SPECS["msconvert"].build_command(params, (src,), out)
    env = {**os.environ, "WINEPREFIX": _PREFIX, "WINEDEBUG": "-all", "DISPLAY": ""}
    done = subprocess.run(cmd, env=env, capture_output=True, timeout=300)
    assert done.returncode == 0, done.stdout[-500:]
    data = (out / "o.mzML").read_bytes()
    assert (b"MS:1000574" in data) is zlib_on
    assert (b"MS:1000576" in data) is (not zlib_on)
    assert TOOL_SPECS["msconvert"].hook("verify_params")((str(out / "o.mzML"),), params) == []


def test_numpress_all_is_treated_like_the_other_numpress_requests(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    assert TOOL_SPECS["msconvert"].hook("verify_params")((out,), {"zlib": True, "numpress_all": True}) == []
