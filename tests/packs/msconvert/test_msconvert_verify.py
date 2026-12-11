"""msconvert logs a failed conversion and still exits 0 — L4 checks must fail the run (P3).

Seen on two corrupt timsTOF files: "Error writing run 1: zlib error" /
"Conversion failed for 1 runs in …", exit 0, step COMPLETED, a truncated mzML
handed downstream until MSFragger refused it 73 minutes later.
"""
from __future__ import annotations

import base64
import dataclasses
import sys
import zlib
from pathlib import Path

import pytest

from topdown_agent.service.models import ToolServiceConfig
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import CheckStatus, L4Input
from topdown_agent.service.runner import run_tool_process
from topdown_agent.service.specs import TOOL_SPECS, ToolSpec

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
_CLOSED_MZXML = ('<?xml version="1.0" encoding="utf-8"?>\n<mzXML>\n<msRun scanCount="1">\n'
                 '</msRun>\n</mzXML>\n')
_TRUNCATED_MZXML = ('<?xml version="1.0" encoding="utf-8"?>\n<mzXML>\n<msRun scanCount="5">\n'
                    '<scan num="1"><peaks>')


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def _run_l4(tmp_path: Path, outputs: tuple[str, ...], log_file: Path, params: dict | None = None):
    return l4.run_l4_checks(
        L4Input(
            spec=TOOL_SPECS["msconvert"],
            output_root=tmp_path,
            output_files=outputs,
            log_file=log_file,
            params=params or {},
        ),
    )


def _by_id(res) -> dict:
    return {r.name: r for r in res.results}


def test_the_spec_declares_l4_verify_checks() -> None:
    spec = TOOL_SPECS["msconvert"]
    assert not hasattr(spec, "hooks")
    assert l4.has_l4_checks(spec)


def test_a_clean_run_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _CLOSED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    res = _run_l4(tmp_path, (out,), log)
    assert all(r.status is CheckStatus.PASSED for r in res.results)


def test_failure_lines_fail_the_run_even_when_every_output_is_closed(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _CLOSED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text(_REAL_LOG)
    by_id = _by_id(_run_l4(tmp_path, (out,), log))
    log_res = by_id["conversion_failed_log"]
    assert log_res.status is CheckStatus.FAILED
    assert log_res.fail_run is True
    assert "conversion failed" in log_res.reason and "exit code 0" in log_res.reason
    assert by_id["mzml_closed"].status is CheckStatus.PASSED


def test_a_truncated_output_fails_the_run_even_with_a_clean_log(tmp_path: Path) -> None:
    good = _write(tmp_path / "good.mzML", _CLOSED)
    bad = _write(tmp_path / "bad.mzML", _TRUNCATED)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    by_id = _by_id(_run_l4(tmp_path, (good, bad), log))
    mzml_res = by_id["mzml_closed"]
    assert mzml_res.status is CheckStatus.FAILED
    assert mzml_res.fail_run is True
    assert mzml_res.reason == "output is truncated (no closing tag): bad.mzML"


def test_indexed_mzml_truncated_after_inner_mzml_close_fails(tmp_path: Path) -> None:
    cut_in_index = _write(
        tmp_path / "cut.mzML",
        '<indexedmzML><mzML><run/></mzML>\n<indexList count="1">\n  <index name="spectrum">',
    )
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    mzml_res = _by_id(_run_l4(tmp_path, (cut_in_index,), log))["mzml_closed"]
    assert mzml_res.status is CheckStatus.FAILED
    assert mzml_res.reason == "output is truncated (no closing tag): cut.mzML"


@pytest.mark.parametrize(
    ("filename", "body", "expected"),
    [
        pytest.param("plain.mzML", "<mzML><run/></mzML>", True, id="plain_mzml"),
        pytest.param("plain_ws.mzML", "<mzML><run/></mzML> \t\r\n\n", True, id="plain_mzml_ws"),
        pytest.param(
            "indexed.mzML",
            "<indexedmzML><mzML><run/></mzML><indexList/><fileChecksum>0</fileChecksum></indexedmzML>\n",
            True,
            id="indexed_mzml",
        ),
        pytest.param(
            "i03_fixture.mzML",
            'product\n<peptideprophet_result probability="0.99"/>\n</indexedmzML>\n</mzML>\n</mzXML>\n',
            True,
            id="i03_fixture_mzml",
        ),
        pytest.param(
            "i03_fixture.mzXML",
            'product\n<peptideprophet_result probability="0.99"/>\n</indexedmzML>\n</mzML>\n</mzXML>\n',
            True,
            id="i03_fixture_mzxml",
        ),
        pytest.param("closed.mzXML", "<mzXML><msRun/></mzXML>\r\n", True, id="closed_mzxml"),
        pytest.param(
            "large_closed.mzML",
            "<indexedmzML><mzML>\n" + ("<s/>\n" * 2000) + "</mzML><indexList/></indexedmzML>\n",
            True,
            id="large_closed_mzml",
        ),
        pytest.param(
            "trunc_in_index.mzML",
            '<indexedmzML><mzML><run/></mzML>\n<indexList count="1">\n  <index name="spectrum">',
            False,
            id="trunc_in_index",
        ),
        pytest.param(
            "trunc_in_checksum.mzML",
            "<indexedmzML><mzML><run/></mzML>\n<indexList/>\n<fileChecksum>ab",
            False,
            id="trunc_in_checksum",
        ),
        pytest.param(
            "large_trunc_index.mzML",
            "<indexedmzML><mzML>\n" + ("<s/>\n" * 2000) + "</mzML>\n<indexList count='1'>",
            False,
            id="large_trunc_index",
        ),
        pytest.param("trailing_comment.mzML", "<mzML><run/></mzML>\n<!-- trailing -->", False, id="trailing_comment"),
        pytest.param("wrong_case.mzML", "<mzML><run/></mzml>\n", False, id="wrong_case"),
        pytest.param("wrong_tag.mzML", "<mzML><run/></indexedmzXML>\n", False, id="wrong_tag"),
        pytest.param("empty.mzML", "", False, id="empty_mzml"),
        pytest.param("trunc.mzXML", "<mzXML><msRun>", False, id="trunc_mzxml"),
    ],
)
def test_msconvert_tail_block_strictly_matches_mz_file_closed(
    tmp_path: Path, filename: str, body: str, expected: bool,
) -> None:
    from topdown_agent.service.hookkit import mz_file_closed

    out = _write(tmp_path / filename, body)
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    check_id = "mzxml_closed" if filename.endswith(".mzXML") else "mzml_closed"
    res = _by_id(_run_l4(tmp_path, (out,), log))[check_id]
    assert mz_file_closed(Path(out)) is expected
    assert (res.status is CheckStatus.PASSED) is expected


def test_large_cr_progress_log_beyond_8mib_passes_and_catches_late_failure(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _CLOSED)
    big_clean = tmp_path / "clean_big.log"
    chunk = "writing spectra: 12345/99999\r" * 4000
    with big_clean.open("w", encoding="utf-8") as fh:
        for _ in range(80):
            fh.write(chunk)
    assert big_clean.stat().st_size > (8 << 20)
    clean_res = _by_id(_run_l4(tmp_path, (out,), big_clean))["conversion_failed_log"]
    assert clean_res.status is CheckStatus.PASSED

    big_bad = tmp_path / "bad_big.log"
    with big_bad.open("w", encoding="utf-8") as fh:
        for _ in range(80):
            fh.write(chunk)
        fh.write("Conversion failed for 1 run in late.raw\n")
    bad_res = _by_id(_run_l4(tmp_path, (out,), big_bad))["conversion_failed_log"]
    assert bad_res.status is CheckStatus.FAILED


def test_a_truncated_mzxml_fails_the_run_while_closed_mzxml_passes(tmp_path: Path) -> None:
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("writing spectra: 1/1\n")
    good = _write(tmp_path / "good.mzXML", _CLOSED_MZXML)
    assert _by_id(_run_l4(tmp_path, (good,), log))["mzxml_closed"].status is CheckStatus.PASSED
    bad = _write(tmp_path / "bad.mzXML", _TRUNCATED_MZXML)
    bad_res = _by_id(_run_l4(tmp_path, (bad,), log))["mzxml_closed"]
    assert bad_res.status is CheckStatus.FAILED and bad_res.fail_run is True
    assert bad_res.reason == "output is truncated (no closing tag): bad.mzXML"


def test_non_xml_outputs_are_not_judged_by_a_closing_tag(tmp_path: Path) -> None:
    mgf = _write(tmp_path / "a.mgf", "BEGIN IONS\n")
    log = tmp_path / "msconvert_stdout.log"
    log.write_text("")
    res = _run_l4(tmp_path, (mgf,), log)
    assert all(r.status is CheckStatus.PASSED for r in res.results)


def _fake_msconvert(script: str) -> ToolSpec:
    return dataclasses.replace(
        TOOL_SPECS["msconvert"],
        default_binary=sys.executable,
        build_command=lambda params, inputs, out: [sys.executable, "-c", script],
    )


async def _run(spec: ToolSpec, tmp_path: Path, extra_params: dict | None = None):
    return await run_tool_process(
        spec, (), tmp_path, {"binary_path": sys.executable, **(extra_params or {})}, ToolServiceConfig(),
    )


@pytest.mark.asyncio
async def test_runner_fails_an_exit_zero_run_that_logged_a_failed_conversion(tmp_path: Path) -> None:
    script = (f"open('day30c.mzML','w').write({_TRUNCATED!r}); "
              f"print({_REAL_LOG!r}); raise SystemExit(0)")
    result = await _run(_fake_msconvert(script), tmp_path)
    assert result.exit_code == 0
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "conversion failed" in result.error_message
    assert "truncated" in result.error_message and "day30c.mzML" in result.error_message
    assert result.output_files == ()


@pytest.mark.asyncio
async def test_runner_completes_a_clean_conversion(tmp_path: Path) -> None:
    script = f"open('a.mzML','w').write({_CLOSED!r}); print('writing spectra: 1/1')"
    result = await _run(_fake_msconvert(script), tmp_path)
    assert result.status == "completed", result.error_message
    assert result.output_files == (str(tmp_path / "a.mzML"),)


@pytest.mark.asyncio
async def test_a_run_that_wrote_nothing_fails_and_says_why(tmp_path: Path) -> None:
    """An argument msconvert rejects prints its usage error, writes nothing and
    exits 0 — the run must fail via missing required outputs with the log error surfaced."""
    msg = (
        'invalid syntax "1-813,815-5986" for IntegerSet interval; should be [Start,End], '
        "Start-End, Start- or just Start, where Start and End are integers"
    )
    script = f"print({msg!r}); raise SystemExit(0)"
    result = await _run(_fake_msconvert(script), tmp_path)
    assert result.exit_code == 0
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "missing required outputs" in result.error_message
    assert "invalid syntax" in result.error_message


# ---------------------------------------------------------------------------
# The compression the caller asked for must be the compression written.

_ZLIB_CV = '<cvParam cvRef="MS" accession="MS:1000574" name="zlib compression" value=""/>'
_NONE_CV = '<cvParam cvRef="MS" accession="MS:1000576" name="no compression" value=""/>'


def _mzml(cv: str) -> str:
    return ('<?xml version="1.0" encoding="utf-8"?>\n<mzML>\n<spectrumList count="1">'
            f'<spectrum index="0"><binaryDataArrayList count="1"><binaryDataArray>{cv}'
            '<binary>AAAA</binary></binaryDataArray></binaryDataArrayList></spectrum>'
            '</spectrumList>\n</mzML>\n')


def test_a_zlib_output_for_a_request_to_turn_compression_off_fails(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_ZLIB_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    res = _by_id(_run_l4(tmp_path, (out,), log, {"zlib": False}))["verify_zlib"]
    assert res.status is CheckStatus.FAILED and res.fail_run is True
    assert "请求的压缩设置与输出不一致" in res.reason
    assert "a.mzML" in res.reason


def test_an_uncompressed_output_for_a_request_to_turn_compression_off_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    assert _by_id(_run_l4(tmp_path, (out,), log, {"zlib": False}))["verify_zlib"].status is CheckStatus.PASSED


def test_an_uncompressed_output_for_a_request_for_compression_fails(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    for params in ({}, {"zlib": True}):
        res = _by_id(_run_l4(tmp_path, (out,), log, params))["verify_zlib"]
        assert res.status is CheckStatus.FAILED and res.fail_run is True
        assert "请求的压缩设置与输出不一致" in res.reason


def test_a_zlib_output_for_a_request_for_compression_passes(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_ZLIB_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    for params in ({"zlib": True}, {}):
        assert _by_id(_run_l4(tmp_path, (out,), log, params))["verify_zlib"].status is CheckStatus.PASSED


def test_formats_without_the_declaration_are_not_checked(tmp_path: Path) -> None:
    mgf = _write(tmp_path / "a.mgf", "BEGIN IONS\nEND IONS\n")
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    assert _by_id(_run_l4(tmp_path, (mgf,), log, {"zlib": False}))["verify_zlib"].status is CheckStatus.PASSED
    assert _by_id(_run_l4(tmp_path, (mgf,), log, {"zlib": True}))["verify_zlib"].status is CheckStatus.PASSED


def test_numpress_requests_are_not_judged_by_the_zlib_marker(tmp_path: Path) -> None:
    # numpress arrays carry their own encoding terms; only "off" stays checkable.
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    res = _by_id(_run_l4(tmp_path, (out,), log, {"zlib": True, "numpress_linear": True}))["verify_zlib"]
    assert res.status is CheckStatus.PASSED


def test_the_spec_declares_the_request_check() -> None:
    spec = TOOL_SPECS["msconvert"]
    assert not hasattr(spec, "hooks")
    assert spec.pack is not None
    assert any(c.get("id") == "verify_zlib" for c in spec.pack.meta.get("checks") or ())


@pytest.mark.asyncio
async def test_runner_fails_a_run_whose_output_ignores_the_compression_request(tmp_path: Path) -> None:
    spec = _fake_msconvert(f"open('a.mzML','w').write({_mzml(_ZLIB_CV)!r})")
    result = await _run(spec, tmp_path, {"zlib": False})
    assert (result.status, result.error_code) == ("failed", "OUTPUT_VALIDATION_FAILED")
    assert "请求的压缩设置与输出不一致" in result.error_message


@pytest.mark.asyncio
async def test_runner_completes_a_run_whose_output_matches_the_request(tmp_path: Path) -> None:
    spec = _fake_msconvert(f"open('a.mzML','w').write({_mzml(_NONE_CV)!r})")
    result = await _run(spec, tmp_path, {"zlib": False})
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
            return (f'<binaryDataArray encodedLength="{len(arr)}">'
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
            '<softwareList count="1"><software id="s" version="1">'
            + cv("MS:1000799", "custom unreleased software tool", "t")
            + '</software></softwareList>\n'
            '<instrumentConfigurationList count="1"><instrumentConfiguration id="IC">'
            + cv("MS:1000031", "instrument model")
            + '</instrumentConfiguration></instrumentConfigurationList>\n'
            '<dataProcessingList count="1"><dataProcessing id="dp"><processingMethod order="0" softwareRef="s">'
            + cv("MS:1000544", "Conversion to mzML")
            + '</processingMethod></dataProcessing></dataProcessingList>\n'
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
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    assert _by_id(_run_l4(tmp_path, (str(out / "o.mzML"),), log, params))["verify_zlib"].status is CheckStatus.PASSED


def test_numpress_all_is_treated_like_the_other_numpress_requests(tmp_path: Path) -> None:
    out = _write(tmp_path / "a.mzML", _mzml(_NONE_CV))
    log = tmp_path / "msconvert_stdout.log"; log.write_text("")
    res = _by_id(_run_l4(tmp_path, (out,), log, {"zlib": True, "numpress_all": True}))["verify_zlib"]
    assert res.status is CheckStatus.PASSED
