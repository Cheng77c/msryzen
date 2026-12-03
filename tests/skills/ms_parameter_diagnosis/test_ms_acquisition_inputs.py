"""Input and missing-data contracts for offline acquisition diagnosis."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[3] /
          "topdown_agent/skills/ms-parameter-diagnosis/scripts/diagnose_ms_acquisition.py")
SPEC = importlib.util.spec_from_file_location("diagfix_skill", SCRIPT)
assert SPEC and SPEC.loader
SKILL = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SKILL
SPEC.loader.exec_module(SKILL)

SINGLE = ('<mzML><run><spectrumList><spectrum id="scan=1" index="0">'
          '<cvParam accession="MS:1000511" value="2"/>'
          '</spectrum></spectrumList></run></mzML>')
EMPTY = '<mzML><run><spectrumList count="0"/></run></mzML>'
MULTI_WITHOUT_TIMES = (
    '<mzML><run><spectrumList>'
    '<spectrum id="scan=1" index="0"><cvParam accession="MS:1000511" value="1"/></spectrum>'
    '<spectrum id="scan=2" index="1"><cvParam accession="MS:1000511" value="2"/></spectrum>'
    '<spectrum id="scan=3" index="2"><cvParam accession="MS:1000511" value="1"/></spectrum>'
    '</spectrumList></run></mzML>'
)


@pytest.fixture
def diagnose():
    return SKILL.diagnose_ms_acquisition


def _assert_error_code(result: subprocess.CompletedProcess, code: str) -> dict:
    assert result.returncode == 1, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False and payload["error_code"] == code
    assert isinstance(payload.get("next_step"), str) and payload["next_step"].strip()
    return payload


def run_cli(workspace: Path, mzml: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPT), "--mzml", str(mzml), *map(str, args)],
                          cwd=workspace, text=True, capture_output=True)


def mzml_at(workspace: Path, name: str = "sampleA.mzML", body: str = SINGLE) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    mzml = workspace / name
    mzml.write_text(body, encoding="utf-8")
    return mzml


@pytest.mark.parametrize("report", ["ms_diagnosis.json", "ms_diagnosis_report.md", "ms_diagnosis_report.html"])
def test_d1_method_input_is_not_overwritten(tmp_path, report):
    mzml = mzml_at(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    method = out / report
    original = '{"ms2_max_it_ms": 118}\n'
    method.write_text(original, encoding="utf-8")
    result = run_cli(tmp_path, mzml, "--method-json", method, "--out-dir", out)
    _assert_error_code(result, "OUTPUT_PATH_CONFLICT")
    assert method.read_text(encoding="utf-8") == original
    assert set(p.name for p in out.iterdir()) == {report}


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_d1_same_input_through_link_is_not_overwritten(tmp_path, kind):
    mzml = mzml_at(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    method = tmp_path / "method.json"
    original = '{"ms2_max_it_ms": 118}\n'
    method.write_text(original, encoding="utf-8")
    destination = out / "ms_diagnosis.json"
    try:
        if kind == "symlink":
            destination.symlink_to(method)
        else:
            destination.hardlink_to(method)
    except OSError as exc:
        pytest.skip(f"links unavailable: {exc}")
    result = run_cli(tmp_path, mzml, "--method-json", method, "--out-dir", out)
    _assert_error_code(result, "OUTPUT_PATH_CONFLICT")
    assert method.read_text(encoding="utf-8") == original
    assert set(p.name for p in out.iterdir()) == {"ms_diagnosis.json"}


def test_d1_mzml_input_is_not_overwritten(tmp_path):
    out = tmp_path / "out"
    mzml = mzml_at(out, "ms_diagnosis_report.md")
    result = run_cli(tmp_path, mzml, "--out-dir", out)
    _assert_error_code(result, "OUTPUT_PATH_CONFLICT")
    assert mzml.read_text(encoding="utf-8") == SINGLE


@pytest.mark.parametrize("kind", ["outside", "symlink"])
def test_d2_rejects_outside_real_path_before_creating_files(tmp_path, kind):
    workspace = tmp_path / "workspace"
    mzml = mzml_at(workspace)
    outside = Path("/var/tmp") / f"nonexistent_diag_out_{tmp_path.name}"
    if kind == "symlink":
        link = workspace / "link"
        try:
            link.symlink_to(Path("/var/tmp"), target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"links unavailable: {exc}")
        out = link / f"nonexistent_diag_sym_{tmp_path.name}"
    else:
        out = outside / "new"
    result = run_cli(workspace, mzml, "--out-dir", out)
    _assert_error_code(result, "OUT_PATH_OUTSIDE_WORKSPACE")
    assert not out.exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_d2_accepts_workspace_paths(tmp_path, absolute):
    mzml = mzml_at(tmp_path)
    out = tmp_path / "out"
    result = run_cli(tmp_path, mzml, "--out-dir", out if absolute else "out")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["ok"] is True
    assert (out / "ms_diagnosis.json").is_file()


def test_d3_does_not_choose_another_sample_or_generic_table(tmp_path, diagnose):
    mzml = mzml_at(tmp_path)
    table = ('Scan(s)\tSpectrum ID\tProtein accession\tSpectrum-level Q-value\tE-value\n'
             '1\t0\tOTHER\t0.001\t0.001\n')
    (tmp_path / "sampleB_toppic_prsm.tsv").write_text(table, encoding="utf-8")
    (tmp_path / "sampleAB_toppic_prsm.tsv").write_text(table, encoding="utf-8")
    (tmp_path / "psm.tsv").write_text("Scan\tQ-value\n1\t0.001\n", encoding="utf-8")
    diag = diagnose(mzml)
    assert diag.discovered_files["prsm_tsv"] is None
    assert diag.discovered_files["psm_tsv"] is None
    assert diag.cohorts["rates"]["id_rate"] is None
    assert any("无鉴定结果" in warning for warning in diag.warnings)


def test_d3_selects_matching_sample(tmp_path, diagnose):
    mzml = mzml_at(tmp_path)
    match = tmp_path / "sampleA_ms2_toppic_prsm.tsv"
    match.write_text('Scan(s)\tSpectrum ID\tProtein accession\tSpectrum-level Q-value\tE-value\n'
                     '1\t0\tP1\t0.001\t0.001\n', encoding="utf-8")
    diag = diagnose(mzml)
    assert diag.discovered_files["prsm_tsv"] == str(match)
    assert diag.cohorts["rates"]["id_rate"] == 1.0


@pytest.mark.parametrize("kind,body,reason", [
    ("psm", "Protein\tQ-value\nP1\t0.001\n", "扫描"),
    ("psm", "Scan\tProtein\tQ-value\n1\tP1\tnot-a-number\n", "Q"),
    ("psm", "Scan\tQ-value\n1\t0.001\n1\tnan\n", "Q"),
    ("psm", "Scan\tProtein\n1\tP1\n", "Q"),
    ("prsm", "Spectrum ID\tProtein accession\tSpectrum-level Q-value\n0\tP1\t0.001\n", "扫描"),
    ("prsm", "Scan(s)\tProtein accession\tSpectrum-level Q-value\tE-value\n1\tP1\tbad\t0.001\n", "Q"),
    ("prsm", "Spectrum-level cutoff type: EVALUE\nScan(s)\tProtein accession\tE-value\n1\tP1\t0.001\n", "Q"),
])
def test_d4_explicit_unusable_table_is_result_table_unreadable(tmp_path, diagnose, kind, body, reason):
    mzml = mzml_at(tmp_path)
    table = tmp_path / "input.tsv"
    table.write_text(body, encoding="utf-8")
    with pytest.raises(SKILL.ResultTableUnreadableError) as exc:
        diagnose(mzml, auto_discover=False, **{f"{kind}_tsv_path": table})
    assert exc.value.error_code == "RESULT_TABLE_UNREADABLE" and reason in str(exc.value)
    if kind == "psm":
        res = run_cli(tmp_path, mzml, "--psm-tsv", table, "--out-dir", "out")
        _assert_error_code(res, "RESULT_TABLE_UNREADABLE")
        assert not (tmp_path / "out").exists()


def test_d4_auto_discovered_unusable_table_warns_only(tmp_path, diagnose):
    mzml = mzml_at(tmp_path)
    (tmp_path / "sampleA_psm.tsv").write_text("Scan\tQ-value\n1\tbad\n", encoding="utf-8")
    diag = diagnose(mzml)
    assert diag.cohorts["rates"]["id_rate"] is None
    assert not diag.cohorts["has_search_results"]
    assert any("无法计算" in w and "Q" in w for w in diag.warnings)


def test_d4_scans_column_is_recognized(tmp_path, diagnose):
    mzml = mzml_at(tmp_path)
    table = tmp_path / "input.tsv"
    table.write_text("Scans\tProtein accession\tSpectrum-level Q-value\tE-value\n"
                     "1\tP1\t0.001\t0.001\n", encoding="utf-8")
    diag = diagnose(mzml, prsm_tsv_path=table, auto_discover=False)
    assert diag.cohorts["rates"]["id_rate"] == 1.0


def test_d4_reason_is_in_all_reports(tmp_path):
    mzml = mzml_at(tmp_path)
    (tmp_path / "sampleA_psm.tsv").write_text("Scan\tQ-value\n1\tbad\n", encoding="utf-8")
    result = run_cli(tmp_path, mzml, "--out-dir", "out")
    assert result.returncode == 0, result.stderr
    for name in ("ms_diagnosis.json", "ms_diagnosis_report.md", "ms_diagnosis_report.html"):
        text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        assert "无法计算" in text and "Q" in text


@pytest.mark.parametrize("body", [SINGLE, MULTI_WITHOUT_TIMES],
                         ids=["metrics_missing", "multiple_missing_times"])
def test_d5_axes_do_not_claim_normal_without_observations(tmp_path, diagnose, body):
    mzml = mzml_at(tmp_path, body=body)
    diag = diagnose(mzml, auto_discover=False)
    assert len(diag.axes) == 5
    assert all(axis["status"] == "insufficient_data" and axis["diagnosis"] == "数据不足"
               for axis in diag.axes.values())
    assert not any(row["axis"] == "overall_method_balance" for row in diag.next_injection_plan)


def test_d5_empty_mzml_emits_no_ms2_scans(tmp_path, diagnose):
    mzml = mzml_at(tmp_path, body=EMPTY)
    with pytest.raises(SKILL.NoMs2ScansError) as exc:
        diagnose(mzml, auto_discover=False)
    assert exc.value.error_code == "NO_MS2_SCANS"
    res = run_cli(tmp_path, mzml, "--out-dir", "out")
    _assert_error_code(res, "NO_MS2_SCANS")


@pytest.mark.parametrize("kind", ["msalign", "ms2_feature", "ms1_feature", "prsm_tsv", "proteoform_tsv", "psm_tsv"])
def test_d6_explicit_missing_input_is_an_error(tmp_path, diagnose, kind):
    mzml = mzml_at(tmp_path)
    missing = tmp_path / "missing.tsv"
    with pytest.raises(SKILL.ResultTableUnreadableError) as exc:
        diagnose(mzml, **{f"{kind}_path": missing})
    assert exc.value.error_code == "RESULT_TABLE_UNREADABLE" and str(missing) in str(exc.value)


@pytest.mark.parametrize(
    "option",
    ["--msalign", "--ms2-feature", "--ms1-feature", "--prsm-tsv", "--proteoform-tsv", "--psm-tsv"],
)
def test_d6_cli_rejects_missing_input(tmp_path, option):
    mzml = mzml_at(tmp_path)
    missing = tmp_path / "missing.tsv"
    result = run_cli(tmp_path, mzml, option, missing, "--out-dir", "out")
    payload = _assert_error_code(result, "RESULT_TABLE_UNREADABLE")
    assert str(missing) in payload["message"]
    assert not (tmp_path / "out").exists()


def test_missing_mzml_and_invalid_method_json_emit_codes(tmp_path):
    missing_mzml = tmp_path / "absent.mzML"
    res1 = run_cli(tmp_path, missing_mzml, "--out-dir", "out")
    _assert_error_code(res1, "MZML_NOT_FOUND")

    mzml = mzml_at(tmp_path)
    res2 = run_cli(tmp_path, mzml, "--method", "{bad", "--out-dir", "out")
    p2 = _assert_error_code(res2, "METHOD_JSON_INVALID")
    assert p2["field"] == "method"

    res3 = run_cli(tmp_path, mzml, "--method-json", tmp_path / "no_m.json", "--out-dir", "out")
    p3 = _assert_error_code(res3, "METHOD_JSON_INVALID")
    assert p3["field"] == "method_json"


@pytest.mark.parametrize("option", ["--proteoform-tsv", "--msalign", "--ms2-feature", "--ms1-feature"])
def test_d6_explicit_non_utf8_and_empty_tables_emit_error(tmp_path, option):
    mzml = mzml_at(tmp_path)
    bad_utf8 = tmp_path / "bad_bytes.tsv"
    bad_utf8.write_bytes(b"\xff\xfe\x80\x81\n")
    res_utf8 = run_cli(tmp_path, mzml, option, bad_utf8, "--out-dir", "out")
    _assert_error_code(res_utf8, "RESULT_TABLE_UNREADABLE")

    empty = tmp_path / "empty.tsv"
    empty.write_text("   \n", encoding="utf-8")
    res_empty = run_cli(tmp_path, mzml, option, empty, "--out-dir", "out")
    _assert_error_code(res_empty, "RESULT_TABLE_UNREADABLE")


@pytest.mark.parametrize(
    ("option", "body", "expected_field"),
    [
        ("--msalign", "ColA\tColB\n1\t2\n", "msalign"),
        ("--ms2-feature", "ColA\tColB\n1\t2\n", "ms2_feature"),
        ("--ms1-feature", "ColA\tColB\n1\t2\n", "ms1_feature"),
    ],
)
def test_d6_explicit_wrong_columns_or_blocks_emit_error(tmp_path, option, body, expected_field):
    mzml = mzml_at(tmp_path)
    bad = tmp_path / "wrong_cols.tsv"
    bad.write_text(body, encoding="utf-8")
    res = run_cli(tmp_path, mzml, option, bad, "--out-dir", "out")
    payload = _assert_error_code(res, "RESULT_TABLE_UNREADABLE")
    assert payload["field"] == expected_field

    help_res = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0 and "/tmp/ms-parameter-diagnosis" in help_res.stdout
