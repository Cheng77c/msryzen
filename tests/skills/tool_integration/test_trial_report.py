"""Unit tests for tool-integration trial_report.py (L5S sections 2.5, 2.8)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[3] / "topdown_agent/skills/tool-integration/scripts/trial_report.py"
FIXTURES = Path(__file__).resolve().parent / "fixtures"
TRIAL_PASS = FIXTURES / "trial_pass"
TRIAL_REF = FIXTURES / "trial_reference.tsv"


def _run(ws: Path, *args: str) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ws,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "PYTHONPATH": ""},
    )
    return proc.returncode, json.loads(proc.stdout) if proc.stdout.strip() else {}


def _copy_check_run(ws: Path, name: str = "demo-tool", check_name: str = "check-1") -> Path:
    dest = ws / ".msryzen" / "integrations" / name / check_name
    shutil.copytree(TRIAL_PASS, dest)
    return dest


def _write_pack(ws: Path, name: str = "demo-tool", *, required_pattern: str = "*.tsv") -> Path:
    pack = ws / ".msryzen" / "toolpacks" / name
    pack.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": 2,
        "name": name,
        "version": "1.0",
        "binary": {"program": "/bin/true"},
        "outputs": [{"pattern": required_pattern, "type": "tsv", "required": True}],
    }
    (pack / "tool.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return pack


def test_trial_report_pass_writes_trial_and_appends_record(tmp_path: Path) -> None:
    run_dir = _copy_check_run(tmp_path)
    pack_dir = _write_pack(tmp_path)
    rc, env = _run(
        tmp_path,
        "--run-dir", str(run_dir.relative_to(tmp_path)),
        "--pack", str(pack_dir.relative_to(tmp_path)),
        "--reference", str(TRIAL_REF),
    )
    assert rc == 0 and env["ok"], env
    data = env["data"]
    assert data["job_id"] == "job-demo-1"
    assert data["exit_code"] == 0
    assert data["argv"] == ["/usr/bin/demo-tool", "--in", "sample.dat", "--out", "result.tsv"]
    assert data["products"][0]["data_rows"] == 3
    assert data["processed"] == [{"unit": "spectra", "count": 42}]
    rec_file = tmp_path / data["record_path"]
    assert rec_file.is_file()
    entries = [json.loads(ln) for ln in rec_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(entries) == 1
    assert entries[0]["job_id"] == "job-demo-1"
    assert entries[0]["argv"] == data["argv"]
    assert entries[0]["exit_code"] == 0
    assert entries[0]["verdict"] == "passed"
    assert (run_dir.parent / "trial-1.json").is_file()


def test_trial_report_run_not_found_and_not_finished(tmp_path: Path) -> None:
    rc, env = _run(tmp_path, "--run-dir", str(tmp_path / ".msryzen/integrations/demo/check-1"))
    assert rc == 1 and env["error_code"] == "RUN_NOT_FOUND"

    run_dir = _copy_check_run(tmp_path)
    status_path = run_dir / ".run" / "status.json"
    status_doc = json.loads(status_path.read_text(encoding="utf-8"))
    status_doc["status"] = "RUNNING"
    status_path.write_text(json.dumps(status_doc), encoding="utf-8")
    rc2, env2 = _run(tmp_path, "--run-dir", str(run_dir))
    assert rc2 == 1 and env2["error_code"] == "RUN_NOT_FINISHED"


@pytest.mark.parametrize(
    ("exit_code", "err_msg", "expected_hint"),
    [
        (127, "tool-bin: command not found", "environment"),
        (1, "Permission failed: Read-only file system writing temp", "staging"),
        (1, "Invalid license key provided", "license"),
        (2, "unknown option --bad-flag\nUsage: tool --in", "argv"),
    ],
)
def test_trial_report_run_failed_hint_classes(
    tmp_path: Path, exit_code: int, err_msg: str, expected_hint: str
) -> None:
    run_dir = _copy_check_run(tmp_path)
    st_path = run_dir / ".run" / "status.json"
    ex_path = run_dir / ".run" / "execution.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st.update({"status": "FAILED", "exit_code": exit_code, "error_message": err_msg})
    st_path.write_text(json.dumps(st), encoding="utf-8")
    ex = json.loads(ex_path.read_text(encoding="utf-8"))
    ex["observation"]["exit_code"] = exit_code
    ex_path.write_text(json.dumps(ex), encoding="utf-8")

    rc, env = _run(tmp_path, "--run-dir", str(run_dir))
    assert rc == 1 and env["error_code"] == "RUN_FAILED"
    assert env["data"]["hint_class"] == expected_hint


def test_trial_report_required_output_missing_zero_records_and_nothing_processed(tmp_path: Path) -> None:
    run_dir = _copy_check_run(tmp_path, "missing-out")
    pack_missing = _write_pack(tmp_path, "missing-out", required_pattern="*.mzid")
    rc, env = _run(tmp_path, "--run-dir", str(run_dir), "--pack", str(pack_missing))
    assert rc == 1 and env["error_code"] == "REQUIRED_OUTPUT_MISSING"

    zero_dir = _copy_check_run(tmp_path, "zero-rows")
    (zero_dir / "result.tsv").write_text("protein\tscore\tqvalue\n", encoding="utf-8")
    facts_p = zero_dir / ".run" / "facts.json"
    facts = json.loads(facts_p.read_text(encoding="utf-8"))
    facts["output_summary"]["files"][0]["records"] = 0
    facts["output_summary"]["total_records"] = 0
    facts["output_summary"]["has_zero_records"] = True
    facts_p.write_text(json.dumps(facts), encoding="utf-8")
    ex_p = zero_dir / ".run" / "execution.json"
    ex = json.loads(ex_p.read_text(encoding="utf-8"))
    ex["observation"]["outputs"][0]["rows"] = 0
    ex_p.write_text(json.dumps(ex), encoding="utf-8")
    rc2, env2 = _run(tmp_path, "--run-dir", str(zero_dir))
    assert rc2 == 1 and env2["error_code"] == "ZERO_RECORDS"
    assert env2["data"]["hint_class"] == "usage_or_params"

    nothing_dir = _copy_check_run(tmp_path, "zero-proc")
    f2_p = nothing_dir / ".run" / "facts.json"
    f2 = json.loads(f2_p.read_text(encoding="utf-8"))
    f2["processed"] = [{"unit": "spectra", "count": 0}]
    f2_p.write_text(json.dumps(f2), encoding="utf-8")
    rc3, env3 = _run(tmp_path, "--run-dir", str(nothing_dir))
    assert rc3 == 1 and env3["error_code"] == "NOTHING_PROCESSED"


def test_trial_report_reference_mismatch(tmp_path: Path) -> None:
    run_dir = _copy_check_run(tmp_path, "ref-diff")
    bad_ref = tmp_path / "ref_bad.tsv"
    bad_ref.write_text("protein\tdifferent_col\nP04637\t1.0\n", encoding="utf-8")
    rc, env = _run(tmp_path, "--run-dir", str(run_dir), "--reference", str(bad_ref))
    assert rc == 1 and env["error_code"] == "REFERENCE_MISMATCH"
    assert "column" in json.dumps(env["data"]).lower() or "expected_columns" in env["data"]
