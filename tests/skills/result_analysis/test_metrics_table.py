"""Exercise metrics_table.py over schema-2 facts and run records."""

import csv
import json
from pathlib import Path

import pytest

from tests.skills.conftest import REPO_ROOT, SKILLS_ROOT, run_python_script

SCRIPT = SKILLS_ROOT / "result-analysis" / "scripts" / "metrics_table.py"
BASELINE = REPO_ROOT / "tests/fixtures/facts_v1/baseline_e7087c53.json"
ARGUMENTS = ["--run-dir", "group", "--out-dir", "table"]


def _write_group(root: Path, coverages: list[float]) -> Path:
    baseline = json.loads(BASELINE.read_text())
    group_records = root / "group/.run"
    group_records.mkdir(parents=True)
    steps = []
    for index, coverage in enumerate(coverages):
        for step, source in [("deconv", "topfd"), ("search", "toppic")]:
            key = f"sample.{index}"
            step_id = f"{step}[{key}]"
            output_dir = group_records.parent / step_id
            records = output_dir / ".run"
            records.mkdir(parents=True)
            run_id = f"{step}-{index}"
            (records / "facts.json").write_text(json.dumps({**baseline[source], "schema": 2}))
            steps.append({"step_id": step_id, "status": "COMPLETED", "tool": source, "output_dir": str(output_dir)})
            if step == "deconv":
                (records / "execution.json").write_text(json.dumps({"run_id": run_id}))
                analysis = {"metrics": [{"id": "deconv_coverage", "value": coverage}]}
                receipt = {"schema": 1, "run_id": run_id, "result": {"metadata": {"analysis": analysis}}}
                (records / f"result-{run_id}.json").write_text(json.dumps(receipt))
    (group_records / "run.json").write_text(json.dumps({"steps": steps}))
    return group_records.parent


def _read_table(data: dict) -> list[dict[str, str]]:
    with Path(data["path"]).open(newline="") as table:
        return list(csv.DictReader(table, delimiter="\t"))


def test_low_coverage_is_flagged_without_failing_the_run(tmp_path: Path) -> None:
    _write_group(tmp_path, [0.80, 0.85, 0.90, 0.20])
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)

    assert result.returncode == 0 and result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    data = payload["data"]
    summary = data["statistics"]["deconv"]["deconv_coverage"]
    assert summary == pytest.approx({"n": 4, "median": 0.825, "mad": 0.05})
    assert "deconv_coverage" not in data["statistics"]["search"]
    rows = _read_table(data)
    assert len(rows) == 8
    flagged = [row for row in rows if row["deconv_coverage.outlier"] == "true"]
    assert [(row["sample"], row["step"], row["deconv_coverage"]) for row in flagged] == [
        ("sample.3", "deconv", "0.2"),
    ]
    assert float(flagged[0]["deconv_coverage.robust_z"]) == pytest.approx(-8.431121877)


def test_too_few_samples_keep_values_and_skip_flags(tmp_path: Path) -> None:
    _write_group(tmp_path, [0.05, 0.95])
    result = run_python_script(SCRIPT, [*ARGUMENTS, "--metrics", "deconv_coverage"], cwd=tmp_path)

    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    data = payload["data"]
    assert [warning["code"] for warning in data["warnings"]] == ["TOO_FEW_SAMPLES"]
    rows = _read_table(data)
    assert "spectra.count" not in rows[0]
    measured = [row for row in rows if row["deconv_coverage"]]
    assert [row["deconv_coverage"] for row in measured] == ["0.05", "0.95"]
    assert all(row["deconv_coverage.robust_z"] == "" and row["deconv_coverage.outlier"] == "" for row in rows)


@pytest.mark.parametrize(
    ("facts", "code"),
    [
        (None, "NO_FACTS_FOUND"),
        ({"schema": 3}, "FACTS_SCHEMA_UNKNOWN"),
        ({"schema_version": 2}, "FACTS_SCHEMA_UNKNOWN"),
    ],
)
def test_metrics_require_current_facts_schema(tmp_path: Path, facts, code: str) -> None:
    if facts is not None:
        group = _write_group(tmp_path, [0.4])
        (group / "deconv[sample.0]/.run/facts.json").write_text(json.dumps(facts))
    result = run_python_script(SCRIPT, ARGUMENTS, cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == code
    assert not (tmp_path / "table").exists()
