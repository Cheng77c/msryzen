from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from tests.skills.conftest import REPO_ROOT, SKILLS_ROOT, run_python_script

SCRIPT = SKILLS_ROOT / "statistical-analysis" / "scripts" / "check_assumptions.py"


def test_assumption_numbers(tmp_path):
    rng = np.random.default_rng(180)
    values = rng.normal(size=24)
    values[-1] = 20
    table = pd.DataFrame({"value": values, "group": ["A"] * 12 + ["B"] * 12})
    table.loc[24] = [np.nan, "A"]
    table.to_csv(tmp_path / "values.tsv", sep="\t", index=False)

    result = run_python_script(
        SCRIPT, ["--table", "values.tsv", "--value-col", "value", "--group-col", "group"], cwd=tmp_path
    )
    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    data = payload["data"]
    normality = {record["group"]: record for record in data["normality"]}
    assert set(normality) == {"A", "B"}
    assert normality["A"]["n"] == normality["B"]["n"] == 12
    assert normality["A"]["p_value"] == pytest.approx(0.319274, abs=1e-6)
    assert normality["B"]["statistic"] == pytest.approx(0.493631, abs=1e-6)
    assert data["homogeneity"]["p_value"] == pytest.approx(0.34893575)
    assert data["outliers"]["outlier_indices"] == [23]
    assert data["outliers"]["outlier_values"] == [20]
    assert data["recommendation"] == "nonparametric"


@pytest.mark.parametrize(
    ("column", "code"), [("missing", "COLUMN_NOT_FOUND"), ("group", "TOO_FEW_OBSERVATIONS")]
)
def test_assumptions_reject_unusable_table(tmp_path, column, code):
    (tmp_path / "table.csv").write_text("value,group\n1,A\n2,A\n3,A\n4,B\n", encoding="utf-8")
    result = run_python_script(
        SCRIPT, ["--table", "table.csv", "--value-col", "value", "--group-col", column], cwd=tmp_path
    )
    assert result.returncode == 1, result.stdout or result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == code
    assert payload["message"] and payload["next_step"]


def test_check_assumptions_imports_as_package_module(tmp_path):
    mod = "topdown_agent.skills.statistical-analysis.scripts.check_assumptions"
    proc = subprocess.run(
        [sys.executable, "-c", f"import importlib; importlib.import_module({mod!r})"],
        cwd=tmp_path,
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "PYTHONPATH": str(REPO_ROOT),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
