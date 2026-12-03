from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from tests.skills.conftest import SKILLS_ROOT, run_python_script

SCRIPTS = SKILLS_ROOT / "bio-proteomics-differential-abundance" / "scripts"
CONTROL_COLUMNS = ["ctrl 1", "ctrl 2", "ctrl 3", "ctrl 4"]
needs_rscript = pytest.mark.skipif(
    shutil.which("Rscript") is None,
    reason="Rscript (R with limma) is not installed on this host; the limma method needs it")
LIMMA = pytest.param("limma", marks=needs_rscript)
CASE_COLUMNS = ["case 1", "case 2", "case 3", "case 4"]


def _run(method, args, cwd):
    if method == "welch":
        return run_python_script(SCRIPTS / "differential_abundance.py", args, cwd=cwd)
    return subprocess.run(
        ["Rscript", "--vanilla", str(SCRIPTS / "limma_analysis.R"), *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=30,
    )


@pytest.fixture
def matrix(tmp_path):
    rng = np.random.default_rng(445)
    values = rng.normal(20, .25, size=(20, 8))
    values[0, 4:] += 2.5
    values[1, 4:] -= 2.5
    values[2, 4:] += 1.5
    values[19, :3] = np.nan
    matrix = pd.DataFrame(2 ** values, index=[f"P{i:02d}" for i in range(20)], columns=CONTROL_COLUMNS + CASE_COLUMNS)
    matrix.to_csv(tmp_path / "matrix.tsv", sep="\t", index_label="protein")
    return matrix


def _args(control_columns=CONTROL_COLUMNS, min_obs=2):
    return [
        "--matrix", "matrix.tsv", "--case-cols", ",".join(CASE_COLUMNS),
        "--ctrl-cols", ",".join(control_columns), "--min-obs", str(min_obs), "--out-dir", "out",
    ]


@pytest.mark.parametrize(
    ("method", "fold_change", "adjusted_p"),
    [("welch", 2.347191, 6.721854e-6), pytest.param("limma", 2.3554433, 2.348819e-46, marks=needs_rscript)],
)
def test_abundance_numbers(tmp_path, matrix, method, fold_change, adjusted_p):
    result = _run(method, _args(), tmp_path)
    assert result.returncode == 0, result.stderr or result.stdout
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    data = payload["data"]
    assert (data["tested"], data["significant"]) == (19, 4)
    table = pd.read_csv(tmp_path / data["results_path"], sep="\t", index_col="protein")
    assert "P19" not in table.index
    assert table.loc["P00", "log2fc"] == pytest.approx(fold_change, abs=1e-6)
    assert table.loc["P00", "padj"] == pytest.approx(adjusted_p, rel=1e-4, abs=0)
    assert table.loc["P00", "padj"] > table.loc["P00", "pvalue"]
    assert table.loc["P01", "log2fc"] < 0


@pytest.mark.parametrize("method", ["welch", LIMMA])
@pytest.mark.parametrize(
    ("control_columns", "min_obs", "code"),
    [
        (["missing", "ctrl 2"], 2, "COLUMN_NOT_FOUND"),
        (CONTROL_COLUMNS, 5, "TOO_FEW_OBSERVATIONS"),
        (CONTROL_COLUMNS, 2, "PADJ_INVALID"),
    ],
)
def test_abundance_rejects_invalid_results(tmp_path, matrix, method, control_columns, min_obs, code):
    if code == "PADJ_INVALID":
        matrix.loc["P01":, "ctrl 1":"ctrl 3"] = np.nan
        matrix.to_csv(tmp_path / "matrix.tsv", sep="\t", index_label="protein")
    result = _run(method, _args(control_columns, min_obs), tmp_path)
    assert result.returncode == 1, result.stdout or result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == code
    assert payload["message"] and payload["next_step"]
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("method", ["welch", LIMMA])
def test_abundance_rejects_output_escape(tmp_path, matrix, method):
    args = _args()[:-1] + ["/etc"]
    result = _run(method, args, tmp_path)
    assert result.returncode == 1, result.stdout or result.stderr
    assert json.loads(result.stdout)["error_code"] == "OUT_PATH_OUTSIDE_WORKSPACE"
