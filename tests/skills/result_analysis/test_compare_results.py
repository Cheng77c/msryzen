"""Exercise compare_results.py with paired search result tables."""

import csv
import json
from pathlib import Path

import pytest

from tests.skills.conftest import SKILLS_ROOT, run_python_script

SCRIPT = SKILLS_ROOT / "result-analysis" / "scripts" / "compare_results.py"
COMPARE = [
    "--a", "a.tsv", "--b", "b.tsv",
    "--key-col", "Scan", "--protein-col", "Protein", "--mass-col", "Mass", "--mass-tol-da", "0.5",
    "--out-dir", "details",
]
HEADER = "Scan\tProtein\tMass\tQ\n"


def test_compare_classifies_matches_before_reporting_new_hits(tmp_path: Path) -> None:
    (tmp_path / "a.tsv").write_text(
        HEADER + "1\tP1\t100\t0.01\n2\tP2\t200\t0.01\n3\tP3\t300\t0.01\n5\tP5\t500\t0.1\n"
    )
    (tmp_path / "b.tsv").write_text(
        HEADER + "1\tP1\t100\t0.01\n2\tP6\t201\t0.01\n6\tP3\t300.5\t0.01\n"
        "4\tP4\t400\t0.01\n5\tP5\t500\t0.01\n7\tP7\t700\t0.1\n"
    )
    result = run_python_script(SCRIPT, [*COMPARE, "--pass-col", "Q", "--threshold", "0.01"], cwd=tmp_path)

    assert result.returncode == 0 and result.stderr == ""
    data = json.loads(result.stdout)["data"]
    for category, key in {
        "direct_hit": "1",
        "reinterpreted": "2",
        "same_protein_close_mass": "6",
        "new_no_match": "4",
        "new_below_threshold": "5",
    }.items():
        assert data[category]["count"] == 1
        with Path(data[category]["path"]).open(newline="") as table:
            assert [row["key"] for row in csv.DictReader(table, delimiter="\t")] == [key]
    for side, proteins in {"a_only": ["P2"], "b_only": ["P4", "P5", "P6"]}.items():
        difference = data["protein_sym_diff"][side]
        assert difference["count"] == len(proteins)
        with Path(difference["path"]).open(newline="") as table:
            assert [row["protein"] for row in csv.DictReader(table, delimiter="\t")] == proteins


def test_compare_accepts_already_filtered_tables(tmp_path: Path) -> None:
    for name in ("a.tsv", "b.tsv"):
        (tmp_path / name).write_text(HEADER + "1\tP1\t100\t0.5\n")
    result = run_python_script(SCRIPT, COMPARE, cwd=tmp_path)

    assert result.returncode == 0
    data = json.loads(result.stdout)["data"]
    assert data["direct_hit"]["count"] == 1
    assert data["protein_sym_diff"]["b_only"]["count"] == 0


@pytest.mark.parametrize(
    ("table", "code"),
    [
        ("Scan\tProtein\tQ\n1\tP1\t0.01\n", "COLUMN_NOT_FOUND"),
        (HEADER + "1\tP1\t100\t0.01\n1\tP2\t200\t0.01\n", "KEY_NOT_UNIQUE"),
        (HEADER, "EMPTY_TABLE"),
    ],
)
def test_compare_rejects_invalid_tables(tmp_path: Path, table: str, code: str) -> None:
    (tmp_path / "a.tsv").write_text(table)
    (tmp_path / "b.tsv").write_text(HEADER + "1\tP1\t100\t0.01\n")
    result = run_python_script(SCRIPT, COMPARE, cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == code
    assert not (tmp_path / "details").exists()


def test_compare_refuses_an_output_path_outside_the_workspace(tmp_path: Path) -> None:
    result = run_python_script(SCRIPT, [*COMPARE, "--out-dir", "../outside"], cwd=tmp_path)

    assert result.returncode == 1
    assert json.loads(result.stdout)["error_code"] == "OUT_PATH_OUTSIDE_WORKSPACE"


@pytest.mark.parametrize("existing_table", ["a.tsv", "b.tsv"])
def test_compare_missing_input_reports_file_not_found(tmp_path: Path, existing_table: str) -> None:
    (tmp_path / existing_table).write_text(HEADER + "1\tP1\t100\t0.01\n")
    result = run_python_script(SCRIPT, COMPARE, cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == "FILE_NOT_FOUND"
    assert not (tmp_path / "details").exists()


@pytest.mark.parametrize("row", ["1\tP1\tabc\t0.01\n", "1\tP1\t100\tnan\n"])
def test_compare_reports_invalid_values_as_format_errors(tmp_path: Path, row: str) -> None:
    (tmp_path / "a.tsv").write_text(HEADER + row)
    (tmp_path / "b.tsv").write_text(HEADER + "1\tP1\t100\t0.01\n")
    result = run_python_script(SCRIPT, [*COMPARE, "--pass-col", "Q", "--threshold", "0.01"], cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == "UNSUPPORTED_FORMAT"
    assert "a.tsv, line 2" in error["message"]
    assert not (tmp_path / "details").exists()
