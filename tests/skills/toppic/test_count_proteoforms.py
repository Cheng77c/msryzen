"""Exercise count_proteoforms.py with TopPIC headers and sample-local IDs."""

import json
from pathlib import Path

import pytest

from tests.skills.conftest import REPO_ROOT, run_python_script

SCRIPT = REPO_ROOT / "packs" / "toppic-suite" / "1.8.1" / "skills" / "toppic" / "scripts" / "count_proteoforms.py"


def test_count_missing_proteoform_table_reports_file_not_found(tmp_path: Path) -> None:
    result = run_python_script(SCRIPT, ["--tables", "missing.tsv"], cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == "FILE_NOT_FOUND"
    assert "missing.tsv" in error["message"]
HEADER = (
    "Data file name\tProteoform ID\tProtein accession\tProteoform\tSpectrum-level Q-value\tProteoform-level Q-value\n"
)


def test_shared_forms_use_accession_and_form_instead_of_local_id(tmp_path: Path) -> None:
    (tmp_path / "a.tsv").write_text(
        "Parameters\n\n" + HEADER + "a\t1\tP1\tAA\t-\t-\na\t1\tP1\tAA\t-\t-\n"
        "a\t2\tP2\tBB\t-\t-\na\t3\tP3\tCC\t-\t-\n"
    )
    (tmp_path / "b.tsv").write_text(
        "Parameters\n\n" + HEADER + "b\t3\tP1\tAA\t-\t-\nb\t2\tP2\tDD\t-\t-\nb\t1\tP4\tAA\t-\t-\n"
    )
    result = run_python_script(SCRIPT, ["--tables", "a.tsv", "b.tsv"], cwd=tmp_path)

    assert result.returncode == 0 and result.stderr == ""
    data = json.loads(result.stdout)["data"]
    assert [(x["proteoforms"], x["proteins"], x["scope"]) for x in data["samples"]] == [
        (4, 3, "evalue_cutoff"),
        (3, 3, "evalue_cutoff"),
    ]
    assert (data["shared_proteoforms"], data["shared_proteins"]) == (1, 2)


@pytest.mark.parametrize(
    ("content", "code"),
    [
        ("Parameters\nNo results\n", "HEADER_NOT_FOUND"),
        ("Parameters\n" + HEADER, "EMPTY_TABLE"),
    ],
)
def test_proteoforms_rejects_an_unusable_table(tmp_path: Path, content: str, code: str) -> None:
    (tmp_path / "sample.tsv").write_text(content)
    result = run_python_script(SCRIPT, ["--tables", "sample.tsv"], cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == code
    assert "sample.tsv" in error["message"]
    if code == "HEADER_NOT_FOUND":
        assert "Data file name" in error["next_step"]
