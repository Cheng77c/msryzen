"""Exercise the fdr_count.py CLI and its stdout contract."""

import json
from pathlib import Path

import pytest

from tests.skills.conftest import SKILLS_ROOT, run_python_script

SCRIPT = SKILLS_ROOT / "result-analysis" / "scripts" / "fdr_count.py"
COLUMNS = ["--spectrum-col", "scan", "--score-col", "score", "--protein-col", "protein"]
HITS = "scan\tscore\tprotein\n1\t3\tA\n2\t2\tB\n3\t1\trev_C\n"


def test_filtered_count_returns_the_existing_totals_in_json(tmp_path: Path) -> None:
    (tmp_path / "hits.tsv").write_text(HITS)
    result = run_python_script(SCRIPT, ["count", "hits.tsv", *COLUMNS, "--fdr", "0.75"], cwd=tmp_path)

    assert result.returncode == 0 and result.stderr == ""
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["data"]["totals"]["psm_pass"] == 2
    assert payload["data"]["totals"]["proteins"] == 2
    assert payload["data"]["totals"]["decoys"] == 1


@pytest.mark.parametrize(
    ("content", "arguments", "code", "field"),
    [
        (None, ["inspect", "hits.tsv"], "FILE_NOT_FOUND", None),
        ("", ["inspect", "hits.tsv"], "UNSUPPORTED_FORMAT", None),
        ("scan\tprotein\n1\tP\n", ["count", "hits.tsv", *COLUMNS], "COLUMN_NOT_FOUND", "score"),
        ("scan\tscore\tprotein\n1\t2\tP\n", ["count", "hits.tsv", *COLUMNS], "NO_DECOYS", None),
    ],
)
def test_fdr_data_errors_emit_json(tmp_path: Path, content, arguments, code, field) -> None:
    if content is not None:
        (tmp_path / "hits.tsv").write_text(content)
    result = run_python_script(SCRIPT, arguments, cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == code
    assert error["message"] and error["next_step"]
    assert error.get("field") == field


@pytest.mark.parametrize("option", ["--json", "--psm-out"])
@pytest.mark.parametrize("bad_destination", ["output", "missing/output"])
def test_fdr_failed_writes_are_reported_as_output_errors(tmp_path: Path, option: str, bad_destination: str) -> None:
    (tmp_path / "hits.tsv").write_text(HITS)
    (tmp_path / "output").mkdir()
    result = run_python_script(SCRIPT, ["count", "hits.tsv", *COLUMNS, option, bad_destination], cwd=tmp_path)

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == "OUTPUT_WRITE_FAILED"
    assert error["message"] and error["next_step"]


@pytest.mark.parametrize(("option", "other_option"), [("--json", "--psm-out"), ("--psm-out", "--json")])
@pytest.mark.parametrize("use_symlink", [False, True], ids=["parent-path", "symlink"])
def test_fdr_rejects_external_destinations_before_either_write(
    tmp_path: Path, option: str, other_option: str, use_symlink: bool,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "hits.tsv").write_text(HITS)
    outside = tmp_path / "outside"
    outside.write_text("untouched")
    bad_destination = "../outside"
    if use_symlink:
        bad_destination = "local-link"
        (workspace / bad_destination).symlink_to(outside)

    result = run_python_script(
        SCRIPT, ["count", "hits.tsv", *COLUMNS, option, bad_destination, other_option, "local-output"], cwd=workspace,
    )

    assert result.returncode == 1 and result.stderr == ""
    error = json.loads(result.stdout)
    assert error["ok"] is False and error["error_code"] == "OUT_PATH_OUTSIDE_WORKSPACE"
    assert outside.read_text() == "untouched"
    assert not (workspace / "local-output").exists()
