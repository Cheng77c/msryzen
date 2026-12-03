"""Verify that the standalone report and table CLIs start without an implicit import path."""

import subprocess
import sys
from pathlib import Path

import pytest

from tests.skills.conftest import SKILLS_ROOT


@pytest.mark.parametrize(
    ("card", "script", "option"),
    [
        ("result-analysis", "compare_results.py", "--mass-tol-da"),
        ("result-analysis", "metrics_table.py", "--run-dir"),
        ("deliverables", "render_report.py", "--input"),
    ],
)
def test_cli_help_loads_under_isolated_python(tmp_path: Path, card: str, script: str, option: str) -> None:
    executable = SKILLS_ROOT / card / "scripts" / script
    result = subprocess.run(
        [sys.executable, "-I", str(executable), "--help"], cwd=tmp_path,
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert option in result.stdout
