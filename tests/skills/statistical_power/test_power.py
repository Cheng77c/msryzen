from __future__ import annotations

import json

import pytest

from tests.skills.conftest import SKILLS_ROOT, run_python_script

SCRIPT = SKILLS_ROOT / "statistical-power" / "scripts" / "power.py"


@pytest.mark.parametrize(
    ("test", "effect", "options", "size", "given_n", "achieved"),
    [
        ("ttest", ".5", [], 64, 64, 0.80145956),
        ("anova", ".25", ["--groups", "4"], 179, 180, 0.80398691),
        ("prop", ".4", [], 99, 100, 0.80743042),
        ("corr", ".3", [], 85, 85, 0.80034625),
    ],
)
def test_solve_numbers(tmp_path, test, effect, options, size, given_n, achieved):
    args = ["solve", "--test", test, "--effect", effect, "--alpha", ".05", *options]
    planned = run_python_script(SCRIPT, [*args, "--power", ".8"], cwd=tmp_path)
    observed = run_python_script(SCRIPT, [*args, "--n", str(given_n)], cwd=tmp_path)
    assert planned.returncode == observed.returncode == 0
    planned_json, observed_json = json.loads(planned.stdout), json.loads(observed.stdout)
    assert planned_json["ok"] is True and observed_json["ok"] is True
    assert planned_json["data"]["n"] == size
    assert observed_json["data"]["power"] == pytest.approx(achieved)


@pytest.mark.parametrize(
    ("test", "effect", "code"),
    [("chi2", ".5", "UNSUPPORTED_TEST"), ("corr", "1", "INFEASIBLE_DESIGN")],
)
def test_solve_rejects_invalid_design(tmp_path, test, effect, code):
    result = run_python_script(
        SCRIPT, ["solve", "--test", test, "--effect", effect, "--alpha", ".05", "--power", ".8"], cwd=tmp_path
    )
    assert result.returncode == 1, result.stdout or result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert payload["error_code"] == code
    assert payload["message"] and payload["next_step"]
