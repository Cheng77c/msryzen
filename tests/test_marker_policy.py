"""Policy guards for pytest marker registration, default selection, strict xfail, and timeout."""
from __future__ import annotations

import configparser
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXPECTED_MARKERS = {"integration", "slow", "e2e", "model", "smoke"}


def _run_pytest(
    root: Path,
    *args: str,
    with_collection_hook: bool = False,
    slow_list: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run pytest inside an isolated root using the repository pytest.ini."""
    if with_collection_hook:
        hook_lines = [
            "import sys",
            "from pathlib import Path",
            f"sys.path.insert(0, {str(REPO)!r})",
            "import tests.conftest as _root_conftest",
        ]
        if slow_list is not None:
            (root / "slow-list.txt").write_text(slow_list, encoding="utf-8")
            hook_lines.append('_root_conftest.SLOW_LIST = Path(__file__).with_name("slow-list.txt")')
        hook_lines.extend([
            "",
            "def pytest_collection_modifyitems(config, items):",
            "    _root_conftest.pytest_collection_modifyitems(config, items)",
            "",
        ])
        (root / "conftest.py").write_text("\n".join(hook_lines), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-c",
        str(REPO / "pytest.ini"),
        "--rootdir",
        str(root),
        "-p",
        "no:cacheprovider",
        "-q",
        *args,
    ]
    return subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True, timeout=120)


def _collected_nodeids(stdout: str) -> set[str]:
    return {line.strip() for line in stdout.splitlines() if "::" in line and not line.startswith(" ")}


def _marker_names(config: pytest.Config) -> list[str]:
    return [entry.split(":", 1)[0].split("(", 1)[0].strip() for entry in config.getini("markers")]


def test_unknown_marker_fails_collection(tmp_path: Path) -> None:
    bad = tmp_path / "test_bad_marker.py"
    bad.write_text(
        "import pytest\n\n@pytest.mark.unregistered_policy_marker\ndef test_bad() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    bad_run = _run_pytest(tmp_path, str(bad), "--collect-only")
    assert bad_run.returncode != 0
    assert "unregistered_policy_marker" in bad_run.stdout + bad_run.stderr

    good = tmp_path / "test_good_marker.py"
    good.write_text(
        "import pytest\n\n@pytest.mark.integration\ndef test_good() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    good_run = _run_pytest(tmp_path, str(good), "--collect-only")
    assert good_run.returncode == 0
    assert "PytestUnknownMarkWarning" not in good_run.stdout + good_run.stderr


def test_default_selection_excludes_slow(tmp_path: Path) -> None:
    target = tmp_path / "test_slow_filter.py"
    target.write_text(
        "import pytest\n\n"
        "def test_unit() -> None:\n    pass\n\n"
        "@pytest.mark.slow\ndef test_slow_case() -> None:\n    pass\n",
        encoding="utf-8",
    )
    proc = _run_pytest(tmp_path, str(target), "--collect-only")
    assert proc.returncode == 0
    collected = _collected_nodeids(proc.stdout)
    assert collected == {"test_slow_filter.py::test_unit"}


def test_default_selection_keeps_integration(tmp_path: Path) -> None:
    target = tmp_path / "test_integration_filter.py"
    target.write_text(
        "import pytest\n\n"
        "def test_unit() -> None:\n    pass\n\n"
        "@pytest.mark.integration\ndef test_integration_case() -> None:\n    pass\n\n"
        "@pytest.mark.slow\ndef test_slow_case() -> None:\n    pass\n",
        encoding="utf-8",
    )
    proc = _run_pytest(tmp_path, str(target), "--collect-only")
    assert proc.returncode == 0
    collected = _collected_nodeids(proc.stdout)
    assert collected == {
        "test_integration_filter.py::test_unit",
        "test_integration_filter.py::test_integration_case",
    }


def test_xfail_strict_is_on(tmp_path: Path, pytestconfig: pytest.Config) -> None:
    assert pytestconfig.getini("strict_xfail") is True

    passing_xfail = tmp_path / "test_strict_xfail.py"
    passing_xfail.write_text(
        "import pytest\n\n"
        '@pytest.mark.xfail(reason="must fail when it unexpectedly passes")\n'
        "def test_unexpected_pass() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    proc = _run_pytest(tmp_path, str(passing_xfail))
    assert proc.returncode != 0
    assert "XPASS(strict)" in proc.stdout + proc.stderr


def test_default_timeout_is_set(pytestconfig: pytest.Config) -> None:
    assert pytestconfig.pluginmanager.hasplugin("timeout")
    assert pytestconfig.getini("timeout") == "120"


def test_default_selection_excludes_e2e_model_and_smoke(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    (tests_dir / "e2e" / "nested").mkdir(parents=True)
    (tests_dir / "e2e_other").mkdir(parents=True)

    (tests_dir / "test_suite.py").write_text(
        "import pytest\n\n"
        "def test_unit() -> None:\n    pass\n\n"
        "@pytest.mark.integration\ndef test_integration_case() -> None:\n    pass\n\n"
        "@pytest.mark.e2e\ndef test_e2e_explicit() -> None:\n    pass\n\n"
        "@pytest.mark.model\ndef test_model_case() -> None:\n    pass\n\n"
        "@pytest.mark.smoke\ndef test_smoke_case() -> None:\n    pass\n\n"
        "@pytest.mark.slow\ndef test_slow_case() -> None:\n    pass\n",
        encoding="utf-8",
    )
    (tests_dir / "e2e" / "test_e2e_path.py").write_text(
        "def test_e2e_auto_marked() -> None:\n    pass\n", encoding="utf-8"
    )
    (tests_dir / "e2e" / "nested" / "test_nested.py").write_text(
        "def test_nested_auto_marked() -> None:\n    pass\n", encoding="utf-8"
    )
    (tests_dir / "e2e_other" / "test_sibling.py").write_text(
        "def test_non_e2e_sibling() -> None:\n    pass\n", encoding="utf-8"
    )

    default_run = _run_pytest(tmp_path, str(tests_dir), "--collect-only", with_collection_hook=True)
    assert default_run.returncode == 0
    assert _collected_nodeids(default_run.stdout) == {
        "tests/test_suite.py::test_unit",
        "tests/test_suite.py::test_integration_case",
        "tests/e2e_other/test_sibling.py::test_non_e2e_sibling",
    }

    e2e_run = _run_pytest(tmp_path, str(tests_dir), "-m", "e2e", "--collect-only", with_collection_hook=True)
    assert e2e_run.returncode == 0
    assert _collected_nodeids(e2e_run.stdout) == {
        "tests/test_suite.py::test_e2e_explicit",
        "tests/e2e/test_e2e_path.py::test_e2e_auto_marked",
        "tests/e2e/nested/test_nested.py::test_nested_auto_marked",
    }

    full_run = _run_pytest(tmp_path, str(tests_dir), "-m", "", "--collect-only", with_collection_hook=True)
    assert full_run.returncode == 0
    assert len(_collected_nodeids(full_run.stdout)) == 9


def test_e2e_path_marking_in_collection_hook() -> None:
    import tests.conftest as top_conftest

    class _Item:
        def __init__(self, nodeid: str) -> None:
            self.nodeid = nodeid
            self.marks: list[str] = []

        def add_marker(self, mark: pytest.MarkDecorator) -> None:
            self.marks.append(mark.name)

    items = [
        _Item("tests/e2e/test_a.py::test_one"),
        _Item("tests/e2e/nested/test_b.py::test_two[param]"),
        _Item("tests/e2e_other/test_c.py::test_three"),
        _Item("tests/agent/test_d.py::test_four"),
    ]
    top_conftest.pytest_collection_modifyitems(None, items)
    e2e_marked = [item.nodeid for item in items if "e2e" in item.marks]
    assert e2e_marked == [
        "tests/e2e/test_a.py::test_one",
        "tests/e2e/nested/test_b.py::test_two[param]",
    ]


def test_registered_markers_match_policy_without_duplicates(pytestconfig: pytest.Config) -> None:
    names = _marker_names(pytestconfig)
    for marker in EXPECTED_MARKERS:
        assert names.count(marker) == 1, marker
    assert "workflow" not in names

    parser = configparser.ConfigParser()
    parser.read(REPO / "pytest.ini", encoding="utf-8")
    ini_markers = {
        line.split(":", 1)[0].strip()
        for line in parser.get("pytest", "markers").splitlines()
        if line.strip()
    }
    assert ini_markers == EXPECTED_MARKERS


def test_slow_list_sets_long_timeout_and_preserves_explicit(tmp_path: Path) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_slow_timeout.py").write_text(
        "import pytest\n"
        "import pytest_timeout\n\n"
        "def test_unit_default_timeout(request: pytest.FixtureRequest) -> None:\n"
        "    assert pytest_timeout._get_item_settings(request.node).timeout == 120.0\n\n"
        "def test_slow_default_timeout(request: pytest.FixtureRequest) -> None:\n"
        "    assert pytest_timeout._get_item_settings(request.node).timeout == 900.0\n\n"
        "@pytest.mark.timeout(300)\n"
        "def test_slow_explicit_timeout(request: pytest.FixtureRequest) -> None:\n"
        "    assert pytest_timeout._get_item_settings(request.node).timeout == 300.0\n",
        encoding="utf-8",
    )
    slow_list = (
        "tests/test_slow_timeout.py::test_slow_default_timeout  # >5s\n"
        "tests/test_slow_timeout.py::test_slow_explicit_timeout  # >5s\n"
    )
    proc = _run_pytest(
        tmp_path, str(tests_dir), "-m", "", with_collection_hook=True, slow_list=slow_list
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "3 passed" in proc.stdout
