"""Native options a wrapper script spells count as mapped by the run declaration."""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from topdown_agent.service import tool_catalog


@pytest.fixture
def wrapper_tool_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    tool_dir = tmp_path / "suite" / "1.0.0" / "tools" / "wrapped"
    (tool_dir / "scripts").mkdir(parents=True)
    (tool_dir / "meta.yml").write_text(
        yaml.safe_dump({"run": {"form": "wrapper", "script": "scripts/run.py"}}), encoding="utf-8")
    monkeypatch.setattr(tool_catalog, "_builtin_tool_dir", lambda _name: tool_dir)
    tool_catalog._tool_run_source.cache_clear()
    yield tool_dir
    tool_catalog._tool_run_source.cache_clear()


def test_wrapper_script_strings_are_part_of_run_source(wrapper_tool_dir: Path) -> None:
    (wrapper_tool_dir / "scripts" / "run.py").write_text(
        '"""Docstring --not-an-option."""\nARGV = ["--frobnicate", "1"]\n', encoding="utf-8")
    src = tool_catalog._tool_run_source("wrapped")
    assert "--frobnicate" in src.splitlines()
    assert "--not-an-option" not in src


def test_wrapper_script_outside_the_pack_is_not_read(wrapper_tool_dir: Path) -> None:
    (wrapper_tool_dir.parents[3] / "run.py").write_text('ARGV = ["--outside"]\n', encoding="utf-8")
    (wrapper_tool_dir / "meta.yml").write_text(
        yaml.safe_dump({"run": {"form": "wrapper", "script": "../../../../run.py"}}), encoding="utf-8")
    assert "--outside" not in tool_catalog._tool_run_source("wrapped")
