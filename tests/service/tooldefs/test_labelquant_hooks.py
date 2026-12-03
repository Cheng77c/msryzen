"""Tests for labelquant hooks: quant/annotation validation, milestones, and import boundary."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("labelquant")
FORBIDDEN_IMPORTS = (
    "topdown_agent.runtime",
    "topdown_agent.agent",
    "topdown_agent.api",
    "topdown_agent.service.runner",
    "topdown_agent.service.store",
    "topdown_agent.service.job_manager",
)


def _valid_inputs(tmp_path: Path) -> tuple[Path, Path]:
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    (report_dir / ".meta").mkdir()
    tsv = report_dir / "psm.tsv"
    tsv.write_text("Spectrum\tPeptide\n", encoding="utf-8")
    mzml = tmp_path / "run.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    return (tsv, mzml)


def test_validate_inputs_accepts_optional_existing_annotation_file(tmp_path: Path) -> None:
    inputs = _valid_inputs(tmp_path)
    annot = tmp_path / "annotation.txt"
    annot.write_text("plex\tsample\n", encoding="utf-8")
    HOOKS.validate_inputs(inputs, {})
    HOOKS.validate_inputs(inputs, {"annotation_file": "   "})
    HOOKS.validate_inputs(inputs, {"annotation_file": str(annot)})


def test_validate_inputs_rejects_missing_annotation_file(tmp_path: Path) -> None:
    inputs = _valid_inputs(tmp_path)
    missing = tmp_path / "missing_annotation.txt"
    with pytest.raises(InputError, match="annotation file does not exist"):
        HOOKS.validate_inputs(inputs, {"annotation_file": str(missing)})


def test_validate_inputs_enforces_quant_requirements(tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    with pytest.raises(InputError):
        HOOKS.validate_inputs((mzml,), {})
    (tsv.parent / ".meta").rmdir()
    with pytest.raises(InputError):
        HOOKS.validate_inputs((tsv, mzml), {})


@pytest.mark.parametrize(
    ("milestone", "expected_status"),
    [
        ("TMT quantification", "running"),
        ("Reading spectra", "running"),
        ("Calculating ratios", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_tracks_philosopher_milestones(milestone: str, expected_status: str) -> None:
    line = f'level=info msg="{milestone}"\n'
    prog = HOOKS.parse_progress(line, {}, "running", 7.25)
    assert prog is not None
    assert prog.tool == "labelquant"
    assert prog.status == expected_status
    assert prog.elapsed_seconds == 7.25
    assert prog.message == milestone


def test_parse_progress_ignores_non_milestone_lines() -> None:
    assert HOOKS.parse_progress("debug line", {}, "running", 0.5) is None
    assert HOOKS.parse_progress('level=info msg="Loading parameters"', {}, "running", 0.5) is None


def test_hooks_module_imports_no_runtime_layer() -> None:
    tree = ast.parse(inspect.getsource(HOOKS))
    imported = [
        f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    ]
    imported += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert [mod for mod in imported if mod.startswith(FORBIDDEN_IMPORTS)] == []
