"""Tests for freequant hooks: quant input validation, philosopher milestones, and import boundary."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("freequant")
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


def test_validate_inputs_accepts_tsv_with_meta_and_spectra(tmp_path: Path) -> None:
    HOOKS.validate_inputs(_valid_inputs(tmp_path), {})


def test_validate_inputs_rejects_missing_roles_or_missing_files(tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    with pytest.raises(InputError):
        HOOKS.validate_inputs((mzml,), {})
    with pytest.raises(InputError):
        HOOKS.validate_inputs((tsv,), {})
    with pytest.raises(InputError):
        HOOKS.validate_inputs((tsv, tmp_path / "missing.mzML"), {})


def test_validate_inputs_requires_single_report_dir_with_meta(tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / ".meta").mkdir()
    other_tsv = other_dir / "ion.tsv"
    other_tsv.write_text("Peptide\n", encoding="utf-8")
    with pytest.raises(InputError):
        HOOKS.validate_inputs((tsv, other_tsv, mzml), {})

    (tsv.parent / ".meta").rmdir()
    with pytest.raises(InputError):
        HOOKS.validate_inputs((tsv, mzml), {})


@pytest.mark.parametrize(
    ("milestone", "expected_status"),
    [
        ("Label-free quantification", "running"),
        ("Indexing PSM information", "running"),
        ("Creating reports", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_tracks_philosopher_milestones(milestone: str, expected_status: str) -> None:
    line = f'time="2026-01-01" level=info msg="{milestone} started"\n'
    prog = HOOKS.parse_progress(line, {}, "running", 12.5)
    assert prog is not None
    assert prog.tool == "freequant"
    assert prog.status == expected_status
    assert prog.elapsed_seconds == 12.5
    assert milestone in prog.message


def test_parse_progress_ignores_unrelated_or_malformed_lines() -> None:
    assert HOOKS.parse_progress("plain text output", {}, "running", 1.0) is None
    assert HOOKS.parse_progress('level=info msg="Unlisted step"', {}, "running", 1.0) is None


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
