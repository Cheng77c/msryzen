"""freequant/labelquant input validation and progress through the declarative pack entrypoints."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _valid_inputs(tmp_path: Path) -> tuple[Path, Path]:
    report_dir = tmp_path / "report"
    report_dir.mkdir()
    (report_dir / ".meta").mkdir()
    tsv = report_dir / "psm.tsv"
    tsv.write_text("Spectrum\tPeptide\n", encoding="utf-8")
    mzml = tmp_path / "run.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    return (tsv, mzml)


def _validate(tool: str, inputs: tuple[Path, ...], params: dict) -> None:
    checks.validate_inputs(TOOL_SPECS[tool], inputs, params)


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_quant_tools_have_no_python_hooks(tool: str) -> None:
    spec = TOOL_SPECS[tool]
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_validate_inputs_accepts_tsv_with_meta_and_spectra(tool: str, tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    _validate(tool, (tsv, mzml), {})
    mgf = tmp_path / "run.mgf"
    mgf.write_text("BEGIN IONS\n", encoding="utf-8")
    _validate(tool, (tsv, mgf), {})


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_validate_inputs_rejects_missing_roles_or_missing_files(tool: str, tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    no_report = rf"{tool} requires the philosopher-report output \(psm.tsv\).*got \['run.mzML'\]$"
    with pytest.raises(InputError, match=no_report):
        _validate(tool, (mzml,), {})
    with pytest.raises(InputError, match=rf"{tool} requires at least one spectra file .*got \['psm.tsv'\]$"):
        _validate(tool, (tsv,), {})
    missing = tmp_path / "missing.mzML"
    with pytest.raises(InputError, match=rf"{tool} input does not exist: {missing}$"):
        _validate(tool, (tsv, missing), {})


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_validate_inputs_requires_single_report_dir_with_meta(tool: str, tmp_path: Path) -> None:
    tsv, mzml = _valid_inputs(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    (other_dir / ".meta").mkdir()
    other_tsv = other_dir / "ion.tsv"
    other_tsv.write_text("Peptide\n", encoding="utf-8")
    with pytest.raises(InputError, match="come from 2 different report directories"):
        _validate(tool, (tsv, other_tsv, mzml), {})

    (tsv.parent / ".meta").rmdir()
    with pytest.raises(InputError, match="needs the philosopher workspace"):
        _validate(tool, (tsv, mzml), {})


def test_labelquant_accepts_optional_existing_annotation_file(tmp_path: Path) -> None:
    inputs = _valid_inputs(tmp_path)
    annot = tmp_path / "annotation.txt"
    annot.write_text("plex\tsample\n", encoding="utf-8")
    _validate("labelquant", inputs, {})
    _validate("labelquant", inputs, {"annotation_file": "   "})
    _validate("labelquant", inputs, {"annotation_file": str(annot)})


def test_labelquant_rejects_missing_annotation_file(tmp_path: Path) -> None:
    inputs = _valid_inputs(tmp_path)
    missing = tmp_path / "missing_annotation.txt"
    with pytest.raises(InputError, match=f"labelquant annotation file does not exist: {missing}$"):
        _validate("labelquant", inputs, {"annotation_file": str(missing)})


@pytest.mark.parametrize(
    ("tool", "milestone", "expected_status"),
    [
        ("freequant", "Label-free quantification started", "running"),
        ("freequant", "Indexing PSM information started", "running"),
        ("freequant", "Creating reports started", "running"),
        ("freequant", "Done started", "completed"),
        ("labelquant", "TMT quantification", "running"),
        ("labelquant", "Reading spectra", "running"),
        ("labelquant", "Calculating ratios", "running"),
        ("labelquant", "Done", "completed"),
    ],
)
def test_parse_progress_tracks_philosopher_milestones(tool: str, milestone: str, expected_status: str) -> None:
    line = f'time="2026-01-01" level=info msg="{milestone}"\n'
    prog = checks.parse_progress(TOOL_SPECS[tool], line, {}, "running", 12.5)
    assert prog is not None
    assert prog.tool == tool
    assert prog.status == expected_status
    assert prog.elapsed_seconds == 12.5
    assert prog.message == milestone
    assert prog.last_log_line == line.strip()[:200]


@pytest.mark.parametrize("tool", ["freequant", "labelquant"])
def test_parse_progress_ignores_unrelated_or_malformed_lines(tool: str) -> None:
    spec = TOOL_SPECS[tool]
    assert checks.parse_progress(spec, "plain text output", {}, "running", 1.0) is None
    assert checks.parse_progress(spec, 'level=info msg="Unlisted step"', {}, "running", 1.0) is None
    assert checks.parse_progress(spec, 'level=info msg="Loading parameters"', {}, "running", 1.0) is None
