"""Declarative tests for proteinprophet: pep.xml/filelist validation, progress parsing, and no hooks.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def test_validate_inputs_accepts_pepxml_variants_and_filelist(tmp_path: Path) -> None:
    spec = TOOL_SPECS["proteinprophet"]
    checks.validate_inputs(spec, (tmp_path / "run.pep.xml", tmp_path / "other.PEPXML"), {})
    checks.validate_inputs(spec, (tmp_path / "filelist_proteinprophet.txt",), {})


def test_validate_inputs_rejects_empty_or_non_pepxml_inputs(tmp_path: Path) -> None:
    spec = TOOL_SPECS["proteinprophet"]
    with pytest.raises(InputError, match="requires at least one"):
        checks.validate_inputs(spec, (), {})
    with pytest.raises(InputError, match="must be .pep.xml or a filelist"):
        checks.validate_inputs(spec, (tmp_path / "run.mzML",), {})


@pytest.mark.parametrize(
    ("msg", "expected_status"),
    [
        ("Running ProteinProphet", "running"),
        ("Inference complete", "running"),
        ("Computing probabilities", "running"),
        ("Writing interact.prot.xml", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_emits_milestones(msg: str, expected_status: str) -> None:
    spec = TOOL_SPECS["proteinprophet"]
    raw = f'level=info msg="{msg}"'
    prog = checks.parse_progress(spec, raw, {}, "running", 9.5)
    assert prog is not None
    assert prog.tool == "proteinprophet"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 9.5
    assert prog.last_log_line == raw


def test_parse_progress_ignores_non_milestone_and_truncates_log_line() -> None:
    spec = TOOL_SPECS["proteinprophet"]
    assert checks.parse_progress(spec, "plain stdout line", {}, "running", 1.0) is None
    assert checks.parse_progress(spec, 'level=info msg="Unrecognized"', {}, "running", 1.0) is None
    long_line = f'level=info msg="Done" {"z" * 240}'
    prog = checks.parse_progress(spec, long_line, {}, "running", 2.0)
    assert prog is not None and len(prog.last_log_line) == 200


def test_proteinprophet_pack_has_no_hooks_module() -> None:
    spec = TOOL_SPECS["proteinprophet"]
    assert spec.pack is not None
    assert not (spec.pack.tool_dir / "hooks.py").exists()
    assert not spec.pack.meta.get("hooks")
