"""Tests for proteinprophet hooks: pep.xml/filelist validation, progress parsing, and import boundary."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("proteinprophet")
FORBIDDEN_IMPORTS = (
    "topdown_agent.runtime",
    "topdown_agent.agent",
    "topdown_agent.api",
    "topdown_agent.service.runner",
    "topdown_agent.service.store",
    "topdown_agent.service.job_manager",
)


def test_validate_inputs_accepts_pepxml_variants_and_filelist(tmp_path: Path) -> None:
    HOOKS.validate_inputs((tmp_path / "run.pep.xml", tmp_path / "other.PEPXML"), {})
    HOOKS.validate_inputs((tmp_path / "filelist_proteinprophet.txt",), {})


def test_validate_inputs_rejects_empty_or_non_pepxml_inputs(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="requires at least one"):
        HOOKS.validate_inputs((), {})
    with pytest.raises(InputError, match="must be .pep.xml or a filelist"):
        HOOKS.validate_inputs((tmp_path / "run.mzML",), {})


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
    raw = f'level=info msg="{msg}"'
    prog = HOOKS.parse_progress(raw, {}, "running", 9.5)
    assert prog is not None
    assert prog.tool == "proteinprophet"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 9.5
    assert prog.last_log_line == raw


def test_parse_progress_ignores_non_milestone_and_truncates_log_line() -> None:
    assert HOOKS.parse_progress("plain stdout line", {}, "running", 1.0) is None
    assert HOOKS.parse_progress('level=info msg="Unrecognized"', {}, "running", 1.0) is None
    long_line = f'level=info msg="Done" {"z" * 240}'
    prog = HOOKS.parse_progress(long_line, {}, "running", 2.0)
    assert prog is not None and len(prog.last_log_line) == 200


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
