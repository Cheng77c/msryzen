"""Tests for philosopher-database hooks: fasta validation, progress parsing, and import boundary."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.tooldefs import hooks_module

HOOKS = hooks_module("philosopher-database")
FORBIDDEN_IMPORTS = (
    "topdown_agent.runtime",
    "topdown_agent.agent",
    "topdown_agent.api",
    "topdown_agent.service.runner",
    "topdown_agent.service.store",
    "topdown_agent.service.job_manager",
)


@pytest.mark.parametrize("suffix", [".fasta", ".FASTA", ".fa", ".fas"])
def test_validate_inputs_accepts_single_existing_fasta(tmp_path: Path, suffix: str) -> None:
    fasta = tmp_path / f"db{suffix}"
    fasta.write_text(">sp|P00001|TEST\nMSEQ\n", encoding="utf-8")
    HOOKS.validate_inputs((fasta,), {})


def test_validate_inputs_rejects_wrong_count_extension_or_missing(tmp_path: Path) -> None:
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|P00001|TEST\nMSEQ\n", encoding="utf-8")
    other = tmp_path / "notes.txt"
    other.write_text("text", encoding="utf-8")

    with pytest.raises(InputError, match="exactly one .fasta input"):
        HOOKS.validate_inputs((), {})
    with pytest.raises(InputError, match="exactly one .fasta input"):
        HOOKS.validate_inputs((fasta, fasta), {})
    with pytest.raises(InputError, match="must be .fasta/.fa/.fas"):
        HOOKS.validate_inputs((other,), {})
    with pytest.raises(InputError, match="target fasta does not exist"):
        HOOKS.validate_inputs((tmp_path / "missing.fasta",), {})


@pytest.mark.parametrize(
    ("msg", "expected_status"),
    [
        ("Creating workspace", "running"),
        ("Generating the target-decoy database", "running"),
        ("Creating file", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_emits_noteworthy_milestones(msg: str, expected_status: str) -> None:
    raw = f'time="00:01" level=info msg="{msg}"'
    prog = HOOKS.parse_progress(raw, {}, "running", 3.0)
    assert prog is not None
    assert prog.tool == "philosopher-database"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 3.0
    assert prog.current is None and prog.total is None and prog.percent is None
    assert prog.last_log_line == raw


def test_parse_progress_truncates_long_lines_and_skips_noise() -> None:
    padded = "x" * 240
    raw = f'level=info msg="Done" extra={padded}'
    prog = HOOKS.parse_progress(raw, {}, "running", 4.0)
    assert prog is not None
    assert len(prog.last_log_line) == 200
    assert HOOKS.parse_progress('level=info msg="Fetching UniProt"', {}, "running", 1.0) is None
    assert HOOKS.parse_progress("not a philosopher line", {}, "running", 1.0) is None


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
