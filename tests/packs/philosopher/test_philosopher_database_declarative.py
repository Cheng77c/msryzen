"""Declarative tests for philosopher-database: input_rules validation, progress parsing, and no hooks.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


@pytest.mark.parametrize("suffix", [".fasta", ".FASTA", ".fa", ".fas"])
def test_validate_inputs_accepts_single_existing_fasta(tmp_path: Path, suffix: str) -> None:
    fasta = tmp_path / f"db{suffix}"
    fasta.write_text(">sp|P00001|TEST\nMSEQ\n", encoding="utf-8")
    checks.validate_inputs(TOOL_SPECS["philosopher-database"], (fasta,), {})


def test_validate_inputs_exact_refusal_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["philosopher-database"]
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">sp|P00001|TEST\nMSEQ\n", encoding="utf-8")
    other = tmp_path / "notes.txt"
    other.write_text("text", encoding="utf-8")
    pepxml = tmp_path / "r1.pepXML"
    pepxml.write_text("<x/>", encoding="utf-8")
    missing = tmp_path / "missing.fasta"

    cases = [
        ((), "step 'philosopher-database' [inputs.count]: philosopher-database takes exactly one .fasta input, got 0"),
        (
            (fasta, fasta),
            "step 'philosopher-database' [inputs.count]: philosopher-database takes exactly one .fasta input, got 2",
        ),
        (
            (other,),
            "step 'philosopher-database' [inputs.reject_unmatched]: "
            "philosopher-database input must be .fasta/.fa/.fas, got notes.txt",
        ),
        (
            (pepxml,),
            "step 'philosopher-database' [inputs.reject_unmatched]: "
            "philosopher-database input must be .fasta/.fa/.fas, got r1.pepXML",
        ),
        (
            (missing,),
            f"step 'philosopher-database' [inputs.database.exists]: target fasta does not exist: {missing}",
        ),
    ]
    for bad_inputs, expected in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert str(exc.value) == expected


@pytest.mark.parametrize(
    ("params", "contam_note"),
    [
        ({}, " (note: removing this step also drops add_contam contaminant sequences; handle separately)"),
        (
            {"add_contam": True},
            " (note: removing this step also drops add_contam contaminant sequences; handle separately)",
        ),
        ({"add_contam": False}, ""),
        ({"add_contam": 0}, ""),
        (
            {"add_contam": "false"},
            " (note: removing this step also drops add_contam contaminant sequences; handle separately)",
        ),
    ],
)
def test_validate_inputs_rejects_decoy_fasta_with_exact_contam_note(
    tmp_path: Path, params: dict[str, object], contam_note: str,
) -> None:
    spec = TOOL_SPECS["philosopher-database"]
    decoy = tmp_path / "already_decoy.fasta"
    decoy.write_text(">sp|P00001|TEST\nMSEQ\n>rev_sp|P00001|TEST\nQESM\n", encoding="utf-8")
    expected = (
        "step 'philosopher-database' [fasta.no_decoys]: "
        "target fasta 'already_decoy.fasta' already contains decoy sequences "
        "(prefix rev_, 1/2, 50.0%); philosopher-database would add duplicate decoys. "
        f"next_step: (1) remove the decoy-generating step and use existing decoys{contam_note}, "
        "or (2) switch to a target-only FASTA."
    )
    with pytest.raises(InputError) as exc:
        checks.validate_inputs(spec, (decoy,), params)
    assert str(exc.value) == expected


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
    spec = TOOL_SPECS["philosopher-database"]
    raw = f'time="00:01" level=info msg="{msg}"'
    prog = checks.parse_progress(spec, raw, {}, "running", 3.0)
    assert prog is not None
    assert prog.tool == "philosopher-database"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 3.0
    assert prog.current is None and prog.total is None and prog.percent is None
    assert prog.last_log_line == raw


def test_parse_progress_truncates_long_lines_and_skips_noise() -> None:
    spec = TOOL_SPECS["philosopher-database"]
    padded = "x" * 240
    raw = f'level=info msg="Done" extra={padded}'
    prog = checks.parse_progress(spec, raw, {}, "running", 4.0)
    assert prog is not None
    assert len(prog.last_log_line) == 200
    assert checks.parse_progress(spec, 'level=info msg="Fetching UniProt"', {}, "running", 1.0) is None
    assert checks.parse_progress(spec, "not a philosopher line", {}, "running", 1.0) is None


def test_philosopher_database_pack_has_no_hooks_module() -> None:
    spec = TOOL_SPECS["philosopher-database"]
    assert spec.pack is not None
    assert not (spec.pack.tool_dir / "hooks.py").exists()
    assert not spec.pack.meta.get("hooks")
