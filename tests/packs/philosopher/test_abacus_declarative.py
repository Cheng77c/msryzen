"""Declarative abacus tests: build_command, validate_inputs, and parse_progress via public entrypoints."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks, stepplan
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

BINARY = "/opt/philosopher"


def _reports(tmp_path: Path) -> tuple[Path, ...]:
    e1, e2 = tmp_path / "e1", tmp_path / "e2"
    return (e1 / "psm.tsv", e1 / "protein.tsv", e2 / "psm.tsv", e1 / "ion.tsv")


def _build(params: dict, inputs: tuple[Path, ...], out: Path) -> stepplan.StepPlan:
    plan = TOOL_SPECS["abacus"].build_command({"binary_path": BINARY, **params}, inputs, out)
    assert isinstance(plan, stepplan.StepPlan)
    return plan


def test_abacus_has_no_python_hooks() -> None:
    spec = TOOL_SPECS["abacus"]
    assert spec.pack is not None
    assert not spec.pack.meta.get("hooks")
    assert not (spec.pack.tool_dir / "hooks.py").exists()


def test_positionals_are_the_distinct_report_dirs_in_edge_order(tmp_path: Path) -> None:
    inputs = (*_reports(tmp_path), tmp_path / "c" / "combined.prot.xml")
    (run,) = _build({}, inputs, tmp_path / "out").main
    assert run.argv == (
        BINARY, "abacus", "--tag", "rev_", "--protein", "--pepProb", "0.5", "--prtProb", "0.9",
        str(tmp_path / "e1"), str(tmp_path / "e2"),
    )


def test_combined_files_are_staged_under_the_exact_names_abacus_looks_up(tmp_path: Path) -> None:
    out = tmp_path / "out"
    inputs = (*_reports(tmp_path), tmp_path / "c" / "x.prot.xml", tmp_path / "c" / "y.pep.xml")
    plan = _build({}, inputs, out)
    assert isinstance(plan.steps[0], stepplan.Run)
    assert plan.steps[0].argv == (BINARY, "workspace", "--init", "--nocheck")
    links = [(Path(s.src).name, Path(s.dst)) for s in plan.steps if isinstance(s, stepplan.Link)]
    assert links == [("x.prot.xml", out / "combined.prot.xml"), ("y.pep.xml", out / "combined.pep.xml")]


@pytest.mark.parametrize(
    ("params", "flags"),
    [
        ({}, ["--protein"]),
        ({"protein": False, "peptide": True}, ["--peptide"]),
        ({"peptide": True}, ["--protein", "--peptide"]),
    ],
)
def test_selected_levels_become_flags(params: dict, flags: list[str], tmp_path: Path) -> None:
    inputs = (*_reports(tmp_path), tmp_path / "x.prot.xml", tmp_path / "y.pep.xml")
    (run,) = _build(params, inputs, tmp_path / "out").main
    assert [a for a in run.argv if a in ("--protein", "--peptide")] == flags


def test_neither_level_is_a_parameter_error(tmp_path: Path) -> None:
    with pytest.raises(ParamError, match="neither level"):
        _build({"protein": False, "peptide": False}, _reports(tmp_path), tmp_path)


@pytest.mark.parametrize(
    ("params", "missing"),
    [({}, "combined.prot.xml"), ({"protein": False, "peptide": True}, "combined.pep.xml")],
)
def test_selected_level_without_its_combined_file_is_refused(params: dict, missing: str, tmp_path: Path) -> None:
    with pytest.raises(InputError, match=missing):
        _build(params, _reports(tmp_path), tmp_path)


@pytest.mark.parametrize(("labels", "plex"), [(False, []), (True, ["--labels", "--plex", "16"])])
def test_plex_follows_labels_and_extra_cmdline_precedes_the_dirs(
    labels: bool, plex: list[str], tmp_path: Path,
) -> None:
    inputs = (*_reports(tmp_path), tmp_path / "combined.prot.xml")
    (run,) = _build({"labels": labels, "plex": 16, "extra_cmdline": "--x 1"}, inputs, tmp_path / "out").main
    assert list(run.argv[9:]) == [*plex, "--x", "1", str(tmp_path / "e1"), str(tmp_path / "e2")]


@pytest.mark.parametrize(
    ("milestone", "expected_status"),
    [
        ("Executing Abacus v5.1.0", "running"),
        ("Converged to 0.97 % FDR with 311 Proteins", "running"),
        ("Creating Reprint reports", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_tracks_philosopher_milestones(milestone: str, expected_status: str) -> None:
    line = f'time="12:00:00" level=info msg="{milestone}"\n'
    prog = checks.parse_progress(TOOL_SPECS["abacus"], line, {}, "running", 12.5)
    assert prog is not None
    assert prog.tool == "abacus"
    assert prog.status == expected_status
    assert prog.message == milestone
    assert prog.elapsed_seconds == 12.5
    assert prog.last_log_line == line.strip()[:200]


def test_parse_progress_ignores_non_milestone_lines() -> None:
    spec = TOOL_SPECS["abacus"]
    for line in (
        'time="12:00:07" level=warning msg="Abacus warning"',
        'time="12:00:07" level=info msg="Loading the project"',
        "plain text line",
    ):
        assert checks.parse_progress(spec, line, {}, "running", 1.0) is None


def test_explicit_null_level_counts_as_unselected(tmp_path: Path) -> None:
    """keep_null: protein=None is not replaced by the default True (former hook: bool(None))."""
    with pytest.raises(ParamError, match=r"^step 'abacus' \[REQUIRE_LEVEL\]: abacus needs protein=True"):
        _build({"protein": None}, _reports(tmp_path), tmp_path)


def test_missing_report_tsvs_lists_the_inputs_received(tmp_path: Path) -> None:
    with pytest.raises(InputError) as exc:
        _build({}, (tmp_path / "combined.prot.xml",), tmp_path)
    assert str(exc.value) == (
        "step 'abacus' [REQUIRE_TSVS]: abacus requires the report TSVs of the experiments to combine "
        "(psm.tsv per philosopher-report step); got ['combined.prot.xml']"
    )
