"""Declarative tests for peptideprophet: steps build_command, input_rules, L4 checks, progress, and no hooks.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks, stepplan
from topdown_agent.service.models import InputError
from topdown_agent.service.result_checks import l4
from topdown_agent.service.result_checks.models import CheckStatus, L4Input
from topdown_agent.service.specs import TOOL_SPECS

BINARY = "/opt/philosopher"


def _plan(params: dict[str, Any], inputs: tuple[Path, ...], out: Path) -> stepplan.StepPlan:
    plan = TOOL_SPECS["peptideprophet"].build_command({"binary_path": BINARY, **params}, inputs, out)
    assert isinstance(plan, stepplan.StepPlan)
    return plan


def _links(plan: stepplan.StepPlan) -> list[tuple[str, str]]:
    return [(s.src, s.dst) for s in plan.steps if isinstance(s, stepplan.Link)]


def test_pepxmls_are_linked_into_output_dir_calibrated_last(tmp_path: Path) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    inputs = (up / "r_calibrated.pepXML", up / "db.fasta", up / "r.pepXML")
    plan = _plan({}, inputs, out)
    assert _links(plan) == [
        (str(up / "r.pepXML"), str(out / "r.pepXML")),
        (str(up / "r_calibrated.pepXML"), str(out / "r_calibrated.pepXML")),
    ]
    database, prophet = plan.main
    assert database.argv == (BINARY, "database", "--custom", str(up / "db.fasta"), "--prefix", "rev_", "--nodecoys")
    assert prophet.argv[-2:] == (str(out / "r.pepXML"), str(out / "r_calibrated.pepXML"))


@pytest.mark.parametrize(
    ("rel_fasta", "staged_name"),
    [
        ("données/base.fasta", "base.fasta"),
        ("in/库.fasta", "database.fasta"),
        ("库/数据.fas", "database.fas"),
    ],
)
def test_non_ascii_fasta_is_linked_under_an_ascii_name(
    rel_fasta: str, staged_name: str, tmp_path: Path,
) -> None:
    up, out = tmp_path / "up", tmp_path / "out"
    fasta = up / rel_fasta
    plan = _plan({}, (up / "r.pepXML", fasta), out)
    assert (str(fasta), str(out / staged_name)) in _links(plan)
    assert plan.main[0].argv[:4] == (BINARY, "database", "--custom", str(out / staged_name))
    assert plan.main[1].argv[2:4] == ("--database", str(out / staged_name))


@pytest.mark.parametrize(
    ("params", "output"),
    [
        ({}, "interact"),
        ({"output_prefix": "x"}, "x"),
        ({"combine": False, "output_prefix": "x"}, "interact"),
        ({"combine": None, "output_prefix": "x"}, "interact"),
    ],
)
def test_combine_decides_the_output_prefix(params: dict[str, Any], output: str, tmp_path: Path) -> None:
    plan = _plan(params, (tmp_path / "r.pepXML", tmp_path / "db.fasta"), tmp_path / "out")
    argv = plan.main[1].argv
    assert argv[argv.index("--output") + 1] == output
    assert ("--combine" in argv) is bool(params.get("combine", True))


def test_numeric_options_are_cast_and_unset_ones_absent(tmp_path: Path) -> None:
    params = {"min_prob": 0, "clevel": 2.0, "ppm": False, "glyc": True}
    argv = _plan(params, (tmp_path / "r.pepXML", tmp_path / "db.fasta"), tmp_path / "out").main[1].argv
    assert list(argv[6:argv.index("--output")]) == [
        "--accmass", "--nonparam", "--decoyprobs", "--combine",
        "--minprob", "0.0", "--clevel", "2", "--glyc", "--expectscore",
    ]


@pytest.mark.parametrize(
    ("names", "expected"),
    [
        (("db.fasta",), "step 'peptideprophet' [REQUIRE_PEPXML]: peptideprophet requires a pepXML input"),
        (("r.pepXML",), "step 'peptideprophet' [REQUIRE_FASTA]: peptideprophet requires a decoy fasta input"),
        (("r.pepXML", "db.fa"), "step 'peptideprophet' [REQUIRE_FASTA]: peptideprophet requires a decoy fasta input"),
    ],
)
def test_build_command_refuses_missing_role_with_exact_messages(
    names: tuple[str, ...], expected: str, tmp_path: Path,
) -> None:
    with pytest.raises(InputError) as exc:
        _plan({}, tuple(tmp_path / n for n in names), tmp_path / "out")
    assert str(exc.value) == expected


def test_validate_inputs_exact_refusal_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["peptideprophet"]
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    pep = in_dir / "r1.pepXML"
    pep.write_text("<msms_pipeline_analysis/>\n", encoding="utf-8")
    db = in_dir / "db.fasta"
    db.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    fa_db = in_dir / "db.fa"
    fa_db.write_text(">sp|P1\nACDE\n>rev_sp|P1\nEDCA\n", encoding="utf-8")
    target_only = tmp_path / "target" / "db.fasta"
    target_only.parent.mkdir()
    target_only.write_text(">sp|P1\nACDE\n", encoding="utf-8")
    missing_pep = tmp_path / "missing" / "r1.pepXML"
    missing_db = tmp_path / "missing" / "db.fasta"

    checks.validate_inputs(spec, (pep, fa_db), {})

    cases = [
        (
            (),
            {},
            "step 'peptideprophet' [inputs.groups.psms]: peptideprophet requires a .pepXML or .pep.xml input, got []",
        ),
        (
            (db,),
            {},
            "step 'peptideprophet' [inputs.groups.psms]: "
            "peptideprophet requires a .pepXML or .pep.xml input, got ['db.fasta']",
        ),
        (
            (pep,),
            {},
            "step 'peptideprophet' [inputs.groups.database]: "
            "peptideprophet requires a .fas/.fasta (target+decoy database) input, got ['r1.pepXML']",
        ),
        (
            (missing_pep, db),
            {},
            f"step 'peptideprophet' [inputs.psms.exists]: pepXML does not exist: {missing_pep}",
        ),
        (
            (pep, missing_db),
            {},
            f"step 'peptideprophet' [inputs.database.exists]: decoy fasta does not exist: {missing_db}",
        ),
        (
            (pep, target_only),
            {},
            "step 'peptideprophet' [fasta.has_decoys]: "
            "database 'db.fasta' has no decoy sequences (no '>rev_' headers): "
            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
            "matches this step's decoy_prefix ('rev_'). Wire the decoy FASTA "
            "produced upstream, or align decoy_prefix with how it was built.",
        ),
        (
            (pep, db),
            {"decoy_prefix": "DECOY_"},
            "step 'peptideprophet' [fasta.has_decoys]: "
            "database 'db.fasta' has no decoy sequences (no '>DECOY_' headers): "
            "PeptideProphet FDR needs a target+decoy database whose decoy prefix "
            "matches this step's decoy_prefix ('DECOY_'). Wire the decoy FASTA "
            "produced upstream, or align decoy_prefix with how it was built.",
        ),
    ]
    for bad_inputs, params, expected in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, bad_inputs, params)
        assert str(exc.value) == expected


def test_l4_scored_psms_check_fails_run_when_no_pep_xml_has_results(tmp_path: Path) -> None:
    spec = TOOL_SPECS["peptideprophet"]
    empty = tmp_path / "interact-a.pep.xml"
    empty.write_text(
        '<msms_pipeline_analysis><spectrum_query spectrum="a.1.1.2"/></msms_pipeline_analysis>',
        encoding="utf-8",
    )
    scored = tmp_path / "interact-b.pep.xml"
    scored.write_text(
        '<msms_pipeline_analysis><peptideprophet_result probability="0.9"/></msms_pipeline_analysis>',
        encoding="utf-8",
    )

    failed = l4.run_l4_checks(L4Input(spec=spec, output_root=tmp_path, output_files=(str(empty),)))
    assert len(failed.results) == 1
    assert failed.results[0].status is CheckStatus.FAILED
    assert failed.results[0].fail_run is True
    assert "deltacnstar" in failed.results[0].reason
    assert "Percolator" in failed.results[0].reason
    assert "interact-a.pep.xml" in failed.results[0].reason

    passed = l4.run_l4_checks(L4Input(spec=spec, output_root=tmp_path, output_files=(str(empty), str(scored))))
    assert len(passed.results) == 1
    assert passed.results[0].status is CheckStatus.PASSED

    no_pepxml = l4.run_l4_checks(L4Input(spec=spec, output_root=tmp_path, output_files=()))
    assert len(no_pepxml.results) == 1
    assert no_pepxml.results[0].status is CheckStatus.PASSED


@pytest.mark.parametrize(
    ("msg", "expected_status"),
    [
        ("Executing PeptideProphet", "running"),
        ("Reading the pepXML files", "running"),
        ("Modeling the distributions", "running"),
        ("Writing the results", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_emits_milestones(msg: str, expected_status: str) -> None:
    spec = TOOL_SPECS["peptideprophet"]
    raw = f'time="03:10:59" level=info msg="{msg}"'
    prog = checks.parse_progress(spec, raw, {}, "running", 5.0)
    assert prog is not None
    assert prog.tool == "peptideprophet"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 5.0
    assert prog.last_log_line == raw


def test_parse_progress_ignores_noise_truncates_and_pack_has_no_hooks() -> None:
    spec = TOOL_SPECS["peptideprophet"]
    assert spec.pack is not None
    assert not (spec.pack.tool_dir / "hooks.py").exists()
    assert not spec.pack.meta.get("hooks")
    assert checks.parse_progress(spec, 'level=info msg="Executing Database"', {}, "running", 1.0) is None
    assert checks.parse_progress(spec, 'time="03:10:59" level=info msg=Done', {}, "running", 1.0) is None
    long_line = f'level=info msg="Done" {"z" * 240}'
    prog = checks.parse_progress(spec, long_line, {}, "running", 2.0)
    assert prog is not None and len(prog.last_log_line) == 200
