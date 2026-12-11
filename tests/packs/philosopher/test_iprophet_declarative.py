"""Declarative tests for iprophet: steps build_command, input_rules validation, progress, and no hooks.py."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from topdown_agent.service import checks, stepplan
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS

BINARY = "/opt/philosopher"
CLOSED_PEPXML = "<msms_pipeline_analysis><msms_run_summary/></msms_pipeline_analysis>\n"


def _main_argv(params: dict[str, Any], inputs: tuple[Path, ...], out: Path) -> tuple[str, ...]:
    plan = TOOL_SPECS["iprophet"].build_command({"binary_path": BINARY, **params}, inputs, out)
    assert isinstance(plan, stepplan.StepPlan)
    (run,) = plan.main
    return run.argv


@pytest.mark.parametrize(
    ("min_prob", "expected"),
    [(0.0, []), (-1.0, []), (0.5, ["--minProb", "0.5"]), (1, ["--minProb", "1.0"])],
)
def test_min_prob_is_written_as_float_only_when_positive(
    min_prob: float, expected: list[str], tmp_path: Path,
) -> None:
    argv = _main_argv({"min_prob": min_prob}, (tmp_path / "a.pep.xml",), tmp_path)
    assert list(argv[8:-1]) == expected


def test_defaults_fill_decoy_threads_and_output(tmp_path: Path) -> None:
    argv = _main_argv({}, (tmp_path / "a.pep.xml",), tmp_path)
    assert argv == (
        BINARY, "iprophet", "--decoy", "rev_", "--threads", "4",
        "--output", "interact.iproph", str(tmp_path / "a.pep.xml"),
    )


def test_only_pepxml_inputs_become_positionals(tmp_path: Path) -> None:
    inputs = (tmp_path / "db.fasta", tmp_path / "a.pep.xml", tmp_path / "b.pepXML")
    argv = _main_argv({"no_nss": True, "length": True}, inputs, tmp_path)
    assert argv[-4:] == ("--length", "--nonss", str(inputs[1]), str(inputs[2]))


def test_workspace_init_in_output_dir_prepares_the_run(tmp_path: Path) -> None:
    plan = TOOL_SPECS["iprophet"].build_command({"binary_path": BINARY}, (tmp_path / "a.pep.xml",), tmp_path)
    assert isinstance(plan, stepplan.StepPlan)
    init = plan.steps[0]
    assert init.prepare and init.cwd == str(tmp_path)
    assert init.argv == (BINARY, "workspace", "--init", "--nocheck")


def test_build_command_refuses_missing_pepxml_and_null_min_prob_with_exact_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["iprophet"]
    pep = tmp_path / "a.pep.xml"
    with pytest.raises(InputError) as no_pep:
        spec.build_command({}, (tmp_path / "db.fasta",), tmp_path)
    assert str(no_pep.value) == "step 'iprophet' [REQUIRE_PSMS]: iprophet requires at least one .pep.xml input"

    with pytest.raises(ParamError) as null_prob:
        spec.build_command({"binary_path": BINARY, "min_prob": None}, (pep,), tmp_path)
    assert str(null_prob.value) == (
        "step 'iprophet' [MIN_PROB_NULL]: float() argument must be a string or a real number, not 'NoneType'"
    )


def test_validate_inputs_exact_refusal_messages(tmp_path: Path) -> None:
    spec = TOOL_SPECS["iprophet"]
    good = tmp_path / "a.pep.xml"
    good.write_text(CLOSED_PEPXML, encoding="utf-8")
    wrong = tmp_path / "psm.tsv"
    wrong.write_text("x\n", encoding="utf-8")
    missing = tmp_path / "nothing.pep.xml"
    empty = tmp_path / "empty.pep.xml"
    empty.write_text("", encoding="utf-8")
    unclosed = tmp_path / "b.pep.xml"
    unclosed.write_text("<msms_pipeline_analysis><msms_run_summary/>", encoding="utf-8")
    hidden = tmp_path / "hidden.pep.xml"
    hidden.write_text("<msms_pipeline_analysis><!-- </msms_pipeline_analysis> -->\n", encoding="utf-8")

    cases = [
        ((), "step 'iprophet' [inputs.count]: iprophet requires at least one .pep.xml input"),
        ((good, wrong), "step 'iprophet' [inputs.reject_unmatched]: iprophet inputs must be .pep.xml, got psm.tsv"),
        ((missing,), f"step 'iprophet' [inputs.psms.exists]: pepXML does not exist: {missing}"),
        (
            (empty,),
            f"step 'iprophet' [pepxml.closed]: pepXML missing closing tag </msms_pipeline_analysis> "
            f"(empty or truncated input): {empty}",
        ),
        (
            (good, unclosed),
            f"step 'iprophet' [pepxml.closed]: pepXML missing closing tag </msms_pipeline_analysis> "
            f"(empty or truncated input): {unclosed}",
        ),
        (
            (hidden,),
            f"step 'iprophet' [pepxml.closed]: pepXML missing closing tag </msms_pipeline_analysis> "
            f"(empty or truncated input): {hidden}",
        ),
    ]
    for bad_inputs, expected in cases:
        with pytest.raises(InputError) as exc:
            checks.validate_inputs(spec, bad_inputs, {})
        assert str(exc.value) == expected


@pytest.mark.parametrize(
    ("msg", "expected_status"),
    [
        ("Executing InterProphet", "running"),
        ("iProphet model", "running"),
        ("Computing probabilities", "running"),
        ("Writing interact.iproph.pep.xml", "running"),
        ("Done", "completed"),
    ],
)
def test_parse_progress_emits_milestones(msg: str, expected_status: str) -> None:
    spec = TOOL_SPECS["iprophet"]
    raw = f'level=info msg="{msg}"'
    prog = checks.parse_progress(spec, raw, {}, "running", 4.5)
    assert prog is not None
    assert prog.tool == "iprophet"
    assert prog.status == expected_status
    assert prog.message == msg
    assert prog.elapsed_seconds == 4.5
    assert prog.last_log_line == raw


def test_parse_progress_ignores_noise_truncates_and_pack_has_no_hooks() -> None:
    spec = TOOL_SPECS["iprophet"]
    assert spec.pack is not None
    assert not (spec.pack.tool_dir / "hooks.py").exists()
    assert not spec.pack.meta.get("hooks")
    assert checks.parse_progress(spec, 'level=info msg="Creating workspace"', {}, "running", 1.0) is None
    long_line = f'level=info msg="Done" {"z" * 240}'
    prog = checks.parse_progress(spec, long_line, {}, "running", 2.0)
    assert prog is not None and len(prog.last_log_line) == 200


@pytest.mark.parametrize("bad_prob", [-1.0, -0.01])
def test_negative_min_prob_refused_by_normalize_and_draft_validation(bad_prob: float) -> None:
    from topdown_agent.runtime.draft_manager import ParamValidationError, _validate_params
    from topdown_agent.service.models import ToolServiceConfig
    from topdown_agent.service.service import ToolService

    spec = TOOL_SPECS["iprophet"]
    _, errors = ToolService(ToolServiceConfig())._normalize_params(spec, {"min_prob": bad_prob})
    assert [(e.field, e.code, e.message) for e in errors] == [
        ("min_prob", "INVALID_PARAM", "min_prob must be at least 0"),
    ]
    with pytest.raises(ParamValidationError) as exc:
        _validate_params("iprophet", {"min_prob": bad_prob})
    assert exc.value.field_errors[0]["field"] == "min_prob"
    assert "0" in exc.value.field_errors[0]["message"]
