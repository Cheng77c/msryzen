"""mspathfindert build_command: ProMex-then-search plan, staging-relative paths, and flag forms."""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.stepplan import StepPlan

BINARY = "/opt/informed-proteomics/MSPathFinderT.exe"


def _build(params: dict, inputs: tuple[Path, ...], out: Path):
    return TOOL_SPECS["mspathfindert"].build_command({"binary_path": BINARY, **params}, inputs, out)


def test_without_feature_file_promex_runs_first_and_hands_over_its_ms1ft(tmp_path: Path) -> None:
    plan = _build({"launcher_path": "/usr/bin/wine"}, (tmp_path / "run.pbf", tmp_path / "db.fasta"), tmp_path)
    assert isinstance(plan, StepPlan)
    promex, search = (step.argv for step in plan.main)
    assert promex == ("/usr/bin/wine", "/opt/informed-proteomics/ProMex.exe", "-i=run.pbf", "-o=.",
                      "-FeatureMap:false")
    assert search == ("/usr/bin/wine", BINARY, "-i=run.pbf", "-d=db.fasta", "-FeatureFile=run.ms1ft", "-o=.")


def test_with_feature_file_the_command_is_one_run(tmp_path: Path) -> None:
    inputs = (tmp_path / "run.pbf", tmp_path / "db.fasta", tmp_path / "run.ms1ft")
    cmd = _build({}, inputs, tmp_path)
    assert cmd == [BINARY, "-i=run.pbf", "-d=db.fasta", "-FeatureFile=run.ms1ft", "-o=."]


def test_inputs_outside_output_dir_keep_their_paths(tmp_path: Path) -> None:
    up = tmp_path / "up"
    inputs = (up / "run.pbf", up / "db.fasta", up / "run.ms1ft")
    cmd = _build({}, inputs, tmp_path / "out")
    assert cmd[1:4] == [f"-i={up / 'run.pbf'}", f"-d={up / 'db.fasta'}", f"-FeatureFile={up / 'run.ms1ft'}"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, []), (False, ["-TagSearch:false"]), (True, ["-TagSearch:true"])],
)
def test_boolean_flag_is_written_inline_and_absent_when_unset(
    value: bool | None, expected: list[str], tmp_path: Path,
) -> None:
    inputs = (tmp_path / "run.pbf", tmp_path / "db.fasta", tmp_path / "run.ms1ft")
    cmd = _build({"tag_search": value}, inputs, tmp_path)
    assert cmd[5:] == expected


def test_value_flags_path_flags_param_file_then_extra_cmdline(tmp_path: Path) -> None:
    inputs = (tmp_path / "run.pbf", tmp_path / "db.fasta", tmp_path / "run.ms1ft")
    params = {"tda": 1, "pm_tolerance": 10.0, "mod_file": "/m/mods.txt", "include_decoys": False,
              "param_file": "/p/mspf.param", "extra_cmdline": "-x 1"}
    cmd = _build(params, inputs, tmp_path)
    assert cmd[5:] == ["-tda", "1", "-PMTolerance", "10.0", "-ModificationFile=/m/mods.txt",
                       "-IncludeDecoys:false", "-ParamFile=/p/mspf.param", "-x", "1"]
