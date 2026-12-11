"""Per-suite tests split from tests/service/test_multirank_pepxml_fanin.py."""
from __future__ import annotations

from pathlib import Path

from tests.packs.conftest import pepxml_ranks as _ranks
from tests.packs.conftest import spec_defaults as _defaults
from tests.service._plans import assert_no_shell, carry_out, main_argvs
from topdown_agent.service import stepplan
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _dry_plan(params, inputs, out: Path) -> stepplan.StepPlan:
    res = wrapper_exec.dry_run(TOOL_SPECS["philosopher-report"], params, inputs, out)
    steps: list[stepplan.Step] = []
    for entry in res.steps:
        if "mkdir" in entry:
            steps.append(stepplan.MakeDir(str(entry["mkdir"])))
        elif "link" in entry:
            steps.append(stepplan.Link(str(entry["to"]), str(entry["link"])))
        elif "run" in entry:
            steps.append(stepplan.run(entry["run"], entry.get("cwd"), prepare=bool(entry.get("prepare"))))
    return stepplan.StepPlan(tuple(steps))


def _report_inputs(tmp_path: Path, run: str, n_ranks: int) -> tuple[Path, ...]:
    peps = _ranks(tmp_path, run, n_ranks)
    fas = tmp_path / "decoy.fas"
    fas.write_text(">x\nM\n>rev_x\nM\n")
    return (*peps, fas)

def _stages(cmd) -> dict[str, list[str]]:
    assert_no_shell(cmd)
    return {argv[1]: argv for argv in main_argvs(cmd)}

class TestPhilosopherReportFeedsEveryRank:
    def test_proteinprophet_gets_all_ranks(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        cmd = carry_out(_dry_plan(
            _defaults(TOOL_SPECS["philosopher-report"]),
            _report_inputs(tmp_path, "runA", 5),
            tmp_path,
        ), tmp_path)
        argv = _stages(cmd)["proteinprophet"]
        assert sorted(Path(a).name for a in argv if a.endswith(".pep.xml")) == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_filter_gets_a_directory_holding_all_ranks(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """`filter --pepxml` takes one value, so the family is staged into a dir."""
        cmd = carry_out(_dry_plan(
            _defaults(TOOL_SPECS["philosopher-report"]),
            _report_inputs(tmp_path, "runA", 5),
            tmp_path,
        ), tmp_path)
        argv = _stages(cmd)["filter"]
        staged = Path(argv[argv.index("--pepxml") + 1])
        assert staged.is_dir()
        assert sorted(p.name for p in staged.glob("*.pep.xml")) == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_single_pepxml_still_passed_as_a_file(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """DDA templates' argv must not churn: one pepXML → the plain path."""
        pep = tmp_path / "interact-runA.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>")
        fas = tmp_path / "decoy.fas"
        fas.write_text(">x\nM\n")
        cmd = carry_out(_dry_plan(
            _defaults(TOOL_SPECS["philosopher-report"]), (pep, fas), tmp_path
        ), tmp_path)
        argv = _stages(cmd)["filter"]
        assert argv[argv.index("--pepxml") + 1] == str(pep)
