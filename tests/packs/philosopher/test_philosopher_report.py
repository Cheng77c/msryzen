"""Philosopher report spec — argv composition, FDR flags, output gathering.

Companion to docs/design/msfragger-integration.md §3.5. workspace --init
and `database --annotate` are the plan's preparation, carried out here as
the runner would (tests/service/_plans.carry_out) through a monkeypatched
subprocess.run so tests are hermetic. After the peptideprophet split, this
spec expects an interact-*.pep.xml as inputs[0] and the decoy fasta as
inputs[1]; its plan runs `database --custom`, `proteinprophet`, `filter`,
`report` (the proteinprophet step is omitted when inference=False).
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from tests._links import is_link
from tests.service._plans import carry_out, chain, main_argvs
from topdown_agent.runtime.samples import pepxml_run_stem
from topdown_agent.service import checks, stepplan
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError, MultiParentPolicy
from topdown_agent.service.specs import TOOL_SPECS


def _dry_plan(params, inputs, out) -> stepplan.StepPlan:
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


def _build(params, inputs, out):
    """Dry-run wrapper plan, then carry out preparation and local steps."""
    return carry_out(_dry_plan(params, inputs, out), out)


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["philosopher-report"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_pair(tmp_path: Path) -> tuple[Path, Path]:
    pep = tmp_path / "interact-PXD.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>")
    fas = tmp_path / "decoy.fas"
    fas.write_text(">x\nM\n>rev_x\nM\n")
    return pep, fas


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []
    real_run = subprocess.run

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        if cmd and Path(str(cmd[0])).name == "bwrap":
            return real_run(cmd, **kwargs)
        calls.append((tuple(cmd), kwargs.get("cwd")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def _parse_chain(cmd) -> dict[str, list[str]]:
    """The plan's programs as {philosopher-subcommand: argv}.

    The plan is `database, [proteinprophet,] filter, report`; the
    proteinprophet step is present only when inference is enabled.
    """
    parts = main_argvs(cmd)
    stages = {argv[1]: argv for argv in parts}
    assert {"database", "filter", "report"} <= set(stages), parts
    return stages


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "philosopher-report" in TOOL_SPECS

    def test_default_policy_single(self) -> None:
        assert TOOL_SPECS["philosopher-report"].multi_parent == MultiParentPolicy.SINGLE

    def test_supported_extension(self) -> None:
        assert ".pepXML" in TOOL_SPECS["philosopher-report"].supported_input_extensions

    def test_the_compound_suffix_is_declared(self) -> None:
        """声明的是纯后缀，比对方式是 endswith，所以 `.pepXML` 永远匹配不上
        `interact-PXD.pep.xml` —— 而那正是本工具唯一真读的输入。少了这一条，
        dag_runner 按 supported_input_extensions 过滤上游产物时会把
        peptideprophet 的产物全滤掉，报 `produced no supported input`。"""
        exts = TOOL_SPECS["philosopher-report"].supported_input_extensions
        assert ".pep.xml" in exts
        name = "interact-PXD.pep.xml"
        assert any(name.lower().endswith(e.lower()) for e in exts)

    def test_the_psms_slot_declares_the_same_extensions(self) -> None:
        """输入槽的后缀集合必须覆盖 supported_input_extensions（见
        test_tool_io 的划分不变式），否则加一个后缀就让那条不变式变红。"""
        psms = next(s for s in TOOL_SPECS["philosopher-report"].inputs if s.role == "psms")
        assert ".pep.xml" in psms.extensions


class TestBuildCommand:
    def test_workspace_init_side_effect(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        _build(_defaults(), (pep, fas), tmp_path)
        assert any(
            c[0][-3:] == ("workspace", "--init", "--nocheck") for c in stub_subprocess
        )

    def test_chains_database_filter_report(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(_defaults(), (pep, fas), tmp_path)
        stages = _parse_chain(cmd)
        db = stages["database"]
        assert "--custom" in db and str(fas) in db
        assert stages["filter"][1] == "filter"
        assert stages["report"][1] == "report"

    def test_builds_correctly_with_reversed_input_order(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """Regression: inputs arrive in parent-edge order. A database→report
        edge declared before validator→report yields [fasta, pepXML]; the
        build must still pass the pepXML (not the fasta) to filter --pepxml."""
        pep, fas = _make_pair(tmp_path)
        cmd = _build(_defaults(), (fas, pep), tmp_path)
        stages = _parse_chain(cmd)
        flt = stages["filter"]
        assert flt[flt.index("--pepxml") + 1] == str(pep)
        assert "--custom" in stages["database"] and str(fas) in stages["database"]

    def test_inference_runs_proteinprophet(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        """inference=True (default): ProteinProphet builds combined.prot.xml,
        which filter consumes via --protxml — mirrors FragPipe exactly."""
        pep, fas = _make_pair(tmp_path)
        cmd = _build(_defaults(), (pep, fas), tmp_path)
        stages = _parse_chain(cmd)
        assert "proteinprophet" in stages
        pp = stages["proteinprophet"]
        assert "--output" in pp and pp[pp.index("--output") + 1] == "combined"
        assert str(pep) in pp
        filt = stages["filter"]
        idx = filt.index("--protxml")
        assert filt[idx + 1] == str(tmp_path / "combined.prot.xml")
        assert "--inference" not in filt

    def test_no_inference_skips_proteinprophet(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(
            _defaults({"inference": False}), (pep, fas), tmp_path,
        )
        stages = _parse_chain(cmd)
        assert "proteinprophet" not in stages
        assert "--protxml" not in stages["filter"]

    def test_filter_consumes_interact_pepxml(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(_defaults(), (pep, fas), tmp_path)
        filt = _parse_chain(cmd)["filter"]
        idx = filt.index("--pepxml")
        assert filt[idx + 1] == str(pep)

    def test_filter_carries_fdr_flags(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(
            _defaults({"psm_fdr": 0.05, "protein_fdr": 0.03}), (pep, fas), tmp_path,
        )
        filt = _parse_chain(cmd)["filter"]
        idx = filt.index("--psm");  assert filt[idx + 1] == "0.05"
        idx = filt.index("--prot"); assert filt[idx + 1] == "0.03"

    def test_razor_default_on_picked_off(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(_defaults(), (pep, fas), tmp_path)
        filt = _parse_chain(cmd)["filter"]
        assert "--razor" in filt
        assert "--picked" not in filt

    def test_picked_opt_in(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(
            _defaults({"picked": True, "razor": False}), (pep, fas), tmp_path,
        )
        filt = _parse_chain(cmd)["filter"]
        assert "--picked" in filt
        assert "--razor" not in filt

    def test_decoy_tag_propagates(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(
            _defaults({"decoy_prefix": "DECOY_"}), (pep, fas), tmp_path,
        )
        stages = _parse_chain(cmd)
        filt, db = stages["filter"], stages["database"]
        idx = filt.index("--tag");    assert filt[idx + 1] == "DECOY_"
        idx = db.index("--prefix");   assert db[idx + 1] == "DECOY_"

    def test_report_flags(
        self, tmp_path: Path, stub_subprocess: list[tuple]
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        cmd = _build(
            _defaults({
                "report_decoys": True,
                "report_msstats": True,
                "remove_contam": True,
            }),
            (pep, fas), tmp_path,
        )
        rep = _parse_chain(cmd)["report"]
        assert "--decoys" in rep
        assert "--msstats" in rep
        assert "--removecontam" in rep


class TestValidateInputs:
    def test_rejects_single_input(self, tmp_path: Path) -> None:
        pep, _ = _make_pair(tmp_path)
        with pytest.raises(InputError, match="fasta.*got 0"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep,), _defaults())

    def test_accepts_multiple_pepxmls_for_joint_reporting(
        self, tmp_path: Path
    ) -> None:
        pep, fas = _make_pair(tmp_path)
        second = tmp_path / "interact-second.pep.xml"
        second.write_text("<msms_pipeline_analysis/>")
        checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, second, fas), _defaults())

    def test_rejects_multiple_fastas(self, tmp_path: Path) -> None:
        pep, fas = _make_pair(tmp_path)
        extra = tmp_path / "extra.fas"
        extra.write_text(">y\nM\n>rev_y\nM\n")
        with pytest.raises(InputError, match="exactly one.*fasta"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fas, extra), _defaults())

    def test_rejects_unknown_extra_input(self, tmp_path: Path) -> None:
        pep, fas = _make_pair(tmp_path)
        extra = tmp_path / "notes.txt"
        extra.write_text("not a report input")
        with pytest.raises(InputError, match="unsupported input"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fas, extra), _defaults())

    def test_rejects_non_pepxml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        fas = tmp_path / "d.fas"; fas.write_text(">x\nM\n")
        with pytest.raises(InputError, match="pep"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (bad, fas), _defaults())

    def test_rejects_non_fasta_as_second_input(self, tmp_path: Path) -> None:
        pep, _ = _make_pair(tmp_path)
        bad = tmp_path / "notes.txt"; bad.write_text("")
        with pytest.raises(InputError, match="fasta"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, bad), _defaults())

    def test_rejects_missing(self, tmp_path: Path) -> None:
        fas = tmp_path / "d.fas"; fas.write_text(">x\nM\n")
        with pytest.raises(InputError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], 
                (tmp_path / "ghost.pep.xml", fas), _defaults()
            )

    def test_passes_valid(self, tmp_path: Path) -> None:
        pep, fas = _make_pair(tmp_path)
        checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fas), _defaults())

    def test_rejects_target_only_fasta(self, tmp_path: Path) -> None:
        # Regression (H4): Philosopher FDR filtering needs decoys in the DB.
        pep, _ = _make_pair(tmp_path)
        target_only = tmp_path / "target_only.fas"
        target_only.write_text(">sp|P1|X\nMSEQ\n>sp|P2|Y\nKKRE\n")
        with pytest.raises(InputError, match="no decoy sequences"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, target_only), _defaults())

    def test_passes_reversed_order(self, tmp_path: Path) -> None:
        """Regression: a database→report edge declared before validator→report
        yields [fasta, pepXML]. validate_inputs must match by extension (like
        build_command) rather than positional unpacking."""
        pep, fas = _make_pair(tmp_path)
        checks.validate_inputs(TOOL_SPECS["philosopher-report"], (fas, pep), _defaults())

    def test_accepts_raw_pepxml_extension(self, tmp_path: Path) -> None:
        """Back-compat: raw MSFragger .pepXML still valid as input shape."""
        pep = tmp_path / "raw.pepXML"; pep.write_text("<msms_pipeline_analysis/>")
        fas = tmp_path / "d.fas"; fas.write_text(">x\nM\n>rev_x\nM\n")
        checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fas), _defaults())


class TestExperiments:
    """P17: `experiments` reports each experiment on its own, FragPipe's layout —
    ProteinProphet once over every run, then workspace / annotate / filter /
    report inside `<experiment>/`, whose psm.tsv IonQuant turns into a column."""

    @staticmethod
    def _peps(tmp_path: Path, *runs: str) -> tuple[list[Path], Path]:
        peps = []
        for run in runs:
            pep = tmp_path / "pp" / f"interact-{run}.pep.xml"
            pep.parent.mkdir(exist_ok=True)
            pep.write_text("<msms_pipeline_analysis/>")
            peps.append(pep)
        fas = tmp_path / "decoy.fas"
        fas.write_text(">x\nM\n>rev_x\nM\n")
        return peps, fas

    def test_each_run_becomes_an_experiment(
        self, tmp_path: Path, stub_subprocess: list[tuple],
    ) -> None:
        peps, fas = self._peps(tmp_path, "day30a_1", "day59a_1")
        out = tmp_path / "out"
        out.mkdir()
        cmd = _build(
            _defaults({"experiments": ["*"]}), (*peps, fas), out)

        top, *experiments = chain(cmd).split(" && ( ")
        assert [shlex.split(p)[1] for p in top.split(" && ")] == ["database", "proteinprophet"]
        assert all(str(p) in top for p in peps)          # inference over every run
        assert len(experiments) == 2
        for run, piece in zip(("day30a_1", "day59a_1"), experiments, strict=True):
            exp = out / run
            argvs = [shlex.split(p) for p in piece.removesuffix(" )").split(" && ")]
            assert argvs[0] == ["cd", str(exp)]
            assert [a[1] for a in argvs[1:5]] == ["workspace", "database", "filter", "report"]
            flt = argvs[3]
            assert flt[flt.index("--pepxml") + 1] == str(exp / "pepxml")
            assert flt[flt.index("--protxml") + 1] == str(out / "combined.prot.xml")
            # no `test` on Windows: the non-empty check is the bundled interpreter's
            assert argvs[5][0] == sys.executable and argvs[5][1].endswith("nonempty_file.py")
            assert argvs[5][2:] == ["psm.tsv"]
            assert is_link(exp / "pepxml" / f"interact-{run}.pep.xml")

    def test_named_experiments_pool_their_runs(
        self, tmp_path: Path, stub_subprocess: list[tuple],
    ) -> None:
        peps, fas = self._peps(tmp_path, "day30a_1", "day30a_2", "day59a_1")
        out = tmp_path / "out"
        out.mkdir()
        cmd = _build(
            _defaults({"experiments": ["day30a=day30a_*", "day59a=day59a_*"]}),
            (*peps, fas), out)
        assert chain(cmd).count(" && ( cd ") == 2
        assert sorted(p.name for p in (out / "day30a" / "pepxml").iterdir() if p.name != ".run") == [
            "interact-day30a_1.pep.xml", "interact-day30a_2.pep.xml"]

    def test_a_run_no_entry_matches_is_refused(self, tmp_path: Path) -> None:
        peps, fas = self._peps(tmp_path, "day30a_1", "blank_1")
        with pytest.raises(InputError, match="blank_1"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], 
                (*peps, fas), _defaults({"experiments": ["day30a=day30a_*"]}))

    def test_a_malformed_entry_is_refused(self, tmp_path: Path) -> None:
        peps, fas = self._peps(tmp_path, "day30a_1")
        with pytest.raises(InputError, match="experiments entry"):
            checks.validate_inputs(TOOL_SPECS["philosopher-report"], 
                (*peps, fas), _defaults({"experiments": ["day 30=day30*"]}))

    def test_without_experiments_every_run_is_one_report(
        self, tmp_path: Path, stub_subprocess: list[tuple],
    ) -> None:
        peps, fas = self._peps(tmp_path, "a", "b")
        cmd = _build(_defaults(), (*peps, fas), tmp_path)
        assert "( cd " not in chain(cmd)
        assert set(_parse_chain(cmd)) == {"database", "proteinprophet", "filter", "report"}

    def test_the_run_name_drops_prefix_extension_and_rank(self) -> None:
        assert pepxml_run_stem(Path("interact-day30a_1_2-C,1_01_11339.pep.xml")) == \
            "day30a_1_2-C,1_01_11339"
        assert pepxml_run_stem(Path("interact-run_rank2.pep.xml")) == "run"
        assert pepxml_run_stem(Path("interact-run.mod.pep.xml")) == "run"
        assert pepxml_run_stem(Path("run.pepXML")) == "run"

    def test_per_experiment_tables_are_claimed(self, tmp_path: Path) -> None:
        from topdown_agent.service.claiming import claim_outputs

        for experiment in ("a", "b"):
            (tmp_path / experiment).mkdir()
            (tmp_path / experiment / "psm.tsv").write_text("header\n")
        claimed = set(claim_outputs(TOOL_SPECS["philosopher-report"], tmp_path))
        assert {str(tmp_path / e / "psm.tsv") for e in ("a", "b")} <= claimed


class TestDagRunnerExtensionFilter:
    def test_peptideprophet_output_survives_the_parent_output_filter(self) -> None:
        """dag_runner 拿 supported_input_extensions 过滤上游产物（纯 endswith）。
        这条直接跑那段判据：上游 interact-*.pep.xml 必须留得下来。"""
        allowed = tuple(e.lower() for e in
                        TOOL_SPECS["philosopher-report"].supported_input_extensions)
        produced = ["/out/pp/interact-PXD.pep.xml"]
        matched = [p for p in produced if any(p.lower().endswith(e) for e in allowed)]
        assert matched == produced


# ── 债务 D17：decoy 前缀校验必须用本步的 decoy_prefix ────────────────────────

def _d17_inputs(tmp_path, prefix: str):
    fa = tmp_path / "db.fasta"
    fa.write_text(f">sp|P1|A\nMKV\n>{prefix}sp|P1|A\nVKM\n", encoding="utf-8")
    pep = tmp_path / "interact.pep.xml"
    pep.write_text("<msms_pipeline_analysis/>", encoding="utf-8")
    return pep, fa


def test_philosopher_report_accepts_custom_decoy_prefix(tmp_path):
    pep, fa = _d17_inputs(tmp_path, "DECOY_")
    checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fa), {"decoy_prefix": "DECOY_"})


def test_philosopher_report_rejects_prefix_mismatch_and_names_the_prefix(tmp_path):
    pep, fa = _d17_inputs(tmp_path, "DECOY_")
    with pytest.raises(InputError, match="rev_"):
        checks.validate_inputs(TOOL_SPECS["philosopher-report"], (pep, fa), {})
