"""Per-suite tests split from tests/service/test_ptmprophet_multirank_fanout.py."""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.executors.script import WrapperDryRunResult, dry_run
from topdown_agent.service.specs import TOOL_SPECS


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["ptmprophet"].param_defs.items()
        if pd.default is not None
    }
    base["binary_path"] = "/opt/fragpipe-tools/ptmprophet/PTMProphetParser"
    if overrides:
        base.update(overrides)
    return base

def _ranks(tmp_path: Path, run: str, n: int) -> list[Path]:
    """The `interact-<run>_rank1..rankN.pep.xml` family, as percolator writes it."""
    out = []
    for i in range(1, n + 1):
        p = tmp_path / f"interact-{run}_rank{i}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>")
        out.append(p)
    return out

def _run_dry(params: dict, inputs: tuple[Path, ...], out: Path) -> WrapperDryRunResult:
    return dry_run(TOOL_SPECS["ptmprophet"], params, inputs, out)


def _calls(res: WrapperDryRunResult) -> list[list[str]]:
    """A dry-run's individual PTMProphetParser argvs (one per step)."""
    return [list(step["run"]) for step in res.steps]

def _io(argv: list[str]) -> tuple[str, str]:
    return Path(argv[-2]).name, Path(argv[-1]).name

class TestEveryRankGetsLocalized:
    def test_five_ranks_yield_five_calls(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        assert len(_calls(cmd)) == 5

    def test_each_call_is_one_rank_in_one_rank_out(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        assert [_io(a) for a in _calls(cmd)] == [
            (f"interact-itraq_1_rank{i}.pep.xml",
             f"interact-itraq_1_rank{i}.mod.pep.xml")
            for i in range(1, 6)
        ]

    def test_no_call_reuses_another_ranks_output_name(self, tmp_path: Path) -> None:
        # The failure mode this replaces: five inputs, one output name.
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        outs = [a[-1] for a in _calls(cmd)]
        assert len(set(outs)) == 5

    def test_flags_are_identical_across_ranks(self, tmp_path: Path) -> None:
        """FragPipe varies only the two trailing paths."""
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        flagsets = {tuple(a[:-2]) for a in _calls(cmd)}
        assert len(flagsets) == 1

    def test_ranks_are_ordered_not_arbitrary(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        shuffled = (peps[3], peps[0], peps[4], peps[1], peps[2])
        cmd = _run_dry(_defaults(), shuffled, tmp_path / "o")
        assert [_io(a)[0] for a in _calls(cmd)] == [p.name for p in peps]

    def test_a_pepxml_reachable_twice_is_localized_once(
        self, tmp_path: Path
    ) -> None:
        """`_collect_input_paths` concatenates parent outputs without dedup."""
        peps = _ranks(tmp_path, "itraq_1", 3)
        cmd = _run_dry(
            _defaults(), (*peps, peps[1]), tmp_path / "o"
        )
        assert len(_calls(cmd)) == 3

    def test_several_runs_each_get_localized(self, tmp_path: Path) -> None:
        """The other axis: DIA-Umpire's _Q1/_Q2/_Q3, one pepXML per run."""
        peps = []
        for q in ("Q1", "Q2", "Q3"):
            p = tmp_path / f"interact-hela_{q}.pep.xml"
            p.write_text("<x/>")
            peps.append(p)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        assert [_io(a)[0] for a in _calls(cmd)] == [p.name for p in peps]

class TestMatchesFragPipeGroundTruth:
    """Byte-level agreement with FragPipe 24.0's DIA_SpecLib_Quant_Phospho log."""

    TRUTH = [
        "NOSTACK", "KEEPOLD", "STATIC", "FRAGPPMTOL=10", "EM=1", "NIONS=b",
        "M:15.9949,n:42.0106,STY:79.96633", "MINPROB=0.5", "MAXTHREADS=1",
    ]

    def test_flags_match_the_captured_run(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        params = _defaults({
            "nostack": True, "keepold": True, "static": True,
            "fragppmtol": 10, "em": 1, "nions": "b",
            "mods": "M:15.9949,n:42.0106,STY:79.96633",
            "minprob": 0.5, "threads": 1,
        })
        cmd = _run_dry(params, tuple(peps), tmp_path / "o")
        for argv in _calls(cmd):
            assert argv[1:-2] == self.TRUTH

    def test_io_pairs_match_the_captured_run(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = _run_dry(_defaults(), tuple(peps), tmp_path / "o")
        # Exactly the five (input, output) pairs in the FragPipe log, which
        # emitted them out of order (rank4, rank5, rank3, rank2, rank1).
        assert {_io(a) for a in _calls(cmd)} == {
            ("interact-itraq_1_rank4.pep.xml", "interact-itraq_1_rank4.mod.pep.xml"),
            ("interact-itraq_1_rank5.pep.xml", "interact-itraq_1_rank5.mod.pep.xml"),
            ("interact-itraq_1_rank3.pep.xml", "interact-itraq_1_rank3.mod.pep.xml"),
            ("interact-itraq_1_rank2.pep.xml", "interact-itraq_1_rank2.mod.pep.xml"),
            ("interact-itraq_1_rank1.pep.xml", "interact-itraq_1_rank1.mod.pep.xml"),
        }

class TestOutputRegistrationCoversEveryRank:
    def _localize(self, tmp_path: Path, n: int) -> tuple[list[Path], Path]:
        peps = _ranks(tmp_path, "itraq_1", n)
        out = tmp_path / "o"
        out.mkdir()
        for i in range(1, n + 1):
            (out / f"interact-itraq_1_rank{i}.mod.pep.xml").write_text(
                "<x>\n" + "<spectrum_query/>\n" * i + "</x>\n"
            )
        return peps, out

    def test_all_five_registered(self, tmp_path: Path) -> None:
        _peps, out = self._localize(tmp_path, 5)
        claimed = claim_outputs(TOOL_SPECS["ptmprophet"], out)
        assert [Path(o).name for o in claimed] == [
            f"interact-itraq_1_rank{i}.mod.pep.xml" for i in range(1, 6)
        ]

class TestSingleRankArgvUnchanged:
    def test_single_pepxml_is_a_bare_argv_not_a_shell(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        res = _run_dry(_defaults(), (pep,), tmp_path / "o")
        assert res.kind == "list"
        assert res.inner_argv[0].endswith("PTMProphetParser")
        assert "bash" not in res.inner_argv[0]

    def test_single_pepxml_argv_is_verbatim_fragpipe(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        params = _defaults({
            "nostack": True, "keepold": True, "static": True,
            "fragppmtol": 10, "em": 1, "nions": "b",
            "mods": "M:15.9949,n:42.0106,STY:79.96633",
            "minprob": 0.5, "threads": 1,
        })
        cmd = list(_run_dry(params, (pep,), tmp_path / "o").inner_argv)
        assert cmd[1:-2] == TestMatchesFragPipeGroundTruth.TRUTH
        assert _io(cmd) == (
            "interact-itraq_1.pep.xml", "interact-itraq_1.mod.pep.xml",
        )

    def test_single_pepxml_registers_one_output(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        out = tmp_path / "o"
        out.mkdir()
        (out / "interact-itraq_1.mod.pep.xml").write_text("<x><spectrum_query/></x>")
        assert len(claim_outputs(TOOL_SPECS["ptmprophet"], out)) == 1

    def test_mzml_alongside_one_pepxml_does_not_fan_out(self, tmp_path: Path) -> None:
        """mzMLs are symlink fodder, not localization units."""
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        mz = tmp_path / "itraq_1.mzML"
        mz.write_text("x")
        cmd = _run_dry(_defaults(), (pep, mz), tmp_path / "o")
        assert len(_calls(cmd)) == 1

class TestGroundTruthLogsStillSayFanOut:
    """Re-derives the claim from the captured FragPipe logs when present.

    Skipped where /share/jubao isn't mounted; the assertions above encode the
    same facts as literals so the suite stands on its own.
    """

    REAL = Path("/share/jubao/fp-dryrun/real")

    def _calls_in(self, log: Path) -> list[tuple[str, str]]:
        pat = re.compile(r"PTMProphetParser-[\d.]+ .*")
        out = []
        for line in log.read_text(errors="ignore").splitlines():
            m = pat.search(line)
            if m:
                parts = shlex.split(m.group(0))
                out.append((parts[-2], parts[-1]))
        return out

    @pytest.mark.parametrize(
        "name", ["DIA_SpecLib_Quant_Phospho", "DIA_SpecLib_Quant_Ubiq"]
    )
    def test_multirank_workflows_call_it_once_per_rank(self, name: str) -> None:
        log = self.REAL / name / "run.log"
        if not log.exists():
            pytest.skip(f"captured FragPipe log not available: {log}")
        calls = self._calls_in(log)
        assert len(calls) == 5
        assert {i for i, _ in calls} == {
            f"interact-itraq_1_rank{i}.pep.xml" for i in range(1, 6)
        }
        for inp, outp in calls:
            assert outp == inp.replace(".pep.xml", ".mod.pep.xml")

    @pytest.mark.parametrize(
        "name",
        ["LFQ-phospho", "LFQ-ubiquitin", "iTRAQ4-phospho",
         "Labile_phospho", "Labile_ADP-ribosylation", "Nonspecific-HLA-phospho"],
    )
    def test_singlerank_workflows_call_it_once(self, name: str) -> None:
        log = self.REAL / name / "run.log"
        if not log.exists():
            pytest.skip(f"captured FragPipe log not available: {log}")
        calls = self._calls_in(log)
        assert len(calls) == 1
        assert "_rank" not in calls[0][0]
