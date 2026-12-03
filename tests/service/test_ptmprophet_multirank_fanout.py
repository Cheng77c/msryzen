"""PTMProphet at top-N>1: the rank axis is a fan-out, not a fan-in.

This is the fourth site of the same defect class as
`test_multirank_pepxml_fanin.py`. MSFragger with `output_report_topN: 5`
writes `<run>_rank1..rank5.pepXML`, Percolator's converter turns each into
`interact-<run>_rank<N>.pep.xml`, and three places downstream used to keep
only the first (fixed in `cbb21c7` / `8edc1d4`). PTMProphet is the fourth,
and it sits *upstream* of two of them — so on the phospho/ubiq DIA templates
those fixes could not pay off no matter what: `localize` fed them one file.

But the shape of the fix is the opposite one. PTMProphet's CLI takes exactly
one input pepXML and one output pepXML per invocation; there is no multi-file
form to collapse the rank axis into. FragPipe therefore *repeats the call*.
Ground truth is FragPipe 24.0's own run logs (method:
docs/fragpipe/GROUND-TRUTH-METHOD.md), /share/jubao/fp-dryrun/real:

    DIA_SpecLib_Quant_Phospho/run.log   5 calls, rank1..rank5
    DIA_SpecLib_Quant_Ubiq/run.log      5 calls, rank1..rank5
    LFQ-phospho, LFQ-ubiquitin, iTRAQ4-phospho, Labile_phospho,
    Labile_ADP-ribosylation, Nonspecific-HLA-phospho   1 call each

verbatim, e.g.

    …/PTMProphetParser-6.3.2 NOSTACK KEEPOLD STATIC FRAGPPMTOL=10 EM=1 NIONS=b \
      M:15.9949,n:42.0106,STY:79.96633 MINPROB=0.5 MAXTHREADS=1 \
      interact-itraq_1_rank4.pep.xml interact-itraq_1_rank4.mod.pep.xml

Same flags every time; only the two trailing paths move.

Three things had to change together, and each alone was inert:

  _validate_ptmprophet_inputs  demanded exactly 1 pepXML → after the upstream
                               validator fix started registering all five, the
                               step failed outright with InputError
  _build_ptmprophet_command    localized inputs[0] only
  _validate_ptmprophet_output  registered `<stem>.mod.pep.xml` for inputs[0]
                               only — the *gate*: the DAG runner hands children
                               exactly what a step registers, so ranks 2..N
                               would have sat localized on disk and invisible.

Affected templates (the full set: `tool: ptmprophet` AND an upstream
`output_report_topN` > 1) are exactly two —
`fp-dia-speclib-quant-phospho` and `fp-dia-speclib-quant-ubiq`. The other 17
ptmprophet templates run at the default topN=1 and must keep a byte-identical
argv; `TestSingleRankArgvUnchanged` pins that.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import yaml

from tests.service._plans import main_argvs
from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.specs import TOOL_SPECS

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = REPO_ROOT / "templates" / "official" / "migrated"


# ── helpers ────────────────────────────────────────────────────────────────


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


def _calls(cmd) -> list[list[str]]:
    """A built command's individual PTMProphetParser argvs (one per step)."""
    return main_argvs(cmd)


def _io(argv: list[str]) -> tuple[str, str]:
    return Path(argv[-2]).name, Path(argv[-1]).name


# ── the fan-out itself ─────────────────────────────────────────────────────


class TestEveryRankGetsLocalized:
    def test_five_ranks_yield_five_calls(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        assert len(_calls(cmd)) == 5

    def test_each_call_is_one_rank_in_one_rank_out(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        assert [_io(a) for a in _calls(cmd)] == [
            (f"interact-itraq_1_rank{i}.pep.xml",
             f"interact-itraq_1_rank{i}.mod.pep.xml")
            for i in range(1, 6)
        ]

    def test_no_call_reuses_another_ranks_output_name(self, tmp_path: Path) -> None:
        # The failure mode this replaces: five inputs, one output name.
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        outs = [a[-1] for a in _calls(cmd)]
        assert len(set(outs)) == 5

    def test_flags_are_identical_across_ranks(self, tmp_path: Path) -> None:
        """FragPipe varies only the two trailing paths."""
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        flagsets = {tuple(a[:-2]) for a in _calls(cmd)}
        assert len(flagsets) == 1

    def test_ranks_are_ordered_not_arbitrary(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        shuffled = (peps[3], peps[0], peps[4], peps[1], peps[2])
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), shuffled, tmp_path / "o")
        assert [_io(a)[0] for a in _calls(cmd)] == [p.name for p in peps]

    def test_a_pepxml_reachable_twice_is_localized_once(
        self, tmp_path: Path
    ) -> None:
        """`_collect_input_paths` concatenates parent outputs without dedup."""
        peps = _ranks(tmp_path, "itraq_1", 3)
        cmd = TOOL_SPECS["ptmprophet"].build_command(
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
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        assert [_io(a)[0] for a in _calls(cmd)] == [p.name for p in peps]


class TestMatchesFragPipeGroundTruth:
    """Byte-level agreement with FragPipe 24.0's DIA_SpecLib_Quant_Phospho log."""

    TRUTH = (
        "NOSTACK KEEPOLD STATIC FRAGPPMTOL=10 EM=1 NIONS=b "
        "M:15.9949,n:42.0106,STY:79.96633 MINPROB=0.5 MAXTHREADS=1"
    ).split()

    def test_flags_match_the_captured_run(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        params = _defaults({
            "nostack": True, "keepold": True, "static": True,
            "fragppmtol": 10, "em": 1, "nions": "b",
            "mods": "M:15.9949,n:42.0106,STY:79.96633",
            "minprob": 0.5, "threads": 1,
        })
        cmd = TOOL_SPECS["ptmprophet"].build_command(params, tuple(peps), tmp_path / "o")
        for argv in _calls(cmd):
            assert argv[1:-2] == self.TRUTH

    def test_io_pairs_match_the_captured_run(self, tmp_path: Path) -> None:
        peps = _ranks(tmp_path, "itraq_1", 5)
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), tuple(peps), tmp_path / "o")
        # Exactly the five (input, output) pairs in the FragPipe log, which
        # emitted them out of order (rank4, rank5, rank3, rank2, rank1).
        assert {_io(a) for a in _calls(cmd)} == {
            ("interact-itraq_1_rank4.pep.xml", "interact-itraq_1_rank4.mod.pep.xml"),
            ("interact-itraq_1_rank5.pep.xml", "interact-itraq_1_rank5.mod.pep.xml"),
            ("interact-itraq_1_rank3.pep.xml", "interact-itraq_1_rank3.mod.pep.xml"),
            ("interact-itraq_1_rank2.pep.xml", "interact-itraq_1_rank2.mod.pep.xml"),
            ("interact-itraq_1_rank1.pep.xml", "interact-itraq_1_rank1.mod.pep.xml"),
        }


# ── the gate: what the step registers is what children receive ─────────────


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


# ── the DDA templates must not churn ───────────────────────────────────────


class TestSingleRankArgvUnchanged:
    def test_single_pepxml_is_a_bare_argv_not_a_shell(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep,), tmp_path / "o")
        assert cmd[0].endswith("PTMProphetParser")
        assert "bash" not in cmd[0]

    def test_single_pepxml_argv_is_verbatim_fragpipe(self, tmp_path: Path) -> None:
        pep = tmp_path / "interact-itraq_1.pep.xml"
        pep.write_text("<x/>")
        params = _defaults({
            "nostack": True, "keepold": True, "static": True,
            "fragppmtol": 10, "em": 1, "nions": "b",
            "mods": "M:15.9949,n:42.0106,STY:79.96633",
            "minprob": 0.5, "threads": 1,
        })
        cmd = TOOL_SPECS["ptmprophet"].build_command(params, (pep,), tmp_path / "o")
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
        cmd = TOOL_SPECS["ptmprophet"].build_command(_defaults(), (pep, mz), tmp_path / "o")
        assert len(_calls(cmd)) == 1


# ── which templates this actually reaches ──────────────────────────────────


class TestAffectedTemplateSet:
    """Pins the blast radius, so a template that gains topN>1 shows up here."""

    @staticmethod
    def _topn(doc: dict) -> int:
        top = 1
        for step in doc.get("steps") or []:
            if str(step.get("tool", "")).startswith("msfragger"):
                params = step.get("params") or {}
                top = max(top, int(params.get("output_report_topN", 1)))
        return top

    def _scan(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for path in sorted(TEMPLATE_DIR.glob("*.yaml")):
            doc = yaml.safe_load(path.read_text())
            tools = {s.get("tool") for s in (doc.get("steps") or [])}
            if "ptmprophet" not in tools:
                continue
            found[path.stem] = self._topn(doc)
        return found

    def test_multirank_localization_templates_are_exactly_these_two(self) -> None:
        multi = {name for name, top in self._scan().items() if top > 1}
        assert multi == {
            "fp-dia-speclib-quant-phospho",
            "fp-dia-speclib-quant-ubiq",
        }

    def test_every_other_ptmprophet_template_is_single_rank(self) -> None:
        scanned = self._scan()
        assert len(scanned) >= 19, "template scan found suspiciously few"
        single = {name for name, top in scanned.items() if top == 1}
        assert len(single) == len(scanned) - 2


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
