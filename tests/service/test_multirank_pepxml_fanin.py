"""A search reported at top-N>1 emits N pepXMLs per run. We kept the first one.

MSFragger with `output_report_topN: 5` (every FragPipe DIA workflow, plus
`fp-citrullination`) writes `<run>_rank1.pepXML` … `<run>_rank5.pepXML`, and
Percolator's converter turns each into `interact-<run>_rank<N>.pep.xml`. Three
places then threw four of them away — independently, and each one alone was
enough to keep the library thin:

    specs.py  _validate_percolator_to_pepxml_output  glob("interact-<run>_rank1*")
    specs.py  _build_philosopher_report_command      pepxml = str(pepxmls[0])
    specs.py  _build_easypqp_command                 pepxml = next(p for p in …)

FragPipe does neither. Its dry-run (`/share/jubao/fp-dryrun/truth/
chemprot-ABPP-diaTOP.DIA.log`) hands ProteinProphet a filelist of all five,
runs `filter --pepxml <workdir>` so Philosopher parses the whole directory,
and `gen_con_spec_lib.py:528-540` collapses the rank axis into *one*
`easypqp convert` per spectra file whose `--pepxml` is a Python list literal
of the entire rank family (`runname_rank_spectra_pepxml_collapse_rank`).

Nothing in the harness noticed, because every step still succeeded:

  * philosopher filter/report exit 0 on one pepXML and write a complete,
    well-formed psm.tsv — just a shorter one;
  * easypqp convert exits 0 and the library validator only asks for fragment
    columns and ≥1 row;
  * DIA-NN then quantifies happily off the thin library.

Measured on PXD027578 / `fp-chemprot-abpp-diatop` against a real FragPipe run
of the same data (2026-07-28, /share/jubao/fp-truth-speclib/diatop):

    psm.tsv     ours 16207 (rank1 only)  →  19549 with all ranks  |  truth 21209
    protein.tsv ours  3056               →   3267                 |  truth  4087

The residual gap to truth is MSBooster, which we deliberately do not migrate.

The second builder is the *silent* one. `easypqp library` joins the convert
pickles to psm.tsv on a `group_id` of `<run>_<scan>_rank<N>`
(easypqp/library.py:129-134, easypqp/convert.py:963). Rank-2 rows in psm.tsv
whose pickles were never produced simply fail the join and vanish — no
warning, no non-zero exit. So the defects mask each other: measured on real
artifacts, fixing easypqp alone moved the library 14207 → 14207 precursors and
fixing philosopher-report alone 14207 → 14215. Only all three together get to
17026 (+19.8%). And the validator one is upstream of both — it decides what the
DAG runner even hands the two builders, so it had to be found by a real e2e.

A third, unrelated-looking symptom shares the root cause: with several
*runs* (DIA-Umpire emits `<run>_Q1/_Q2/_Q3.mzML`, each with its own pepXML)
the old easypqp builder handed `interact-<run>_Q1.pep.xml` to all three
convert calls — verified in
outputs/e2e/fp-dia-dia-umpire-speclib-quant__pxd005573-dia__20260727-232851.
Pairing pepXMLs to spectra by basename (FragPipe's
`pairing_pepxml_spectra_v3`) fixes that at the same time.

These tests pin the argv seam: which pepXMLs each builder passes, and how.
"""
from __future__ import annotations

import ast
import subprocess
from pathlib import Path

import pytest

from tests.service._plans import assert_no_shell, carry_out, main_argvs
from topdown_agent.service.claiming import claim_outputs
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS

# ── helpers ────────────────────────────────────────────────────────────────


def _defaults(spec, overrides: dict | None = None) -> dict:
    base = {
        name: p.default for name, p in spec.param_defs.items() if p.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _ranks(tmp_path: Path, run: str, n: int) -> list[Path]:
    out = []
    for i in range(1, n + 1):
        p = tmp_path / f"interact-{run}_rank{i}.pep.xml"
        p.write_text("<msms_pipeline_analysis/>")
        out.append(p)
    return out


def _easypqp_inputs(tmp_path: Path, run: str, n_ranks: int) -> tuple[Path, ...]:
    peps = _ranks(tmp_path, run, n_ranks)
    mz = tmp_path / f"{run}.mzML"
    mz.write_text("<mzML/>")
    psm = tmp_path / "psm.tsv"
    psm.write_text("Spectrum\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\n")
    return (*peps, mz, psm)


def _convert_argvs(cmd) -> list[list[str]]:
    assert_no_shell(cmd)
    return [
        argv
        for argv in main_argvs(cmd)
        if len(argv) > 1 and argv[1] in ("convert", "convertpsm")
    ]


def _pepxml_arg(argv: list[str]) -> str:
    return argv[argv.index("--pepxml") + 1]


@pytest.fixture
def stub_subprocess(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    calls: list[tuple] = []

    def fake_run(cmd, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(tuple(cmd))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


# ── easypqp ────────────────────────────────────────────────────────────────


class TestEasypqpFeedsEveryRank:
    def test_all_five_ranks_reach_convert(self, tmp_path: Path) -> None:
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(TOOL_SPECS["easypqp"]), inputs, tmp_path)
        (convert,) = _convert_argvs(cmd)
        passed = ast.literal_eval(_pepxml_arg(convert))
        assert [Path(p).name for p in passed] == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_one_convert_call_per_spectra_not_per_rank(self, tmp_path: Path) -> None:
        """FragPipe collapses the rank axis: 5 pepXMLs, 1 mzML → 1 convert."""
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        cmd = TOOL_SPECS["easypqp"].build_command(_defaults(TOOL_SPECS["easypqp"]), inputs, tmp_path)
        assert len(_convert_argvs(cmd)) == 1

    def test_single_pepxml_stays_a_bare_path(self, tmp_path: Path) -> None:
        """Top-N=1 (every DDA template) must keep the pre-fix argv verbatim."""
        pep = tmp_path / "interact-runA.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>")
        mz = tmp_path / "runA.mzML"
        mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults(TOOL_SPECS["easypqp"]), (pep, mz, psm), tmp_path
        )
        (convert,) = _convert_argvs(cmd)
        assert _pepxml_arg(convert) == str(pep)

    def test_each_run_gets_its_own_pepxml(self, tmp_path: Path) -> None:
        """DIA-Umpire: 3 pseudo-MS2 runs, 3 pepXMLs — no cross-feeding."""
        peps, mzmls = [], []
        for q in ("Q1", "Q2", "Q3"):
            p = tmp_path / f"interact-run_{q}.pep.xml"
            p.write_text("<msms_pipeline_analysis/>")
            peps.append(p)
            m = tmp_path / f"run_{q}.mzML"
            m.write_text("<mzML/>")
            mzmls.append(m)
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults(TOOL_SPECS["easypqp"]), (*peps, *mzmls, psm), tmp_path
        )
        converts = _convert_argvs(cmd)
        assert len(converts) == 3
        for argv, q in zip(converts, ("Q1", "Q2", "Q3")):
            assert argv[argv.index("--spectra") + 1].endswith(f"run_{q}.mzML")
            assert _pepxml_arg(argv) == str(tmp_path / f"interact-run_{q}.pep.xml")

    def test_calibrated_spectra_pair_with_the_plain_run(self, tmp_path: Path) -> None:
        """`write_calibrated_mzml` renames the spectra, not the pepXML."""
        peps = _ranks(tmp_path, "runA", 2)
        mz = tmp_path / "runA_calibrated.mzML"
        mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults(TOOL_SPECS["easypqp"]), (*peps, mz, psm), tmp_path
        )
        (convert,) = _convert_argvs(cmd)
        assert len(ast.literal_eval(_pepxml_arg(convert))) == 2

    def test_unpairable_spectra_is_an_error_not_a_wrong_pepxml(
        self, tmp_path: Path
    ) -> None:
        """Silently reusing another run's pepXML is what we are fixing."""
        pep_a = tmp_path / "interact-runA_rank1.pep.xml"
        pep_a.write_text("<msms_pipeline_analysis/>")
        pep_b = tmp_path / "interact-runB_rank1.pep.xml"
        pep_b.write_text("<msms_pipeline_analysis/>")
        mz = tmp_path / "runC.mzML"
        mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        with pytest.raises(InputError, match="no pepXML matches"):
            TOOL_SPECS["easypqp"].build_command(
                _defaults(TOOL_SPECS["easypqp"]), (pep_a, pep_b, mz, psm), tmp_path
            )

    def test_convertpsm_ignores_pepxml_pairing(self, tmp_path: Path) -> None:
        """The glyco path reads psm.tsv; an unpairable pepXML must not block it."""
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        cmd = TOOL_SPECS["easypqp"].build_command(
            _defaults(TOOL_SPECS["easypqp"], {"convert_from_psm": True}), inputs, tmp_path
        )
        (convert,) = _convert_argvs(cmd)
        assert convert[1] == "convertpsm"
        assert "--pepxml" not in convert


# ── philosopher-report ─────────────────────────────────────────────────────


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
        cmd = carry_out(TOOL_SPECS["philosopher-report"].build_command(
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
        cmd = carry_out(TOOL_SPECS["philosopher-report"].build_command(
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
        cmd = carry_out(TOOL_SPECS["philosopher-report"].build_command(
            _defaults(TOOL_SPECS["philosopher-report"]), (pep, fas), tmp_path
        ), tmp_path)
        argv = _stages(cmd)["filter"]
        assert argv[argv.index("--pepxml") + 1] == str(pep)


# ── percolator-to-pepxml: the gate that made the other two fixes invisible ──


class TestPercolatorToPepxmlRegistersEveryRank:
    """The converter WROTE all five ranks; its validator only REGISTERED one.

    `_build_percolator_to_pepxml_command` strips `_rank<N>` before handing the
    converter a basename, so the tool writes interact-<run>_rank1..rankN.
    `_validate_percolator_to_pepxml_output` then globbed on the *un*stripped
    stem of inputs[0] — `interact-<run>_rank1*` — and returned rank1 alone as
    the step's output. Since the DAG runner feeds a child the parent's
    *registered* outputs, ranks 2..N never reached philosopher-report or
    easypqp no matter what those builders did with what they were given.

    Caught only by a real e2e (fp-dia-speclib-quant / PXD005573, 2026-07-28):
    every unit test and every offline replay had handed the builders the five
    files straight off disk, so all three defects had to be fixed before the
    runner produced a deeper library.
    """

    def _write(self, d: Path, run: str, n: int) -> None:
        for i in range(1, n + 1):
            (d / f"interact-{run}_rank{i}.pep.xml").write_text(
                "<msms_pipeline_analysis><spectrum_query/></msms_pipeline_analysis>"
            )

    def test_all_ranks_registered(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        self._write(out, "runA", 5)
        claimed = claim_outputs(TOOL_SPECS["percolator-to-pepxml"], out)
        assert [Path(o).name for o in claimed] == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_dda_single_file_unchanged(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        (out / "interact-runA.pep.xml").write_text(
            "<msms_pipeline_analysis><spectrum_query/></msms_pipeline_analysis>"
        )
        claimed = claim_outputs(TOOL_SPECS["percolator-to-pepxml"], out)
        assert [Path(o).name for o in claimed] == ["interact-runA.pep.xml"]
