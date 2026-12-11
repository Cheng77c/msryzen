"""Per-suite tests split from tests/service/test_multirank_pepxml_fanin.py."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.packs.conftest import pepxml_ranks as _ranks
from tests.packs.conftest import spec_defaults as _defaults
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _easypqp_inputs(tmp_path: Path, run: str, n_ranks: int) -> tuple[Path, ...]:
    peps = _ranks(tmp_path, run, n_ranks)
    mz = tmp_path / f"{run}.mzML"
    mz.write_text("<mzML/>")
    psm = tmp_path / "psm.tsv"
    psm.write_text("Spectrum\n")
    (tmp_path / "peptide.tsv").write_text("Peptide\n")
    return (*peps, mz, psm)

def _convert_argvs(dry: wrapper_exec.WrapperDryRunResult) -> list[list[str]]:
    return [
        list(step["run"])
        for step in dry.steps
        if "run" in step and len(step["run"]) > 1 and step["run"][1] in ("convert", "convertpsm")
    ]

def _pepxml_arg(argv: list[str]) -> str:
    return argv[argv.index("--pepxml") + 1]

class TestEasypqpFeedsEveryRank:
    def test_all_five_ranks_reach_convert(self, tmp_path: Path) -> None:
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), inputs, tmp_path)
        (convert,) = _convert_argvs(dry)
        passed = ast.literal_eval(_pepxml_arg(convert))
        assert [Path(p).name for p in passed] == [
            f"interact-runA_rank{i}.pep.xml" for i in range(1, 6)
        ]

    def test_one_convert_call_per_spectra_not_per_rank(self, tmp_path: Path) -> None:
        """FragPipe collapses the rank axis: 5 pepXMLs, 1 mzML → 1 convert."""
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        dry = wrapper_exec.dry_run(TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), inputs, tmp_path)
        assert len(_convert_argvs(dry)) == 1

    def test_single_pepxml_stays_a_bare_path(self, tmp_path: Path) -> None:
        """Top-N=1 (every DDA template) must keep the pre-fix argv verbatim."""
        pep = tmp_path / "interact-runA.pep.xml"
        pep.write_text("<msms_pipeline_analysis/>")
        mz = tmp_path / "runA.mzML"
        mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), (pep, mz, psm), tmp_path
        )
        (convert,) = _convert_argvs(dry)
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
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), (*peps, *mzmls, psm), tmp_path
        )
        converts = _convert_argvs(dry)
        assert len(converts) == 3
        for argv, q in zip(converts, ("Q1", "Q2", "Q3"), strict=False):
            assert argv[argv.index("--spectra") + 1].endswith(f"run_{q}.mzML")
            assert _pepxml_arg(argv) == str(tmp_path / f"interact-run_{q}.pep.xml")

    def test_calibrated_spectra_pair_with_the_plain_run(self, tmp_path: Path) -> None:
        """`write_calibrated_mzml` renames the spectra, not the pepXML."""
        peps = _ranks(tmp_path, "runA", 2)
        mz = tmp_path / "runA_calibrated.mzML"
        mz.write_text("<mzML/>")
        psm = tmp_path / "psm.tsv"
        psm.write_text("Spectrum\n")
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), (*peps, mz, psm), tmp_path
        )
        (convert,) = _convert_argvs(dry)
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
            wrapper_exec.dry_run(
                TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"]), (pep_a, pep_b, mz, psm), tmp_path
            )

    def test_convertpsm_ignores_pepxml_pairing(self, tmp_path: Path) -> None:
        """The glyco path reads psm.tsv; an unpairable pepXML must not block it."""
        inputs = _easypqp_inputs(tmp_path, "runA", 5)
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"], _defaults(TOOL_SPECS["easypqp"], {"convert_from_psm": True}), inputs, tmp_path
        )
        (convert,) = _convert_argvs(dry)
        assert convert[1] == "convertpsm"
        assert "--pepxml" not in convert
