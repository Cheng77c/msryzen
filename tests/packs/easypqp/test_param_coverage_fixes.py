"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from tests.service.test_param_coverage_fixes import _defaults, _out
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import ParamError
from topdown_agent.service.specs import TOOL_SPECS


class TestEasyPqpCoverage:
    def _chain(self, tmp_path: Path, overrides: dict) -> str:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pep = src / "interact.pep.xml"; pep.write_text("x")
        psm = src / "psm.tsv"; psm.write_text("x")
        (src / "peptide.tsv").write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        dry = wrapper_exec.dry_run(
            TOOL_SPECS["easypqp"],  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("easypqp", overrides),
            (pep, mz, psm),
            _out(tmp_path),
        )
        return " && ".join(shlex.join(step["run"]) for step in dry.steps if "run" in step)

    def test_rt_im_reference_alignment(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"rt_reference": "/ref/irt.tsv", "rt_filter": "QC",
                                       "im_reference": "/ref/im.tsv",
                                       "rt_psm_fdr_threshold": 0.005, "min_peptides": 10})
        assert "--rt_reference /ref/irt.tsv" in chain
        assert "--rt_filter QC" in chain
        assert "--im_reference /ref/im.tsv" in chain
        assert "--rt_psm_fdr_threshold 0.005" in chain
        assert "--min_peptides 10" in chain

    def test_pi0_lambda_triplet(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"pi0_lambda": "0.4 0 0"})
        assert "--pi0_lambda 0.4 0 0" in chain

    def test_pi0_lambda_validates(self, tmp_path: Path) -> None:
        with pytest.raises(ParamError, match="pi0_lambda"):
            self._chain(tmp_path, {"pi0_lambda": "0.4 0"})

    def test_proteotypic_and_consensus_toggles(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"proteotypic": False, "consensus": False})
        assert "--no-proteotypic" in chain
        assert "--no-consensus" in chain

    def test_convert_unimod_controls(self, tmp_path: Path) -> None:
        chain = self._chain(tmp_path, {"unimod_xml": "/db/unimod.xml",
                                       "exclude_range": "-1.5,3.5",
                                       "enable_massdiff": True, "precision_digits": 4})
        assert "--unimod /db/unimod.xml" in chain
        assert "--exclude-range -1.5,3.5" in chain
        assert "--enable_massdiff" in chain
        assert "--precision_digits 4" in chain
