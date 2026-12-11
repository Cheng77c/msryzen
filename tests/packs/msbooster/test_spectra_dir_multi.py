"""Per-suite tests split from tests/service/test_spectra_dir_multi.py."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from tests.service.test_spectra_dir_multi import _FRAGGER, _HAVE_JAVA, _TOOLS, NAMES, _defaults, _mzmls, _value
from topdown_agent.service import stepplan
from topdown_agent.service.specs import TOOL_SPECS


class TestMsbooster:
    def _inputs(self, tmp_path):
        mzs = _mzmls(tmp_path, NAMES)
        pin = tmp_path / f"{NAMES[1]}.pin"
        pin.write_text(
            "SpecId\tLabel\tScanNr\tExpMass\tretentiontime\tdelta_RT_loess\tlog10_evalue\thyperscore\tnextscore\tcharge_2\tPeptide\tProteins\n"
            f"{NAMES[1]}.00001.00001.2\t1\t1\t900.0\t0.17\t0\t-1\t20\t10\t1\tK.PEPTIDEK.A\tp1\n")
        frag = tmp_path / "fragger.params"; shutil.copy(_FRAGGER, frag)
        return pin, frag, mzs

    def test_mzml_directory_holds_every_run(self, tmp_path: Path) -> None:
        pin, frag, mzs = self._inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        plan = TOOL_SPECS["msbooster"].build_command(_defaults(TOOL_SPECS["msbooster"]), (pin, *mzs, frag), out)
        assert isinstance(plan, stepplan.StepPlan)
        for st in plan.steps:
            if not isinstance(st, stepplan.Run):
                stepplan.do_local(st, output_root=out)
        d = _value(out / "msbooster_params.txt", "mzmlDirectory")
        assert {p.name for p in d.iterdir()} >= {m.name for m in mzs}

    @pytest.mark.skipif(not _HAVE_JAVA or not (_TOOLS / "MSBooster-1.4.14.jar").exists(),
                        reason="needs java and the FragPipe 24 MSBooster jar")
    def test_real_jar_locates_the_second_run(self, tmp_path: Path) -> None:
        pin, frag, mzs = self._inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        plan = TOOL_SPECS["msbooster"].build_command(_defaults(TOOL_SPECS["msbooster"], {"ram_gb": 1}), (pin, *mzs,
                                                                                                         frag), out)
        assert isinstance(plan, stepplan.StepPlan)
        for st in plan.steps:
            if not isinstance(st, stepplan.Run):
                stepplan.do_local(st, output_root=out)
        r = subprocess.run(list(plan.main[0].argv), cwd=out, capture_output=True, text=True, timeout=120)
        text = r.stdout + r.stderr
        assert "No matching mzml" not in text, text[:800]
        assert "RunHeaderParsingException" in text or "umich.ms.fileio" in text, text[:800]
