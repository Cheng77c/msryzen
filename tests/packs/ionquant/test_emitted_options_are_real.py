"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import (
    _assert_cli_flags,
    _defaults,
    _out,
)
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestCliFlagsExist:
    def _assert(self, tool: str, argv: list[str], surface_file: str, stage_index: int | None = None) -> None:
        _assert_cli_flags(tool, argv, surface_file, stage_index)

    def test_ionquant_every_flag_is_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        mz = src / "run.mzML"; mz.write_text("<mzML/>")
        psm = src / "psm.tsv"; psm.write_text("Assigned Modifications\n")
        params = _defaults("ionquant", {
            "mbr": True, "perform_isoquant": True, "annotation_file": str(src / "a.txt"),
            "ionmobility": True, "imtol": 0.03, "isotol_ppm": 12.0, "minions": 2,
            "minexps": 1, "minfreq": 0.5, "topn_ions": 3, "uniqueness": 1,
            "intensitymode": 1, "locprob": 0.75, "excludemods": "K42.0106",
            "ibaq": True, "writeindex": True, "site_reports": True,
            "mbrrttol": 1.0, "mbrimtol": 0.05, "mbrtoprun": 10, "mbrmincorr": 0.5,
            "ionfdr": 0.01, "peptidefdr": 1.0, "proteinfdr": 1.0,
            "light_labels": "K0.0", "medium_labels": "K4.0", "heavy_labels": "K8.014199",
            "label_formula": "C(2)H(2)O", "requantify": True,
        })
        res = wrapper_exec.dry_run(TOOL_SPECS["ionquant"], params, (mz, psm), _out(tmp_path))
        for step in res.steps:
            self._assert("ionquant", list(step["run"]), "ionquant.flags")
