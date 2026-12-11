"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

import re
from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.specs import TOOL_SPECS


def _umpire_params(tmp_path: Path, overrides: dict | None = None) -> str:
    f = _seed(tmp_path, "run.mzML")
    out = _out(tmp_path)
    wrapper_exec.dry_run(
        TOOL_SPECS["diaumpire"],
        _defaults("diaumpire", overrides),
        (f["run.mzML"],),
        out,
    )
    return (out / "diaumpire_se.params").read_text()

class TestDiaUmpireWindows:
    def test_window_scheme_written(self, tmp_path: Path) -> None:
        # WindowSize is an int: DIA_Umpire_SE parses it with Integer.parseInt
        # and dies on "25.0" (FragPipe's own default params write `= 10`).
        text = _umpire_params(tmp_path, {"WindowType": "V_SWATH", "WindowSize": 25})
        assert "WindowType = V_SWATH" in text
        assert "WindowSize = 25\n" in text

    def test_signal_extraction_knobs(self, tmp_path: Path) -> None:
        text = _umpire_params(tmp_path, {"Resolution": 120000, "StartCharge": 2,
                                         "EndRT": 90.0, "MinFrag": 6})
        assert "SE.Resolution = 120000" in text
        assert "SE.StartCharge = 2" in text
        assert "SE.EndRT = 90.0" in text
        assert "SE.MinFrag = 6" in text

    def test_extra_params(self, tmp_path: Path) -> None:
        text = _umpire_params(tmp_path, {"extra_params": "SE.MS1PPM = 5.0"})
        assert "SE.MS1PPM = 5.0" in text
        assert len(re.findall(r"^SE\.MS1PPM", text, re.MULTILINE)) == 1
