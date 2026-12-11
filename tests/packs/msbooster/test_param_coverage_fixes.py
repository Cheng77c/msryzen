"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_param_coverage_fixes import _defaults, _out
from topdown_agent.service.specs import TOOL_SPECS


class TestMsBoosterCoverage:
    def _params_text(self, tmp_path: Path, overrides: dict | None = None) -> str:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pin = src / "run.pin"; pin.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        fragger = src / "fragger.params"; fragger.write_text("x")
        out = _out(tmp_path)
        TOOL_SPECS["msbooster"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("msbooster", overrides), (pin, mz, fragger), out,
        )
        return (out / "msbooster_params.txt").read_text()

    def test_koina_and_tolerance(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path, {
            "use_koina": True, "koina_url": "https://koina.example/v2",
            "ppm_tolerance": 15.0, "instrument": "LUMOS",
            "fragmentation_type": "HCD", "find_best_rt_model": True,
        })
        assert "useKoina = true" in text
        assert "KoinaURL = https://koina.example/v2" in text
        assert "ppmTolerance = 15.0" in text
        assert "instrument = LUMOS" in text
        assert "FragmentationType = HCD" in text
        assert "findBestRtModel = true" in text

    def test_defaults_unchanged(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path)
        assert "useKoina = false" in text
        assert "KoinaURL = " in text
        assert "useDetect = false" in text
        assert "deletePreds = false" in text

    def test_extra_params(self, tmp_path: Path) -> None:
        text = self._params_text(tmp_path, {"extra_params": "numPinColumns = 90000"})
        assert "numPinColumns = 90000" in text
