"""Per-suite tests split from tests/service/test_emitted_options_are_real.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_emitted_options_are_real import _assert_config_keys, _defaults, _out
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


class TestConfigKeysExist:
    def _assert_keys(self, tool: str, text: str, surface_file: str) -> None:
        _assert_config_keys(tool, text, surface_file)

    def test_msbooster_keys_are_real(self, tmp_path: Path) -> None:
        src = tmp_path / "in"; src.mkdir(exist_ok=True)
        pin = src / "run.pin"; pin.write_text("x")
        mz = src / "run.mzML"; mz.write_text("x")
        fragger = src / "fragger.params"; fragger.write_text("x")
        out = _out(tmp_path)
        params = _defaults("msbooster", {
            "use_koina": True, "koina_url": "https://koina.example/v2",
            "ppm_tolerance": 15.0, "instrument": "LUMOS", "features": "unweighted_spectral_entropy",
            "find_best_rt_model": True, "find_best_spectra_model": True,
            "find_best_im_model": True, "use_detect": True, "delete_predictions": True,
        })
        TOOL_SPECS["msbooster"].build_command(params, (pin, mz, fragger), out)  # type: ignore[index]  reason: dynamic spec lookup
        self._assert_keys("msbooster", (out / "msbooster_params.txt").read_text(),
                          "msbooster.keys")
