"""MSBooster spec — wraps FragPipe-bundled MSBooster jar.

MSBooster reads a `.pin` (MSFragger output) + mzML directory + fragger.params,
calls local DIA-NN to predict RT/spectra for every PSM, and emits an enriched
`<stem>_edited.pin` with 7 extra feature columns (spectral_entropy ×2,
hypergeometric_probability, intersection, top6_matched_intensity,
delta_RT_loess ×2). Percolator trained on the edited pin yields a much
narrower 1% FDR PSM set that matches the FragPipe baseline (~99% overlap)
versus running raw `.pin` directly (4-8× more candidate PSMs, MSBooster-class
filtering missing).

Covers:
- ToolSpec registration + supported extensions + expected outputs
- build_command writes msbooster_params.txt + invokes mainsteps.MainClass
- staged_input_indexes=(0,) stages the pin into output_dir so the edited
  pin lands there too
- validate_inputs rejects missing pin/mzml/fragger.params
"""

from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["msbooster"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create minimal placeholder pin/mzml/fragger.params files."""
    pin = tmp_path / "sample.pin"
    pin.write_text(
        "SpecId\tLabel\tScanNr\tExpMass\tretentiontime\trank\thyperscore\n"
        "spec_1\t1\t100\t1000.5\t300.0\t1\t10.0\n",
        encoding="utf-8",
    )
    mzml_dir = tmp_path / "raw"
    mzml_dir.mkdir()
    mzml = mzml_dir / "sample.mzML"
    mzml.write_text("<mzML/>", encoding="utf-8")
    fragger = tmp_path / "fragger.params"
    fragger.write_text("precursor_mass_lower = -20\n", encoding="utf-8")
    return pin, mzml, fragger


class TestSpecRegistration:
    def test_registered_in_tool_specs(self) -> None:
        assert "msbooster" in TOOL_SPECS

    def test_default_policy_single(self) -> None:
        from topdown_agent.service.models import MultiParentPolicy
        assert TOOL_SPECS["msbooster"].multi_parent == MultiParentPolicy.SINGLE

    def test_supported_extensions(self) -> None:
        assert ".pin" in TOOL_SPECS["msbooster"].supported_input_extensions

    def test_expected_outputs(self) -> None:
        # MSBooster writes <stem>_edited.pin alongside the input pin.
        assert any("_edited.pin" in pat for pat in TOOL_SPECS["msbooster"].expected_output_patterns)

    def test_pin_input_is_staged(self) -> None:
        # The pin (index 0) must be staged into output_dir so the edited
        # pin lands there rather than in the upstream search step's dir.
        assert 0 in TOOL_SPECS["msbooster"].staged_input_indexes


class TestBuildCommand:
    def test_canonical_invocation(self, tmp_path: Path) -> None:
        pin, mzml, fragger = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["msbooster"].build_command(_defaults(), (pin, mzml, fragger), tmp_path)
        # Java invocation with classpath containing MSBooster + batmass-io jars.
        assert cmd[0] == "java"
        assert "-cp" in cmd
        cp_idx = cmd.index("-cp")
        classpath = cmd[cp_idx + 1]
        assert "MSBooster" in classpath
        assert "batmass-io" in classpath
        # Main class.
        assert "mainsteps.MainClass" in cmd
        # paramsList file path.
        assert "--paramsList" in cmd
        params_path = Path(cmd[cmd.index("--paramsList") + 1])
        assert params_path.exists(), "msbooster_params.txt should have been written"
        assert params_path.parent == tmp_path

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        pin, mzml, fragger = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["msbooster"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (pin, mzml, fragger), tmp_path)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        from topdown_agent.service import specs
        monkeypatch.setattr(specs.os, "pathsep", ";")
        pin, mzml, fragger = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["msbooster"].build_command(_defaults(), (pin, mzml, fragger), tmp_path)
        classpath = cmd[cmd.index("-cp") + 1]
        assert ";" in classpath and ":" not in classpath

    def test_params_file_contents(self, tmp_path: Path) -> None:
        pin, mzml, fragger = _make_inputs(tmp_path)
        TOOL_SPECS["msbooster"].build_command(_defaults(), (pin, mzml, fragger), tmp_path)
        params = (tmp_path / "msbooster_params.txt").read_text()
        # Core fields baseline uses — verified by grep across all
        # /share/jubao/topdown_agent/baselines/*/*/msbooster_params.txt.
        assert "rtModel" in params and "DIA-NN" in params
        assert "spectraModel" in params
        assert "DiaNN" in params  # path to local diann binary
        assert "KoinaURL" in params  # explicitly empty — no remote inference
        assert "fragger" in params
        assert "mzmlDirectory" in params
        assert "pinPepXMLDirectory" in params

    def test_xmx_heap_propagates(self, tmp_path: Path) -> None:
        pin, mzml, fragger = _make_inputs(tmp_path)
        cmd = TOOL_SPECS["msbooster"].build_command(
            _defaults({"ram_gb": 24}), (pin, mzml, fragger), tmp_path,
        )
        assert any(arg == "-Xmx24G" for arg in cmd)


class TestValidateInputs:
    def test_accepts_pin_mzml_fragger(self, tmp_path: Path) -> None:
        pin, mzml, fragger = _make_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["msbooster"], (pin, mzml, fragger), _defaults())

    def test_rejects_missing_pin(self, tmp_path: Path) -> None:
        _, mzml, fragger = _make_inputs(tmp_path)
        with pytest.raises(InputError, match="pin"):
            checks.validate_inputs(TOOL_SPECS["msbooster"], (mzml, fragger), _defaults())

    def test_rejects_missing_mzml(self, tmp_path: Path) -> None:
        pin, _, fragger = _make_inputs(tmp_path)
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["msbooster"], (pin, fragger), _defaults())

    def test_rejects_missing_fragger(self, tmp_path: Path) -> None:
        pin, mzml, _ = _make_inputs(tmp_path)
        with pytest.raises(InputError, match="fragger"):
            checks.validate_inputs(TOOL_SPECS["msbooster"], (pin, mzml), _defaults())

    def test_rejects_non_fragger_params(self, tmp_path: Path) -> None:
        # Regression (M5): a .params file that isn't an MSFragger params must not
        # satisfy the fragger.params role by extension alone.
        pin, mzml, _ = _make_inputs(tmp_path)
        bad = tmp_path / "other.params"; bad.write_text("foo = bar\n")
        with pytest.raises(InputError, match="MSFragger params"):
            checks.validate_inputs(TOOL_SPECS["msbooster"], (pin, mzml, bad), _defaults())


