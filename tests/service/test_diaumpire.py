"""DIA-Umpire SE — legacy library-free DIA deconvolution.

Takes 1 raw DIA mzML, writes `<stem>_Q[1-3].mzML` pseudo-DDA spectra files
next to the input. The spec materializes a `diaumpire_se.params` file in
output_dir and invokes `java -Xmx<N>G -jar DIA_Umpire_SE.jar <mz> <params>`.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["diaumpire"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_mzml(tmp_path: Path) -> Path:
    p = tmp_path / "sample.mzML"; p.write_text("<mzML/>")
    return p


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "diaumpire" in TOOL_SPECS


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diaumpire"].build_command(_defaults(), (mz,), out)
        assert cmd[0] == "java"
        # invoked via classpath + main class (deps must be on -cp), not -jar
        assert "-cp" in cmd
        assert any("DIA_Umpire_SE" in a for a in cmd)

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diaumpire"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (mz,), out)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        from topdown_agent.service import specs
        monkeypatch.setattr(specs.os, "pathsep", ";")
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diaumpire"].build_command(_defaults(), (mz,), out)
        classpath = cmd[cmd.index("-cp") + 1]
        assert ";" in classpath and ":" not in classpath

    def test_ram_propagates(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diaumpire"].build_command(
            _defaults({"ram_gb": 32}), (mz,), out,
        )
        assert "-Xmx32G" in cmd

    def test_positional_args_mzml_then_params(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diaumpire"].build_command(_defaults(), (mz,), out)
        assert cmd[-2] == str(mz)
        assert cmd[-1] == str(out / "diaumpire_se.params")

    def test_params_file_content(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["diaumpire"].build_command(
            _defaults({"threads": 16, "MS1PPM": 5.0, "MS2PPM": 15.0,
                       "RTOverlap": 0.5, "BoostComplementaryIon": True}),
            (mz,), out,
        )
        cfg = (out / "diaumpire_se.params").read_text()
        assert "Thread = 16" in cfg
        assert "SE.MS1PPM = 5.0" in cfg
        assert "SE.MS2PPM = 15.0" in cfg
        assert "RTOverlap = 0.5" in cfg
        assert "BoostComplementaryIon = true" in cfg
        assert "AdjustFragIntensity = true" in cfg     # default
        assert "ExportPrecursorPeak = false" in cfg    # default

    def test_window_size_is_written_as_an_integer(self, tmp_path: Path) -> None:
        """DIA_Umpire_SE parses WindowSize with Integer.parseInt.

        Rendering the default as `10.0` makes the JVM die with
        NumberFormatException before it reads a single spectrum — FragPipe's
        own umpire-se_default.params writes `WindowSize = 10`.
        """
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["diaumpire"].build_command(_defaults(), (mz,), out)
        cfg = (out / "diaumpire_se.params").read_text()
        assert "WindowSize = 10\n" in cfg, cfg

    def test_quality_tier_toggles(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["diaumpire"].build_command(
            _defaults({"Q1": True, "Q2": False, "Q3": True}),
            (mz,), out,
        )
        cfg = (out / "diaumpire_se.params").read_text()
        assert "Q1 = true" in cfg
        assert "Q2 = false" in cfg
        assert "Q3 = true" in cfg


class TestWindowBlock:
    """The V_SWATH window table is a legal part of diaumpire_se.params (ms-missing-dia r1)."""

    BLOCK = "==window setting begin\n350\t395\n394\t426\n==window setting end"

    def _cfg(self, tmp_path: Path, extra: str) -> str:
        mz = _make_mzml(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["diaumpire"].build_command(
            _defaults({"WindowType": "V_SWATH", "extra_params": extra}), (mz,), out)
        return (out / "diaumpire_se.params").read_text()

    def test_window_block_is_written_verbatim(self, tmp_path: Path) -> None:
        cfg = self._cfg(tmp_path, self.BLOCK)
        assert "==window setting begin\n350\t395\n394\t426\n==window setting end\n" in cfg
        assert "WindowType = V_SWATH" in cfg

    def test_window_block_beside_ordinary_keys(self, tmp_path: Path) -> None:
        cfg = self._cfg(tmp_path, "RPmax = 30\n" + self.BLOCK)
        assert "RPmax = 30" in cfg and "RPmax = 25" not in cfg
        assert "==window setting begin" in cfg

    @pytest.mark.parametrize("bad", [
        "==window setting begin\n350\t395\nrm -rf /\n==window setting end",   # not a window row
        "==window setting begin\n500\t400\n==window setting end",              # end before start
        "==window setting begin\n350\t395\n",                                  # never closed
        "==window setting begin\n==window setting end",                          # empty table
        "==window setting end",                                                   # stray marker
    ])
    def test_malformed_window_block_is_refused(self, tmp_path: Path, bad: str) -> None:
        with pytest.raises(ParamError):
            self._cfg(tmp_path, bad)

    def test_other_empty_keys_still_refused(self, tmp_path: Path) -> None:
        with pytest.raises(Exception, match="empty key"):
            self._cfg(tmp_path, "= 5")


class TestValidateInputs:
    def test_rejects_zero(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="1 mzML"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (), _defaults())

    def test_rejects_two(self, tmp_path: Path) -> None:
        mz1 = _make_mzml(tmp_path)
        mz2 = tmp_path / "second.mzML"; mz2.write_text("<mzML/>")
        with pytest.raises(InputError, match="got 2"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (mz1, mz2), _defaults())

    def test_rejects_non_mzml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["diaumpire"], (bad,), _defaults())

    def test_passes_mzxml(self, tmp_path: Path) -> None:
        p = tmp_path / "raw.mzXML"; p.write_text("<mzXML/>")
        checks.validate_inputs(TOOL_SPECS["diaumpire"], (p,), _defaults())

    def test_passes_valid(self, tmp_path: Path) -> None:
        mz = _make_mzml(tmp_path)
        checks.validate_inputs(TOOL_SPECS["diaumpire"], (mz,), _defaults())


