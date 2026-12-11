"""Per-suite tests split from tests/service/test_topdown_param_audit.py."""
from __future__ import annotations

from pathlib import Path

from tests.service.test_topdown_param_audit import _defaults, _mzml
from topdown_agent.service.specs import TOOL_SPECS


class TestFlashDeconvSpecOutputs:
    """`FLASHDeconv --helphelp` lists -out_spec1..-out_spec4; only 1 and 2
    were wired, so MS3/MS4 deconvolved spectra could not be requested."""

    def _cmd(self, tmp_path: Path, **over: object) -> list[str]:
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("flashdeconv", dict(over)), (_mzml(tmp_path),), out)

    def test_spec3_and_spec4_are_reachable(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, write_spec3=True, write_spec4=True)
        i3, i4 = cmd.index("-out_spec3"), cmd.index("-out_spec4")
        assert cmd[i3 + 1].endswith("sample_spec3.tsv")
        assert cmd[i4 + 1].endswith("sample_spec4.tsv")

    def test_spec3_and_spec4_off_by_default(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path)
        assert "-out_spec3" not in cmd and "-out_spec4" not in cmd

    def test_all_four_spec_levels_declared(self) -> None:
        names = set(TOOL_SPECS["flashdeconv"].param_defs)  # type: ignore[index]  reason: dynamic spec lookup
        assert {"write_spec1", "write_spec2", "write_spec3", "write_spec4"} <= names

class TestEscapeHatches:

    def test_flashdeconv_hatch_appended(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("flashdeconv", {"extra_cmdline": "-instance 2"}),
            (_mzml(tmp_path),), out)
        assert cmd[-2:] == ["-instance", "2"]

class TestDefaultsUnchanged:
    FLASHDECONV_TAIL: list[str] = []

    def test_flashdeconv_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["flashdeconv"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("flashdeconv"), (mz,), out)
        assert cmd == [
            "FLASHDeconv",
            "-in", str(mz),
            "-out", str(out / "sample.tsv"),
            "-out_msalign1", str(out / "sample_ms1.msalign"),
            "-out_msalign2", str(out / "sample_ms2.msalign"),
            "-out_feature1", str(out / "sample_ms1.feature"),
            "-out_feature2", str(out / "sample_ms2.feature"),
            *self.FLASHDECONV_TAIL,
        ]
