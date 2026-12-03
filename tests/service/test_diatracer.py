"""diaTracer — Bruker timsTOF diaPASEF pseudo-DDA conversion.

The spec wraps Nesvilab's diaTracer-2.2.1 jar. Distinctive: input is a
`.d` DIRECTORY (Bruker native format), not a file. The JVM needs
`-Dlibs.bruker.dir` pointing at ext/bruker (libtimsdata-*.so).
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
        for name, pd in TOOL_SPECS["diatracer"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _make_d(tmp_path: Path) -> Path:
    """Bruker .d is a directory, not a file."""
    d = tmp_path / "sample.d"
    d.mkdir()
    (d / "analysis.tdf").write_text("")
    return d


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "diatracer" in TOOL_SPECS


class TestBuildCommand:
    def test_invokes_java_with_jar(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(_defaults(), (d,), out)
        assert cmd[0] == "java"
        assert "-jar" in cmd

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (d,), out)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"
        assert any("diaTracer" in a for a in cmd)

    def test_ram_propagates(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(
            _defaults({"ram_gb": 32}), (d,), out,
        )
        assert "-Xmx32G" in cmd

    def test_bruker_lib_dir_propagates(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(
            _defaults({"bruker_lib_dir": "/custom/bruker"}),
            (d,), out,
        )
        assert "-Dlibs.bruker.dir=/custom/bruker" in cmd

    def test_headless_jvm_flag(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(_defaults(), (d,), out)
        assert "-Djava.awt.headless=true" in cmd

    def test_dfile_and_workdir_present(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(_defaults(), (d,), out)
        idx = cmd.index("--dFilePath"); assert cmd[idx + 1] == str(d)
        idx = cmd.index("--workDir");   assert cmd[idx + 1] == str(out)

    def test_tuning_knobs(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(
            _defaults({
                "deltaApexIM": 0.02,
                "deltaApexRT": 5.0,
                "ms1MS2Corr": 0.5,
                "RFMax": 1000,
            }),
            (d,), out,
        )
        idx = cmd.index("--deltaApexIM"); assert cmd[idx + 1] == "0.02"
        idx = cmd.index("--deltaApexRT"); assert cmd[idx + 1] == "5"  # 5.0 → "5" (trailing .0 stripped)
        idx = cmd.index("--ms1MS2Corr");  assert cmd[idx + 1] == "0.5"
        idx = cmd.index("--RFMax");       assert cmd[idx + 1] == "1000"

    def test_boolean_flags_emit_1_or_0(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diatracer"].build_command(
            _defaults({"massDefectFilter": False, "writeInter": True}),
            (d,), out,
        )
        idx = cmd.index("--massDefectFilter"); assert cmd[idx + 1] == "0"
        idx = cmd.index("--writeInter");        assert cmd[idx + 1] == "1"


class TestValidateInputs:
    def test_rejects_zero(self, tmp_path: Path) -> None:
        with pytest.raises(InputError, match="1 .d"):
            checks.validate_inputs(TOOL_SPECS["diatracer"], (), _defaults())

    def test_rejects_two(self, tmp_path: Path) -> None:
        d1 = _make_d(tmp_path)
        d2 = tmp_path / "second.d"; d2.mkdir()
        with pytest.raises(InputError, match="got 2"):
            checks.validate_inputs(TOOL_SPECS["diatracer"], (d1, d2), _defaults())

    def test_rejects_mzml(self, tmp_path: Path) -> None:
        p = tmp_path / "x.mzML"; p.write_text("<mzML/>")
        with pytest.raises(InputError, match=r"\.d directory"):
            checks.validate_inputs(TOOL_SPECS["diatracer"], (p,), _defaults())

    def test_rejects_d_file_not_dir(self, tmp_path: Path) -> None:
        """Bruker .d is a directory by convention; reject if someone hands
        us a file with .d suffix."""
        p = tmp_path / "sample.d"; p.write_text("")
        with pytest.raises(InputError, match="must be a directory"):
            checks.validate_inputs(TOOL_SPECS["diatracer"], (p,), _defaults())

    def test_passes_d_dir(self, tmp_path: Path) -> None:
        d = _make_d(tmp_path)
        checks.validate_inputs(TOOL_SPECS["diatracer"], (d,), _defaults())


