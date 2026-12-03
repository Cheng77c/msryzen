"""CrystalC — chimeric / monoisotopic-mass cleanup for MSFragger pepXML.

The spec materializes a `crystalc.params` file in output_dir at build time
(CrystalC's CLI takes <params_file> <input.pepXML> positionally) and then
returns the java invocation. Output filename convention is <stem>_c.pepXML.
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
        for name, pd in TOOL_SPECS["crystalc"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    pep = raw_dir / "sample.pepXML"; pep.write_text("<msms_pipeline_analysis/>")
    fas = tmp_path / "decoy.fas";    fas.write_text(">x\nM\n")
    mz  = raw_dir / "sample.mzML";   mz.write_text("<mzML/>")
    return pep, fas, mz


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "crystalc" in TOOL_SPECS


class TestBuildCommand:
    def test_argv_invokes_java_with_crystalc_run(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (pep, fas, mz), out)
        assert cmd[0] == "java"
        assert any(a == "crystalc.Run" for a in cmd)
        assert "-cp" in cmd

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(
            _defaults({"launcher_path": r"C:\Topdown\tools\jre\bin\java.exe"}), (pep, fas, mz), out)
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_classpath_uses_the_platform_separator(self, tmp_path: Path, monkeypatch) -> None:
        # Windows java wants ';' between classpath entries, not the ':' that
        # is hardcoded to work only because os.pathsep == ':' on Linux/macOS.
        from topdown_agent.service import specs
        monkeypatch.setattr(specs.os, "pathsep", ";")
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (pep, fas, mz), out)
        classpath = cmd[cmd.index("-cp") + 1]
        assert classpath.count(";") == 2 and ":" not in classpath

    def test_xmx_propagates(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(
            _defaults({"ram_gb": 16}), (pep, fas, mz), out,
        )
        assert "-Xmx16G" in cmd

    def test_classpath_includes_grppr(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (pep, fas, mz), out)
        cp_idx = cmd.index("-cp")
        assert "grppr" in cmd[cp_idx + 1]
        assert "crystalc" in cmd[cp_idx + 1]

    def test_last_arg_is_input_pepxml(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (pep, fas, mz), out)
        assert cmd[-1] == str(pep)

    def test_params_file_written(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (pep, fas, mz), out)
        params_file = out / "crystalc.params"
        assert params_file.exists()  # debug copy in output_dir
        # the command runs against a LOCAL tempfile copy (NFS read-after-write
        # safety), not the output_dir copy — assert a crystalc params file is passed
        assert any("crystalc-" in a and a.endswith(".params") for a in cmd)
        text = params_file.read_text()
        assert f"fasta = {fas}" in text
        assert f"raw_file_location = {mz.parent}" in text
        assert f"output_location = {out}" in text
        assert "raw_file_extension = mzML" in text
        assert "precursor_charge = 1 6" in text  # default range
        assert "isotope_number = 3" in text
        assert "precursor_mass = 20.0" in text
        assert "correct_isotope_error = false" in text

    def test_params_file_picks_inputs_regardless_of_order(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        # Shuffle: fasta first, mzML second, pepXML last
        cmd = TOOL_SPECS["crystalc"].build_command(_defaults(), (fas, mz, pep), out)
        assert cmd[-1] == str(pep)
        text = (out / "crystalc.params").read_text()
        assert f"fasta = {fas}" in text
        assert f"raw_file_location = {mz.parent}" in text

    def test_correct_isotope_error_flag(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["crystalc"].build_command(
            _defaults({"correct_isotope_error": True}), (pep, fas, mz), out,
        )
        text = (out / "crystalc.params").read_text()
        assert "correct_isotope_error = true" in text

    def test_charge_range_propagates(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        TOOL_SPECS["crystalc"].build_command(
            _defaults({"precursor_charge_min": 2, "precursor_charge_max": 4}),
            (pep, fas, mz), out,
        )
        text = (out / "crystalc.params").read_text()
        assert "precursor_charge = 2 4" in text


class TestValidateInputs:
    def test_rejects_missing_pepxml(self, tmp_path: Path) -> None:
        _, fas, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="pepXML"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (fas, mz), _defaults())

    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        pep, _, mz = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="fasta"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, mz), _defaults())

    def test_rejects_missing_mzml(self, tmp_path: Path) -> None:
        pep, fas, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas), _defaults())

    def test_passes_complete_bundle(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, fas, mz), _defaults())

    def test_rejects_unsharded_multiple_runs(self, tmp_path: Path) -> None:
        pep, fas, mz = _seed_inputs(tmp_path)
        pep2 = pep.with_name("sample2.pepXML"); pep2.write_text("<xml/>")
        mz2 = mz.with_name("sample2.mzML"); mz2.write_text("<mzML/>")
        with pytest.raises(InputError, match="single-run"):
            checks.validate_inputs(TOOL_SPECS["crystalc"], (pep, pep2, fas, mz, mz2), _defaults())


