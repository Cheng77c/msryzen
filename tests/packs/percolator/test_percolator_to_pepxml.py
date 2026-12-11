"""percolator-to-pepxml — wraps FragPipe's PercolatorOutputToPepXML converter.

Java method signature (verified against FragPipe-GUI src):
    percolatorToPepXML(pin, basename, target_psms, decoy_psms,
                       outBasename, DIA_DDA, minProb,
                       lcmsPath /* slot 7 */, updatedFastaPath /* slot 8, optional */)

Slot 7 is the **mzML/mzXML path** (used to rewrite <base_name> in the
output pepXML), NOT the decoy prefix as one might guess from the name.
Slot 8 is an optional fasta path override for <search_database>.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service import checks
from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["percolator-to-pepxml"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    """Materialize the bundle the DAG runner forwards: msfragger's
    (.pepXML, .pin, .mzML) + percolator's full 4-file TSV set."""
    pep = tmp_path / "sample.pepXML"; pep.write_text("<msms_pipeline_analysis/>")
    pin = tmp_path / "sample.pin";    pin.write_text("Label\tScannr\t1\n")
    mz  = tmp_path / "sample.mzML";   mz.write_text("<mzML/>")
    tgt = tmp_path / "sample_percolator_target_psms.tsv"; tgt.write_text("h\n")
    dcy = tmp_path / "sample_percolator_decoy_psms.tsv";  dcy.write_text("h\n")
    tpep = tmp_path / "sample_percolator_target_peptides.tsv"; tpep.write_text("h\n")
    dpep = tmp_path / "sample_percolator_decoy_peptides.tsv";  dpep.write_text("h\n")
    return pep, pin, mz, tgt, dcy, tpep, dpep


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "percolator-to-pepxml" in TOOL_SPECS


class TestBuildCommand:
    def test_argv_invokes_java_with_class(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults(), (pep, pin, mz, tgt, dcy), tmp_path,
        )
        assert cmd[0] == "java"
        assert "-cp" in cmd
        assert "org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML" in cmd

    def test_uses_binary_path_as_java_when_set(self, tmp_path: Path) -> None:
        # default_binary is "java" itself for this spec (unlike the other
        # jar-based tools): the runner's registry override lands in
        # binary_path, not launcher_path.
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"binary_path": r"C:\Topdown\tools\jre\bin\java.exe"}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        assert cmd[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_dia_rank_pepxml_converts_under_the_run_name(self, tmp_path: Path) -> None:
        """A DIA search reports ranks as <run>_rank1..rankN.pepXML.

        FragPipe converts once, named after the run (its dry-run shows a single
        conversion for `<run>.pin` → `<run>`). Passing the rank as the basename
        made the converter index past the end of the spectrum list and die with
        IndexOutOfBounds.
        """
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        rank = pep.with_name(pep.name.replace(".pepXML", "_rank1.pepXML"))
        rank.write_text(pep.read_text())
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults(), (rank, pin, mz, tgt, dcy), tmp_path,
        )
        start = cmd.index("org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML")
        args = cmd[start + 1:]
        assert args[1] == str(pep.with_suffix("")), "basename must be the run"
        assert any(a.endswith(f"interact-{pep.with_suffix('').name}") for a in args)

    def test_positional_arg_order(self, tmp_path: Path) -> None:
        """Order matters: pin, basename, target_psms, decoy_psms, out_prefix,
        data_type, min_prob, lcmsPath, updatedFastaPath."""
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"data_type": "DDA", "min_prob": 0.0}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        start = cmd.index("org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML")
        args = cmd[start + 1:]
        assert args[0] == str(pin)
        assert args[1] == str(pep.with_suffix(""))
        assert args[2] == str(tgt)
        assert args[3] == str(dcy)
        assert args[4] == str(tmp_path / f"interact-{pep.stem}")
        assert args[5] == "DDA"
        assert args[6] == "0.0"
        # Slot 7 = lcmsPath (NOT decoy prefix).
        assert args[7] == str(mz)
        # Slot 8 = optional updated_fasta_path (default empty).
        assert args[8] == ""

    def test_updated_fasta_path_propagates(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        fa = tmp_path / "decoy.fas"; fa.write_text(">x\nM\n")
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"updated_fasta_path": str(fa)}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        start = cmd.index("org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML")
        args = cmd[start + 1:]
        assert args[8] == str(fa)

    def test_picks_files_from_mixed_bundle(self, tmp_path: Path) -> None:
        """Order in inputs[] is arbitrary — the spec must pick by suffix/name."""
        pep, pin, mz, tgt, dcy, tpep, dpep = _seed_inputs(tmp_path)
        bundle = (tpep, dpep, dcy, mz, pep, tgt, pin)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults(), bundle, tmp_path,
        )
        start = cmd.index("org.nesvilab.fragpipe.tools.percolator.PercolatorOutputToPepXML")
        args = cmd[start + 1:]
        assert args[0] == str(pin)
        assert args[2] == str(tgt)
        assert args[3] == str(dcy)
        assert args[7] == str(mz)
        # peptides files must not appear anywhere in argv.
        assert str(tpep) not in args
        assert str(dpep) not in args

    def test_jar_path_overrideable(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"jar_path": "/tmp/custom.jar"}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        cp_idx = cmd.index("-cp")
        assert cmd[cp_idx + 1] == "/tmp/custom.jar"

    def test_dia_mode_propagates(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"data_type": "DIA"}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        assert "DIA" in cmd

    def test_min_prob_propagates(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        cmd = TOOL_SPECS["percolator-to-pepxml"].build_command(
            _defaults({"min_prob": 0.5}),
            (pep, pin, mz, tgt, dcy), tmp_path,
        )
        assert "0.5" in cmd


class TestValidateInputs:
    def test_missing_pin_rejected(self, tmp_path: Path) -> None:
        pep, _, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match=r"\.pin"):
            checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], (pep, mz, tgt, dcy), _defaults())

    def test_missing_pepxml_rejected(self, tmp_path: Path) -> None:
        _, pin, mz, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match=r"\.pepXML"):
            checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], (pin, mz, tgt, dcy), _defaults())

    def test_missing_mzml_rejected(self, tmp_path: Path) -> None:
        pep, pin, _, tgt, dcy, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match=r"mzML"):
            checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], (pep, pin, tgt, dcy), _defaults())

    def test_missing_target_psms_rejected(self, tmp_path: Path) -> None:
        pep, pin, mz, _, dcy, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="target_psms"):
            checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], (pep, pin, mz, dcy), _defaults())

    def test_missing_decoy_psms_rejected(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, _, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="decoy_psms"):
            checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], (pep, pin, mz, tgt), _defaults())

    def test_passes_full_bundle(self, tmp_path: Path) -> None:
        pep, pin, mz, tgt, dcy, tpep, dpep = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["percolator-to-pepxml"], 
            (pep, pin, mz, tgt, dcy, tpep, dpep), _defaults(),
        )


