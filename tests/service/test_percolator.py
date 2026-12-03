"""Percolator spec — builder, validators, output parsing.

Companion to docs/design/msfragger-integration.md §3.3. Covers:
- build_command renders the canonical CLI invocation with all expected
  result-file flags + threading/seed args
- only_psms toggles peptide-level output flags
- picked_protein_fasta enables protein-level FDR plumbing
- validate_inputs rejects non-pin inputs and wrong arity
"""

from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import InputError
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["percolator"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


class TestSpecRegistration:
    def test_registered_in_tool_specs(self) -> None:
        assert "percolator" in TOOL_SPECS

    def test_default_policy_single(self) -> None:
        # SINGLE: one pin per run. Multi-pin merge would be a separate tool.
        from topdown_agent.service.models import MultiParentPolicy
        assert TOOL_SPECS["percolator"].multi_parent == MultiParentPolicy.SINGLE

    def test_supported_extensions(self) -> None:
        assert ".pin" in TOOL_SPECS["percolator"].supported_input_extensions

    def test_expected_outputs(self) -> None:
        # One target/decoy pair either way: only_psms picks the level those two
        # files are written at, not how many there are (mirrors FragPipe).
        # The protein tables appear only with picked_protein_fasta; they are
        # declared so they get claimed, never required.
        assert TOOL_SPECS["percolator"].expected_output_patterns == (
            "target_psms.tsv", "decoy_psms.tsv",
            "psm_level_target.tsv", "psm_level_decoy.tsv",
            "target_proteins.tsv", "decoy_proteins.tsv")


class TestBuildCommand:
    def test_canonical_invocation(self, tmp_path: Path) -> None:
        pin = tmp_path / "sample.pin"
        pin.write_text("Label\tScannr\n")
        cmd = TOOL_SPECS["percolator"].build_command(_defaults(), (pin,), tmp_path)
        assert cmd[0].endswith("percolator")
        # pin must be the last positional argument so flags don't swallow it.
        assert cmd[-1] == str(pin)
        # Core flags present.
        assert "--testFDR" in cmd
        assert "--trainFDR" in cmd
        assert "--num-threads" in cmd
        assert "--seed" in cmd
        # Result level follows only_psms (default False → peptide level), but the
        # filenames don't — see test_result_files_keep_one_name_at_either_level.
        assert "--results-peptides" in cmd
        assert "--decoy-results-peptides" in cmd
        assert "--weights" in cmd

    def test_threads_and_fdr_propagate(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        cmd = TOOL_SPECS["percolator"].build_command(
            _defaults({"threads": 16, "test_fdr": 0.05, "train_fdr": 0.02}),
            (pin,),
            tmp_path,
        )
        assert "16" in cmd
        # Floats stringified with the locale-independent default.
        assert "0.05" in cmd
        assert "0.02" in cmd

    def test_peptide_outputs_by_default(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        cmd = TOOL_SPECS["percolator"].build_command(_defaults(), (pin,), tmp_path)
        assert "--results-peptides" in cmd
        assert "--decoy-results-peptides" in cmd
        # the PSM-level tables go to their own files; target_psms.tsv stays peptide-level
        assert cmd[cmd.index("--results-psms") + 1].endswith("psm_level_target.tsv")
        assert cmd[cmd.index("--results-peptides") + 1].endswith("target_psms.tsv")

    def test_only_psms_suppresses_peptide_outputs(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        cmd = TOOL_SPECS["percolator"].build_command(
            _defaults({"only_psms": True}), (pin,), tmp_path
        )
        assert "--only-psms" in cmd
        assert "--results-psms" in cmd
        assert "--results-peptides" not in cmd
        assert "--decoy-results-peptides" not in cmd

    def test_result_files_keep_one_name_at_either_level(self, tmp_path: Path) -> None:
        """FragPipe writes both levels to the same two filenames; so do we.

        Downstream (percolator-to-pepxml) picks its inputs up by name, so if the
        peptide-level branch wrote different names it would silently fall back to
        whatever PSM-level file happened to be around.
        """
        pin = tmp_path / "s.pin"
        pin.write_text("")
        psms = TOOL_SPECS["percolator"].build_command(
            _defaults({"only_psms": True}), (pin,), tmp_path)
        peptides = TOOL_SPECS["percolator"].build_command(
            _defaults({"only_psms": False}), (pin,), tmp_path)
        target = str(tmp_path / "target_psms.tsv")
        decoy = str(tmp_path / "decoy_psms.tsv")
        assert psms[psms.index("--results-psms") + 1] == target
        assert peptides[peptides.index("--results-peptides") + 1] == target
        assert psms[psms.index("--decoy-results-psms") + 1] == decoy
        assert peptides[peptides.index("--decoy-results-peptides") + 1] == decoy

    def test_post_processing_tdc_flag(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        cmd = TOOL_SPECS["percolator"].build_command(
            _defaults({"post_processing_tdc": True}), (pin,), tmp_path
        )
        assert "--post-processing-tdc" in cmd

    def test_picked_protein_mode(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        fasta = tmp_path / "db.fasta"
        cmd = TOOL_SPECS["percolator"].build_command(
            _defaults({
                "picked_protein_fasta": str(fasta),
                "decoy_prefix": "rev_",
            }),
            (pin,),
            tmp_path,
        )
        assert "--picked-protein" in cmd
        assert str(fasta) in cmd
        assert "--protein-decoy-pattern" in cmd
        assert "rev_" in cmd
        assert "--results-proteins" in cmd

    def test_picked_protein_off_by_default(self, tmp_path: Path) -> None:
        pin = tmp_path / "s.pin"
        pin.write_text("")
        cmd = TOOL_SPECS["percolator"].build_command(_defaults(), (pin,), tmp_path)
        assert "--picked-protein" not in cmd
        assert "--results-proteins" not in cmd


class TestValidateInputs:
    def test_rejects_non_pin(self, tmp_path: Path) -> None:
        bad = tmp_path / "psms.csv"
        bad.write_text("")
        with pytest.raises(InputError, match="pin"):
            checks.validate_inputs(TOOL_SPECS["percolator"], (bad,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "ghost.pin"
        with pytest.raises(InputError):
            checks.validate_inputs(TOOL_SPECS["percolator"], (missing,), _defaults())

    def test_rejects_wrong_arity(self, tmp_path: Path) -> None:
        a = tmp_path / "a.pin"
        b = tmp_path / "b.pin"
        a.write_text("")
        b.write_text("")
        with pytest.raises(InputError, match="exactly one"):
            checks.validate_inputs(TOOL_SPECS["percolator"], (a, b), _defaults())

    def test_passes_with_valid_input(self, tmp_path: Path) -> None:
        pin = tmp_path / "ok.pin"
        pin.write_text("Label\tScannr\n")
        # No exception = OK.
        checks.validate_inputs(TOOL_SPECS["percolator"], (pin,), _defaults())


