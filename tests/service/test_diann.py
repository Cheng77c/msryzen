"""DIA-NN — library-based DIA search/quant.

DIA-NN replaces the msfragger→percolator→philosopher chain for DIA
workflows. Inputs: 1+ mzML/mzXML/.d + required `library_path` param +
optional `fasta_path` param. Output: report.tsv + report.*_matrix.tsv.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ParamError,
)
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["diann"].param_defs.items()
        if pd.default is not None and pd.default != ""
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path, n_mzml: int = 1) -> tuple[list[Path], Path]:
    mzmls = []
    for i in range(n_mzml):
        mz = tmp_path / f"sample_{i:02d}.mzML"; mz.write_text("<mzML/>")
        mzmls.append(mz)
    # Realistic transition-library header: DIA-NN libraries carry a fragment m/z
    # column (ProductMz) — that column is what distinguishes a real library from
    # a peptide/PSM report and what the submit-time content sniff requires.
    lib = tmp_path / "library.tsv"
    lib.write_text("ModifiedPeptide\tPrecursorMz\tProductMz\tLibraryIntensity\n")
    return mzmls, lib


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "diann" in TOOL_SPECS

    def test_multi_parent_optional(self) -> None:
        assert TOOL_SPECS["diann"].multi_parent == MultiParentPolicy.OPTIONAL


class TestBuildCommand:
    def test_argv_starts_with_diann_binary(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib)}), tuple(mzmls), out,
        )
        assert cmd[0].endswith("diann-1.8.1.8")

    def test_f_flag_per_mzml(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path, n_mzml=3)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib)}), tuple(mzmls), out,
        )
        f_count = sum(1 for a in cmd if a == "--f")
        assert f_count == 3
        for mz in mzmls:
            assert str(mz) in cmd

    def test_lib_and_out_present(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib)}), tuple(mzmls), out,
        )
        lib_idx = cmd.index("--lib"); assert cmd[lib_idx + 1] == str(lib)
        out_idx = cmd.index("--out"); assert cmd[out_idx + 1] == str(out / "report.tsv")

    def test_qvalues_propagate(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({
                "library_path": str(lib),
                "precursor_qvalue": 0.05,
                "protein_qvalue": 0.02,
            }),
            tuple(mzmls), out,
        )
        idx = cmd.index("--qvalue");        assert cmd[idx + 1] == "0.05"
        idx = cmd.index("--matrix-qvalue"); assert cmd[idx + 1] == "0.02"

    def test_matrices_flag_default_on(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib)}), tuple(mzmls), out,
        )
        assert "--matrices" in cmd

    def test_mbr_opt_in(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib), "mbr": True}),
            tuple(mzmls), out,
        )
        assert "--reanalyse" in cmd

    def test_fasta_included_when_set(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        fa = tmp_path / "x.fasta"; fa.write_text(">x\nM\n")
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib), "fasta_path": str(fa)}),
            tuple(mzmls), out,
        )
        idx = cmd.index("--fasta"); assert cmd[idx + 1] == str(fa)

    def test_no_protein_inference(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({"library_path": str(lib), "no_protein_inference": True}),
            tuple(mzmls), out,
        )
        assert "--no-prot-inf" in cmd

    def test_extra_cmdline_split(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["diann"].build_command(
            _defaults({
                "library_path": str(lib),
                "extra_cmdline": "--smart-profiling --gen-spec-lib",
            }),
            tuple(mzmls), out,
        )
        assert "--smart-profiling" in cmd
        assert "--gen-spec-lib" in cmd

    def test_missing_library_rejected(self, tmp_path: Path) -> None:
        mzmls, _ = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="library_path"):
            TOOL_SPECS["diann"].build_command(_defaults(), tuple(mzmls), out)

    def test_no_mzml_rejected(self, tmp_path: Path) -> None:
        _, lib = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        with pytest.raises(InputError, match="spectra input"):
            TOOL_SPECS["diann"].build_command(
                _defaults({"library_path": str(lib)}), (), out,
            )


class TestValidateInputs:
    def test_accepts_one_mzml(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["diann"], 
            tuple(mzmls), _defaults({"library_path": str(lib)}),
        )

    def test_accepts_many_mzmls(self, tmp_path: Path) -> None:
        mzmls, lib = _seed_inputs(tmp_path, n_mzml=4)
        checks.validate_inputs(TOOL_SPECS["diann"], 
            tuple(mzmls), _defaults({"library_path": str(lib)}),
        )

    def test_rejects_empty(self, tmp_path: Path) -> None:
        _, lib = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="at least one"):
            checks.validate_inputs(TOOL_SPECS["diann"], (), _defaults({"library_path": str(lib)}))

    def test_rejects_non_mzml(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("")
        _, lib = _seed_inputs(tmp_path)
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["diann"], 
                (bad,), _defaults({"library_path": str(lib)}),
            )

    def test_rejects_missing_library(self, tmp_path: Path) -> None:
        mzmls, _ = _seed_inputs(tmp_path)
        with pytest.raises(ParamError, match="library_path"):
            checks.validate_inputs(TOOL_SPECS["diann"], tuple(mzmls), _defaults())

    def test_rejects_nonexistent_library(self, tmp_path: Path) -> None:
        mzmls, _ = _seed_inputs(tmp_path)
        with pytest.raises(ParamError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["diann"], 
                tuple(mzmls),
                _defaults({"library_path": str(tmp_path / "ghost.tsv")}),
            )

    def test_report_library_param_remains_eligible(self, tmp_path: Path) -> None:
        # DEC-324: uncertain schemas are left for the engine to interpret.
        mzmls, _ = _seed_inputs(tmp_path)
        fake = tmp_path / "spectral_library.tsv"
        fake.write_text(
            "Peptide Sequence\tPrev AA\tNext AA\tCharges\tProtein\t"
            "search Spectral Count\tsearch Intensity\n"
        )
        checks.validate_inputs(TOOL_SPECS["diann"], 
            tuple(mzmls), _defaults({"library_path": str(fake)}),
        )

    def test_report_library_input_remains_eligible(self, tmp_path: Path) -> None:
        # Same schema check on the hybrid-topology path (library*.tsv wired in
        # as an input rather than passed as a param).
        mzmls, _ = _seed_inputs(tmp_path)
        fake = tmp_path / "library.tsv"
        fake.write_text("Peptide Sequence\tCharges\tProtein\n")
        checks.validate_inputs(TOOL_SPECS["diann"], 
            (*mzmls, fake), _defaults(),
        )

    def test_unrecognized_speclib_remains_eligible(self, tmp_path: Path) -> None:
        # A suffix alone does not establish a readable library format.
        mzmls, _ = _seed_inputs(tmp_path)
        speclib = tmp_path / "lib.speclib"
        speclib.write_bytes(b"\x00\x01binary-diann-library\x00")
        checks.validate_inputs(TOOL_SPECS["diann"], 
            tuple(mzmls), _defaults({"library_path": str(speclib)}),
        )


