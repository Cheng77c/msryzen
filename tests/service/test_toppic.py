"""TopPIC — top-down proteoform identification against a FASTA database.

inputs[0] = .msalign spectrum file (PRIMARY), inputs[1] = .fasta (EXTERNAL),
inputs[2] = optional TopFD .feature file. The binary is invoked positionally as
``toppic [flags] <database.fasta> <spectrum.msalign>`` (note: fasta BEFORE
msalign). Outputs are named after the msalign stem (e.g. ``<stem>_toppic_prsm.tsv``).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.runtime.models import InputSpec, InputType
from topdown_agent.service import checks
from topdown_agent.service.execution.staging_io import _prepare_inputs
from topdown_agent.service.specs import TOOL_SPECS


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["toppic"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


_MSALIGN_BLOCK = (
    "BEGIN IONS\n"
    "ID=0\n"
    "SCANS=1\n"
    "PRECURSOR_MASS=1000.5\n"
    "100.0 200.0 1\n"
    "END IONS\n"
)


def _seed_inputs(tmp_path: Path, *, with_feature: bool = True) -> tuple[Path, Path]:
    """Return (msalign, fasta). Also drops a sibling .feature unless suppressed."""
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    msalign = raw_dir / "sample_ms2.msalign"
    msalign.write_text(_MSALIGN_BLOCK)
    if with_feature:
        (raw_dir / "sample_ms2.feature").write_text("Sample_ID\tID\n0\t0\n")
    fasta = tmp_path / "db.fasta"
    fasta.write_text(">prot1\nMKAILVADE\n")
    return msalign, fasta


def _prsm_tsv(rows: list[str]) -> str:
    header = "Data file name\tPrsm ID\tProtein accession\tE-value\n"
    return header + "".join(rows)


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "toppic" in TOOL_SPECS
        assert TOOL_SPECS["toppic"] is TOOL_SPECS["toppic"]

    def test_declares_optional_topfd_feature_input(self) -> None:
        assert ".feature" in TOOL_SPECS["toppic"].supported_input_extensions

    def test_stages_fasta_as_symlink_for_step_dir_index_creation(
        self, tmp_path: Path,
    ) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        fasta.chmod(0o444)
        output = tmp_path / "out"
        output.mkdir()
        prepared, _ = _prepare_inputs(
            TOOL_SPECS["toppic"],
            (
                InputSpec(
                    path=str(msalign), input_type=InputType.PRIMARY, name=msalign.name,
                ),
                InputSpec(
                    path=str(fasta), input_type=InputType.EXTERNAL, name="fasta",
                ),
            ),
            output,
        )

        staged_msalign, staged_fasta = prepared
        assert staged_msalign.parent == output
        assert staged_fasta.parent == output
        assert staged_fasta.is_symlink() and staged_fasta.samefile(fasta)
        assert staged_fasta.read_text() == fasta.read_text()
        staged_fasta.with_name(staged_fasta.name + "_idx").mkdir()
        assert not (fasta.parent / f"{fasta.name}_idx").exists()


    def test_fasta_after_the_feature_file_is_staged_too(self, tmp_path: Path) -> None:
        # desk-S6: a DAG hands TopPIC (msalign, feature, fasta) — TopFD's two
        # products, then the database. Staging by position (0, 1) left the FASTA
        # where it was: TopPIC then wrote `<db>_idx` into the customer's data
        # folder, and on Windows a FASTA under a non-ASCII path ("Topdown 工作区")
        # reached the MinGW build as an absolute path it cannot decode.
        msalign, fasta = _seed_inputs(tmp_path)
        feature = msalign.with_name("sample_ms2.feature")
        output = tmp_path / "out"
        output.mkdir()
        prepared, _ = _prepare_inputs(
            TOOL_SPECS["toppic"],
            (
                InputSpec(path=str(msalign), input_type=InputType.PRIMARY, name=msalign.name),
                InputSpec(path=str(feature), input_type=InputType.PRIMARY, name=feature.name),
                InputSpec(path=str(fasta), input_type=InputType.EXTERNAL, name="fasta"),
            ),
            output,
        )
        assert [p.parent for p in prepared] == [output] * 3
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), tuple(prepared), output)
        assert cmd[-2:] == ["db.fasta", "sample_ms2.msalign"]


class TestBuildCommand:
    def test_binary_first_and_positional_order_fasta_then_msalign(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), (msalign, fasta), out)
        # binary_path is not a param_def → defaults to "toppic"
        assert cmd[0] == "toppic"
        # toppic [flags] <database.fasta> <spectrum.msalign>
        assert cmd[-2] == str(fasta)
        assert cmd[-1] == str(msalign)

    def test_inputs_staged_in_cwd_are_passed_by_bare_name(self, tmp_path: Path) -> None:
        # TopPIC 1.8.1 rejects long absolute paths ("path is too long!"); a job
        # directory alone is ~170 characters. The runner's cwd is output_dir.
        # Two 60-character levels keep the path long here yet under Windows'
        # MAX_PATH (260), which the test machine's temp directory would exceed.
        out = tmp_path / ("d" * 60) / ("e" * 60); out.mkdir(parents=True)
        msalign = out / "sample_ms2.msalign"; msalign.write_text("BEGIN IONS\nEND IONS\n")
        fasta = out / "db.fasta"; fasta.write_text(">p\nMK\n")
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), (msalign, fasta), out)
        assert cmd[-2:] == ["db.fasta", "sample_ms2.msalign"]

    @pytest.mark.parametrize("value", ["0", "none", "/no/such/file.txt"])
    def test_invalid_fixed_mod_is_rejected_before_the_run(self, tmp_path: Path, value: str) -> None:
        # TopPIC reads anything but C57/C58 as a file name and dies at runtime.
        msalign, fasta = _seed_inputs(tmp_path)
        with pytest.raises(ValueError, match="fixed_mod"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), {**_defaults(), "fixed_mod": value})

    def test_malformed_variable_ptm_file_is_rejected_before_the_run(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        ptm = tmp_path / "ptm.txt"; ptm.write_text("42.010565 Acetylation K\n")
        # Layouts the agent actually wrote, then the one TopPIC 1.8.1 accepts.
        for bad in ("42.010565 Acetylation K", "Acetylation,42.010565,K,,", "Phospho,79.966331,21,STY,any"):
            ptm.write_text(bad + "\n")
            with pytest.raises(ValueError, match="name,mass,residues,position,unimod_id"):
                checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), {**_defaults(),
                                                                        "variable_ptm_file_name": str(ptm)})
        ptm.write_text("# comment\nPhospho,79.966331,STY,any,21\nAcetyl,42.010565,K,N-term,1\n")
        checks.validate_inputs(TOOL_SPECS["toppic"],
            (msalign, fasta), {**_defaults(), "variable_ptm_file_name": str(ptm)})

    def test_empty_string_params_are_left_out(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(
            {**_defaults(), "fixed_mod": "", "variable_ptm_file_name": ""}, (msalign, fasta), out)
        assert "-f" not in cmd and "-b" not in cmd

    def test_positional_inputs_are_resolved_by_extension(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), (fasta, msalign), out)
        assert cmd[-2] == str(fasta)
        assert cmd[-1] == str(msalign)

    def test_binary_path_override(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(
            _defaults({"binary_path": "/usr/bin/toppic"}), (msalign, fasta), out,
        )
        assert cmd[0] == "/usr/bin/toppic"

    def test_default_value_flags_present(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(_defaults({"threads": 4}), (msalign, fasta), out)
        # activation default FILE → -a FILE; explicit threads 4 → -u 4
        assert "-a" in cmd and cmd[cmd.index("-a") + 1] == "FILE"
        assert "-u" in cmd and cmd[cmd.index("-u") + 1] == "4"

    def test_value_flag_mapping(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(
            _defaults({
                "fixed_mod": "C57",
                "mass_error_tolerance": 10.0,
                "spectrum_cutoff_type": "FDR",
                "spectrum_cutoff_value": 0.01,
            }),
            (msalign, fasta), out,
        )
        assert cmd[cmd.index("-f") + 1] == "C57"
        # whole-number float coerced to int, no trailing ".0"
        assert cmd[cmd.index("-e") + 1] == "10"
        assert cmd[cmd.index("-t") + 1] == "FDR"
        # non-integer float keeps its decimal form
        assert cmd[cmd.index("-v") + 1] == "0.01"

    def test_none_valued_param_omitted(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), (msalign, fasta), out)
        # mass_error_tolerance default is None → no -e flag emitted
        assert "-e" not in cmd
        # fixed_mod default is None → no -f flag emitted
        assert "-f" not in cmd

    def test_boolean_flags(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(
            _defaults({"decoy": True, "lookup_table": True}), (msalign, fasta), out,
        )
        assert "-d" in cmd
        assert "-l" in cmd
        # boolean flags take no value argument
        assert cmd[cmd.index("-d") + 1] != "True"

    def test_boolean_flags_false_omitted(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(_defaults(), (msalign, fasta), out)
        # all bool defaults are False → none of their flags present
        for flag in ("-d", "-A", "-l", "-x", "-g", "-k", "-K"):
            assert flag not in cmd

    def test_combined_file_name(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["toppic"].build_command(
            _defaults({"combined_file_name": "merged"}), (msalign, fasta), out,
        )
        assert cmd[cmd.index("-c") + 1] == "merged"

    def test_flashdeconv_msalign_forces_no_topfd_feature(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"; raw_dir.mkdir()
        msalign = raw_dir / "fd_ms2.msalign"
        msalign.write_text("#FLASHDeconv generated msalign file\n" + _MSALIGN_BLOCK)
        fasta = tmp_path / "db.fasta"; fasta.write_text(">p\nMK\n")
        out = tmp_path / "out"; out.mkdir()
        params = _defaults()
        cmd = TOOL_SPECS["toppic"].build_command(params, (msalign, fasta), out)
        # -x flag is forced and the caller's dict is mutated
        assert "-x" in cmd
        assert params["no_topfd_feature"] is True


class TestValidateInputs:
    def test_accepts_two_inputs(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), _defaults())

    def test_accepts_three_inputs(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        feature = msalign.with_suffix(".feature")
        checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta, feature), _defaults())

    def test_rejects_wrong_input_count(self, tmp_path: Path) -> None:
        msalign, _ = _seed_inputs(tmp_path)
        with pytest.raises(ValueError, match="2 or 3 inputs"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign,), _defaults())

    def test_rejects_missing_msalign(self, tmp_path: Path) -> None:
        _, fasta = _seed_inputs(tmp_path)
        missing = tmp_path / "nope.msalign"
        with pytest.raises(ValueError, match="msalign"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (missing, fasta), _defaults())

    def test_rejects_non_msalign_suffix(self, tmp_path: Path) -> None:
        _, fasta = _seed_inputs(tmp_path)
        wrong = tmp_path / "raw" / "spectrum.txt"
        wrong.write_text(_MSALIGN_BLOCK)
        with pytest.raises(ValueError, match="\\.msalign"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (wrong, fasta), _defaults())

    def test_rejects_msalign_without_ion_blocks(self, tmp_path: Path) -> None:
        _, fasta = _seed_inputs(tmp_path)
        empty = tmp_path / "raw" / "noblocks_ms2.msalign"
        empty.write_text("just some header text\nno ion blocks here\n")
        with pytest.raises(ValueError, match="BEGIN IONS"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (empty, fasta), _defaults())

    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        msalign, _ = _seed_inputs(tmp_path)
        missing_fasta = tmp_path / "absent.fasta"
        with pytest.raises(ValueError, match="FASTA"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, missing_fasta), _defaults())

    def test_rejects_feature_in_fasta_slot(self, tmp_path: Path) -> None:
        msalign, _ = _seed_inputs(tmp_path)
        feature = msalign.with_suffix(".feature")
        with pytest.raises(ValueError, match="FASTA"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, feature), _defaults())

    def test_rejects_missing_feature_sibling(self, tmp_path: Path) -> None:
        # no_topfd_feature stays False and msalign is NOT flashdeconv → a
        # sibling .feature is required next to the msalign.
        msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
        with pytest.raises(ValueError, match="TopFD feature file"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), _defaults())

    def test_missing_feature_ok_when_no_topfd_feature(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
        checks.validate_inputs(TOOL_SPECS["toppic"], 
            (msalign, fasta), _defaults({"no_topfd_feature": True}),
        )

    def test_missing_feature_ok_for_flashdeconv_msalign(self, tmp_path: Path) -> None:
        raw_dir = tmp_path / "raw"; raw_dir.mkdir()
        msalign = raw_dir / "fd_ms2.msalign"
        msalign.write_text("#FLASHDeconv generated msalign file\n" + _MSALIGN_BLOCK)
        fasta = tmp_path / "db.fasta"; fasta.write_text(">p\nMK\n")
        # no sibling .feature, no_topfd_feature default False — but FD sniff
        # auto-skips the feature requirement.
        checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta), _defaults())

    def test_rejects_explicit_feature_path_missing(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path, with_feature=False)
        missing_feature = tmp_path / "raw" / "elsewhere.feature"
        with pytest.raises(ValueError, match="feature file not found"):
            checks.validate_inputs(TOOL_SPECS["toppic"], (msalign, fasta, missing_feature), _defaults())

    def test_lookup_table_rejects_bad_tolerance(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        with pytest.raises(ValueError, match="lookup_table"):
            checks.validate_inputs(TOOL_SPECS["toppic"], 
                (msalign, fasta),
                _defaults({"lookup_table": True, "mass_error_tolerance": 12.0}),
            )

    def test_lookup_table_accepts_valid_tolerance(self, tmp_path: Path) -> None:
        msalign, fasta = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["toppic"], 
            (msalign, fasta),
            _defaults({"lookup_table": True, "mass_error_tolerance": 15.0}),
        )


class TestParseProgress:
    def test_matches_processing_line(self) -> None:
        prog = checks.parse_progress(TOOL_SPECS["toppic"], 
            "Processing spectrum - processing 42.5%", _defaults(), "2026-01-01T00:00:00Z", 12.0,
        )
        assert prog is not None
        assert prog.percent == 42.5
        assert prog.status == "running"

    def test_no_match_returns_none(self) -> None:
        prog = checks.parse_progress(TOOL_SPECS["toppic"], 
            "loading database from disk", _defaults(), "2026-01-01T00:00:00Z", 1.0,
        )
        assert prog is None




def test_decoy_param_description_says_how_to_enable_it() -> None:
    """DEC-051: decoy stays off by default, so the form text must say how to switch it on."""
    from topdown_agent.service.specs import TOOL_SPECS

    pd = TOOL_SPECS["toppic"].param_defs["decoy"]
    assert pd.default is False
    text = pd.description
    assert "off by default" in text and "FDR" in text and "decoy" in text.lower()
