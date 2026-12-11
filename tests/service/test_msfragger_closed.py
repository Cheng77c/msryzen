"""MSFragger-closed spec — builder, params rendering, validators.

Companion to docs/design/msfragger-integration.md §3.2. Covers:
- build_command writes fragger.params + returns java -jar invocation
- The rendered fragger.params contains the expected keys with sensible
  defaults (closed search: narrow precursor window, mass_offsets=0,
  labile_search_mode=off, data_type=0)
- TMT label propagates to add_K_lysine + add_Nterm_peptide
- validate_inputs rejects non-mzML inputs and missing FASTA
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.packs.msfragger.test_wrapper import load_wrapper_module
from topdown_agent.service import checks
from topdown_agent.service.executors import script as wrapper_exec
from topdown_agent.service.models import (
    InputError,
    MultiParentPolicy,
    ParamError,
)
from topdown_agent.service.specs import TOOL_SPECS

pytestmark = pytest.mark.usefixtures("roomy_host_memory")


def _defaults(overrides: dict | None = None) -> dict:
    """Build a baseline params dict matching MSFRAGGER_CLOSED_PARAMS defaults."""
    base = {
        name: pd.default for name, pd in TOOL_SPECS["msfragger-closed"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


class TestSpecRegistration:
    def test_registered_in_tool_specs(self) -> None:
        assert "msfragger-closed" in TOOL_SPECS

    def test_default_policy_is_single(self) -> None:
        # SINGLE: one mzML at a time; future merge tools (ionquant) declare OPTIONAL.
        assert TOOL_SPECS["msfragger-closed"].multi_parent == MultiParentPolicy.SINGLE

    def test_supported_extensions(self) -> None:
        assert ".mzML" in TOOL_SPECS["msfragger-closed"].supported_input_extensions

    def test_expected_outputs(self) -> None:
        # pepXML and pin are the two artifact types every downstream
        # (Percolator / Philosopher / MSBooster) needs.
        assert "*.pepXML" in TOOL_SPECS["msfragger-closed"].expected_output_patterns
        assert "*.pin" in TOOL_SPECS["msfragger-closed"].expected_output_patterns

    def test_search_inputs_are_staged_into_node_dir(self) -> None:
        spec = TOOL_SPECS["msfragger-closed"]
        assert spec.copy_reason == "writes_beside_inputs"
        assert not hasattr(spec, "stage_all_inputs")
        assert not hasattr(spec, "copy_staged_inputs")


class TestParamsRendering:
    def test_closed_search_signature(self) -> None:
        text = load_wrapper_module().render_params(_defaults(), db="/db.fasta", threads=4)
        # Closed-search means narrow precursor window + no mass offsets + DDA.
        assert "precursor_mass_lower = -20" in text
        assert "precursor_mass_upper = 20" in text
        assert "precursor_mass_units = 1" in text  # 1 = ppm
        assert "mass_offsets = 0" in text
        assert "labile_search_mode = off" in text
        assert "data_type = 0" in text

    def test_database_and_threads(self) -> None:
        text = load_wrapper_module().render_params(_defaults(), db="/db.fasta", threads=16)
        assert "database_name = /db.fasta" in text
        assert "num_threads = 16" in text

    def test_default_variable_mods(self) -> None:
        text = load_wrapper_module().render_params(_defaults(), db="/db.fasta", threads=4)
        # Met oxidation + N-term acetylation are common defaults.
        assert "variable_mod_01 = 15.9949 M 3" in text
        assert "variable_mod_02 = 42.0106 [^ 1" in text

    def test_carbamidomethyl_fixed_default(self) -> None:
        text = load_wrapper_module().render_params(_defaults(), db="/db.fasta", threads=4)
        assert "add_C_cysteine = 57.02146" in text

    def test_tmt_label_propagates_to_K_and_nterm(self) -> None:
        # TMT-6/10/11plex monoisotopic = 229.16293
        text = load_wrapper_module().render_params(
            _defaults({"tmt_label_mass": 229.16293}), db="/db.fasta", threads=4
        )
        assert "add_K_lysine = 229.16293" in text
        assert "add_Nterm_peptide = 229.16293" in text

    def test_lfq_mode_omits_tmt_lines(self) -> None:
        text = load_wrapper_module().render_params(_defaults(), db="/db.fasta", threads=4)
        assert "add_K_lysine" not in text
        assert "add_Nterm_peptide" not in text

    def test_custom_tolerance_overrides_default(self) -> None:
        text = load_wrapper_module().render_params(
            _defaults({"precursor_tolerance_ppm": 50.0, "fragment_tolerance_ppm": 30.0}),
            db="/db.fasta",
            threads=4,
        )
        assert "precursor_mass_lower = -50.0" in text
        assert "precursor_mass_upper = 50.0" in text
        assert "fragment_mass_tolerance = 30.0" in text

    def test_open_search_true_tolerance_stays_ppm(self) -> None:
        text = load_wrapper_module().render_params(
            _defaults({
                "precursor_mass_lower_da": -200.0,
                "precursor_mass_upper_da": 4000.0,
            }),
            db="/db.fasta",
            threads=4,
        )
        assert "precursor_mass_units = 0" in text
        assert "precursor_mass_upper = 4000.0" in text
        assert "precursor_true_tolerance = 20.0" in text

    def test_decoy_prefix_round_trip(self) -> None:
        text = load_wrapper_module().render_params(
            _defaults({"decoy_prefix": "DECOY_"}), db="/db.fasta", threads=4
        )
        assert "decoy_prefix = DECOY_" in text


class TestBuildCommand:
    def test_emits_java_jar_invocation(self, tmp_path: Path) -> None:
        # Create a real fasta path so validate_inputs upstream would pass.
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nMSEQ\n")
        params = _defaults({
            "binary_path": "/opt/msfragger.jar", "database_path": str(fasta),
            "ram_gb": 16, "_workspace_root": str(tmp_path),
        })
        mzml = tmp_path / "sample.mzML"
        mzml.write_text("")
        res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], params, (mzml,), tmp_path)
        cmd = res.inner_argv

        assert cmd[0] == "java"
        assert "-Xmx16G" in cmd
        assert "-jar" in cmd
        assert "/opt/msfragger.jar" in cmd
        # Params file path must come before mzML inputs.
        params_file_idx = next(i for i, c in enumerate(cmd) if c.endswith("fragger.params"))
        mzml_idx = cmd.index(str(mzml))
        assert params_file_idx < mzml_idx

    def test_uses_launcher_path_as_java_when_set(self, tmp_path: Path) -> None:
        # desk-S7 (Windows): the runner injects launcher_path from
        # tool_service.windows.toml's [tools.msfragger-closed].launcher (the
        # bundled JRE) since there is no `java` on PATH there.
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nMSEQ\n")
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        params = _defaults({
            "binary_path": "/opt/msfragger.jar", "database_path": str(fasta),
            "launcher_path": r"C:\Topdown\tools\jre\bin\java.exe",
            "_workspace_root": str(tmp_path),
        })
        res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], params, (mzml,), tmp_path)
        assert res.inner_argv[0] == r"C:\Topdown\tools\jre\bin\java.exe"

    def test_writes_fragger_params_file(self, tmp_path: Path) -> None:
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nM\n")
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        params = _defaults({
            "binary_path": "/jar", "database_path": str(fasta), "_workspace_root": str(tmp_path),
        })
        res = wrapper_exec.dry_run(TOOL_SPECS["msfragger-closed"], params, (mzml,), tmp_path)
        assert "database_name" in res.files["fragger.params"]


class TestValidateInputs:
    def test_rejects_non_mzml(self, tmp_path: Path) -> None:
        bad = tmp_path / "spectra.txt"
        bad.write_text("")
        params = _defaults({"database_path": str(tmp_path / "db.fasta")})
        (tmp_path / "db.fasta").write_text(">x\nM\n")
        with pytest.raises(InputError, match="mzML"):
            checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (bad,), params)

    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        params = _defaults({"database_path": str(tmp_path / "nonexistent.fasta")})
        with pytest.raises(ParamError, match="database_path"):
            checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mzml,), params)

    def test_passes_with_valid_inputs(self, tmp_path: Path) -> None:
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        fasta = tmp_path / "db.fasta"
        # target+decoy DB (Philosopher tags decoys >rev_) — closed search needs it.
        fasta.write_text(">x\nMSEQ\n>rev_x\nQESM\n")
        params = _defaults({"database_path": str(fasta)})
        # No exception = OK
        checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mzml,), params)

    def test_rejects_target_only_database(self, tmp_path: Path) -> None:
        # Regression (H2): a target-only FASTA makes MSFragger emit 0 decoys and
        # silently corrupts downstream FDR. Must be rejected at submit.
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        fasta = tmp_path / "target_only.fasta"
        fasta.write_text(">sp|P1|X\nMSEQENCE\n>sp|P2|Y\nKKREDES\n")
        params = _defaults({"database_path": str(fasta)})
        with pytest.raises(ParamError, match="no decoy sequences"):
            checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mzml,), params)

    def test_target_only_ok_with_custom_decoy_prefix(self, tmp_path: Path) -> None:
        # decoy_prefix param is honored: a DB tagged with a custom prefix passes.
        mzml = tmp_path / "s.mzML"
        mzml.write_text("")
        fasta = tmp_path / "db.fasta"
        fasta.write_text(">x\nMSEQ\n>DECOY_x\nQESM\n")
        params = _defaults({"database_path": str(fasta), "decoy_prefix": "DECOY_"})
        checks.validate_inputs(TOOL_SPECS["msfragger-closed"], (mzml,), params)


