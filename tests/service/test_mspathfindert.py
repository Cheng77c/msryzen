"""MSPathFinderT — Informed-Proteomics top-down database search.

Built command is a PRISM/.NET CLI invocation ([launcher] binary -i=… -d=…),
NOT java -jar: path-bearing flags use "key=value" form to dodge PRISM's
"/"-prefix quirk; boolean flags use "flag:true"/"flag:false". Inputs are
(spec[.pbf/.mzML/.raw], fasta[, optional feature .ms1ft/.csv/.msalign]).
validate_inputs raises plain ValueError (not InputError).

NB: _ip_launcher_prefix reads params["binary_path"] via subscript, so every
build_command test must supply binary_path explicitly (the service injects it
from default_binary at runtime — _defaults() does not, since binary_path has
no ParamDef in MSPATHFINDERT_PARAMS).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.claiming import known_runtime_failure
from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service.stepplan import StepPlan
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["mspathfindert"].param_defs.items()
        if pd.default is not None
    }
    # build_command needs binary_path (subscript access in _ip_launcher_prefix);
    # the service injects this from default_binary at runtime.
    base["binary_path"] = "/opt/InformedProteomics/MSPathFinderT.exe"
    if overrides:
        base.update(overrides)
    return base


def _seed_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    spec = tmp_path / "sample.pbf"; spec.write_bytes(b"\x00pbf\x00")
    fas = tmp_path / "db.fasta";    fas.write_text(">x\nMPEPTIDE\n")
    ft = tmp_path / "sample.ms1ft"; ft.write_text("MonoMass\n3000.0\n")
    return spec, fas, ft


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "mspathfindert" in TOOL_SPECS
        assert TOOL_SPECS["mspathfindert"] is TOOL_SPECS["mspathfindert"]

    def test_every_input_is_staged_together(self) -> None:
        # D160: spec/fasta/ms1ft must land in this node's own output_dir so
        # _build_mspathfindert_command has bare relative names to spell.
        spec = TOOL_SPECS["mspathfindert"]
        assert spec.copy_reason == "writes_beside_inputs"
        assert not hasattr(spec, "stage_all_inputs")
        assert not hasattr(spec, "copy_staged_inputs")

    def test_declares_every_input_its_validator_requires(self) -> None:
        """Regression: validate_inputs demands (spec, fasta[, ms1ft]), but the
        spec advertised spectra only — so dag_runner dropped ProMex's .ms1ft as
        unsupported and semantic_preflight rejected a workflow.fasta binding."""
        allowed = tuple(e.lower() for e in TOOL_SPECS["mspathfindert"].supported_input_extensions)
        for produced in ("run.pbf", "db.fasta", "run.ms1ft"):
            assert any(produced.lower().endswith(ext) for ext in allowed), produced

    def test_does_not_advertise_promex_csv_as_an_input(self) -> None:
        """ProMex emits a .csv beside the .ms1ft; accepting it here would let
        the edge filter hand the wrong artifact over as the feature file."""
        allowed = tuple(e.lower() for e in TOOL_SPECS["mspathfindert"].supported_input_extensions)
        assert ".csv" not in allowed

    def test_accepts_nonzero_exit_if_output_valid(self) -> None:
        # FDR-merge failure exits non-zero under wine but _IcTarget.tsv exists.
        assert TOOL_SPECS["mspathfindert"].accept_nonzero_exit_if_output_valid is True


class TestBuildCommand:
    def test_argv_starts_with_binary(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        assert cmd[0] == "/opt/InformedProteomics/MSPathFinderT.exe"

    def test_launcher_prefix_when_present(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"launcher_path": "/usr/bin/mono"}), (spec, fas, ft), out,
        )
        assert cmd[0] == "/usr/bin/mono"
        assert cmd[1] == "/opt/InformedProteomics/MSPathFinderT.exe"

    def test_path_flags_use_equals_form(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        # D160: these three are unstaged here (their parent != out), so they
        # stay absolute; -o is always "." — the node's own output_dir doubles
        # as the process cwd (Run.cwd=None), never an absolute path. See
        # test_ascii_staging_uses_bare_relative_names for the staged case,
        # which is the actual D160 fix.
        assert f"-i={spec}" in cmd
        assert f"-d={fas}" in cmd
        assert f"-FeatureFile={ft}" in cmd
        assert "-o=." in cmd

    def test_ascii_staging_uses_bare_relative_names(self, tmp_path: Path) -> None:
        # D160: MSPathFinderT.exe shares ProMex's InformedProteomics decode
        # crash on a non-ASCII absolute -i/-d/-o (the default Chinese
        # workspace). Once every input is staged into this node's own
        # output_dir (stage_all_inputs), the argv must spell each as a bare
        # relative name so it never carries an absolute path at all.
        out = tmp_path / "out"; out.mkdir()
        spec = out / "st 1.pbf"; spec.write_bytes(b"\x00pbf\x00")
        fas = out / "db.fasta"; fas.write_text(">x\nMPEPTIDE\n")
        ft = out / "st 1.ms1ft"; ft.write_text("MonoMass\n3000.0\n")
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        assert "-i=st 1.pbf" in cmd
        assert "-d=db.fasta" in cmd
        assert "-FeatureFile=st 1.ms1ft" in cmd
        assert "-o=." in cmd
        assert not any(str(out) in tok for tok in cmd)

    def test_two_inputs_get_the_feature_file_from_a_preceding_promex_step(self, tmp_path: Path) -> None:
        # Without a feature file MSPathFinderT runs ProMex itself and then draws the
        # feature map, which crashes under Wine before any search. The plan runs ProMex
        # first (map off) and hands its .ms1ft over; see TestFeatureFileStep.
        spec, fas, _ = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        plan = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas), out)
        main = plan.main[-1].argv
        assert f"-i={spec}" in main
        assert f"-d={fas}" in main
        assert "-FeatureFile=sample.ms1ft" in main

    def test_numeric_flags_separate_tokens(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        # default tda=1 -> "-tda" "1" as two separate tokens
        i = cmd.index("-tda")
        assert cmd[i + 1] == "1"
        # default pm_tolerance=10.0 stringified as-is (no de-zeroing)
        j = cmd.index("-PMTolerance")
        assert cmd[j + 1] == "10.0"
        # default min_length=21
        k = cmd.index("-MinLength")
        assert cmd[k + 1] == "21"

    def test_optional_numeric_omitted_when_none(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        # num_matches/ic_mode/activation default None -> their flags absent
        assert "-NumMatchesPerSpec" not in cmd
        assert "-ic" not in cmd
        assert "-ActivationMethod" not in cmd

    def test_ic_mode_and_activation_propagate(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"ic_mode": "SingleInternalCleavage", "activation": "HCD"}),
            (spec, fas, ft), out,
        )
        assert cmd[cmd.index("-ic") + 1] == "SingleInternalCleavage"
        assert cmd[cmd.index("-ActivationMethod") + 1] == "HCD"

    def test_bool_flags_colon_form(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"tag_search": True, "include_decoys": False}),
            (spec, fas, ft), out,
        )
        assert "-TagSearch:true" in cmd
        assert "-IncludeDecoys:false" in cmd

    def test_bool_flags_omitted_when_none(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(_defaults(), (spec, fas, ft), out)
        # tag_search/include_decoys/flip_scoring default None (overwrite defaults to true, see test_overwrite_defaults_to_true_p04)
        assert not any(a.startswith("-TagSearch") for a in cmd)
        assert not any(a.startswith("-IncludeDecoys") for a in cmd)
        assert not any(a.startswith("-UseFlipScoring") for a in cmd)

    def test_path_string_flags_use_equals_form(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"mod_file": "/data/mods.txt", "scans_file": "/data/scans.txt"}),
            (spec, fas, ft), out,
        )
        assert "-ModificationFile=/data/mods.txt" in cmd
        assert "-ScansFilePath=/data/scans.txt" in cmd

    def test_param_file_uses_equals_form(self, tmp_path: Path) -> None:
        """`-ParamFile /abs/path` aborts with "Unrecognized argument name":
        PRISM reads the leading `/` as a flag prefix (verified against
        MSPathFinderT 1.1.7867). Only the equals form works."""
        spec, fas, ft = _seed_inputs(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"param_file": "/data/run.ini"}), (spec, fas, ft), out,
        )
        assert "-ParamFile=/data/run.ini" in cmd
        assert "-ParamFile" not in cmd


class TestValidateInputs:
    def test_passes_three_input_bundle(self, tmp_path: Path) -> None:
        spec, fas, ft = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec, fas, ft), _defaults())

    def test_passes_two_input_bundle(self, tmp_path: Path) -> None:
        spec, fas, _ = _seed_inputs(tmp_path)
        checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec, fas), _defaults())

    def test_rejects_wrong_input_count(self, tmp_path: Path) -> None:
        spec, _, _ = _seed_inputs(tmp_path)
        with pytest.raises(ValueError, match="2 or 3 inputs"):
            checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec,), _defaults())

    def test_rejects_unsupported_spec_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "sample.txt"; bad.write_text("x")
        fas = tmp_path / "db.fasta";   fas.write_text(">x\nM\n")
        with pytest.raises(ValueError, match="unsupported extension"):
            checks.validate_inputs(TOOL_SPECS["mspathfindert"], (bad, fas), _defaults())

    def test_rejects_missing_fasta(self, tmp_path: Path) -> None:
        spec, _, _ = _seed_inputs(tmp_path)
        missing = tmp_path / "nope.fasta"
        with pytest.raises(ValueError, match="FASTA input validation failed"):
            checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec, missing), _defaults())

    def test_rejects_unsupported_feature_file(self, tmp_path: Path) -> None:
        spec, fas, _ = _seed_inputs(tmp_path)
        ft = tmp_path / "feat.txt"; ft.write_text("x")
        with pytest.raises(ValueError, match="feature file must be"):
            checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec, fas, ft), _defaults())

    def test_rejects_missing_feature_file(self, tmp_path: Path) -> None:
        spec, fas, _ = _seed_inputs(tmp_path)
        missing = tmp_path / "gone.ms1ft"
        with pytest.raises(ValueError, match="input validation failed"):
            checks.validate_inputs(TOOL_SPECS["mspathfindert"], (spec, fas, missing), _defaults())


class TestParseProgress:
    def test_matches_processing_line(self) -> None:
        line = "Processing, 100 spectra done, 42.5 % complete"
        prog = checks.parse_progress(TOOL_SPECS["mspathfindert"], line, _defaults(), "t0", 5.0)
        assert prog is not None
        assert prog.percent == 42.5
        assert prog.status == "running"

    def test_matches_integer_percent(self) -> None:
        line = "Processing, 10 scans done, 7 % complete"
        prog = checks.parse_progress(TOOL_SPECS["mspathfindert"], line, _defaults(), "t0", 1.0)
        assert prog is not None
        assert prog.percent == 7.0

    def test_ignores_unrelated_line(self) -> None:
        assert checks.parse_progress(TOOL_SPECS["mspathfindert"], 
            "Loading database...", _defaults(), "t0", 1.0,
        ) is None




THREE_INPUT_ARGV = [
    "/usr/bin/wine", "/opt/InformedProteomics/MSPathFinderT.exe", "-i=st 1.pbf", "-d=db.fasta",
    "-FeatureFile=st 1.ms1ft", "-o=.", "-tda", "1", "-PMTolerance", "10.0", "-FragTolerance", "10.0",
    "-MinLength", "21", "-MaxLength", "500", "-MinCharge", "2", "-MaxCharge", "50",
    "-MinFragCharge", "1", "-MaxFragCharge", "20", "-MinMass", "3000.0", "-MaxMass", "50000.0",
    "-ThreadCount", "4", "-overwrite:true",
]


class TestFeatureFileStep:
    """No feature file given: ProMex (feature map off) runs first and feeds MSPathFinderT."""

    @staticmethod
    def _staged(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
        out = tmp_path / "out"; out.mkdir()
        spec = out / "st 1.pbf"; spec.write_bytes(b"\x00pbf\x00")
        fas = out / "db.fasta"; fas.write_text(">x\nMPEPTIDE\n")
        ft = out / "st 1.ms1ft"; ft.write_text("MonoMass\n3000.0\n")
        return out, spec, fas, ft

    def test_without_feature_file_promex_runs_first_with_map_off(self, tmp_path: Path) -> None:
        out, spec, fas, _ = self._staged(tmp_path)
        plan = TOOL_SPECS["mspathfindert"].build_command(_defaults({"launcher_path": "/usr/bin/wine"}), (spec, fas),
                                                         out)
        assert isinstance(plan, StepPlan)
        first, second = plan.main
        assert first.argv[:2] == ("/usr/bin/wine", "/opt/InformedProteomics/ProMex.exe")
        assert "-FeatureMap:false" in first.argv
        assert "-i=st 1.pbf" in first.argv and "-o=." in first.argv
        assert second.argv[1] == "/opt/InformedProteomics/MSPathFinderT.exe"
        assert "-FeatureFile=st 1.ms1ft" in second.argv
        assert not any(s.prepare for s in plan.steps)

    def test_promex_step_matches_the_standalone_promex_adapter(self, tmp_path: Path) -> None:
        out, spec, fas, _ = self._staged(tmp_path)
        plan = TOOL_SPECS["mspathfindert"].build_command(_defaults({"launcher_path": "/usr/bin/wine"}), (spec, fas),
                                                         out)
        standalone = TOOL_SPECS["promex"].build_command(
            {"binary_path": "/opt/InformedProteomics/ProMex.exe", "launcher_path": "/usr/bin/wine",
             "feature_map": False}, (spec,), out)
        assert list(plan.main[0].argv) == standalone

    def test_search_step_equals_the_three_input_command(self, tmp_path: Path) -> None:
        out, spec, fas, ft = self._staged(tmp_path)
        params = _defaults({"launcher_path": "/usr/bin/wine"})
        plan = TOOL_SPECS["mspathfindert"].build_command(params, (spec, fas), out)
        assert list(plan.main[1].argv) == TOOL_SPECS["mspathfindert"].build_command(params, (spec, fas, ft), out)

    def test_with_feature_file_the_command_is_unchanged(self, tmp_path: Path) -> None:
        out, spec, fas, ft = self._staged(tmp_path)
        cmd = TOOL_SPECS["mspathfindert"].build_command(
            _defaults({"launcher_path": "/usr/bin/wine", "threads": 4}), (spec, fas, ft), out)
        assert cmd == THREE_INPUT_ARGV

    def test_preview_shows_both_steps(self, tmp_path: Path) -> None:
        from topdown_agent.service.stepplan import as_plan
        out, spec, fas, _ = self._staged(tmp_path)
        plan = as_plan(TOOL_SPECS["mspathfindert"].build_command(_defaults({"launcher_path": "/usr/bin/wine"}),
                                                                 (spec, fas), out))
        line = plan.preview()[0]
        assert "ProMex.exe" in line and "MSPathFinderT.exe" in line and line.index("ProMex") < line.index("MSPathFinderT")


FEATURE_MAP_CRASH_LOG = """Feature File Path: auto-find
Running ProMex...
ProMex output: st_1.ms1ft
CLR: Managed code called FailFast.
   at MS.Internal.FontFace.FontFamily.get_NullFontFamilyCanonicalName()
   at OxyPlot.Wpf.PngExporter.Export(IPlotModel model, Stream stream)
   at InformedProteomics.FeatureFinding.Graphics.LcMsFeatureMap.SaveImage(String path)
"""


class TestFeatureMapCrashReceipt:
    def test_receipt_names_the_next_step(self) -> None:
        note = known_runtime_failure(TOOL_SPECS["mspathfindert"], FEATURE_MAP_CRASH_LOG)
        assert note and "feature_map" in note and "promex" in note and ".ms1ft" in note
        assert "topfd" in note and "toppic" in note

    def test_promex_with_map_on_gets_the_same_note(self) -> None:
        assert known_runtime_failure(TOOL_SPECS["promex"], FEATURE_MAP_CRASH_LOG)

    def test_other_tools_and_other_logs_get_none(self) -> None:
        assert known_runtime_failure(TOOL_SPECS["toppic"], FEATURE_MAP_CRASH_LOG) is None
        assert known_runtime_failure(TOOL_SPECS["mspathfindert"], "Processing, 10 spectra done, 7 % complete") is None
