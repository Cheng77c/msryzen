"""TopFD — top-down deconvolution ToolSpec pure-function coverage.

build_command emits a native binary invocation (no java -cp): valued flags map
via str(params[key]) (NO zero-stripping → 70000.0, 0.02, …) and boolean flags
append only when truthy. validate_inputs/output raise plain ValueError. Output
discovery tolerates either flat or {stem}_file/-nested _ms1.msalign.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["topfd"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_input(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"; raw.mkdir()
    mz = raw / "sample.mzML"; mz.write_text("<mzML/>")
    return mz


def _seed_output(tmp_path: Path, stem: str = "sample", *, nested: bool = False) -> Path:
    out = tmp_path / "out"; out.mkdir()
    if nested:
        sub = out / f"{stem}_file"; sub.mkdir()
        (sub / f"{stem}_ms1.msalign").write_text("BEGIN IONS\nEND IONS\n")
    else:
        (out / f"{stem}_ms1.msalign").write_text("BEGIN IONS\nEND IONS\n")
    (out / f"{stem}_ms2.msalign").write_text("BEGIN IONS\nEND IONS\nBEGIN IONS\nEND IONS\n")
    (out / f"{stem}_ms1.feature").write_text("feat1\n")
    (out / f"{stem}_ms2.feature").write_text("feat2\n")
    return out


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "topfd" in TOOL_SPECS

    def test_supported_extensions(self) -> None:
        assert TOOL_SPECS["topfd"].supported_input_extensions == (".mzML", ".mzXML")


class TestBuildCommand:
    def test_binary_is_first_arg_default_topfd(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), tmp_path / "out")
        # Without params["binary_path"] the steps executor falls back to the
        # spec's default_binary.
        assert cmd[0] == "topfd"

    def test_binary_path_override(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(
            _defaults({"binary_path": "/opt/topfd"}), (mz,), tmp_path / "out",
        )
        assert cmd[0] == "/opt/topfd"

    def test_last_arg_is_input_path(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), tmp_path / "out")
        assert cmd[-1] == str(mz)

    def test_input_staged_in_cwd_is_passed_by_bare_name(self, tmp_path: Path) -> None:
        # desk-S6: the official Windows TopFD decodes argv paths as UTF-8 while it gets
        # ANSI (GBK) bytes, so any non-ASCII path ("Topdown 工作区", a Chinese user
        # name) makes it exit at once ("Illegal byte sequence"). The runner stages
        # the spectrum file into output_dir, which is the process cwd: pass its name.
        out = tmp_path / "Topdown 工作区" / "topfd"; out.mkdir(parents=True)
        mz = out / "st 1.mzML"; mz.write_text("<mzML/>")
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), out)
        assert cmd[-1] == "st 1.mzML"

    def test_valued_flags_keep_raw_repr(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults({"threads": 4}), (mz,), tmp_path / "out")
        # str(params[key]) — floats keep trailing zeros, no formatting.
        assert cmd[cmd.index("-a") + 1] == "FILE"
        assert cmd[cmd.index("-c") + 1] == "30"
        assert cmd[cmd.index("-m") + 1] == "70000.0"
        assert cmd[cmd.index("-e") + 1] == "0.02"
        assert cmd[cmd.index("-r") + 1] == "3.0"
        assert cmd[cmd.index("-s") + 1] == "1.0"
        assert cmd[cmd.index("-w") + 1] == "3.0"
        assert cmd[cmd.index("-t") + 1] == "0.1"
        assert cmd[cmd.index("-u") + 1] == "4"

    def test_env_cnn_cutoff_zero_is_emitted(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), tmp_path / "out")
        # default 0.0 is not None → flag is present with "0.0".
        assert "-v" in cmd
        assert cmd[cmd.index("-v") + 1] == "0.0"

    def test_none_valued_flag_skipped(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(
            _defaults({"max_charge": None}), (mz,), tmp_path / "out",
        )
        assert "-c" not in cmd

    def test_boolean_flags_default_off(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), tmp_path / "out")
        for flag in ("-n", "-o", "-d", "-i", "-f", "-g"):
            assert flag not in cmd

    def test_boolean_flags_when_true(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(
            _defaults({
                "use_msdeconv": True,
                "missing_level_one": True,
                "disable_frag_num_filtering": True,
                "single_scan_noise": True,
                "disable_additional_feature_search": True,
                "skip_html_folder": True,
            }),
            (mz,), tmp_path / "out",
        )
        for flag in ("-n", "-o", "-d", "-i", "-f", "-g"):
            assert flag in cmd
        # bare flags carry no value
        assert cmd.count("-g") == 1

    def test_no_java_cp_invocation(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        cmd = TOOL_SPECS["topfd"].build_command(_defaults(), (mz,), tmp_path / "out")
        assert "java" not in cmd
        assert "-cp" not in cmd


class TestValidateInputs:
    def test_passes_single_mzml(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        checks.validate_inputs(TOOL_SPECS["topfd"], (mz,), _defaults())

    def test_rejects_wrong_count(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        with pytest.raises(ValueError, match="exactly one input file"):
            checks.validate_inputs(TOOL_SPECS["topfd"], (mz, mz), _defaults())

    def test_rejects_zero_inputs(self) -> None:
        with pytest.raises(ValueError, match="exactly one input file"):
            checks.validate_inputs(TOOL_SPECS["topfd"], (), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["topfd"], (tmp_path / "nope.mzML",), _defaults())

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "sample.raw"; bad.write_text("x")
        with pytest.raises(ValueError, match="only accepts .mzML/.mzXML"):
            checks.validate_inputs(TOOL_SPECS["topfd"], (bad,), _defaults())

    def test_accepts_mzxml(self, tmp_path: Path) -> None:
        mz = tmp_path / "sample.mzXML"; mz.write_text("<mzXML/>")
        checks.validate_inputs(TOOL_SPECS["topfd"], (mz,), _defaults())


class TestParseProgress:
    def test_matches_processing_line(self) -> None:
        prog = _parse_progress("Processing spectrum scan 1234 ... 42.5%")
        assert prog is not None
        assert prog.percent == 42.5

    def test_case_insensitive(self) -> None:
        prog = _parse_progress("PROCESSING SPECTRUM SCAN 7 ... 100%")
        assert prog is not None
        assert prog.percent == 100.0

    def test_no_match_returns_none(self) -> None:
        assert _parse_progress("some unrelated log line") is None

    def test_no_match_on_partial(self) -> None:
        assert _parse_progress("Processing spectrum scan 5") is None


def _parse_progress(line: str):
    return checks.parse_progress(TOOL_SPECS["topfd"], line, {}, "2026-01-01T00:00:00Z", 1.0)
