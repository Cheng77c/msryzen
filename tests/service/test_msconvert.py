"""msconvert — ProteoWizard format conversion (runs under wine).

The spec is a thin ToolSpec wrapper around ProteoWizard's `msconvert` CLI:
build_command assembles the flag soup, validate_inputs gates on file
extension/existence (raising plain ValueError), and parse_progress scrapes the
"writing spectra: N/M" line. Products are claimed from the declared output
patterns, not read back by the spec (C11).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["msconvert"].param_defs.items()
        if pd.default is not None
    }
    if overrides:
        base.update(overrides)
    return base


def _seed_raw(tmp_path: Path) -> Path:
    raw = tmp_path / "sample.raw"
    raw.write_text("binary-ish")
    return raw


def _seed_mzml(tmp_path: Path, name: str = "sample.mzML") -> Path:
    mz = tmp_path / name
    mz.write_text('<?xml version="1.0"?><mzML/>')
    return mz


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "msconvert" in TOOL_SPECS
        assert TOOL_SPECS["msconvert"] is TOOL_SPECS["msconvert"]


class TestBuildCommand:
    def test_default_argv_shape(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults(), (raw,), out)
        # binary_path isn't a declared param → falls back to "msconvert"
        assert cmd[0] == "msconvert"
        assert str(raw) in cmd
        assert "--mzML" in cmd
        # output dir passed via -o
        oi = cmd.index("-o")
        assert cmd[oi + 1] == str(out)

    def test_defaults_emit_verbose_precision_zlib_and_peakpicking_filter(
        self, tmp_path: Path,
    ) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults(), (raw,), out)
        assert "-v" in cmd            # verbose default True
        assert "--64" in cmd          # precision default 64
        assert "-z" in cmd            # zlib default True
        # default filters carry the centroiding peakPicking filter as one token
        fi = cmd.index("--filter")
        assert cmd[fi + 1] == "peakPicking true 1-"

    def test_precision_32(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults({"precision": 32}), (raw,), out)
        assert "--32" in cmd
        assert "--64" not in cmd

    def test_output_format_propagates(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"output_format": "mzXML"}), (raw,), out,
        )
        assert "--mzXML" in cmd
        assert "--mzML" not in cmd

    def test_launcher_prefixes_binary(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"launcher_path": "wine"}), (raw,), out,
        )
        assert cmd[0] == "wine"
        assert cmd[1] == "msconvert"

    def test_binary_path_override(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"binary_path": "/opt/pwiz/msconvert.exe"}), (raw,), out,
        )
        assert cmd[0] == "/opt/pwiz/msconvert.exe"

    def test_zlib_off_drops_z_flag(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults({"zlib": False}), (raw,), out)
        assert "-z" not in cmd

    def test_zlib_off_states_the_off_switch(self, tmp_path: Path) -> None:
        """msconvert compresses by default, so leaving the flag out does not turn
        compression off (wine msconvert 3.0.25323: no flag -> Compression-Zlib)."""
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults({"zlib": False}), (raw,), out)
        assert "--zlib=off" in cmd

    def test_zlib_on_sends_z_and_no_off_switch(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        for params in (_defaults(), _defaults({"zlib": True})):
            cmd = TOOL_SPECS["msconvert"].build_command(params, (raw,), out)
            assert "-z" in cmd
            assert "--zlib=off" not in cmd

    def test_verbose_off_drops_v_flag(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults({"verbose": False}), (raw,), out)
        assert "-v" not in cmd

    def test_multiple_inputs_all_present(self, tmp_path: Path) -> None:
        a = tmp_path / "a.raw"; a.write_text("x")
        b = tmp_path / "b.raw"; b.write_text("y")
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(_defaults(), (a, b), out)
        assert str(a) in cmd
        assert str(b) in cmd

    def test_extension_override_is_passed_with_its_leading_dot(self, tmp_path: Path) -> None:
        """msconvert 把 `-e` 的值原样接在文件名后面：`-e mgf` 产出 `pxd000001mgf`。

        真模型 e2e 实测（msconvert 自报 `extension: mgf`，产物名没有点）。这条原先钉的是
        「去掉点」——钉住的是命令行形状，恰好把缺陷当成了规格。带不带点都要规整成带点。
        """
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        for given in (".mz5", "mz5"):
            cmd = TOOL_SPECS["msconvert"].build_command(_defaults({"extension": given}), (raw,), out)
            assert cmd[cmd.index("-e") + 1] == ".mz5", (given, cmd)

    def test_extra_filters_each_repeated(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"filters": ("peakPicking true 1-", "msLevel 2-")}),
            (raw,), out,
        )
        assert cmd.count("--filter") == 2
        # both filter values present immediately after a --filter token
        idxs = [i for i, t in enumerate(cmd) if t == "--filter"]
        vals = {cmd[i + 1] for i in idxs}
        assert vals == {"peakPicking true 1-", "msLevel 2-"}

    def test_chromatogram_filters(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"chromatogram_filters": ("polarity positive",)}),
            (raw,), out,
        )
        ci = cmd.index("--chromatogramFilter")
        assert cmd[ci + 1] == "polarity positive"

    def test_mz_inten_precision_flags(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"mz_precision": 32, "inten_precision": 64}), (raw,), out,
        )
        assert "--mz32" in cmd
        assert "--inten64" in cmd

    def test_numpress_boolean_flags(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({
                "numpress_linear": True,
                "numpress_pic": True,
                "numpress_slof": True,
                "numpress_all": True,
            }),
            (raw,), out,
        )
        assert "--numpressLinear" in cmd
        assert "--numpressPic" in cmd
        assert "--numpressSlof" in cmd
        assert "--numpressAll" in cmd

    def test_numpress_linear_abs_tol_uses_equals_form(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"numpress_linear_abs_tol": 1e-4}), (raw,), out,
        )
        assert "--numpressLinearAbsTol=0.0001" in cmd
        assert "--numpressLinearAbsTol" not in cmd

    def test_truncation_int_strings(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({"mz_truncation": 12, "inten_truncation": 8}), (raw,), out,
        )
        mi = cmd.index("--mzTruncation")
        assert cmd[mi + 1] == "12"
        ii = cmd.index("--intenTruncation")
        assert cmd[ii + 1] == "8"

    def test_outfile_and_io_files(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({
                "outfile": "result.mzML",
                "contact_info": "/tmp/contact.txt",
                "filelist": "/tmp/files.txt",
                "config_file": "/tmp/cfg.txt",
            }),
            (raw,), out,
        )
        oi = cmd.index("--outfile"); assert cmd[oi + 1] == "result.mzML"
        ci = cmd.index("-i"); assert cmd[ci + 1] == "/tmp/contact.txt"
        fi = cmd.index("-f"); assert cmd[fi + 1] == "/tmp/files.txt"
        gi = cmd.index("-c"); assert cmd[gi + 1] == "/tmp/cfg.txt"

    def test_misc_boolean_flags(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["msconvert"].build_command(
            _defaults({
                "single_threaded": True,
                "continue_on_error": True,
                "merge": True,
                "gzip": True,
                "noindex": True,
            }),
            (raw,), out,
        )
        for flag in ("--singleThreaded", "--continueOnError", "--merge", "--gzip", "--noindex"):
            assert flag in cmd


class TestValidateInputs:
    def test_rejects_empty_inputs(self) -> None:
        with pytest.raises(ValueError, match="at least one input"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (), _defaults())

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "sample.txt"; bad.write_text("x")
        with pytest.raises(ValueError, match="unsupported extension"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (bad,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "ghost.raw"
        with pytest.raises(ValueError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (missing,), _defaults())

    def test_rejects_mzml_without_xml_header(self, tmp_path: Path) -> None:
        mz = tmp_path / "bad.mzML"; mz.write_text("not xml at all")
        with pytest.raises(ValueError, match="XML header missing"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (mz,), _defaults())

    def test_rejects_duplicate_basenames(self, tmp_path: Path) -> None:
        d1 = tmp_path / "a"; d1.mkdir()
        d2 = tmp_path / "b"; d2.mkdir()
        f1 = d1 / "sample.raw"; f1.write_text("x")
        f2 = d2 / "sample.raw"; f2.write_text("y")
        with pytest.raises(ValueError, match="unique basenames"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (f1, f2), _defaults())

    def test_accepts_valid_raw(self, tmp_path: Path) -> None:
        raw = _seed_raw(tmp_path)
        checks.validate_inputs(TOOL_SPECS["msconvert"], (raw,), _defaults())  # no raise

    def test_accepts_valid_mzml(self, tmp_path: Path) -> None:
        mz = _seed_mzml(tmp_path)
        checks.validate_inputs(TOOL_SPECS["msconvert"], (mz,), _defaults())  # no raise

    def test_accepts_bruker_d_directory(self, tmp_path: Path) -> None:
        d = tmp_path / "run.d"; d.mkdir()
        (d / "analysis.tdf").write_text("x")  # non-empty dir
        checks.validate_inputs(TOOL_SPECS["msconvert"], (d,), _defaults())  # no raise

    def test_rejects_empty_d_directory(self, tmp_path: Path) -> None:
        d = tmp_path / "run.d"; d.mkdir()
        with pytest.raises(ValueError, match="is empty"):
            checks.validate_inputs(TOOL_SPECS["msconvert"], (d,), _defaults())


class TestParseProgress:
    def test_matches_writing_spectra_line(self) -> None:
        prog = checks.parse_progress(TOOL_SPECS["msconvert"], 
            "writing spectra: 50/200", {}, "2026-01-01T00:00:00Z", 12.3456,
        )
        assert prog is not None
        assert prog.current == 50
        assert prog.total == 200
        assert prog.percent == 25.0
        assert prog.status == "running"
        assert prog.elapsed_seconds == 12.346  # rounded to 3 dp

    def test_returns_none_on_non_match(self) -> None:
        assert checks.parse_progress(TOOL_SPECS["msconvert"], 
            "loading run...", {}, "2026-01-01T00:00:00Z", 1.0,
        ) is None

    def test_percent_none_when_total_zero(self) -> None:
        prog = checks.parse_progress(TOOL_SPECS["msconvert"], 
            "writing spectra: 0/0", {}, "2026-01-01T00:00:00Z", 1.0,
        )
        assert prog is not None
        assert prog.total == 0
        assert prog.percent is None


