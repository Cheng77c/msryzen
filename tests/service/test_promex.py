"""ProMex — Informed-Proteomics MS1 feature detector (pipeline C).

ProMex is a .NET Framework EXE invoked through a wine/mono launcher. The spec
builds a PRISM-style CLI (``-i=<in>``, ``-o=<dir>``, two-token numeric flags,
inline ``-Flag:true`` booleans), reports progress off "Processing N% of mass
bins" log lines, and names its output by the input stem (``<stem>.ms1ft``).

These tests exercise the ToolSpec functions directly. The ToolService normally
injects ``binary_path`` (+ optional ``launcher_path``) into params before
calling build_command — see service.py — so we inject them here too.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["promex"].param_defs.items()
        if pd.default is not None
    }
    # The service injects the resolved binary (and launcher for wine/mono EXEs)
    # into runtime params; param_defs does not carry them.
    base["binary_path"] = "/opt/InformedProteomics/ProMex.exe"
    base["launcher_path"] = "wine"
    if overrides:
        base.update(overrides)
    return base


def _seed_pbf(tmp_path: Path, name: str = "sample.pbf") -> Path:
    raw = tmp_path / "raw"
    raw.mkdir(exist_ok=True)
    p = raw / name
    p.write_bytes(b"PBF\x00fakecontent")
    return p


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "promex" in TOOL_SPECS

    def test_default_binary_and_extensions(self) -> None:
        assert TOOL_SPECS["promex"].default_binary == "/opt/InformedProteomics/ProMex.exe"
        for ext in (".pbf", ".mzML", ".raw"):
            assert ext in TOOL_SPECS["promex"].supported_input_extensions

    def test_pbf_is_staged_into_own_output_dir(self) -> None:
        # D160: without this the .pbf stays in PbfGen's node dir, and
        # _build_promex_command has nothing to spell as a bare relative name.
        assert TOOL_SPECS["promex"].staged_input_indexes == (0,)

    def test_feature_map_defaults_off(self) -> None:
        # OxyPlot.Wpf PNG render crashes under wine on headless Linux.
        assert TOOL_SPECS["promex"].param_defs["feature_map"].default is False


class TestBuildCommand:
    def test_launcher_prefix_then_binary(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(_defaults(), (pbf,), out)
        assert cmd[0] == "wine"
        assert cmd[1] == "/opt/InformedProteomics/ProMex.exe"

    def test_no_launcher_uses_binary_directly(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        params = _defaults({"launcher_path": None})
        cmd = TOOL_SPECS["promex"].build_command(params, (pbf,), out)
        assert cmd[0] == "/opt/InformedProteomics/ProMex.exe"

    def test_input_and_output_use_equals_form(self, tmp_path: Path) -> None:
        # PRISM CLI parses a leading "/" as a flag, so paths must use key=value.
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(_defaults(), (pbf,), out)
        # D160: -i is unstaged here (pbf.parent != out), so it stays absolute;
        # -o is always "." — the node's own output_dir doubles as the process
        # cwd (Run.cwd=None), never an absolute path. See
        # test_ascii_staging_uses_bare_relative_name for the staged case,
        # which is the actual D160 fix.
        assert f"-i={pbf}" in cmd
        assert "-o=." in cmd
        # Bare forms must not leak through.
        assert "-i" not in cmd
        assert "-o" not in cmd

    def test_ascii_staging_uses_bare_relative_name(self, tmp_path: Path) -> None:
        # D160: ProMex.exe crashes decoding a non-ASCII absolute path in its
        # own -i/-o argv (the default Chinese workspace). Once the .pbf is
        # staged into this node's own output_dir (staged_input_indexes), the
        # argv must spell it as a bare relative name so it never carries an
        # absolute path at all, ASCII or not.
        out = tmp_path / "out"; out.mkdir()
        pbf = out / "st 1.pbf"
        pbf.write_bytes(b"PBF\x00fakecontent")
        cmd = TOOL_SPECS["promex"].build_command(_defaults(), (pbf,), out)
        assert "-i=st 1.pbf" in cmd
        assert "-o=." in cmd
        assert not any(str(out) in tok for tok in cmd)

    def test_defaults_emit_threads_and_feature_map(self, tmp_path: Path) -> None:
        # Only feature_map (False) has a non-None spec default; threads comes from default_threads.
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        assert "-MaxThreads" not in TOOL_SPECS["promex"].build_command(_defaults(), (pbf,), out)
        cmd = TOOL_SPECS["promex"].build_command(_defaults({"threads": 4}), (pbf,), out)
        assert "-MaxThreads" in cmd
        assert cmd[cmd.index("-MaxThreads") + 1] == "4"
        assert "-FeatureMap:false" in cmd

    def test_numeric_flags_are_two_tokens(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(
            _defaults({
                "min_charge": 2, "max_charge": 40,
                "min_mass": 1000.0, "max_mass": 30000.0,
                "bin_res_ppm": 16, "score_threshold": -10.0,
            }),
            (pbf,), out,
        )
        for flag, val in (
            ("-MinCharge", "2"), ("-MaxCharge", "40"),
            ("-MinMass", "1000.0"), ("-MaxMass", "30000.0"),
            ("-BinResPPM", "16"), ("-ScoreThreshold", "-10.0"),
        ):
            assert flag in cmd, flag
            assert cmd[cmd.index(flag) + 1] == val

    def test_inline_bool_flags(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(
            _defaults({"feature_map": True, "score_extended": True, "write_csv": False}),
            (pbf,), out,
        )
        assert "-FeatureMap:true" in cmd
        assert "-Score:true" in cmd
        assert "-csv:false" in cmd

    def test_unset_optional_flags_absent(self, tmp_path: Path) -> None:
        # None-defaulted params (e.g. score_extended/write_csv/min_charge) must
        # not appear when left unset.
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(_defaults(), (pbf,), out)
        joined = " ".join(cmd)
        assert "-Score:" not in joined
        assert "-csv:" not in joined
        assert "-MinCharge" not in cmd
        assert "-MinMass" not in cmd

    def test_param_file_emitted(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["promex"].build_command(
            _defaults({"param_file": "/cfg/promex.ini"}), (pbf,), out,
        )
        assert "-ParamFile=/cfg/promex.ini" in cmd


class TestValidateInputs:
    def test_accepts_pbf(self, tmp_path: Path) -> None:
        pbf = _seed_pbf(tmp_path)
        checks.validate_inputs(TOOL_SPECS["promex"], (pbf,), _defaults())

    def test_accepts_mzml(self, tmp_path: Path) -> None:
        mz = tmp_path / "x.mzML"; mz.write_text("<mzML/>")
        checks.validate_inputs(TOOL_SPECS["promex"], (mz,), _defaults())

    def test_rejects_wrong_input_count(self, tmp_path: Path) -> None:
        a = _seed_pbf(tmp_path, "a.pbf")
        b = _seed_pbf(tmp_path, "b.pbf")
        with pytest.raises(ValueError, match="exactly one input"):
            checks.validate_inputs(TOOL_SPECS["promex"], (a, b), _defaults())

    def test_rejects_zero_inputs(self) -> None:
        with pytest.raises(ValueError, match="exactly one input"):
            checks.validate_inputs(TOOL_SPECS["promex"], (), _defaults())

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("nope")
        with pytest.raises(ValueError, match="unsupported extension"):
            checks.validate_inputs(TOOL_SPECS["promex"], (bad,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "ghost.pbf"  # valid ext, never created
        with pytest.raises(ValueError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["promex"], (missing,), _defaults())


class TestParseProgress:
    def test_matches_mass_bins_line(self) -> None:
        line = "Processing 97.4% of mass bins (46161.0 Da); elapsed time = 1008.0 sec"
        p = checks.parse_progress(TOOL_SPECS["promex"], line, _defaults(), "2026-01-01T00:00:00Z", 12.5)
        assert p is not None
        assert p.percent == 97.4
        assert p.tool == "promex"
        assert p.status == "running"
        assert p.elapsed_seconds == 12.5

    def test_matches_integer_percent(self) -> None:
        p = checks.parse_progress(TOOL_SPECS["promex"], "Processing 5% of mass bins", _defaults(), "t", 0.0)
        assert p is not None and p.percent == 5.0

    def test_ignores_noise(self) -> None:
        for line in ("", "Done.", "Loading database", "Writing 50% complete"):
            assert checks.parse_progress(TOOL_SPECS["promex"], line, _defaults(), "t", 0.0) is None
