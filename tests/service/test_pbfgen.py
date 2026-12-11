"""PbfGen — Informed-Proteomics .NET EXE that converts .raw/.mzML into the
binary .pbf working buffer consumed by ProMex / MSPathFinderT.

Invoked via a launcher (mono/wine) over a Windows-style PRISM CLI: every
path-bearing flag uses the ``key=value`` form (``-i=...``, ``-o=...``) so an
absolute ``/path`` is not mis-parsed as a flag. Input refusals come from the
declarative ``input_rules`` as ``InputError`` (a ``ValueError`` subclass).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from topdown_agent.service.specs import TOOL_SPECS
from topdown_agent.service import checks


def _defaults(overrides: dict | None = None) -> dict:
    base = {
        name: pd.default
        for name, pd in TOOL_SPECS["pbfgen"].param_defs.items()
        if pd.default is not None
    }
    # All PBFGEN_PARAMS default to None, so base is empty; the launcher/binary
    # come from the runtime envelope (set by the service), not param_defs.
    base.setdefault("binary_path", "/opt/InformedProteomics/PbfGen.exe")
    base.setdefault("launcher_path", "mono")
    if overrides:
        base.update(overrides)
    return base


def _seed_input(tmp_path: Path, name: str = "sample.mzML") -> Path:
    raw_dir = tmp_path / "raw"; raw_dir.mkdir()
    mz = raw_dir / name; mz.write_text("<mzML/>")
    return mz


class TestSpecRegistration:
    def test_registered(self) -> None:
        assert "pbfgen" in TOOL_SPECS

    def test_supported_extensions(self) -> None:
        assert ".raw" in TOOL_SPECS["pbfgen"].supported_input_extensions
        assert ".mzML" in TOOL_SPECS["pbfgen"].supported_input_extensions


class TestBuildCommand:
    def test_launcher_then_binary_prefix(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(_defaults(), (mz,), out)
        assert cmd[0] == "mono"
        assert cmd[1] == "/opt/InformedProteomics/PbfGen.exe"

    def test_binary_only_when_no_launcher(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(
            _defaults({"launcher_path": None}), (mz,), out,
        )
        assert cmd[0] == "/opt/InformedProteomics/PbfGen.exe"

    def test_input_output_use_equals_form(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(_defaults(), (mz,), out)
        assert f"-i={mz}" in cmd
        assert f"-o={out}" in cmd
        # Bare flag forms must not appear — would break PRISM CLI on abs paths.
        assert "-i" not in cmd
        assert "-o" not in cmd

    def test_no_scan_range_by_default(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(_defaults(), (mz,), out)
        assert "-start" not in cmd
        assert "-end" not in cmd
        assert not any(a.startswith("-ParamFile") for a in cmd)

    def test_scan_range_propagates(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(
            _defaults({"start_scan": 100, "end_scan": 200}), (mz,), out,
        )
        assert "-start" in cmd and cmd[cmd.index("-start") + 1] == "100"
        assert "-end" in cmd and cmd[cmd.index("-end") + 1] == "200"

    def test_scan_range_coerced_to_int_string(self, tmp_path: Path) -> None:
        # str(int(v)) — a float value loses its fractional/zero tail.
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(
            _defaults({"start_scan": 5.0}), (mz,), out,
        )
        assert cmd[cmd.index("-start") + 1] == "5"

    def test_param_file_uses_equals_form(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        out = tmp_path / "out"; out.mkdir()
        cmd = TOOL_SPECS["pbfgen"].build_command(
            _defaults({"param_file": "/etc/pbf.ini"}), (mz,), out,
        )
        assert "-ParamFile=/etc/pbf.ini" in cmd


class TestValidateInputs:
    def test_rejects_zero_inputs(self) -> None:
        with pytest.raises(ValueError, match="exactly one input file"):
            checks.validate_inputs(TOOL_SPECS["pbfgen"], (), _defaults())

    def test_rejects_multiple_inputs(self, tmp_path: Path) -> None:
        a = _seed_input(tmp_path, "a.mzML")
        b = a.parent / "b.mzML"; b.write_text("<mzML/>")
        with pytest.raises(ValueError, match="exactly one input file"):
            checks.validate_inputs(TOOL_SPECS["pbfgen"], (a, b), _defaults())

    def test_rejects_unsupported_extension(self, tmp_path: Path) -> None:
        bad = tmp_path / "x.txt"; bad.write_text("nope")
        with pytest.raises(ValueError, match="unsupported extension"):
            checks.validate_inputs(TOOL_SPECS["pbfgen"], (bad,), _defaults())

    def test_rejects_missing_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "ghost.mzML"  # never created
        with pytest.raises(ValueError, match="does not exist"):
            checks.validate_inputs(TOOL_SPECS["pbfgen"], (missing,), _defaults())

    def test_accepts_mzml(self, tmp_path: Path) -> None:
        mz = _seed_input(tmp_path)
        checks.validate_inputs(TOOL_SPECS["pbfgen"], (mz,), _defaults())

    def test_accepts_raw_case_insensitive(self, tmp_path: Path) -> None:
        raw = _seed_input(tmp_path, "sample.RAW")
        checks.validate_inputs(TOOL_SPECS["pbfgen"], (raw,), _defaults())


class TestParseProgress:
    def test_matches_writing_line(self) -> None:
        line = "Writing scan 4200, 42.5% complete"
        snap = checks.parse_progress(TOOL_SPECS["pbfgen"], line, _defaults(), "2026-01-01T00:00:00Z", 1.5)
        assert snap is not None
        assert snap.percent == 42.5

    def test_matches_integer_percent(self) -> None:
        snap = checks.parse_progress(TOOL_SPECS["pbfgen"], 
            "Writing foo.pbf, 100% complete", _defaults(), "2026-01-01T00:00:00Z", 0.0,
        )
        assert snap is not None
        assert snap.percent == 100.0

    def test_returns_none_on_unrelated_line(self) -> None:
        assert checks.parse_progress(TOOL_SPECS["pbfgen"], 
            "Loading spectra...", _defaults(), "2026-01-01T00:00:00Z", 0.0,
        ) is None
