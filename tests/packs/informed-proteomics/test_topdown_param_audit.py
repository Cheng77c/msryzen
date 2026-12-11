"""Per-suite tests split from tests/service/test_topdown_param_audit.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_topdown_param_audit import _defaults, _fasta, _mzml, _search_argv
from topdown_agent.service.specs import TOOL_SPECS


def _pbf(tmp_path: Path) -> Path:
    p = tmp_path / "sample_ms2.pbf"
    p.write_bytes(b"\x00pbf\x00")
    return p


class TestMsPathFinderParamFile:
    """`-ParamFile /abs/path` makes PRISM parse `/abs` as a flag name:

        Error: Unrecognized argument name: tmp/.../pf.txt

    The equals form is accepted and the file's values are honoured. Every other
    path-bearing flag in this spec already used it; ParamFile was the outlier.
    """

    def _cmd(self, tmp_path: Path, **over: object) -> list[str]:
        out = tmp_path / "out"
        out.mkdir(exist_ok=True)
        return _search_argv(TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("mspathfindert", dict(over)),
            (_pbf(tmp_path), _fasta(tmp_path)), out,
        ))

    def test_param_file_uses_equals_form(self, tmp_path: Path) -> None:
        cmd = self._cmd(tmp_path, param_file="/data/run.ini")
        assert "-ParamFile=/data/run.ini" in cmd
        assert "-ParamFile" not in cmd  # never the bare two-token form

    def test_no_bare_absolute_path_argument(self, tmp_path: Path) -> None:
        """Nothing in the argv may be a lone '/...' token — PRISM would read
        it as a flag."""
        cmd = self._cmd(tmp_path, param_file="/data/run.ini",
                        mod_file="/data/mods.txt", scans_file="/data/scans.txt")
        strays = [a for a in cmd[2:] if a.startswith("/")]
        assert not strays, f"bare path arguments PRISM will misparse: {strays}"

    def test_param_file_absent_by_default(self, tmp_path: Path) -> None:
        assert not any(a.startswith("-ParamFile") for a in self._cmd(tmp_path))

class TestEscapeHatches:

    @pytest.mark.parametrize("tool", ("pbfgen", "promex"))
    def test_informed_proteomics_hatch_appended(self, tool: str, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = TOOL_SPECS[tool].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults(tool, {"extra_cmdline": "-ms1ft=."}), (_mzml(tmp_path),), out)
        assert cmd[-1] == "-ms1ft=."

    def test_mspathfindert_hatch_appended(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        cmd = _search_argv(TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("mspathfindert", {"extra_cmdline": "-CreateParamFile=x.txt"}),
            (_pbf(tmp_path), _fasta(tmp_path)), out))
        assert cmd[-1] == "-CreateParamFile=x.txt"

class TestDefaultsUnchanged:

    def test_pbfgen_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        mz = _mzml(tmp_path)
        cmd = TOOL_SPECS["pbfgen"].build_command(_defaults("pbfgen"), (mz,), out)  # type: ignore[index]  reason: dynamic spec lookup
        assert cmd == ["/opt/InformedProteomics/PbfGen.exe", f"-i={mz}", f"-o={out}"]

    def test_promex_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        pbf = tmp_path / "a.pbf"
        pbf.write_bytes(b"x")
        cmd = TOOL_SPECS["promex"].build_command(_defaults("promex"), (pbf,), out)  # type: ignore[index]  reason: dynamic spec lookup
        # D160: -o is always "." (the node's own output_dir doubles as the
        # process cwd); -i stays absolute here because pbf is not staged
        # into out (this call skips the runner's staging step).
        assert cmd == ["/opt/InformedProteomics/ProMex.exe", f"-i={pbf}", "-o=.",
                       "-FeatureMap:false"]

    def test_mspathfindert_default_argv(self, tmp_path: Path) -> None:
        out = tmp_path / "out"
        out.mkdir()
        msa, fas = _pbf(tmp_path), _fasta(tmp_path)
        built = TOOL_SPECS["mspathfindert"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            _defaults("mspathfindert"), (msa, fas), out)
        # No feature file: ProMex (map off) runs first, its .ms1ft feeds the search step.
        assert built.main[0].argv[0] == "/opt/InformedProteomics/ProMex.exe"
        cmd = _search_argv(built)
        # D160: -o is always "." (the node's own output_dir doubles as the
        # process cwd); -i/-d stay absolute here because msa/fas are not
        # staged into out (this call skips the runner's staging step).
        assert cmd == [
            "/opt/InformedProteomics/MSPathFinderT.exe",
            f"-i={msa}", f"-d={fas}", "-FeatureFile=sample_ms2.ms1ft", "-o=.",
            "-tda", "1",
            "-PMTolerance", "10.0", "-FragTolerance", "10.0",
            "-MinLength", "21", "-MaxLength", "500",
            "-MinCharge", "2", "-MaxCharge", "50",
            "-MinFragCharge", "1", "-MaxFragCharge", "20",
            "-MinMass", "3000.0", "-MaxMass", "50000.0",
            # P0-4 fix round 1: a rerun in the same directory must search again, not
            # keep results of other parameters ("exists; skipping target search").
            "-overwrite:true",
        ]
