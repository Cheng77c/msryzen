"""Per-suite tests split from tests/service/test_param_coverage_fixes.py."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.service.test_param_coverage_fixes import _defaults, _out, _seed
from topdown_agent.service import checks
from topdown_agent.service.models import InputError, ParamError
from topdown_agent.service.specs import TOOL_SPECS


def _diann_cmd(tmp_path: Path, overrides: dict | None = None) -> list[str]:
    f = _seed(tmp_path, "run.mzML", "lib.tsv", "db.fasta")
    params = _defaults("diann", {"library_path": str(f["lib.tsv"])})
    if overrides:
        params.update(overrides)
    return TOOL_SPECS["diann"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
        params, (f["run.mzML"], f["db.fasta"]), _out(tmp_path),
    )

class TestDiannQuantFlags:
    def test_no_quant_is_never_emitted(self, tmp_path: Path) -> None:
        """`--no-quant` is not a DIA-NN 1.8.x option — the binary answers
        'unrecognised option' and quantifies anyway."""
        cmd = _diann_cmd(tmp_path, {"skip_quant": True})
        assert "--no-quant" not in cmd

    def test_real_quant_switches(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {"no_quant_files": True, "quant_only": True})
        assert "--no-quant-files" in cmd
        assert "--quant-only" in cmd

class TestDiannLibraryFree:
    def test_fasta_search_without_library(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        params = _defaults("diann", {
            "fasta_search": True, "gen_spec_lib": True, "predictor": True,
            "fasta_path": str(f["db.fasta"]),
        })
        params.pop("library_path", None)
        cmd = TOOL_SPECS["diann"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
            params, (f["run.mzML"],), _out(tmp_path),
        )
        assert "--fasta-search" in cmd
        assert "--gen-spec-lib" in cmd
        assert "--predictor" in cmd
        assert "--out-lib" in cmd
        assert "--lib" not in cmd

    def test_validate_inputs_allows_library_free(self, tmp_path: Path) -> None:
        """validate_inputs guards submit; it must agree with build_command."""
        f = _seed(tmp_path, "run.mzML", "db.fasta")
        spec = TOOL_SPECS["diann"]  # type: ignore[index]  reason: dynamic spec lookup
        params = _defaults("diann", {"fasta_search": True, "fasta_path": str(f["db.fasta"])})
        params.pop("library_path", None)
        checks.validate_inputs(spec, (f["run.mzML"],), params)  # must not raise
        params.pop("fasta_path")
        with pytest.raises(ParamError, match="fasta"):
            checks.validate_inputs(spec, (f["run.mzML"],), params)

    def test_validate_inputs_still_requires_library_otherwise(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann")
        params.pop("library_path", None)
        with pytest.raises(ParamError, match="library_path"):
            checks.validate_inputs(TOOL_SPECS["diann"], (f["run.mzML"],), params)  # type: ignore[index]  # reason: TOOL_SPECS is keyed by ToolName

    def test_missing_library_and_no_fasta_search_still_errors(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann")
        params.pop("library_path", None)
        with pytest.raises(InputError, match="library_path"):
            TOOL_SPECS["diann"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
                params, (f["run.mzML"],), _out(tmp_path),
            )

    def test_fasta_search_requires_fasta(self, tmp_path: Path) -> None:
        f = _seed(tmp_path, "run.mzML")
        params = _defaults("diann", {"fasta_search": True})
        params.pop("library_path", None)
        with pytest.raises(InputError, match="fasta"):
            TOOL_SPECS["diann"].build_command(  # type: ignore[index]  reason: dynamic spec lookup
                params, (f["run.mzML"],), _out(tmp_path),
            )

    def test_digest_and_accuracy_knobs(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {
            "cut": "K*,R*", "missed_cleavages": 2, "min_pep_len": 7, "max_pep_len": 30,
            "max_pr_charge": 4, "mass_acc": 15.0, "mass_acc_ms1": 12.0, "scan_window": 8,
            "met_excision": True, "unimod4": True, "unimod35": True, "max_var_mods": 2,
            "var_mods": "UniMod:21,79.966331,STY", "pg_level": 2, "smart_profiling": True,
        })
        pairs = list(zip(cmd, cmd[1:], strict=False))
        assert ("--cut", "K*,R*") in pairs
        assert ("--missed-cleavages", "2") in pairs
        assert ("--mass-acc", "15.0") in pairs
        assert ("--mass-acc-ms1", "12.0") in pairs
        assert ("--window", "8") in pairs
        assert ("--var-mods", "2") in pairs
        assert ("--var-mod", "UniMod:21,79.966331,STY") in pairs
        assert ("--pg-level", "2") in pairs
        for flag in ("--met-excision", "--unimod4", "--unimod35", "--smart-profiling"):
            assert flag in cmd

    def test_extra_cmdline_is_shell_quoted(self, tmp_path: Path) -> None:
        cmd = _diann_cmd(tmp_path, {"extra_cmdline": "--out-lib '/tmp/a b'"})
        assert "--out-lib" in cmd
        assert "/tmp/a b" in cmd
